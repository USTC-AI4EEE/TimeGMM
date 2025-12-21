import torch
import math
import torch.nn as nn
import torch.distributions as D


from probts.model.forecaster import Forecaster
from probts.model.nn.arch.decomp import series_decomp
from probts.model.nn.arch.TimeGMMModule.TimeGMM_backbone import TimeGMM_backbone, DiT_backbone
from probts.model.nn.arch.TimeGMMModule.GRIN import GRIN

class TimeGMM(Forecaster):
    def __init__(
        self,
        patch_len: int,
        kernel_size:int,
        emb_dim:int,
        K:int=8,
        grin:int=1,
        **kwargs
    ):
        super().__init__(**kwargs)
        if self.input_size != self.target_dim:
            self.enc_linear = nn.Linear(
                in_features=self.input_size, out_features=self.target_dim
            )
        else:
            self.enc_linear = nn.Identity()

        self.M = K
        self.revin = grin

        # Decompsition Kernel Size
        self.kernel_size = kernel_size
        self.decompsition = series_decomp(kernel_size)

        c_in = self.input_size
        context_window = self.context_length
        target_window = self.prediction_length
        
        self.patch_len = patch_len

        self.trend_enc = TimeGMM_backbone(c_in, context_window, emb_dim, patch_len, stride=patch_len, n_layers=3, n_heads=4)
        self.seasona_enc = TimeGMM_backbone(c_in, context_window, emb_dim, patch_len, stride=patch_len, n_layers=3, n_heads=4)

        self.dec = DiT_backbone(emb_dim, target_window//patch_len, n_layers=3, n_heads=4)

        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2*emb_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2*emb_dim, 2*emb_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2*emb_dim, 3*K*patch_len)
        )

        self.softmax = nn.Softmax(dim=-1)

        if grin == 1:
            self.grin_layer = GRIN(c_in, affine=True, subtract_last=False)


    def pred(self, inputs):
        if self.revin == 1:
            inputs = self.grin_layer(inputs, mode='norm')

        seasonal_init, trend_init = self.decompsition(inputs)

        seasonal_init, trend_init = seasonal_init.permute(0, 2, 1), trend_init.permute(0, 2, 1)

        seasonal_output = self.trend_enc(seasonal_init)
        trend_output = self.seasona_enc(trend_init)

        c_emb = seasonal_output + trend_output

        outputs = self.dec(c_emb)
        outputs = self.mlp(outputs)

        log_weight, mean, log_std = torch.chunk(outputs, 3, dim=-1) # B C X

        std = torch.e ** log_std

        B, C, L, K = log_weight.shape[0], log_weight.shape[1], log_weight.shape[2]*self.patch_len, self.M

        log_weight = log_weight.reshape(B, C, L, K)
        # mean = mean.reshape(mean.shape[0], mean.shape[1], mean.shape[2]*self.patch_len, -1)
        # std = std.reshape(std.shape[0], std.shape[1], std.shape[2]*self.patch_len, -1)

        mean = mean.reshape(B, C, -1).permute(0, 2, 1)
        std = std.reshape(B, C, -1).permute(0, 2, 1)

        if self.revin == 1:
            mean, std = self.grin_layer(mean, std, mode='denorm')

        mean = mean.permute(0, 2, 1).reshape(B, C, L, K)
        std = std.permute(0, 2, 1).reshape(B, C, L, K)

        return log_weight, mean, std
    
    # @staticmethod
    # def crps_gaussian(log_weight, mean, std, target):
    #     target = target.transpose(1, 2).unsqueeze(-1)

    #     std = std.clamp(min=1e-6)

    #     weight = torch.e ** log_weight

    #     z = (target - mean) / std
    #     phi = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    #     Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    #     crps_loss = std * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))
    #     crps_loss = torch.sum(weight * crps_loss, dim=-1)

    #     weight_mean = torch.sum(weight * mean, dim=-1, keepdim=True)
    #     mean_loss = torch.pow(torch.abs(target - weight_mean), 2).squeeze()

    #     weight_sum = torch.sum(weight, dim=-1)
    #     weight_loss = torch.pow(torch.abs(weight_sum - 1.), 2)

    #     crps_loss = crps_loss.permute(0, 2, 1)
    #     mean_loss = mean_loss.permute(0, 2, 1)
    #     return crps_loss, mean_loss, weight_loss
    

    def nll_gaussian(self, log_weight, mean, std, target):
        target = target.transpose(1, 2).unsqueeze(-1)

        std = std.clamp(min=1e-6)

        weight = torch.exp(log_weight)

        z = (target - mean) / std
        phi = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) / std

        nll_loss = -torch.log(torch.sum(weight * phi, dim=-1).clamp(min=1e-6))

        weight_mean = torch.sum(weight * mean, dim=-1, keepdim=True)
        mean_loss = torch.pow(torch.abs(target - weight_mean), 2).squeeze()

        weight_sum = torch.sum(weight, dim=-1)
        weight_loss = torch.pow(torch.abs(weight_sum - 1.), 2)

        nll_loss = nll_loss.permute(0, 2, 1)
        mean_loss = mean_loss.permute(0, 2, 1)
        return nll_loss, mean_loss, weight_loss
    

    def loss(self, batch_data):
        inputs = self.get_inputs(batch_data, 'encode')  # B L C
        inputs = self.enc_linear(inputs)
        log_weight, mean, std = self.pred(inputs)
        
        loss, mean_loss, weight_loss = self.nll_gaussian(log_weight, mean, std, batch_data.future_target_cdf)

        loss = self.get_weighted_loss(batch_data, loss)
        mean_loss = self.get_weighted_loss(batch_data, mean_loss)
        
        return loss.mean() + 0.2 * mean_loss.mean() + 1 * weight_loss.mean()
    

    def forecast(self, batch_data, num_samples=None):
        inputs = self.get_inputs(batch_data, 'encode')
        inputs = self.enc_linear(inputs)
        log_weight, mean, std = self.pred(inputs)

        weight = self.softmax(log_weight)
        B, C, L, K = weight.shape

        weight_flat = weight.view(-1, K)      # (B*C*L, K)
        mean_flat   = mean.view(-1, K)        # (B*C*L, K)
        std_flat    = std.clamp(min=1e-8).view(-1, K)  # (B*C*L, K)

        mix = D.Categorical(weight_flat)
        comp = D.Normal(mean_flat, std_flat)
        gmm = D.MixtureSameFamily(mix, comp)

        samples_flat = gmm.sample((num_samples,))      # (N, B*C*L)
        samples = samples_flat.permute(1, 0)           # (B*C*L, N)
        samples = samples.reshape(B, C, L, num_samples)

        return samples.permute(0, 3, 2, 1), weight, mean, std
