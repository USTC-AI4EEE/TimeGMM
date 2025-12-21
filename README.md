## TimeGMM: Single-Pass Probabilistic Forecasting via Adaptive Gaussian Mixture Models with Reversible Normalization

**Authors:**

Lei Liu, Tengyuan Liu, Hongwei Zhao, Jiahui Huang, Ruibo Guo, Bin Li

### Abstract

Probabilistic time series forecasting is crucial for quantifying future uncertainty, with significant applications in fields such as energy and finance. However, existing methods often rely on computationally expensive sampling or restrictive parametric assumptions to characterize future distributions, which limits predictive performance and introduces distributional mismatch. To address these challenges, this paper presents TimeGMM, a novel probabilistic forecasting framework based on Gaussian Mixture Models (GMM) that captures complex future distributions in a single forward pass. A key component is GMM-adapted Reversible Instance Normalization (GRIN), a novel module designed to dynamically adapt to temporal-probabilistic distribution shifts. The framework integrates a dedicated Temporal Encoder (TE-Module) with a Conditional Temporal-Probabilistic Decoder (CTPD-Module) to jointly capture temporal dependencies and mixture distribution parameters. Extensive experiments demonstrate that TimeGMM consistently outperforms state-of-the-art methods, achieving maximum improvements of 22.48% in CRPS and 21.23% in NMAE.

### Visualization

#### Ettm1 (TimeGMM vs K2VAE)

![TimeGMM](pngs/gmm_m1.png "TimeGMM")
![K^2VAE](pngs/k2vae_m1.png "K^2VAE")

#### Ettm2 (TimeGMM vs K2VAE)

![TimeGMM](pngs/gmm_m2.png "TimeGMM")
![K^2VAE](pngs/k2vae_m2.png "K^2VAE")

#### Multimodal Ability (TimeGMM vs K2VAE)

![TimeGMM](pngs/gmm_mm.png "TimeGMM")
![K^2VAE](pngs/k2vae_mm.png "K^2VAE")


### Environment

To set up the environment:

```bash
conda create -n time_gmm python=3.10
conda activate time_gmm

pip install .
pip uninstall -y probts     # recommended to uninstall the root package (optional)
```

### Datasets

```bash
bash scripts/prepare_datasets.sh "./datasets"
```

### Usage
An example for training and evaluating our model:

```bash
bash scripts/reproduce_results.sh
```

### Acknowledgments

We appreciate the following open-sourced repositories for their valuable code base:

**ProbTS:** https://github.com/microsoft/ProbTS
