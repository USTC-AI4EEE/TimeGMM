## TimeGMM: Single-Pass Probabilistic Forecasting via Adaptive Gaussian Mixture Models with Reversible Normalization

**Authors:**

Lei Liu, Tengyuan Liu, Hongwei Zhao, Jiahui Huang, Ruibo Guo, Bin Li

### Abstract

Probabilistic time series forecasting is crucial for quantifying future uncertainty, with significant applications in fields such as energy and finance. However, existing methods often rely on computationally expensive sampling or restrictive parametric assumptions to characterize future distributions, which limits predictive performance and introduces distributional mismatch. To address these challenges, this paper presents TimeGMM, a novel probabilistic forecasting framework based on Gaussian Mixture Models (GMM) that captures complex future distributions in a single forward pass. A key component is GMM-adapted Reversible Instance Normalization (GRIN), a novel module designed to dynamically adapt to temporal-probabilistic distribution shifts. The framework integrates a dedicated Temporal Encoder (TE-Module) with a Conditional Temporal-Probabilistic Decoder (CTPD-Module) to jointly capture temporal dependencies and mixture distribution parameters. Across 28 forecasting tasks, TimeGMM achieves the best CRPS in 26 and the best NMAE in 27, with maximum relative reductions of approximately 33.57% and 25.58%, respectively, over the best baseline in each task.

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


### Implementation map

- `probts/model/forecaster/prob_forecaster/time_gmm.py`: TimeGMM, mixture-parameter prediction, training loss, and forecasting.
- `probts/model/nn/arch/TimeGMMModule/GRIN.py`: reversible normalization of inputs and GMM parameters.
- `probts/model/nn/arch/TimeGMMModule/TimeGMM_backbone.py`: temporal encoder and conditional decoder.
- `config/ltsf/{etth1,etth2,ettm1,ettm2,electricity_ltsf,weather_ltsf,exchange_ltsf}/time_gmm.yaml`: benchmark configurations.

### Results and reproduction notes

The percentages in the abstract above are recalculated from the rounded scores in the paper's Table 1. For each dataset, forecast horizon, and metric, the relative reduction is `(best_baseline - TimeGMM) / best_baseline * 100`.
The maximum CRPS reduction is approximately 33.57% on ETTh2 with horizon 720 (0.280 to 0.186); the maximum NMAE reduction is approximately 25.58% on Weather with horizon 96 (0.086 to 0.064). These are different tasks.

The original abstract reported 22.48% / 21.23%; that pair cannot be reproduced from the current Table 1 under this definition. These corrected percentages are a table audit, not a new experimental run.

`scripts/reproduce_results.sh` runs the seven datasets and four horizons with seed 0. To match a three-run protocol, repeat each command using the intended three random seeds and aggregate the results. The original script's checkpoint-cleanup line uses `TimeMDN` in its path; review it before enabling checkpoint deletion. For a single run without that cleanup, use:

```bash
python run.py --config config/ltsf/etth2/time_gmm.yaml \
  --seed_everything 0 \
  --data.data_manager.init_args.path ./datasets \
  --data.data_manager.init_args.context_length 96 \
  --data.data_manager.init_args.prediction_length 720 \
  --trainer.default_root_dir ./results
```

The supplied configurations target a GPU. Datasets and checkpoints are not distributed in this source release. The original dependency specification is retained, including its Lightning development-branch dependency; a locked environment was not supplied. Full training and reproduction of Table 1 have not been verified for this release. Optional foundation-model baselines may require the external projects listed in `.gitmodules`; these are not needed for TimeGMM itself.

### License

See [LICENSE](LICENSE). Existing Microsoft Corporation and BlueberryCat notices from the supplied source are retained. This implementation builds on [ProbTS](https://github.com/microsoft/ProbTS).
