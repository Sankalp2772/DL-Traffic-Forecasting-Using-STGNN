# AeroFlow-ST — Traffic Forecasting Using STGNN

Deep Learning course project: predict 5-minute traffic speeds over the next hour on a road-sensor graph. AeroFlow-ST is a **Graph WaveNet-inspired** spatio-temporal model with mask-aware features, bidirectional physical and trainable adaptive graph aggregation, ordered quantiles, and empirical conformal calibration.

## Research questions

1. Does spatial modelling improve accuracy over temporal-only and persistence models?
2. Does learning an adaptive graph improve accuracy relative to physical edges alone?
3. Does simulated sensor-outage augmentation improve forecasting at disabled sensors?
4. Can held-out calibration improve interval coverage without excessively wide intervals?

Do not assume that any hypothesis is supported until the test results have been measured.

## Architecture

- Input: B × 12 × N × 6 (normalized speed, observation mask, time-of-day sine/cosine, weekday sine/cosine).
- Four gated, valid causal temporal convolution blocks (kernel 2, dilations 1/2/4/4): receptive field **12 observations**, with residual and skip connections.
- Spatial aggregation: self, forward random walk, backward random walk and learned adjacency softmax(ReLU(E1 E2ᵀ)); no graph and no adaptive variants remove the indicated supports.
- Direct multi-horizon prediction: B × 12 × N × 3 (Q10/Q50/Q90). Ordered quantiles are constructed around a median using positive softplus widths.
- Training uses masked pinball loss for probabilistic models or masked MAE for point models. All predictions and targets are in mph; the model's output scale is derived from train statistics.

## Setup

Python 3.10–3.12 recommended. Install the appropriate CPU/CUDA PyTorch wheel for your computer first, then dependencies:

```bash
pip install -r requirements.txt
python -m pytest -q
```

For a laptop with 4 GB GPU memory, begin with `--batch-size 8 --channels 32` and increase only if memory permits. CUDA is selected automatically if available; use `--device cpu` to force CPU. Versions are saved in every run's metadata; GPU kernels may still vary across platforms.

### Quick smoke test (synthetic, NOT scientific evidence)

```bash
python scripts/experiments.py --source synthetic --models persistence lstm stgcn aeroflow --seeds 42 --epochs 1 --channels 8 --batch-size 32 --synthetic-steps 500 --synthetic-nodes 5
```

This trains real models on a fixed simulated graph and verifies the complete pipeline; it does not measure METR-LA performance.

### Real benchmark (METR-LA)

The data loader fetches METR-LA speed HDF and a DCRNN graph adjacency if they are missing. You can also place `metr-la.h5` and the official trusted `adj_mx.pkl` in `data/metr-la/`. Never substitute an untrusted pickle: deserialization can execute code. Downloads are atomic; SHA-256 fingerprints are recorded, not authenticated against externally published checksums.

The graph is reordered to match HDF sensor IDs. A five-minute timestamp grid is validated and missing timestamps are filled as missing readings. Zero/non-finite readings are treated as missing under the METR-LA convention. Global training statistics use only valid training observations.

```bash
python scripts/experiments.py --models persistence lstm stgcn aeroflow --seeds 42 43 44 --epochs 35 --channels 32 --batch-size 8
```

Run additional ablations:

```bash
python scripts/experiments.py --models no_adaptive no_graph no_outage point --seeds 42 43 44 --epochs 35 --channels 32 --batch-size 8 --output runs/ablations
```

Alternatively, train and evaluate one model:

```bash
python scripts/train.py --model aeroflow --seed 42 --epochs 35 --batch-size 8
python scripts/evaluate.py --checkpoint runs/metr-la/aeroflow/seed-42/model.pt
python scripts/evaluate.py --checkpoint runs/metr-la/aeroflow/seed-42/model.pt --matched-calibration
```

Checkpoint format v2 is incompatible with legacy checkpoints (new feature count, receptive field, output head and metadata). Retraining is required.

## Evaluation protocol

- Target timestamps are chronologically split 70% train, 5% validation, 5% calibration, 20% test. Validation/checkpoint selection and calibration are separate. A window may use observations strictly before the target split boundary, as available at the forecast origin; targets never overlap across splits.
- Model selection by validation pinball loss or MAE, AdamW, scheduler, gradient clipping and early stopping.
- Three seeds are recommended. All models receive the same randomly generated whole-window outage masks for a given test seed and outage rate; rate masks are nested, using an independent seeded CPU generator. Train augmentation is applied uniformly except the no-outage ablation.
- For all sensors and simulated-disabled sensors separately: MAE, RMSE and MAPE, including 15/30/60-minute forecast horizons. A disabled-sensor metric is undefined at zero outage, reported as null.
- Probabilistic models also report pinball loss, raw/calibrated PICP and MPIW, interval score and quantile crossing rate. PICP is a fraction (0–1); MPIW and interval score are in mph.
- Calibration: per-horizon exact order statistic of Q10/Q90 nonconformity scores from the independent calibration split, conservatively clamped at zero. Default evaluation transfers clean calibration to outage conditions. Optional matched calibration evaluates a separate protocol under the corresponding simulated rates. Correlated windows/nodes and distribution shift mean no theoretical 90% coverage claim is made.
- Persistence: last observed speed for each sensor, falling back to the train mean if its entire input is missing.
- Baseline STGCN is simplified; do not describe it as an exact paper reproduction. Ablations change model capacity and computation along with components; acknowledge that limitation.

## Dashboard

```bash
streamlit run app.py
```

Select the dataset, checkpoint/seed, held-out window, sensor ID and outage rate. Historical observations, actual test truth, trained-model prediction and uncertainty band are shown. Test-wide comparison uses saved evaluation reports with matching data fingerprints, seeds and protocol. There is no random-weight prediction mode. Synthetic checkpoints display an explicit warning.

## Saved artifacts

Each `runs/<source>/<model>/seed-<seed>/` contains:
- `model.pt`: versioned state dict, configuration, train statistics, graph/data fingerprint, environment metadata.
- `metadata.json`, `history.csv`: configuration and epoch losses, learning rate, elapsed training time.
- `evaluation.csv/json`: metrics by outage and per-horizon clean-transfer margins.
- `evaluation_matched.csv/json`: optional matched-outage protocol.

The experiment runner additionally writes `all_results.csv`, `summary.csv` (mean, standard deviation and count across seeds), and `experiment_config.json`. Choose a different output directory for independent experiments; reusing a run directory overwrites that run. Copy verified summary tables and plots into the report; large data, checkpoints and runs are git-ignored.

**A measured METR-LA persistence baseline is recorded in [results/README.md](results/README.md).** Full neural benchmark results are pending training. Never present smoke-test results, randomly generated values or architecture expectations as measured real-world performance.

## References

- Wu et al., Graph WaveNet for Deep Spatial-Temporal Graph Modeling, IJCAI 2019. https://doi.org/10.24963/ijcai.2019/264
- Yu et al., Spatio-Temporal Graph Convolutional Networks, IJCAI 2018. https://doi.org/10.24963/ijcai.2018/505
- Li et al., Diffusion Convolutional Recurrent Neural Network, ICLR 2018. https://arxiv.org/abs/1707.01926
- Romano et al., Conformalized Quantile Regression, NeurIPS 2019. https://arxiv.org/abs/1905.03222

### Export report figures and resume completed runs

```bash
python scripts/plot_results.py --results runs/metr-la/all_results.csv
```

Exports horizon-specific MAE, overall MAE/RMSE, disabled-sensor MAE, coverage, interval widths and interval scores where available. Curves summarize seeds; shading is ± one sample standard deviation when multiple seeds exist. Add `--resume` to the original experiments command to reuse compatible completed checkpoints after an interrupted multi-run sweep (not mid-epoch). Evaluation reports are fingerprinted against the exact checkpoint, so the dashboard ignores stale reports after retraining.
