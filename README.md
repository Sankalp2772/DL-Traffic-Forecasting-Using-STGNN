# AeroFlow-ST: Spatio-Temporal Graph Neural Network for Traffic Forecasting

A modular PyTorch implementation of **AeroFlow-ST** for probabilistic traffic speed forecasting on the **METR-LA** dataset, refactored from `DL_CP_TFSTGNN.ipynb` into a clean, testable Python package.

## Key Features
- **Models (`aeroflow_st/models.py`)**:
  - `AeroFlowST`: Gated dilated temporal convolutions + bidirectional & adaptive diffusion graph convolutions (`DiffusionAdaptiveGCN`) + multi-quantile prediction heads `(0.1, 0.5, 0.9)`.
  - `STGCNBaseline`: Deterministic spatio-temporal graph convolutional baseline.
  - `LSTMBaseline`: Temporal-only LSTM baseline.
- **Mask-Aware Data Pipeline (`aeroflow_st/data.py`)**:
  - Automatic METR-LA download & caching, random-walk transition matrices (`P_fwd`, `P_bwd`), cyclical time-of-day encodings, and stochastic sensor outage injection.
- **Conformal Calibration & Stress Testing (`aeroflow_st/evaluate.py`)**:
  - Conformalized Quantile Regression (CQR) margin calibration on the validation set, multi-horizon metrics (15m, 30m, 60m), PICP/MPIW interval metrics, and sensor outage stress testing.

## Quickstart

```bash
pip install -r requirements.txt

# Run unit tests
python -m pytest -v

# Train AeroFlow-ST
python scripts/train.py --model aeroflow --epochs 35

# Evaluate with conformal calibration and outage stress tests
python scripts/evaluate.py --model aeroflow --checkpoint checkpoints/aeroflow.pt
```
