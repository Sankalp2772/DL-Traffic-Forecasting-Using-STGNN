# Verified experiment records

## METR-LA persistence baseline

Actual full held-out test evaluation, seed 42, CPU PyTorch 2.6.0. This is the no-training baseline used to judge later neural forecasts. The benchmark uses 207 sensors, 34,272 five-minute timestamps, 6,844 test windows and 14,940,228 valid sensor-horizon targets (window targets overlap). Targets are split 70/5/5/20, and the real file SHA-256 hashes and split boundaries are in the metadata JSON.

| Simulated input outage | MAE (mph) | RMSE (mph) | MAE 15m | MAE 30m | MAE 60m | Disabled-sensor MAE |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 4.2507 | 8.1697 | 3.5024 | 4.2135 | 5.3963 | N/A |
| 10% | 4.7712 | 8.8747 | 4.0976 | 4.7393 | 5.8008 | 9.4545 |
| 20% | 5.2910 | 9.5251 | 4.6912 | 5.2624 | 6.2082 | 9.4574 |
| 30% | 5.8110 | 10.1352 | 5.2874 | 5.7846 | 6.6131 | 9.4643 |

Command:

```bash
python scripts/experiments.py --models persistence --seeds 42 --batch-size 32 --rates 0 .1 .2 .3 --output runs --device cpu
```

This baseline falls back to the training mean for sensors with no observed historical speed. It is not a trained STGNN result. All seven trainable model variants passed a finite forward/backward check on real 207-node METR-LA data (batch size 2, channels 8), and the one-epoch simulated fixture sweep executed successfully. Neither check establishes real-world accuracy. Full neural training, three-seed comparisons and ablations on METR-LA are still pending. Never substitute synthetic metrics for real benchmark metrics.
