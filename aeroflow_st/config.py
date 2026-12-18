from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass
class DataConfig:
    data_dir: Path = Path("data/metr-la")
    seq_len: int = 12
    horizon: int = 12
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    batch_size: int = 64
    num_workers: int = 0
    outage_prob: float = 0.15
    seed: int = 42


@dataclass
class ModelConfig:
    num_nodes: int = 207
    in_features: int = 4
    channels: int = 64
    horizon: int = 12
    dropout: float = 0.15
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)


@dataclass
class TrainConfig:
    checkpoint_dir: Path = Path("checkpoints")
    epochs: int = 35
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    patience: int = 7
    seed: int = 42


@dataclass
class EvalConfig:
    alpha: float = 0.10
    outage_rates: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)
    horizons: Tuple[int, ...] = (2, 5, 11)  # 15m, 30m, 60m (0-indexed)
