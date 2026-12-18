import os
import pickle
import random
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from aeroflow_st.config import DataConfig

METR_LA_MIRRORS: Dict[str, List[str]] = {
    "metr-la.h5": [
        "https://huggingface.co/datasets/witgaw/METR-LA/resolve/main/metr-la.h5",
        "https://raw.githubusercontent.com/transpaper/GCNN/master/data/METR-LA_traffic_speed/metr-la.h5",
    ],
    "adj_mx.pkl": [
        "https://huggingface.co/datasets/witgaw/METR-LA/resolve/main/adj_mx.pkl",
        "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx.pkl",
    ],
    "graph_sensor_locations.csv": [
        "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv",
    ],
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_metr_la(data_dir: Path) -> None:
    """Download METR-LA dataset files into `data_dir` if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, urls in METR_LA_MIRRORS.items():
        dest = data_dir / fname
        if dest.exists():
            continue
        for url in urls:
            try:
                print(f"Downloading {fname} from {url}...")
                urllib.request.urlretrieve(url, dest)
                size_mb = dest.stat().st_size / (1024 * 1024)
                print(f"  -> Saved {fname} ({size_mb:.2f} MB)")
                break
            except Exception as exc:
                print(f"  -> Mirror failed ({exc}), trying next...")
        if not dest.exists():
            raise RuntimeError(f"Failed to download {fname} from all mirrors.")


def compute_transition_matrices(adj: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute forward and backward random-walk transition matrices."""

    def _rw(mat: np.ndarray) -> np.ndarray:
        row_sum = mat.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        return mat / row_sum

    p_fwd = torch.tensor(_rw(adj), dtype=torch.float32)
    p_bwd = torch.tensor(_rw(adj.T), dtype=torch.float32)
    return p_fwd, p_bwd


class TrafficWindowDataset(Dataset):
    """Sliding-window dataset with mask-aware features and optional outage injection."""

    def __init__(
        self,
        speed: np.ndarray,
        mean: float,
        std: float,
        seq_len: int = 12,
        horizon: int = 12,
        outage_prob: float = 0.0,
    ):
        self.raw = speed.astype(np.float32)
        self.mean = float(mean)
        self.std = float(std)
        self.seq_len = seq_len
        self.horizon = horizon
        self.outage_prob = outage_prob

        # Time-of-day and day-of-week cyclical encodings (5-min intervals -> 288 steps/day)
        T = len(speed)
        tod = (np.arange(T) % 288) / 288.0 * 2.0 * np.pi
        dow = ((np.arange(T) // 288) % 7) / 7.0 * 2.0 * np.pi
        self.tod_sin = np.sin(tod).astype(np.float32)
        self.tod_cos = np.cos(tod).astype(np.float32)
        self.dow_sin = np.sin(dow).astype(np.float32)

    def __len__(self) -> int:
        return len(self.raw) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_raw = self.raw[idx : idx + self.seq_len].copy()
        y_raw = self.raw[idx + self.seq_len : idx + self.seq_len + self.horizon].copy()

        # Natural missingness mask (0.0 speed = missing sensor reading)
        x_mask = (x_raw > 0.0).astype(np.float32)
        y_mask = (y_raw > 0.0).astype(np.float32)

        # Stochastic sensor outage simulation during training
        if self.outage_prob > 0.0:
            drop = (np.random.rand(x_raw.shape[1]) < self.outage_prob).astype(np.float32)
            x_mask = x_mask * (1.0 - drop[None, :])
            x_raw = x_raw * x_mask

        x_norm = np.where(x_mask > 0, (x_raw - self.mean) / (self.std + 1e-8), 0.0).astype(np.float32)
        N = x_raw.shape[1]

        tod_s = np.broadcast_to(self.tod_sin[idx : idx + self.seq_len, None], (self.seq_len, N))
        tod_c = np.broadcast_to(self.tod_cos[idx : idx + self.seq_len, None], (self.seq_len, N))
        dow_s = np.broadcast_to(self.dow_sin[idx : idx + self.seq_len, None], (self.seq_len, N))

        # Features: [normalized_speed, mask, tod_sin, tod_cos] (4 features)
        x_feat = np.stack([x_norm, x_mask, tod_s, tod_c], axis=-1).astype(np.float32)
        return (
            torch.from_numpy(x_feat),
            torch.from_numpy(y_raw.astype(np.float32)),
            torch.from_numpy(y_mask.astype(np.float32)),
        )


def build_dataloaders(cfg: DataConfig):
    """Load METR-LA, split chronologically, and return DataLoaders + metadata."""
    download_metr_la(cfg.data_dir)
    df = pd.read_hdf(cfg.data_dir / "metr-la.h5")
    speed = df.values.astype(np.float32)

    with open(cfg.data_dir / "adj_mx.pkl", "rb") as f:
        _, _, adj_mx = pickle.load(f, encoding="latin1")

    p_fwd, p_bwd = compute_transition_matrices(adj_mx)

    T = len(speed)
    train_end = int(T * cfg.train_ratio)
    val_end = int(T * (cfg.train_ratio + cfg.val_ratio))

    train_data = speed[:train_end]
    valid_vals = train_data[train_data > 0]
    mean = float(valid_vals.mean())
    std = float(valid_vals.std())

    train_ds = TrafficWindowDataset(train_data, mean, std, cfg.seq_len, cfg.horizon, outage_prob=cfg.outage_prob)
    val_ds = TrafficWindowDataset(speed[train_end:val_end], mean, std, cfg.seq_len, cfg.horizon, outage_prob=0.0)
    test_ds = TrafficWindowDataset(speed[val_end:], mean, std, cfg.seq_len, cfg.horizon, outage_prob=0.0)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    return train_loader, val_loader, test_loader, mean, std, p_fwd, p_bwd
