"""Chronological windows with aligned graphs and train-only normalization."""
import hashlib
import pickle
import random
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from aeroflow_st.config import DataConfig

METR_LA_MIRRORS = {
    "metr-la.h5": [
        "https://raw.githubusercontent.com/transpaper/GCNN/master/data/METR-LA_traffic_speed/metr-la.h5",
    ],
    "adj_mx.pkl": [
        "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx.pkl",
        "https://huggingface.co/datasets/witgaw/METR-LA/resolve/main/adj_mx.pkl",
    ],
}

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_metr_la(data_dir):
    """Download from listed sources only; interrupted downloads are not cached."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, urls in METR_LA_MIRRORS.items():
        dest = data_dir / name
        if dest.is_file() and dest.stat().st_size:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        for url in urls:
            try:
                print(f"Downloading {name} from {url}", flush=True)
                with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                if tmp.stat().st_size == 0:
                    raise ValueError("Empty download")
                tmp.replace(dest)
                break
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                print(f"Download failed: {exc}", flush=True)
        else:
            raise RuntimeError(f"Could not download {name}; place the official file in {data_dir}")

def compute_transition_matrices(adj):
    adj = np.asarray(adj, dtype=np.float32)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or not np.isfinite(adj).all() or (adj < 0).any():
        raise ValueError("Adjacency must be square, finite and nonnegative")
    def rw(mat):
        return torch.from_numpy(mat / np.maximum(mat.sum(axis=1, keepdims=True), 1e-12))
    return rw(adj), rw(adj.T)

def align_graph(df, sensor_ids, mapping, adj):
    """Reorder graph rows/columns to match the exact HDF sensor-column order."""
    columns = [str(c) for c in df.columns]
    ids = [str(s) for s in sensor_ids]
    mapping = {str(k): int(v) for k, v in mapping.items()}
    if len(set(columns)) != len(columns) or set(columns) != set(ids):
        raise ValueError("HDF columns and graph sensor IDs differ")
    if len(ids) != len(set(ids)) or set(mapping) != set(ids) or sorted(mapping.values()) != list(range(len(ids))):
        raise ValueError("Invalid graph index mapping")
    if np.asarray(adj).shape != (len(ids), len(ids)):
        raise ValueError("Adjacency shape does not match sensor IDs")
    order = [mapping[c] for c in columns]
    return np.asarray(adj)[np.ix_(order, order)]

def calendar_features(index):
    idx = pd.DatetimeIndex(index)
    tod = (idx.hour.to_numpy() * 60 + idx.minute.to_numpy()) / 1440 * 2 * np.pi
    dow = idx.dayofweek.to_numpy() / 7 * 2 * np.pi
    return np.stack([np.sin(tod), np.cos(tod), np.sin(dow), np.cos(dow)], axis=-1).astype(np.float32)

def valid_speed(speed):
    # METR-LA uses zero for missing readings. This convention is dataset-specific.
    return np.isfinite(speed) & (speed > 0)

class TrafficWindowDataset(Dataset):
    def __init__(self, speed, calendar, mean, std, seq_len=12, horizon=12,
                 target_start=None, target_end=None, outage_prob=0.):
        self.raw = np.asarray(speed, dtype=np.float32)
        self.calendar = np.asarray(calendar, dtype=np.float32)
        self.mean, self.std = float(mean), float(std)
        self.seq_len, self.horizon = seq_len, horizon
        self.outage_prob = outage_prob
        start = max(seq_len, seq_len if target_start is None else target_start)
        end = len(speed) if target_end is None else target_end
        self.starts = np.arange(start, end - horizon + 1, dtype=np.int64)
        if len(self.starts) == 0:
            raise ValueError("Split is too short for the forecast horizon")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        t = self.starts[idx]
        x = self.raw[t-self.seq_len:t].copy()
        y = self.raw[t:t+self.horizon].copy()
        mask = valid_speed(x)
        ymask = valid_speed(y)
        if self.outage_prob:
            mask &= ~(np.random.rand(x.shape[1]) < self.outage_prob)[None, :]
        norm = np.where(mask, (x-self.mean)/self.std, 0).astype(np.float32)
        cal = np.broadcast_to(self.calendar[t-self.seq_len:t, None, :], (*x.shape, 4))
        features = np.concatenate([norm[..., None], mask[..., None], cal], axis=-1).astype(np.float32)
        return torch.from_numpy(features), torch.from_numpy(np.where(ymask,y,0)), torch.from_numpy(ymask.astype(np.float32))

@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    calibration: DataLoader
    test: DataLoader
    mean: float
    std: float
    p_fwd: torch.Tensor
    p_bwd: torch.Tensor
    sensor_ids: list
    timestamps: pd.DatetimeIndex
    metadata: dict

def synthetic_traffic(steps, nodes):
    """Fixed-seed graph-correlated fixture, never a real benchmark."""
    rng = np.random.default_rng(2026)
    adj = np.eye(nodes, dtype=np.float32)
    for n in range(nodes):
        adj[n, (n+1) % nodes] = .8
        adj[(n+1) % nodes, n] = .4
    transition = adj / adj.sum(axis=1, keepdims=True)
    speed = np.empty((steps, nodes), dtype=np.float32)
    speed[0] = 50
    for t in range(1,steps):
        periodic = 52 - 13 * np.sin(2*np.pi*t/288 + np.arange(nodes)*.18)
        speed[t] = .65*(transition @ speed[t-1]) + .35*periodic + rng.normal(0,.8,nodes)
    speed = np.clip(speed, 5, 80)
    speed[rng.random(speed.shape)<.015] = 0
    idx = pd.date_range("2020-01-06 06:00", periods=steps, freq="5min")
    return pd.DataFrame(speed, index=idx, columns=[str(i) for i in range(nodes)]), adj

def build_dataloaders(cfg: DataConfig):
    if cfg.source == "synthetic":
        df, adj = synthetic_traffic(cfg.synthetic_steps, cfg.synthetic_nodes)
        fingerprint = {"fixture": "graph-correlated-v1", "steps": cfg.synthetic_steps, "nodes": cfg.synthetic_nodes}
    elif cfg.source == "metr-la":
        download_metr_la(cfg.data_dir)
        df = pd.read_hdf(cfg.data_dir / "metr-la.h5")
        # Pickle is executable: only load the trusted official DCRNN graph file.
        with open(cfg.data_dir / "adj_mx.pkl", "rb") as f:
            ids, mapping, raw_adj = pickle.load(f, encoding="latin1")
        adj = align_graph(df, ids, mapping, raw_adj)
        fingerprint = {name: sha256_file(cfg.data_dir/name) for name in METR_LA_MIRRORS}
    else:
        raise ValueError(f"Unknown source: {cfg.source}")
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2 or not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Expected unique, chronological datetime index")
    # Reindex missing timestamps to preserve the five-minute forecast semantics.
    index = pd.date_range(df.index[0], df.index[-1], freq="5min")
    if not df.index.isin(index).all():
        raise ValueError("Dataset is not aligned on a five-minute grid")
    df = df.reindex(index)
    speed = df.to_numpy(dtype=np.float32)
    cal = calendar_features(index)
    T = len(speed)
    ratios = (cfg.train_ratio, cfg.val_ratio, cfg.cal_ratio)
    if any(r <= 0 for r in ratios) or sum(ratios) >= 1 or not 0 <= cfg.outage_prob <= 1:
        raise ValueError("Invalid split ratios or outage probability")
    # Decimal arithmetic keeps split boundaries identical across Python versions.
    precise = [Decimal(str(r)) for r in ratios]
    cuts = [0, *(int(T*sum(precise[:i])) for i in range(1,4)), T]
    valid = speed[:cuts[1]][valid_speed(speed[:cuts[1]])]
    if not valid.size or valid.std() < 1e-6:
        raise ValueError("Training data has insufficient valid speed variability")
    mean, std = float(valid.mean()), float(valid.std())
    datasets = [
        TrafficWindowDataset(speed, cal, mean, std, cfg.seq_len, cfg.horizon, cuts[i], cuts[i+1],
                             cfg.outage_prob if i==0 else 0.)
        for i in range(4)
    ]
    generator = torch.Generator().manual_seed(cfg.seed)
    loaders = [DataLoader(ds, batch_size=cfg.batch_size, shuffle=i==0,
                         num_workers=cfg.num_workers, generator=generator) for i,ds in enumerate(datasets)]
    fwd,bwd = compute_transition_matrices(adj)
    meta = {"source": cfg.source, "fingerprint": fingerprint, "split_bounds": cuts,
            "windows": dict(zip(("train","val","calibration","test"),map(len,datasets))),
            "sensor_ids": list(map(str,df.columns))}
    return DataBundle(*loaders, mean, std, fwd, bwd, meta["sensor_ids"], index, meta)
