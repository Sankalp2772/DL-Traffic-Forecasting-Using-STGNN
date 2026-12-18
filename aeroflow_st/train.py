from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aeroflow_st.config import TrainConfig
from aeroflow_st.losses import masked_mae_loss, masked_quantile_loss


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    p_fwd: torch.Tensor,
    p_bwd: torch.Tensor,
    device: torch.device,
    cfg: TrainConfig,
    is_probabilistic: bool = False,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
) -> Dict[str, float]:
    """Train a spatio-temporal model with AdamW, LR scheduling, and early stopping."""
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.checkpoint_dir / f"{model_name}.pt"

    model = model.to(device)
    p_fwd = p_fwd.to(device)
    p_bwd = p_bwd.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad()
            preds = model(x, p_fwd, p_bwd)
            if is_probabilistic:
                loss = masked_quantile_loss(preds, y, mask, quantiles=quantiles)
            else:
                loss = masked_mae_loss(preds, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, mask in val_loader:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                preds = model(x, p_fwd, p_bwd)
                if is_probabilistic:
                    loss = masked_quantile_loss(preds, y, mask, quantiles=quantiles)
                else:
                    loss = masked_mae_loss(preds, y, mask)
                val_loss += loss.item()
        val_loss /= max(len(val_loader), 1)

        scheduler.step(val_loss)
        print(f"[{model_name}] Epoch {epoch:02d}/{cfg.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"[{model_name}] Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return {"best_val_loss": best_val_loss, "checkpoint": str(ckpt_path)}
