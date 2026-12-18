from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from aeroflow_st.losses import masked_mae_loss, masked_mape_loss, masked_rmse_loss


def compute_conformal_margin(
    model: nn.Module,
    val_loader: DataLoader,
    p_fwd: torch.Tensor,
    p_bwd: torch.Tensor,
    device: torch.device,
    alpha: float = 0.10,
) -> float:
    """Compute Conformalized Quantile Regression (CQR) margin on validation set."""
    model.eval()
    p_fwd, p_bwd = p_fwd.to(device), p_bwd.to(device)
    scores = []

    with torch.no_grad():
        for x, y, mask in val_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            preds_q = model(x, p_fwd, p_bwd)  # (B, H, N, 3)
            q_lo = preds_q[..., 0]
            q_hi = preds_q[..., 2]
            nonconf = torch.maximum(q_lo - y, y - q_hi)
            valid_scores = nonconf[mask > 0.5].cpu().numpy()
            scores.append(valid_scores)

    all_scores = np.concatenate(scores)
    n = len(all_scores)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(all_scores, q_level))


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    p_fwd: torch.Tensor,
    p_bwd: torch.Tensor,
    device: torch.device,
    is_probabilistic: bool = False,
    outage_rate: float = 0.0,
    margin: float = 0.0,
    horizons: Tuple[int, ...] = (2, 5, 11),
) -> Dict[str, float]:
    """Evaluate model across horizons with optional sensor outage stress testing."""
    model.eval()
    p_fwd, p_bwd = p_fwd.to(device), p_bwd.to(device)

    all_preds, all_targets, all_masks = [], [], []
    all_lo, all_hi = [], []

    with torch.no_grad():
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            if outage_rate > 0.0:
                B, T, N, _ = x.shape
                drop = (torch.rand(B, 1, N, device=device) < outage_rate).float()
                x[..., 0] = x[..., 0] * (1.0 - drop)
                x[..., 1] = x[..., 1] * (1.0 - drop)

            out = model(x, p_fwd, p_bwd)
            if is_probabilistic:
                all_preds.append(out[..., 1].cpu())
                all_lo.append((out[..., 0] - margin).cpu())
                all_hi.append((out[..., 2] + margin).cpu())
            else:
                all_preds.append(out.cpu())

            all_targets.append(y.cpu())
            all_masks.append(mask.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    masks = torch.cat(all_masks, dim=0)

    results: Dict[str, float] = {
        "overall_mae": masked_mae_loss(preds, targets, masks).item(),
        "overall_rmse": masked_rmse_loss(preds, targets, masks).item(),
        "overall_mape": masked_mape_loss(preds, targets, masks).item(),
    }

    for h in horizons:
        step_label = f"{(h + 1) * 5}m"
        p_h, t_h, m_h = preds[:, h], targets[:, h], masks[:, h]
        results[f"mae_{step_label}"] = masked_mae_loss(p_h, t_h, m_h).item()
        results[f"rmse_{step_label}"] = masked_rmse_loss(p_h, t_h, m_h).item()

    if is_probabilistic:
        lo = torch.cat(all_lo, dim=0)
        hi = torch.cat(all_hi, dim=0)
        valid = masks > 0.5
        covered = ((targets >= lo) & (targets <= hi) & valid).float().sum()
        results["picp"] = (covered / (valid.float().sum() + 1e-8)).item()
        results["mpiw"] = ((hi - lo)[valid]).mean().item()

    return results
