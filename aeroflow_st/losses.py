from typing import Tuple

import torch


def masked_mae_loss(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute Mean Absolute Error only over valid (unmasked) entries."""
    loss = torch.abs(preds - targets) * mask
    return loss.sum() / (mask.sum() + 1e-8)


def masked_rmse_loss(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute Root Mean Squared Error only over valid (unmasked) entries."""
    sq_err = ((preds - targets) ** 2) * mask
    return torch.sqrt(sq_err.sum() / (mask.sum() + 1e-8))


def masked_mape_loss(
    preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, eps: float = 1e-3
) -> torch.Tensor:
    """Compute Mean Absolute Percentage Error (%) over valid non-zero targets."""
    valid = mask * (torch.abs(targets) > eps).float()
    ape = torch.abs(preds - targets) / (torch.abs(targets) + eps) * valid
    return 100.0 * ape.sum() / (valid.sum() + 1e-8)


def masked_quantile_loss(
    preds_q: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
) -> torch.Tensor:
    """Compute pinball (quantile) loss averaged across quantiles over valid entries.

    Args:
        preds_q: Tensor of shape (B, H, N, Q).
        targets: Tensor of shape (B, H, N).
        mask: Binary mask of shape (B, H, N).
        quantiles: Tuple of quantile levels matching Q.
    """
    total_loss = preds_q.new_tensor(0.0)
    for i, q in enumerate(quantiles):
        errors = targets - preds_q[..., i]
        q_loss = torch.maximum(q * errors, (q - 1.0) * errors) * mask
        total_loss = total_loss + q_loss.sum() / (mask.sum() + 1e-8)
    return total_loss / len(quantiles)
