"""Mask before arithmetic so absent/NaN targets never contaminate reductions."""
import torch

def _valid(targets, mask):
    return (mask > .5) & torch.isfinite(targets)

def _mean(values, valid):
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.sum().clamp_min(1)

def masked_mae_loss(preds, targets, mask):
    valid = _valid(targets, mask)
    err = torch.where(valid, preds, 0.) - torch.where(valid, targets, 0.)
    return _mean(err.abs(), valid)

def masked_rmse_loss(preds, targets, mask):
    valid = _valid(targets, mask)
    err = torch.where(valid, preds, 0.) - torch.where(valid, targets, 0.)
    return _mean(err.square(), valid).sqrt()

def masked_mape_loss(preds, targets, mask, eps=1e-3):
    valid = _valid(targets, mask) & (targets.abs()>eps)
    err = torch.where(valid,preds,0.) - torch.where(valid,targets,0.)
    denom = torch.where(valid,targets.abs(),1.)
    return 100 * _mean(err.abs()/denom,valid)

def masked_quantile_loss(preds_q, targets, mask, quantiles=(.1,.5,.9)):
    valid = _valid(targets,mask)
    err = torch.where(valid,targets,0.)[...,None] - torch.where(valid[...,None],preds_q,0.)
    q = preds_q.new_tensor(quantiles)
    return _mean(torch.maximum(q*err,(q-1)*err).mean(dim=-1),valid)
