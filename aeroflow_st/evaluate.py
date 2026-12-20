"""Fair, streaming evaluation and empirical split-conformal calibration."""
import math
import numpy as np
import torch

def outage_batch(x, rate, generator):
    if not 0 <= rate <= 1:
        raise ValueError("outage rate must be in [0,1]")
    # CPU RNG independent of model initialization, same masks for each model/seed.
    dropped=(torch.rand((x.shape[0],1,x.shape[2]),generator=generator)<rate).to(x.device)
    result=x.clone()
    result[...,:2]=result[...,:2].masked_fill(dropped[...,None],0.)
    return result,dropped

def order_statistic(scores,alpha):
    scores=np.asarray(scores)
    if not 0<alpha<1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores or alpha")
    k=math.ceil((len(scores)+1)*(1-alpha))
    if k>len(scores):
        raise ValueError("Not enough calibration samples for the requested alpha")
    return float(np.partition(scores,k-1)[k-1])

@torch.no_grad()
def compute_conformal_margin(model,cal_loader,p_fwd,p_bwd,device,alpha=.10,outage_rate=0.,seed=42):
    """Per-horizon nonnegative CQR expansion; independent calibration split.
    Empirical coverage only: correlated traffic windows are not exchangeable.
    """
    model.eval()
    p_fwd,p_bwd=p_fwd.to(device),p_bwd.to(device)
    generator=torch.Generator().manual_seed(seed)
    scores=None
    for x,y,mask in cal_loader:
        x,y,mask=x.to(device),y.to(device),mask.to(device)
        x,_=outage_batch(x,outage_rate,generator)
        q=model(x,p_fwd,p_bwd)
        score=torch.maximum(q[...,0]-y,y-q[...,2])
        if scores is None:
            scores=[[] for _ in range(y.shape[1])]
        for h in range(y.shape[1]):
            scores[h].append(score[:,h][mask[:,h]>.5].cpu().numpy())
    if scores is None:
        raise ValueError("Empty calibration loader")
    return [max(0.,order_statistic(np.concatenate(parts),alpha)) for parts in scores]

class Metrics:
    """Sufficient statistics, avoiding storing all test predictions."""
    def __init__(self,horizon,probabilistic,alpha):
        self.count=np.zeros(horizon,dtype=np.float64)
        self.err=self.count.copy()
        self.sq=self.count.copy()
        self.ape=self.count.copy()
        self.probabilistic=probabilistic
        self.alpha=alpha
        self.extra={k:self.count.copy() for k in ("raw_picp","raw_mpiw","picp","mpiw","interval_score","pinball","crossing_rate")} if probabilistic else {}
    def add(self,p,y,mask,q=None,margin=None):
        valid=(mask>.5)&torch.isfinite(y)
        def reduce(v):
            return torch.where(valid,v,0.).sum(dim=(0,2),dtype=torch.float64).cpu().numpy()
        self.count+=valid.sum(dim=(0,2)).cpu().numpy()
        e=(p-y).abs()
        self.err+=reduce(e)
        self.sq+=reduce(e.square())
        self.ape+=reduce(100*e/y.abs().clamp_min(1e-3))
        if q is not None:
            raw_lo,raw_hi=q[...,0],q[...,2]
            lo,hi=raw_lo-margin,raw_hi+margin
            pc=q.new_tensor([.1,.5,.9])
            er=y[...,None]-q
            values={"raw_picp":((y>=raw_lo)&(y<=raw_hi)).float(),
                    "raw_mpiw":raw_hi-raw_lo,"picp":((y>=lo)&(y<=hi)).float(),"mpiw":hi-lo,
                    "interval_score":hi-lo+2/self.alpha*((lo-y).clamp_min(0)+(y-hi).clamp_min(0)),
                    "pinball":torch.maximum(pc*er,(pc-1)*er).mean(dim=-1),
                    "crossing_rate":((q[...,0]>q[...,1])|(q[...,1]>q[...,2])).float()}
            for k,v in values.items():
                self.extra[k]+=reduce(v)
    def summary(self,horizons):
        def metrics(idx):
            n=self.count[idx].sum()
            if n==0:
                return {"mae":None,"rmse":None,"mape":None,**{k:None for k in self.extra}}
            return {"mae":float(self.err[idx].sum()/n),"rmse":float(np.sqrt(self.sq[idx].sum()/n)),
                    "mape":float(self.ape[idx].sum()/n),
                    **{k:float(v[idx].sum()/n) for k,v in self.extra.items()}}
        result={f"overall_{k}":v for k,v in metrics(slice(None)).items()}
        for h in horizons:
            result.update({f"{k}_{5*(h+1)}m":v for k,v in metrics(h).items()})
        result["valid_count"]=int(self.count.sum())
        return result

@torch.no_grad()
def evaluate_model(model,loader,p_fwd,p_bwd,device,is_probabilistic=False,outage_rate=0.,
                   margin=None,horizons=(2,5,11),seed=42,alpha=.1):
    model.eval()
    p_fwd,p_bwd=p_fwd.to(device),p_bwd.to(device)
    generator=torch.Generator().manual_seed(seed)
    overall=missing=None
    for x,y,mask in loader:
        x,y,mask=x.to(device),y.to(device),mask.to(device)
        x,dropped=outage_batch(x,outage_rate,generator)
        out=model(x,p_fwd,p_bwd)
        if not torch.isfinite(out).all():
            raise RuntimeError("Non-finite model predictions")
        H=y.shape[1]
        if overall is None:
            overall=Metrics(H,is_probabilistic,alpha)
            missing=Metrics(H,is_probabilistic,alpha)
            m=torch.as_tensor(0. if margin is None else margin,device=device,dtype=y.dtype)
            m=m.reshape(1,-1,1)
        q=out if is_probabilistic else None
        p=out[...,1] if is_probabilistic else out
        overall.add(p,y,mask,q,m)
        missing.add(p,y,mask*dropped,q,m)
    if overall is None:
        raise ValueError("Empty evaluation loader")
    r=overall.summary(horizons)
    r.update({f"outage_only_{k}":v for k,v in missing.summary(horizons).items()})
    return r
