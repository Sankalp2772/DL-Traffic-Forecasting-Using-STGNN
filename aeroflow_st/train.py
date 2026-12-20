"""Early stopping and checkpoint/history recording."""
import time
import torch
from aeroflow_st.losses import masked_mae_loss,masked_quantile_loss

def train_model(model,train_loader,val_loader,p_fwd,p_bwd,device,cfg,is_probabilistic=False):
    if cfg.epochs<1:
        raise ValueError("epochs must be positive")
    model=model.to(device)
    p_fwd,p_bwd=p_fwd.to(device),p_bwd.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=.5,patience=3)
    def run(loader,training):
        model.train(training)
        loss_sum=count=0.
        with torch.set_grad_enabled(training):
            for x,y,mask in loader:
                x,y,mask=x.to(device),y.to(device),mask.to(device)
                n=mask.sum().item()
                if not n:
                    continue
                if training:
                    optimizer.zero_grad(set_to_none=True)
                pred=model(x,p_fwd,p_bwd)
                loss=masked_quantile_loss(pred,y,mask) if is_probabilistic else masked_mae_loss(pred,y,mask)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
                    optimizer.step()
                loss_sum+=loss.item()*n
                count+=n
        if not count:
            raise ValueError("No valid targets in split")
        return loss_sum/count
    best=float("inf")
    best_state=None
    history=[]
    bad=0
    for epoch in range(1,cfg.epochs+1):
        start=time.perf_counter()
        train_loss=run(train_loader,True)
        val_loss=run(val_loader,False)
        lr=optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        history.append({"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,"lr":lr,
                        "seconds":time.perf_counter()-start})
        print(f"Epoch {epoch:02d}/{cfg.epochs} | train={train_loss:.4f} val={val_loss:.4f}",flush=True)
        if val_loss<best:
            best=val_loss
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad=0
        else:
            bad+=1
            if bad>=cfg.patience:
                break
    model.load_state_dict(best_state)
    return history
