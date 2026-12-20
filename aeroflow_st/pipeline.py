"""Reproducible training/evaluation artifacts shared by CLI and dashboard."""
import json
import platform
from dataclasses import asdict,replace
from pathlib import Path
import pandas as pd
import torch
from aeroflow_st.config import DataConfig,ModelConfig,TrainConfig
from aeroflow_st.data import build_dataloaders,seed_everything,sha256_file
from aeroflow_st.evaluate import compute_conformal_margin,evaluate_model
from aeroflow_st.models import make_model
from aeroflow_st.train import train_model

FORMAT_VERSION=2

def json_write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+"\n",encoding="utf-8")

def data_settings(cfg):
    return {**asdict(cfg),"data_dir":str(cfg.data_dir)}

def config_from_checkpoint(ckpt,data_dir=None,batch_size=None):
    d=ckpt["data_config"].copy()
    d["data_dir"]=Path(data_dir or d["data_dir"])
    if batch_size is not None:
        d["batch_size"]=batch_size
    d["outage_prob"]=0.
    return DataConfig(**d)

def choose_device(name="auto"):
    if name=="auto":
        name="cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)

def train_run(name,dcfg,tcfg,channels,run_dir,device):
    seed_everything(tcfg.seed)
    if name=="no_outage":
        dcfg=replace(dcfg,outage_prob=0.)
    bundle=build_dataloaders(dcfg)
    mcfg=ModelConfig(num_nodes=len(bundle.sensor_ids),channels=channels,seq_len=dcfg.seq_len,horizon=dcfg.horizon)
    model,prob=make_model(name,mcfg,bundle.mean,bundle.std)
    path=Path(run_dir)
    path.mkdir(parents=True,exist_ok=True)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name}: {params:,} trainable parameters | {bundle.metadata['windows']}",flush=True)
    history=[] if name=="persistence" else train_model(model,bundle.train,bundle.val,bundle.p_fwd,bundle.p_bwd,device,tcfg,prob)
    checkpoint={"format_version":FORMAT_VERSION,"model_name":name,"probabilistic":prob,"model_config":asdict(mcfg),
                "data_config":data_settings(dcfg),"train_config":{**asdict(tcfg),"checkpoint_dir":str(tcfg.checkpoint_dir)},
                "data_metadata":bundle.metadata,"mean":bundle.mean,"std":bundle.std,
                "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                "parameters":params,"environment":{"python":platform.python_version(),"torch":str(torch.__version__),
                    "pandas":pd.__version__,"device":str(device)}}
    temp=path/"model.pt.part"
    torch.save(checkpoint,temp)
    temp.replace(path/"model.pt")
    pd.DataFrame(history,columns=["epoch","train_loss","val_loss","lr","seconds"]).to_csv(path/"history.csv",index=False)
    json_write(path/"metadata.json",{**{k:v for k,v in checkpoint.items() if k!="state_dict"},
                                    "checkpoint_sha256":sha256_file(path/"model.pt")})
    return path/"model.pt"

def load_checkpoint(path,device="cpu"):
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    if not isinstance(ckpt,dict) or ckpt.get("format_version")!=FORMAT_VERSION:
        raise ValueError("Legacy/unsupported checkpoint; retrain using the upgraded pipeline.")
    cfg=ModelConfig(**ckpt["model_config"])
    model,prob=make_model(ckpt["model_name"],cfg,ckpt["mean"],ckpt["std"])
    model.load_state_dict(ckpt["state_dict"],strict=True)
    return model.to(device).eval(),ckpt,prob

def verify_data(bundle,ckpt):
    if bundle.metadata!=ckpt["data_metadata"] or abs(bundle.mean-ckpt["mean"])>1e-5 or abs(bundle.std-ckpt["std"])>1e-5:
        raise ValueError("Checkpoint data fingerprint, sensor order or split does not match current dataset")

def evaluate_run(checkpoint,device,data_dir=None,batch_size=None,rates=(0.,.1,.2,.3),alpha=.1,
                 seed=None,matched_calibration=False):
    checkpoint=Path(checkpoint)
    model,ckpt,prob=load_checkpoint(checkpoint,device)
    cfg=config_from_checkpoint(ckpt,data_dir,batch_size)
    bundle=build_dataloaders(cfg)
    verify_data(bundle,ckpt)
    seed=ckpt["train_config"]["seed"] if seed is None else seed
    clean_margin=compute_conformal_margin(model,bundle.calibration,bundle.p_fwd,bundle.p_bwd,device,
                                         alpha,0.,seed+10000) if prob else None
    rows=[]
    margins={}
    for rate in rates:
        rate=float(rate)
        margin=clean_margin
        if prob and matched_calibration and rate:
            margin=compute_conformal_margin(model,bundle.calibration,bundle.p_fwd,bundle.p_bwd,device,
                                            alpha,rate,seed+10000)
        margins[str(rate)]=margin
        metrics=evaluate_model(model,bundle.test,bundle.p_fwd,bundle.p_bwd,device,prob,rate,margin,
                               seed=seed+20000,alpha=alpha)
        rows.append({"source":cfg.source,"model":ckpt["model_name"],"seed":seed,"outage_rate":rate,
                     "parameters":ckpt["parameters"],**metrics})
        print(f"{ckpt['model_name']} outage={rate:.0%} MAE={metrics['overall_mae']:.4f}",flush=True)
    report={"checkpoint_sha256":sha256_file(checkpoint),"source":cfg.source,"alpha":alpha,"calibration":"matched" if matched_calibration else "clean-transfer",
            "seed":seed,"outage_seed":seed+20000,"clean_margin":clean_margin,"margins":margins,"rows":rows}
    # Keep clean-transfer and matched results distinct, so comparisons cannot silently mix protocols.
    name="evaluation_matched" if matched_calibration else "evaluation"
    json_write(checkpoint.parent/f"{name}.json",report)
    pd.DataFrame(rows).to_csv(checkpoint.parent/f"{name}.csv",index=False)
    return report
