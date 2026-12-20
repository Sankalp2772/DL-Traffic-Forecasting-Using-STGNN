"""Run baseline comparisons and ablations with identical chronological splits."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch
from aeroflow_st.config import DataConfig,TrainConfig
from aeroflow_st.models import MODEL_NAMES
from aeroflow_st.pipeline import choose_device,train_run,evaluate_run,json_write,load_checkpoint,data_settings

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=("metr-la","synthetic"),default="metr-la")
    p.add_argument("--models",nargs="+",choices=MODEL_NAMES,default=list(MODEL_NAMES[:4]))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--epochs",type=int,default=35)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--data-dir",type=Path,default=Path("data/metr-la"))
    p.add_argument("--output",type=Path,default=Path("runs"))
    p.add_argument("--rates",nargs="+",type=float,default=[0.,.1,.2,.3])
    p.add_argument("--outage-prob",type=float,default=.15)
    p.add_argument("--alpha",type=float,default=.1)
    p.add_argument("--matched-calibration",action="store_true")
    p.add_argument("--resume",action="store_true",help="Reuse completed checkpoints with identical training configuration")
    p.add_argument("--synthetic-steps",type=int,default=1000)
    p.add_argument("--synthetic-nodes",type=int,default=8)
    p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    device=choose_device(a.device)
    root=a.output/a.source
    rows=[]
    for seed in a.seeds:
        for name in a.models:
            d=DataConfig(data_dir=a.data_dir,source=a.source,seed=seed,batch_size=a.batch_size,
                         outage_prob=a.outage_prob,synthetic_steps=a.synthetic_steps,synthetic_nodes=a.synthetic_nodes)
            t=TrainConfig(seed=seed,epochs=a.epochs)
            run_dir=root/name/f"seed-{seed}"
            checkpoint=run_dir/"model.pt"
            if a.resume and checkpoint.exists():
                _,saved,_=load_checkpoint(checkpoint)
                expected=data_settings(d)
                if name=="no_outage":
                    expected["outage_prob"]=0.
                if (saved["model_name"]!=name or saved["data_config"]!=expected
                    or saved["model_config"]["channels"]!=a.channels
                    or saved["train_config"]["epochs"]!=a.epochs
                    or saved["train_config"]["seed"]!=seed):
                    raise ValueError(f"Cannot resume incompatible run: {checkpoint}")
                print(f"Reusing completed {checkpoint}",flush=True)
            else:
                checkpoint=train_run(name,d,t,a.channels,run_dir,device)
            report=evaluate_run(checkpoint,device,rates=a.rates,alpha=a.alpha,matched_calibration=a.matched_calibration)
            rows.extend(report["rows"])
            # Incremental outputs survive interrupted longer experiments.
            df=pd.DataFrame(rows)
            df.to_csv(root/"all_results.csv",index=False)
            numeric=[c for c in df.select_dtypes(include="number").columns if c not in ("seed","outage_rate")]
            summary=df.groupby(["model","outage_rate"])[numeric].agg(["mean","std","count"])
            summary.columns=["_".join(c) for c in summary.columns]
            summary.to_csv(root/"summary.csv")
            json_write(root/"experiment_config.json",vars(a))
    print(f"Experiment artifacts: {root}")

if __name__=="__main__":
    main()
