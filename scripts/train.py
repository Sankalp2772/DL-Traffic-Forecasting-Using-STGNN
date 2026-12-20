import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from aeroflow_st.config import DataConfig,TrainConfig
from aeroflow_st.models import MODEL_NAMES
from aeroflow_st.pipeline import choose_device,train_run

def main():
    p=argparse.ArgumentParser(description="Train a traffic forecasting model")
    p.add_argument("--model",choices=MODEL_NAMES,default="aeroflow")
    p.add_argument("--source",choices=("metr-la","synthetic"),default="metr-la")
    p.add_argument("--data-dir",type=Path,default=Path("data/metr-la"))
    p.add_argument("--epochs",type=int,default=35)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--outage-prob",type=float,default=.15)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--run-dir",type=Path)
    p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--synthetic-steps",type=int,default=1000)
    p.add_argument("--synthetic-nodes",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    d=DataConfig(data_dir=a.data_dir,source=a.source,batch_size=a.batch_size,outage_prob=a.outage_prob,
                 seed=a.seed,synthetic_steps=a.synthetic_steps,synthetic_nodes=a.synthetic_nodes)
    t=TrainConfig(epochs=a.epochs,lr=a.lr,seed=a.seed)
    root=a.run_dir or Path("runs")/a.source/a.model/f"seed-{a.seed}"
    print("Checkpoint:",train_run(a.model,d,t,a.channels,root,choose_device(a.device)))

if __name__=="__main__":
    main()
