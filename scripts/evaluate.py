import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from aeroflow_st.pipeline import choose_device,evaluate_run

def main():
    p=argparse.ArgumentParser(description="Evaluate a saved checkpoint")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data-dir",type=Path)
    p.add_argument("--batch-size",type=int)
    p.add_argument("--alpha",type=float,default=.10)
    p.add_argument("--rates",type=float,nargs="+",default=[0.,.1,.2,.3])
    p.add_argument("--matched-calibration",action="store_true")
    p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    evaluate_run(a.checkpoint,choose_device(a.device),a.data_dir,a.batch_size,a.rates,a.alpha,
                 matched_calibration=a.matched_calibration)

if __name__=="__main__":
    main()
