"""Export report-ready figures from measured experiment CSVs; no fabricated data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def draw_metric(df,key,label,path):
    if key not in df or not df[key].notna().any():
        return False
    fig,ax=plt.subplots(figsize=(7.4,4.4),layout="constrained")
    for model,g in df.groupby("model",sort=False):
        g=g.dropna(subset=[key])
        if g.empty:
            continue
        stats=g.groupby("outage_rate")[key].agg(["mean","std","count"])
        ax.plot(stats.index*100,stats["mean"],marker="o",label=model)
        if (stats["count"]>1).any():
            sd=stats["std"].fillna(0)
            ax.fill_between(stats.index*100,stats["mean"]-sd,stats["mean"]+sd,alpha=.13)
    ax.set(xlabel="Simulated sensor outage (%)",ylabel=label)
    if key.endswith("picp"):
        ax.set_ylim(0,1.02)
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    ax.set_title(f"{df.source.iloc[0]} · mean across available seeds",loc="left",fontsize=10)
    fig.savefig(path,dpi=200)
    plt.close(fig)
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    df=pd.read_csv(args.results)
    if df.empty or df.source.nunique()!=1 or df.duplicated(["model","seed","outage_rate"]).any():
        raise ValueError("Expected one source and unique model/seed/outage rows")
    out=args.output or args.results.parent/"figures"
    out.mkdir(parents=True,exist_ok=True)
    for key,label in {"overall_mae":"MAE (mph)","overall_rmse":"RMSE (mph)",
                      "outage_only_overall_mae":"Disabled-sensor MAE (mph)",
                      "overall_picp":"Calibrated coverage (fraction)","overall_raw_picp":"Raw coverage (fraction)",
                      "overall_mpiw":"Mean interval width (mph)","overall_interval_score":"Interval score (mph)"}.items():
        draw_metric(df,key,label,out/f"{key}.png")
    clean=df[np.isclose(df.outage_rate,0.)]
    if not clean.empty:
        fig,ax=plt.subplots(figsize=(6.8,4.2),layout="constrained")
        for model,g in clean.groupby("model",sort=False):
            cols=["mae_15m","mae_30m","mae_60m"]
            vals=g[cols].mean()
            ax.plot([15,30,60],vals,marker="o",label=model)
        ax.set(xlabel="Forecast horizon (minutes)",ylabel="MAE (mph)",xticks=[15,30,60])
        ax.legend(frameon=False)
        ax.grid(alpha=.25)
        ax.set_title(f"{df.source.iloc[0]} · zero simulated outage",loc="left",fontsize=10)
        fig.savefig(out/"horizon_mae.png",dpi=200)
        plt.close(fig)
    print(f"Figures written to {out}")

if __name__=="__main__":
    main()
