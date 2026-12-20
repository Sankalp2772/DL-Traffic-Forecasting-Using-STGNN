"""Dashboard for trained, versioned checkpoints and held-out test windows."""
from pathlib import Path
import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from aeroflow_st.data import build_dataloaders,sha256_file
from aeroflow_st.evaluate import outage_batch
from aeroflow_st.pipeline import load_checkpoint,config_from_checkpoint,verify_data

st.set_page_config(page_title="AeroFlow-ST | Traffic Forecasting",page_icon="🚦",layout="wide")
st.title("AeroFlow-ST · Traffic forecasting")
st.caption("Held-out speed forecasts, calibrated uncertainty, and sensor outage robustness")
root=Path(st.sidebar.text_input("Experiment directory","runs"))
paths=sorted(root.glob("*/*/seed-*/model.pt"))
if not paths:
    st.info("No trained checkpoints found. Train a model and run evaluation before opening the dashboard.")
    st.code("python scripts/experiments.py --models persistence lstm stgcn aeroflow --seeds 42 --epochs 35\nstreamlit run app.py",language="bash")
    st.stop()

source=st.sidebar.selectbox("Dataset",sorted({p.parts[-4] for p in paths}))
choices=[p for p in paths if p.parts[-4]==source]
preferred=next((i for i,p in enumerate(choices) if p.parts[-3]=="aeroflow"),0)
checkpoint=st.sidebar.selectbox("Trained model / seed",choices,index=preferred,format_func=lambda p:f"{p.parts[-3]} · {p.parts[-2]}")
datadir=st.sidebar.text_input("METR-LA data directory","data/metr-la")
if source=="synthetic":
    st.warning("Synthetic fixture: trained on simulated traffic for pipeline testing. These are NOT METR-LA benchmark results.")

@st.cache_resource(show_spinner="Loading trained model and verifying dataset…")
def resources(path,mtime,data_dir):
    torch.set_num_threads(2)
    model,ckpt,prob=load_checkpoint(path)
    bundle=build_dataloaders(config_from_checkpoint(ckpt,data_dir))
    verify_data(bundle,ckpt)
    return model,ckpt,prob,bundle

try:
    model,ckpt,prob,bundle=resources(str(checkpoint),checkpoint.stat().st_mtime_ns,datadir)
except Exception as exc:
    st.error(f"Unable to load verified model/data: {exc}")
    st.stop()

ds=bundle.test.dataset
window=st.sidebar.slider("Test window",0,len(ds)-1,0) if len(ds)>1 else 0
sensor=st.sidebar.selectbox("Sensor ID",bundle.sensor_ids)
node=bundle.sensor_ids.index(sensor)
rate=st.sidebar.select_slider("Simulated input outage",options=[0.,.1,.2,.3],format_func=lambda r:f"{r:.0%}")
protocol=st.sidebar.selectbox("Calibration protocol",["Clean calibration → outage test","Matched outage calibration"])
file_name="evaluation.json" if protocol.startswith("Clean") else "evaluation_matched.json"
report_path=checkpoint.parent/file_name
report=json.loads(report_path.read_text()) if report_path.exists() else None
margin=None
if report is not None and report["source"]==source and report.get("checkpoint_sha256")==sha256_file(checkpoint):
    margin=report["margins"].get(str(rate))
    if prob and margin is None and protocol.startswith("Clean"):
        margin=report.get("clean_margin")
else:
    report=None
    st.caption("No matching evaluation report yet. Window forecasts use trained weights; calibrated intervals and test-wide metrics require evaluation.")
x,y,mask=ds[window]
t=int(ds.starts[window])
rng=torch.Generator().manual_seed(12345+window)
x,dropped=outage_batch(x.unsqueeze(0),rate,rng)
with torch.no_grad():
    out=model(x,bundle.p_fwd,bundle.p_bwd)[0].cpu().numpy()
point=out[...,1] if prob else out
future=bundle.timestamps[t:t+ds.horizon]
past=bundle.timestamps[t-ds.seq_len:t]
obs=x[0,:,node,0].numpy()*bundle.std+bundle.mean
obs=np.where(x[0,:,node,1].numpy()>.5,obs,np.nan)
truth=np.where(mask[:,node].numpy()>.5,y[:,node].numpy(),np.nan)
st.subheader(f"Sensor {sensor} — {future[0]}")
if bool(dropped[0,0,node]):
    st.warning("Selected sensor's historical speed readings are deliberately unavailable in this simulation.")
st.caption(f"Historical inputs: {ds.seq_len*5} min · Forecast: {ds.horizon*5} min · "
           f"Model: {ckpt['model_name']} · {ckpt['parameters']:,} trainable parameters")
c1,c2,c3=st.columns(3)
valid=np.isfinite(truth)
c1.metric("Window MAE",f"{np.mean(np.abs(point[:,node][valid]-truth[valid])):.2f} mph" if valid.any() else "N/A")
c2.metric("Simulated sensors dropped",f"{int(dropped.sum())} / {len(bundle.sensor_ids)}")
c3.metric("Interval",f"{1-report['alpha']:.0%} target coverage" if prob and margin is not None else "Raw Q10–Q90" if prob else "Point only")
history=pd.DataFrame({"time":past,"speed":obs,"series":"Observed input"})
pred=pd.DataFrame({"time":future,"speed":point[:,node],"series":"Forecast median" if prob else "Forecast"})
actual=pd.DataFrame({"time":future,"speed":truth,"series":"Held-out ground truth"})
lines=pd.concat([history,pred,actual],ignore_index=True)
line=alt.Chart(lines).mark_line(point=True).encode(x="time:T",y=alt.Y("speed:Q",title="Speed (mph)",scale=alt.Scale(zero=False)),
    color="series:N",tooltip=["time:T","series:N","speed:Q"])
if prob:
    m=np.asarray(margin if margin is not None else np.zeros(ds.horizon))
    bands=pd.DataFrame({"time":future,"lo":out[:,node,0]-m,"hi":out[:,node,2]+m})
    band=alt.Chart(bands).mark_area(opacity=.22,color="#2563eb").encode(x="time:T",y=alt.Y("lo:Q",title="Speed (mph)",scale=alt.Scale(zero=False)),y2="hi:Q")
    st.altair_chart((band+line).interactive(),use_container_width=True)
    st.caption("Prediction interval uses held-out calibration margins when available. Coverage is empirical, not guaranteed for correlated traffic or changed outage conditions.")
else:
    st.altair_chart(line.interactive(),use_container_width=True)

st.subheader("Held-out test performance")
comparison=[]
for other in choices:
    if other.parts[-2]!=checkpoint.parts[-2]:
        continue
    rp=other.parent/file_name
    mp=other.parent/"metadata.json"
    if rp.exists() and mp.exists():
        md=json.loads(mp.read_text())
        rr=json.loads(rp.read_text())
        if (report is not None and rr["source"]==source and rr["alpha"]==report["alpha"]
                and rr["seed"]==report["seed"] and md["data_metadata"]==ckpt["data_metadata"]
                and rr.get("checkpoint_sha256")==sha256_file(other)):
            comparison.extend(rr["rows"])
if comparison:
    results=pd.DataFrame(comparison)
    st.line_chart(results.pivot_table(index="outage_rate",columns="model",values="overall_mae"))
    current=results[np.isclose(results.outage_rate,rate)]
    columns=[c for c in ["model","overall_mae","overall_rmse","mae_15m","mae_30m","mae_60m",
                          "outage_only_overall_mae","overall_picp","overall_mpiw"] if c in current]
    st.dataframe(current[columns],hide_index=True,use_container_width=True)
else:
    st.info("Run evaluation for this checkpoint to display test-wide results. Compare models trained on matching data, seed and protocol.")

hist=checkpoint.parent/"history.csv"
if hist.exists():
    df=pd.read_csv(hist)
    if len(df):
        st.subheader("Training history")
        st.line_chart(df.set_index("epoch")[["train_loss","val_loss"]])
        st.caption("AeroFlow-ST optimizes pinball loss; point baselines optimize MAE. Loss magnitudes across objectives are not directly comparable.")
