import numpy as np
import pandas as pd
import pytest
import torch
from aeroflow_st.config import DataConfig, ModelConfig, TrainConfig
from aeroflow_st.data import align_graph, build_dataloaders, calendar_features, compute_transition_matrices
from aeroflow_st.evaluate import outage_batch,order_statistic,evaluate_model
from aeroflow_st.losses import masked_mae_loss,masked_quantile_loss
from aeroflow_st.models import AeroFlowST,PersistenceBaseline,make_model,MODEL_NAMES
from aeroflow_st.pipeline import train_run,evaluate_run,load_checkpoint

torch.set_num_threads(1)

def test_alignment_and_timestamps():
    df=pd.DataFrame([[1,2]],columns=["b","a"])
    adj=np.array([[1,2],[3,4]])
    np.testing.assert_array_equal(align_graph(df,["a","b"],{"a":0,"b":1},adj),[[4,3],[2,1]])
    start=pd.Timestamp("2020-01-05 18:00")
    cal=calendar_features(pd.date_range(start,periods=2,freq="5min"))
    assert np.isclose(cal[0,0],-1) and np.isclose(cal[0,1],0,atol=1e-6)
    with pytest.raises(ValueError):
        align_graph(df,["a","c"],{"a":0,"c":1},adj)

def test_chronological_splits():
    b=build_dataloaders(DataConfig(source="synthetic",synthetic_steps=500,synthetic_nodes=4))
    cuts=b.metadata["split_bounds"]
    assert cuts==[0,350,375,400,500]
    for i,loader in enumerate([b.train,b.val,b.calibration,b.test]):
        ds=loader.dataset
        assert ds.starts[0]>=max(12,cuts[i])
        assert ds.starts[-1]+12<=cuts[i+1]
        assert ds[0][0].shape==(12,4,6)
    ds=b.test.dataset
    t=ds.starts[0]
    np.testing.assert_allclose(ds[0][0][-1,0,2:],calendar_features(b.timestamps)[t-1])

def test_ordered_quantiles_and_history():
    torch.manual_seed(42)
    m=AeroFlowST(num_nodes=4,channels=8,dropout=0)
    p,q=compute_transition_matrices(np.eye(4))
    x=torch.randn(2,12,4,6,requires_grad=True)
    out=m(x,p,q)
    assert out.shape==(2,12,4,3)
    assert torch.all(out[...,0]<=out[...,1]) and torch.all(out[...,1]<=out[...,2])
    out[...,1].sum().backward()
    assert x.grad[:,0].abs().sum()>0
    assert m.E1.grad is not None
    assert torch.allclose(m.get_adaptive_adj().sum(dim=-1),torch.ones(4),atol=1e-6)

def test_masked_nan_backward():
    p=torch.tensor([1.,9.],requires_grad=True)
    y=torch.tensor([2.,float("nan")])
    mask=torch.tensor([1.,0.])
    loss=masked_mae_loss(p,y,mask)
    assert loss.item()==1.
    loss.backward()
    assert torch.isfinite(p.grad).all()
    q=torch.ones(2,3,requires_grad=True)
    masked_quantile_loss(q,y,mask).backward()
    assert torch.isfinite(q.grad).all()

def test_order_statistic_and_nested_outages():
    assert order_statistic(np.arange(10),.2)==8
    x=torch.ones(3,12,9,6)
    a,mask1=outage_batch(x,.1,torch.Generator().manual_seed(42))
    b,mask2=outage_batch(x,.4,torch.Generator().manual_seed(42))
    assert not (mask1 & ~mask2).any()
    assert torch.equal(a[...,2:],x[...,2:])
    assert torch.equal(b[...,:2],x[...,:2].masked_fill(mask2[...,None],0.))

def test_persistence_fallback():
    model=PersistenceBaseline(mean=50,std=10)
    x=torch.zeros(1,12,2,6)
    x[0,2,0,:2]=torch.tensor([1.,1.])
    x[0,8,0,:2]=torch.tensor([-1.,1.])
    out=model(x)
    assert torch.all(out[0,:,0]==40)
    assert torch.all(out[0,:,1]==50)

@pytest.mark.parametrize("name",MODEL_NAMES)
def test_model_variants_and_metrics(name):
    cfg=ModelConfig(num_nodes=4,channels=4)
    model,prob=make_model(name,cfg,50,10)
    b=build_dataloaders(DataConfig(source="synthetic",synthetic_steps=500,synthetic_nodes=4,batch_size=8))
    x,y,mask=next(iter(b.test))
    out=model(x,b.p_fwd,b.p_bwd)
    assert out.shape==((*y.shape,3) if prob else y.shape)
    metrics=evaluate_model(model,[ (x,y,mask) ],b.p_fwd,b.p_bwd,torch.device("cpu"),prob,.3,seed=42)
    assert metrics["overall_mae"]>=0 and metrics["valid_count"]>0

def test_training_checkpoint_and_evaluation(tmp_path):
    d=DataConfig(source="synthetic",synthetic_steps=500,synthetic_nodes=4,batch_size=32)
    t=TrainConfig(epochs=1,seed=42)
    path=train_run("aeroflow",d,t,4,tmp_path,torch.device("cpu"))
    report=evaluate_run(path,torch.device("cpu"),rates=(0.,.3))
    assert len(report["clean_margin"])==12
    assert len(report["rows"])==2
    assert report["rows"][0]["overall_crossing_rate"]==0
    assert report["rows"][1]["outage_only_valid_count"]>0
    assert (tmp_path/"evaluation.csv").is_file()
    model,ckpt,prob=load_checkpoint(path)
    assert prob and ckpt["data_metadata"]["source"]=="synthetic"

def test_report_is_bound_to_checkpoint(tmp_path):
    from aeroflow_st.data import sha256_file
    d=DataConfig(source="synthetic",synthetic_steps=500,synthetic_nodes=4,batch_size=32)
    path=train_run("persistence",d,TrainConfig(epochs=1),4,tmp_path,torch.device("cpu"))
    report=evaluate_run(path,torch.device("cpu"),rates=(0.,))
    assert report["checkpoint_sha256"]==sha256_file(path)

def test_dashboard_loads_trained_forecast(tmp_path,monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app=Path(__file__).resolve().parents[1]/"app.py"
    d=DataConfig(source="synthetic",synthetic_steps=500,synthetic_nodes=4,batch_size=32)
    dest=tmp_path/"runs"/"synthetic"/"aeroflow"/"seed-42"
    path=train_run("aeroflow",d,TrainConfig(epochs=1),4,dest,torch.device("cpu"))
    evaluate_run(path,torch.device("cpu"),rates=(0.,.3))
    monkeypatch.chdir(tmp_path)
    result=AppTest.from_file(str(app),default_timeout=30).run()
    assert not result.exception
    assert any("Window MAE"==m.label for m in result.metric)
    assert any("Synthetic fixture" in w.value for w in result.warning)
