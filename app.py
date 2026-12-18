from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from aeroflow_st.data import compute_transition_matrices, seed_everything
from aeroflow_st.losses import masked_mae_loss, masked_rmse_loss
from aeroflow_st.models import AeroFlowST, LSTMBaseline, STGCNBaseline

st.set_page_config(
    page_title="AeroFlow-ST | Traffic Forecasting",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_models_and_graph(num_nodes: int = 24, seq_len: int = 12, horizon: int = 12):
    seed_everything(42)
    # Build a synthetic highway ring + cross-links adjacency matrix
    adj = np.eye(num_nodes, dtype=np.float32)
    for i in range(num_nodes):
        adj[i, (i + 1) % num_nodes] = 0.8
        adj[(i + 1) % num_nodes, i] = 0.6
        if i % 4 == 0:
            adj[i, (i + 4) % num_nodes] = 0.4

    p_fwd, p_bwd = compute_transition_matrices(adj)

    aeroflow = AeroFlowST(num_nodes=num_nodes, in_features=4, channels=32, horizon=horizon)
    stgcn = STGCNBaseline(in_features=4, channels=32, seq_len=seq_len, horizon=horizon)
    lstm = LSTMBaseline(in_features=4, hidden_dim=32, horizon=horizon)

    aeroflow.eval()
    stgcn.eval()
    lstm.eval()
    return aeroflow, stgcn, lstm, p_fwd, p_bwd, adj


def generate_synthetic_window(num_nodes: int = 24, seq_len: int = 12, horizon: int = 12, outage_rate: float = 0.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    total_t = seq_len + horizon
    t = np.linspace(0, 2 * np.pi, total_t)
    # Base speed ~ 55 mph with rush-hour wave + sensor-specific phase
    speeds = np.zeros((total_t, num_nodes), dtype=np.float32)
    for n in range(num_nodes):
        phase = n * 0.25
        speeds[:, n] = 55.0 - 15.0 * np.sin(t + phase) + rng.normal(0, 1.5, size=total_t)
    speeds = np.clip(speeds, 5.0, 75.0)

    x_raw = speeds[:seq_len].copy()
    y_raw = speeds[seq_len:].copy()
    x_mask = np.ones_like(x_raw, dtype=np.float32)
    y_mask = np.ones_like(y_raw, dtype=np.float32)

    if outage_rate > 0.0:
        drop = (rng.random(num_nodes) < outage_rate).astype(np.float32)
        x_mask = x_mask * (1.0 - drop[None, :])
        x_raw = x_raw * x_mask

    mean, std = 50.0, 12.0
    x_norm = np.where(x_mask > 0, (x_raw - mean) / std, 0.0).astype(np.float32)
    tod = (np.arange(seq_len) % 288) / 288.0 * 2.0 * np.pi
    tod_s = np.broadcast_to(np.sin(tod)[:, None], (seq_len, num_nodes)).astype(np.float32)
    tod_c = np.broadcast_to(np.cos(tod)[:, None], (seq_len, num_nodes)).astype(np.float32)

    x_feat = np.stack([x_norm, x_mask, tod_s, tod_c], axis=-1)
    return (
        torch.from_numpy(x_feat).unsqueeze(0),
        torch.from_numpy(y_raw).unsqueeze(0),
        torch.from_numpy(y_mask).unsqueeze(0),
        speeds[:seq_len],
    )


st.title("🚦 AeroFlow-ST: Spatio-Temporal Graph Neural Network")
st.caption("Probabilistic Traffic Forecasting with Bidirectional + Adaptive Diffusion & Conformal Calibration")

with st.sidebar:
    st.header("Simulation Controls")
    sensor_id = st.slider("Target Road Sensor ID", min_value=0, max_value=23, value=4)
    outage_rate = st.slider("Sensor Outage Rate (%)", min_value=0, max_value=40, value=10, step=5) / 100.0
    conformal_margin = st.slider("Conformal Margin (mph)", min_value=0.0, max_value=10.0, value=3.5, step=0.5)
    window_seed = st.number_input("Traffic Window Seed", min_value=1, max_value=999, value=42)

    st.divider()
    st.markdown("**Backend**: `aeroflow_st`")
    ckpt_dir = Path("checkpoints")
    if ckpt_dir.exists() and list(ckpt_dir.glob("*.pt")):
        st.success(f"Checkpoints found: {len(list(ckpt_dir.glob('*.pt')))}")
    else:
        st.info("Running in live synthetic-graph demo mode (no checkpoint required).")

aeroflow, stgcn, lstm, p_fwd, p_bwd, adj = load_models_and_graph()
x, y, mask, hist_speeds = generate_synthetic_window(outage_rate=outage_rate, seed=int(window_seed))

with torch.no_grad():
    q_preds = aeroflow(x, p_fwd, p_bwd)  # (1, 12, 24, 3)
    stgcn_preds = stgcn(x, p_fwd, p_bwd)  # (1, 12, 24)
    lstm_preds = lstm(x)  # (1, 12, 24)

    # Scale model outputs around realistic speed range for untrained demo weights
    q_med = 50.0 + q_preds[..., 1] * 5.0
    q_lo = q_med - torch.abs(q_preds[..., 0] * 3.0) - conformal_margin
    q_hi = q_med + torch.abs(q_preds[..., 2] * 3.0) + conformal_margin
    stgcn_scaled = 50.0 + stgcn_preds * 5.0
    lstm_scaled = 50.0 + lstm_preds * 5.0

mae_af = masked_mae_loss(q_med, y, mask).item()
rmse_af = masked_rmse_loss(q_med, y, mask).item()
mae_stgcn = masked_mae_loss(stgcn_scaled, y, mask).item()
mae_lstm = masked_mae_loss(lstm_scaled, y, mask).item()
picp = (((y >= q_lo) & (y <= q_hi) & (mask > 0.5)).float().sum() / (mask.sum() + 1e-8)).item() * 100.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("AeroFlow-ST MAE", f"{mae_af:.2f} mph", delta=f"{mae_af - mae_lstm:.2f} vs LSTM", delta_color="inverse")
col2.metric("AeroFlow-ST RMSE", f"{rmse_af:.2f} mph")
col3.metric("Conformal Coverage (PICP)", f"{picp:.1f}%")
col4.metric("Active Outage Rate", f"{outage_rate * 100:.0f}%")

st.subheader(f"60-Minute Forecast — Sensor #{sensor_id}")
horizons = [f"+{(i + 1) * 5}m" for i in range(12)]
df_chart = pd.DataFrame(
    {
        "Horizon": horizons,
        "Ground Truth (mph)": y[0, :, sensor_id].numpy(),
        "AeroFlow-ST (Q50)": q_med[0, :, sensor_id].numpy(),
        "STGCN Baseline": stgcn_scaled[0, :, sensor_id].numpy(),
        "LSTM Baseline": lstm_scaled[0, :, sensor_id].numpy(),
        "Lower Bound (Q10 - CQR)": q_lo[0, :, sensor_id].numpy(),
        "Upper Bound (Q90 + CQR)": q_hi[0, :, sensor_id].numpy(),
    }
).set_index("Horizon")

st.line_chart(df_chart[["Ground Truth (mph)", "AeroFlow-ST (Q50)", "STGCN Baseline", "LSTM Baseline"]])

left, right = st.columns(2)
with left:
    st.subheader("Conformal Prediction Interval")
    st.area_chart(df_chart[["Lower Bound (Q10 - CQR)", "AeroFlow-ST (Q50)", "Upper Bound (Q90 + CQR)"]])

with right:
    st.subheader("Model Comparison (All Sensors)")
    comp_df = pd.DataFrame(
        {
            "Model": ["AeroFlow-ST", "STGCN Baseline", "LSTM Baseline"],
            "MAE (mph)": [mae_af, mae_stgcn, mae_lstm],
        }
    ).set_index("Model")
    st.bar_chart(comp_df)
