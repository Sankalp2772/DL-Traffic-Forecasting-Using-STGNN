import numpy as np
import torch

from aeroflow_st.data import compute_transition_matrices
from aeroflow_st.losses import masked_mae_loss, masked_mape_loss, masked_quantile_loss, masked_rmse_loss
from aeroflow_st.models import AeroFlowST, LSTMBaseline, STGCNBaseline


def _dummy_graph(num_nodes: int = 10):
    adj = np.eye(num_nodes, dtype=np.float32)
    return compute_transition_matrices(adj)


def test_lstm_forward_shape():
    model = LSTMBaseline(in_features=4, hidden_dim=16, horizon=12)
    x = torch.randn(2, 12, 10, 4)
    out = model(x)
    assert out.shape == (2, 12, 10)


def test_stgcn_forward_shape():
    p_fwd, p_bwd = _dummy_graph(10)
    model = STGCNBaseline(in_features=4, channels=16, seq_len=12, horizon=12)
    x = torch.randn(2, 12, 10, 4)
    out = model(x, p_fwd, p_bwd)
    assert out.shape == (2, 12, 10)


def test_aeroflow_forward_and_backward():
    p_fwd, p_bwd = _dummy_graph(10)
    model = AeroFlowST(num_nodes=10, in_features=4, channels=16, horizon=12, quantiles=(0.1, 0.5, 0.9))
    x = torch.randn(2, 12, 10, 4)
    out = model(x, p_fwd, p_bwd)
    assert out.shape == (2, 12, 10, 3)

    adj = model.get_adaptive_adj()
    assert adj.shape == (10, 10)
    assert torch.allclose(adj.sum(dim=-1), torch.ones(10), atol=1e-5)

    y = torch.randn(2, 12, 10)
    mask = torch.ones(2, 12, 10)
    loss = masked_quantile_loss(out, y, mask)
    loss.backward()
    assert model.E1.grad is not None


def test_masked_losses_ignore_masked_entries():
    preds = torch.tensor([[[1.0, 100.0]]])
    targets = torch.tensor([[[1.0, 0.0]]])
    mask = torch.tensor([[[1.0, 0.0]]])

    assert masked_mae_loss(preds, targets, mask).item() == 0.0
    assert masked_rmse_loss(preds, targets, mask).item() == 0.0
    assert masked_mape_loss(preds, targets, mask).item() == 0.0
