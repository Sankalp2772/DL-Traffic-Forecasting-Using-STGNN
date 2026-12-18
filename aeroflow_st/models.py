from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMBaseline(nn.Module):
    """Temporal-only LSTM baseline (ignores spatial graph structure)."""

    def __init__(self, in_features: int = 4, hidden_dim: int = 64, horizon: int = 12):
        super().__init__()
        self.horizon = horizon
        self.lstm = nn.LSTM(in_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, horizon)

    def forward(
        self,
        x: torch.Tensor,
        P_fwd: Optional[torch.Tensor] = None,
        P_bwd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, T, N, F) -> (B*N, T, F)
        B, T, N, feat = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, feat)
        out, _ = self.lstm(x_flat)
        pred = self.fc(out[:, -1, :])  # (B*N, H)
        return pred.view(B, N, self.horizon).permute(0, 2, 1)  # (B, H, N)


class STGCNBlock(nn.Module):
    """Spatio-Temporal Graph Convolutional block with bidirectional diffusion."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.t_conv1 = nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(1, 0))
        self.g_conv = nn.Linear(channels * 3, channels)
        self.t_conv2 = nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(1, 0))
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor, P_fwd: torch.Tensor, P_bwd: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, N)
        res = x
        h = F.relu(self.t_conv1(x))
        h_n = h.permute(0, 2, 3, 1)  # (B, T, N, C)
        h_fwd = torch.einsum("nm,btmc->btnc", P_fwd, h_n)
        h_bwd = torch.einsum("nm,btmc->btnc", P_bwd, h_n)
        h_g = F.relu(self.g_conv(torch.cat([h_n, h_fwd, h_bwd], dim=-1)))
        h_out = self.t_conv2(h_g.permute(0, 3, 1, 2))
        out = self.norm((h_out + res).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return out


class STGCNBaseline(nn.Module):
    """Deterministic STGCN baseline."""

    def __init__(self, in_features: int = 4, channels: int = 64, seq_len: int = 12, horizon: int = 12):
        super().__init__()
        self.in_proj = nn.Conv2d(in_features, channels, kernel_size=(1, 1))
        self.block1 = STGCNBlock(channels)
        self.block2 = STGCNBlock(channels)
        self.out_proj = nn.Linear(channels * seq_len, horizon)

    def forward(self, x: torch.Tensor, P_fwd: torch.Tensor, P_bwd: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N, F) -> (B, F, T, N)
        B, T, N, _ = x.shape
        h = self.in_proj(x.permute(0, 3, 1, 2))
        h = self.block1(h, P_fwd, P_bwd)
        h = self.block2(h, P_fwd, P_bwd)
        h = h.permute(0, 3, 1, 2).reshape(B, N, -1)
        return self.out_proj(h).permute(0, 2, 1)  # (B, H, N)


class DiffusionAdaptiveGCN(nn.Module):
    """Multi-support diffusion graph convolution (forward, backward, adaptive)."""

    def __init__(self, channels: int, dropout: float = 0.15):
        super().__init__()
        self.mlp = nn.Linear(channels * 4, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        # x: (B, C, T, N)
        x_n = x.permute(0, 2, 3, 1)  # (B, T, N, C)
        outs = [x_n]
        for A in supports:
            outs.append(torch.einsum("nm,btmc->btnc", A, x_n))
        h = self.mlp(torch.cat(outs, dim=-1))
        h = self.dropout(h)
        return h.permute(0, 3, 1, 2)  # (B, C, T, N)


class AeroFlowBlock(nn.Module):
    """Gated TCN + DiffusionAdaptiveGCN residual block."""

    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = dilation  # kernel_size=2, causal-like padding
        self.filter_conv = nn.Conv2d(channels, channels, kernel_size=(2, 1), dilation=(dilation, 1), padding=(pad, 0))
        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=(2, 1), dilation=(dilation, 1), padding=(pad, 0))
        self.gcn = DiffusionAdaptiveGCN(channels, dropout=dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        T = x.shape[2]
        f = torch.tanh(self.filter_conv(x)[:, :, :T, :])
        g = torch.sigmoid(self.gate_conv(x)[:, :, :T, :])
        h = f * g
        h = self.gcn(h, supports)
        out = x + h
        return self.norm(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class AeroFlowST(nn.Module):
    """Probabilistic Spatio-Temporal Graph Neural Network with adaptive adjacency and quantile heads."""

    def __init__(
        self,
        num_nodes: int = 207,
        in_features: int = 4,
        channels: int = 64,
        horizon: int = 12,
        dropout: float = 0.15,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
    ):
        super().__init__()
        self.horizon = horizon
        self.num_quantiles = len(quantiles)
        self.in_proj = nn.Conv2d(in_features, channels, kernel_size=(1, 1))

        # Adaptive adjacency embeddings
        self.E1 = nn.Parameter(torch.randn(num_nodes, 10) * 0.1)
        self.E2 = nn.Parameter(torch.randn(num_nodes, 10) * 0.1)

        self.blocks = nn.ModuleList(
            [
                AeroFlowBlock(channels, dilation=1, dropout=dropout),
                AeroFlowBlock(channels, dilation=2, dropout=dropout),
                AeroFlowBlock(channels, dilation=4, dropout=dropout),
            ]
        )

        self.out_head = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(channels, horizon * self.num_quantiles, kernel_size=(1, 1)),
        )

    def get_adaptive_adj(self) -> torch.Tensor:
        return F.softmax(F.relu(torch.matmul(self.E1, self.E2.T)), dim=-1)

    def forward(self, x: torch.Tensor, P_fwd: torch.Tensor, P_bwd: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N, F) -> (B, F, T, N)
        B, T, N, _ = x.shape
        A_adp = self.get_adaptive_adj()
        supports = [P_fwd, P_bwd, A_adp]

        h = self.in_proj(x.permute(0, 3, 1, 2))
        skip = 0
        for blk in self.blocks:
            h = blk(h, supports)
            skip = skip + h

        # Pool over temporal dimension and predict quantiles
        last = skip[:, :, -1:, :]  # (B, C, 1, N)
        out = self.out_head(last)  # (B, H*Q, 1, N)
        out = out.squeeze(2).view(B, self.horizon, self.num_quantiles, N)
        return out.permute(0, 1, 3, 2)  # (B, H, N, Q)
