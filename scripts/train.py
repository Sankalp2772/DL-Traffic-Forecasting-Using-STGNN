import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aeroflow_st.config import DataConfig, ModelConfig, TrainConfig
from aeroflow_st.data import build_dataloaders, seed_everything
from aeroflow_st.models import AeroFlowST, LSTMBaseline, STGCNBaseline
from aeroflow_st.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Traffic Forecasting Models on METR-LA")
    parser.add_argument("--model", choices=["lstm", "stgcn", "aeroflow"], default="aeroflow")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--outage-prob", type=float, default=0.15)
    parser.add_argument("--data-dir", type=Path, default=Path("data/metr-la"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = DataConfig(data_dir=args.data_dir, batch_size=args.batch_size, outage_prob=args.outage_prob, seed=args.seed)
    model_cfg = ModelConfig()
    train_cfg = TrainConfig(checkpoint_dir=args.checkpoint_dir, epochs=args.epochs, lr=args.lr, seed=args.seed)

    train_loader, val_loader, _, _, _, p_fwd, p_bwd = build_dataloaders(data_cfg)

    if args.model == "lstm":
        model = LSTMBaseline(in_features=model_cfg.in_features, hidden_dim=model_cfg.channels, horizon=model_cfg.horizon)
        is_prob = False
    elif args.model == "stgcn":
        model = STGCNBaseline(
            in_features=model_cfg.in_features,
            channels=model_cfg.channels,
            seq_len=data_cfg.seq_len,
            horizon=model_cfg.horizon,
        )
        is_prob = False
    else:
        model = AeroFlowST(
            num_nodes=model_cfg.num_nodes,
            in_features=model_cfg.in_features,
            channels=model_cfg.channels,
            horizon=model_cfg.horizon,
            dropout=model_cfg.dropout,
            quantiles=model_cfg.quantiles,
        )
        is_prob = True

    summary = train_model(
        model=model,
        model_name=args.model,
        train_loader=train_loader,
        val_loader=val_loader,
        p_fwd=p_fwd,
        p_bwd=p_bwd,
        device=device,
        cfg=train_cfg,
        is_probabilistic=is_prob,
        quantiles=model_cfg.quantiles,
    )
    print(f"Training complete: {summary}")


if __name__ == "__main__":
    main()
