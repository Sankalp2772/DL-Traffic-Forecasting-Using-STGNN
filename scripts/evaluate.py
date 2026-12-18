import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aeroflow_st.config import DataConfig, EvalConfig, ModelConfig
from aeroflow_st.data import build_dataloaders, seed_everything
from aeroflow_st.evaluate import compute_conformal_margin, evaluate_model
from aeroflow_st.models import AeroFlowST, LSTMBaseline, STGCNBaseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Traffic Forecasting Models on METR-LA")
    parser.add_argument("--model", choices=["lstm", "stgcn", "aeroflow"], default="aeroflow")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/metr-la"))
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = DataConfig(data_dir=args.data_dir, outage_prob=0.0, seed=args.seed)
    model_cfg = ModelConfig()
    eval_cfg = EvalConfig(alpha=args.alpha)

    _, val_loader, test_loader, _, _, p_fwd, p_bwd = build_dataloaders(data_cfg)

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

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device)

    margin = 0.0
    if is_prob:
        margin = compute_conformal_margin(model, val_loader, p_fwd, p_bwd, device, alpha=eval_cfg.alpha)
        print(f"Conformal calibration margin (alpha={eval_cfg.alpha}): {margin:.4f}")

    for rate in eval_cfg.outage_rates:
        metrics = evaluate_model(
            model=model,
            loader=test_loader,
            p_fwd=p_fwd,
            p_bwd=p_bwd,
            device=device,
            is_probabilistic=is_prob,
            outage_rate=rate,
            margin=margin,
            horizons=eval_cfg.horizons,
        )
        print(f"\n--- Outage Rate: {rate * 100:.0f}% ---")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
