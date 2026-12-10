"""Train the Stage II MOSAIC conditional flow-matching generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset

from mosaic.flow_generator import MOSAICConfig, MOSAICFlowGenerator


class MultimodalWindowDataset(Dataset):
    def __init__(self, split_dict: dict, modalities: tuple[str, ...]) -> None:
        self.target = split_dict["target"].float()
        self.streams = {m: split_dict["streams"][m].float() for m in modalities}
        self.masks = {m: split_dict["observed_masks"][m].float() for m in modalities}
        self.static = {k: v for k, v in split_dict["static"].items()}

    def __len__(self) -> int:
        return self.target.size(0)

    def __getitem__(self, idx: int) -> dict:
        return {
            "target": self.target[idx],
            "streams": {m: t[idx] for m, t in self.streams.items()},
            "observed_masks": {m: t[idx] for m, t in self.masks.items()},
            "static": {k: v[idx] for k, v in self.static.items()},
        }


def parse_ckpt_map(items: list[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        key, path = item.split("=", 1)
        out[key.strip()] = path.strip()
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stage II MOSAIC flow-matching generator.")
    p.add_argument("--data", type=Path, required=True, help="Path to .pt dataset bundle.")
    p.add_argument("--out", type=Path, required=True, help="Output Stage II checkpoint (.pt).")
    p.add_argument("--cohort", choices=("mimic", "aireadi"), default="mimic")
    p.add_argument(
        "--modalities",
        nargs="+",
        default=["hr", "rr", "spo2"],
        help="Temporal modality keys matching Stage I checkpoints.",
    )
    p.add_argument(
        "--stage1-ckpts",
        nargs="+",
        default=None,
        help="Modality-to-checkpoint pairs, e.g. hr=ckpts/hr.pt rr=ckpts/rr.pt spo2=ckpts/spo2.pt",
    )
    p.add_argument("--ts-cond-mode", choices=("cross_attn", "mean_tokens", "adaln"), default="cross_attn")
    p.add_argument("--static-mode", choices=("tokens_adaln", "token_only", "adaln_only"), default="tokens_adaln")
    p.add_argument("--static-dim", type=int, default=27)
    p.add_argument("--p-mean", type=float, default=None)
    p.add_argument("--p-std", type=float, default=1.2)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def move_nested(batch: dict, device: torch.device) -> dict:
    return {
        "target": batch["target"].to(device),
        "streams": {k: v.to(device) for k, v in batch["streams"].items()},
        "observed_masks": {k: v.to(device) for k, v in batch["observed_masks"].items()},
        "static": {k: v.to(device) for k, v in batch["static"].items()},
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p_mean = args.p_mean if args.p_mean is not None else (0.5 if args.cohort == "aireadi" else 0.0)
    cfg = MOSAICConfig(
        cohort=args.cohort,
        modalities=tuple(args.modalities),
        static_dim=args.static_dim,
        ts_cond_mode=args.ts_cond_mode,
        static_mode=args.static_mode,
        p_mean=p_mean,
        p_std=args.p_std,
    )
    ckpt_map = parse_ckpt_map(args.stage1_ckpts) if args.stage1_ckpts else None

    bundle = torch.load(str(args.data), map_location="cpu", weights_only=False)
    train_ds = MultimodalWindowDataset(bundle["train"], cfg.modalities)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = MOSAICFlowGenerator(cfg, stage1_ckpt_paths=ckpt_map).to(device)
    model.init_ema()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for raw_batch in train_loader:
            b = move_nested(raw_batch, device)
            loss = model(b["target"], b["streams"], b["observed_masks"], b["static"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()
            model.update_ema()
            running += float(loss.item()) * b["target"].size(0)
        epoch_loss = running / max(len(train_ds), 1)

        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"[Stage II] epoch {epoch:4d}/{args.epochs} flow_v_mse={epoch_loss:.5f}")

    with model.ema_scope():
        torch.save(
            {
                "config": cfg,
                "ema_model_state_dict": model.state_dict(),
            },
            str(args.out),
        )
    print(f"Saved EMA Stage II checkpoint to {args.out}")


if __name__ == "__main__":
    main()
