"""Train a Stage I per-modality missingness-aware masked autoencoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from mosaic.stage1_mae import (
    IrregularTimeSeriesAE,
    masked_reconstruction_loss,
    sample_extra_holdout_mask,
)


def filter_by_missingness(
    x: torch.Tensor,
    obs_mask: torch.Tensor,
    max_missing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    if obs_mask.ndim == 2:
        obs_mask = obs_mask.unsqueeze(-1)
    missing_frac = 1.0 - obs_mask.float().mean(dim=(1, 2))
    keep = (obs_mask.float().sum(dim=(1, 2)) > 0) & (missing_frac <= max_missing)
    return x[keep], obs_mask[keep]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stage I per-modality masked autoencoder.")
    p.add_argument("--data", type=Path, required=True, help="Path to .pt dataset bundle.")
    p.add_argument("--modality", type=str, required=True, help="Modality key (e.g. hr, rr, spo2).")
    p.add_argument("--out", type=Path, required=True, help="Output checkpoint path (.pt).")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--mask-ratio", type=float, default=0.30)
    p.add_argument("--max-missing", type=float, default=0.50)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(str(args.data), map_location="cpu", weights_only=False)
    tr_x, tr_m = filter_by_missingness(
        bundle["train"]["streams"][args.modality],
        bundle["train"]["observed_masks"][args.modality],
        args.max_missing,
    )
    va_x, va_m = filter_by_missingness(
        bundle["val"]["streams"][args.modality],
        bundle["val"]["observed_masks"][args.modality],
        args.max_missing,
    )

    train_loader = DataLoader(TensorDataset(tr_x, tr_m), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(va_x, va_m), batch_size=args.batch_size, shuffle=False)

    model = IrregularTimeSeriesAE(
        input_dim=tr_x.size(-1),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        max_len=args.max_len,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, bm in train_loader:
            bx, bm = bx.to(device), bm.to(device)
            extra = sample_extra_holdout_mask(bm, mask_ratio=args.mask_ratio)
            pred = model(bx, bm, extra_mask=extra)
            loss = masked_reconstruction_loss(pred, bx, bm, extra)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * bx.size(0)
        train_loss /= max(len(tr_x), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, bm in val_loader:
                bx, bm = bx.to(device), bm.to(device)
                extra = sample_extra_holdout_mask(bm, mask_ratio=args.mask_ratio)
                pred = model(bx, bm, extra_mask=extra)
                loss = masked_reconstruction_loss(pred, bx, bm, extra)
                val_loss += float(loss.item()) * bx.size(0)
        val_loss /= max(len(va_x), 1)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "modality": args.modality,
                    "epoch": epoch,
                    "val_mse": best_val,
                    "model_state_dict": model.state_dict(),
                },
                str(args.out),
            )

        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(
                f"[Stage I | {args.modality}] epoch {epoch:4d}/{args.epochs} "
                f"train_mse={train_loss:.5f} val_mse={val_loss:.5f} best={best_val:.5f}"
            )


if __name__ == "__main__":
    main()
