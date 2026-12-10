"""Synthesize held-out 24h target traces and evaluate 5-seed downstream probes."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mosaic.flow_generator import MOSAICFlowGenerator
from mosaic.probe import evaluate_downstream_probe
from train_stage2 import MultimodalWindowDataset, move_nested


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MOSAIC under de-leaked 1D-CNN probing.")
    p.add_argument("--data", type=Path, required=True, help="Path to .pt dataset bundle.")
    p.add_argument("--ckpt", type=Path, required=True, help="Stage II EMA checkpoint (.pt).")
    p.add_argument("--label-key", type=str, default="label", help="Outcome key inside split['labels'].")
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--probe-epochs", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saved = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    cfg = saved["config"]
    model = MOSAICFlowGenerator(cfg).to(device)
    model.load_state_dict(saved["ema_model_state_dict"], strict=True)
    model.eval()

    bundle = torch.load(str(args.data), map_location="cpu", weights_only=False)
    test_ds = MultimodalWindowDataset(bundle["test"], cfg.modalities)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    synth_chunks = []
    for raw_batch in test_loader:
        b = move_nested(raw_batch, device)
        synth = model.generate_series(b["streams"], b["observed_masks"], b["static"])
        synth_chunks.append(synth.cpu())
    synth_test_x = torch.cat(synth_chunks, dim=0)

    train_y = bundle["train"]["labels"][args.label_key]
    test_y = bundle["test"]["labels"][args.label_key]

    metrics = evaluate_downstream_probe(
        real_train_x=bundle["train"]["target"],
        real_train_y=train_y,
        synth_test_x=synth_test_x,
        test_y=test_y,
        real_test_x=bundle["test"]["target"],
        num_classes=args.num_classes,
        epochs=args.probe_epochs,
        device=device,
    )
    print(
        f"[{args.label_key}] MOSAIC AUROC={metrics['synth_auroc_mean']:.3f} +/- {metrics['synth_auroc_std']:.3f} "
        f"| AUPRC={metrics['synth_auprc_mean']:.3f} "
        f"| Real-Valid* AUROC={metrics['real_valid_auroc_mean']:.3f}"
    )


if __name__ == "__main__":
    main()
