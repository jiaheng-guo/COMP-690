"""Self-contained smoke test verifying Stage I MAE, Stage II flow matching, and 1D-CNN probing."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mosaic.delay_embedding import DelayEmbedder
from mosaic.flow_generator import MOSAICConfig, MOSAICFlowGenerator
from mosaic.probe import evaluate_downstream_probe
from mosaic.stage1_mae import (
    IrregularTimeSeriesAE,
    masked_reconstruction_loss,
    sample_extra_holdout_mask,
)


def make_synthetic_icu_split(n_samples: int, seed: int) -> dict:
    """Create a dual-resolution ICU benchmark slice (24 hourly vitals -> 288 5-min ABP)."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n_samples,), generator=g)
    sign = (2.0 * labels.float() - 1.0).unsqueeze(1)

    t_24 = torch.linspace(0.0, 2.0 * torch.pi, 24).unsqueeze(0)
    t_288 = torch.linspace(0.0, 2.0 * torch.pi, 288).unsqueeze(0)

    streams, masks = {}, {}
    for idx, name in enumerate(("hr", "rr", "spo2")):
        phase = 0.5 * idx
        base = 0.35 * sign * torch.sin(t_24 + phase) + 0.15 * torch.randn(n_samples, 24, generator=g)
        obs = (torch.rand(n_samples, 24, generator=g) > 0.25).float()
        if name == "spo2":
            # Simulate wholly unattached sensor in 20% of ICU windows.
            attached = (torch.rand(n_samples, 1, generator=g) > 0.20).float()
            obs = obs * attached
        streams[name] = (base.clamp(-1.0, 1.0) * obs).unsqueeze(-1)
        masks[name] = obs.unsqueeze(-1)

    static_mask = (torch.rand(n_samples, 27, generator=g) > 0.15).float()
    static_vals = (0.40 * sign + 0.25 * torch.randn(n_samples, 27, generator=g)) * static_mask

    target = (
        0.55 * sign * torch.cos(2.0 * t_288)
        + 0.25 * sign
        + 0.10 * torch.randn(n_samples, 288, generator=g)
    ).clamp(-1.0, 1.0).unsqueeze(-1)

    return {
        "target": target,
        "streams": streams,
        "observed_masks": masks,
        "static": {"static": static_vals, "static_mask": static_mask},
        "labels": {"sepsis": labels},
    }


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running MOSAIC end-to-end verification on device={device} ...")

    train_split = make_synthetic_icu_split(64, seed=10)
    test_split = make_synthetic_icu_split(32, seed=20)

    # 1. Verify invertible 1D <-> 2D delay embedding.
    embedder = DelayEmbedder(seq_len=288, delay=18, embedding=18)
    phi, phi_mask = embedder.ts_to_img(train_split["target"], return_pad_mask=True)
    reconstructed = embedder.img_to_ts(phi)
    max_err = float((reconstructed - train_split["target"]).abs().max().item())
    assert phi.shape == (64, 1, 18, 18) and int(phi_mask[0].sum().item()) == 288
    assert max_err < 1e-6, f"Delay embedding inversion error too large: {max_err}"
    print(f"[1/4] DelayEmbedder verified: 288 -> 18x18 (288 valid cells) -> 288, max_err={max_err:.2e}")

    # 2. Pretrain Stage I per-modality masked autoencoders on hourly vitals (T_m = 24).
    stage1_states = {}
    for mod in ("hr", "rr", "spo2"):
        ae = IrregularTimeSeriesAE(input_dim=1, d_model=128, nhead=4, num_layers=3, max_len=512).to(device)
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
        x = train_split["streams"][mod].to(device)
        m = train_split["observed_masks"][mod].to(device)
        for _ in range(8):
            extra = sample_extra_holdout_mask(m, mask_ratio=0.30)
            pred = ae(x, m, extra_mask=extra)
            loss = masked_reconstruction_loss(pred, x, m, extra)
            opt.zero_grad()
            loss.backward()
            opt.step()
        stage1_states[mod] = ae.cpu().state_dict()
    print(f"[2/4] Stage I per-modality MAEs pretrained (final held-out MSE={loss.item():.4f})")

    # 3. Train Stage II MOSAIC flow-matching generator with frozen Stage I encoders.
    cfg = MOSAICConfig(
        cohort="mimic",
        modalities=("hr", "rr", "spo2"),
        sampling_steps=10,
        sampling_method="heun",
    )
    generator = MOSAICFlowGenerator(cfg).to(device)
    for mod, state in stage1_states.items():
        generator.temporal_encoder.encoders[mod].load_state_dict(state)
    generator.temporal_encoder.freeze_stage1()
    generator.init_ema()

    trainable = [p for p in generator.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-5)

    tr_target = train_split["target"].to(device)
    tr_streams = {k: v.to(device) for k, v in train_split["streams"].items()}
    tr_masks = {k: v.to(device) for k, v in train_split["observed_masks"].items()}
    tr_static = {k: v.to(device) for k, v in train_split["static"].items()}

    for _ in range(15):
        floss = generator(tr_target, tr_streams, tr_masks, tr_static)
        opt2.zero_grad()
        floss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt2.step()
        generator.update_ema()
    print(f"[3/4] Stage II flow-matching trained (final v-MSE={floss.item():.4f})")

    # 4. Synthesize held-out 288-step curves from 24-step hourly vitals + static records & probe.
    generator.eval()
    te_streams = {k: v.to(device) for k, v in test_split["streams"].items()}
    te_masks = {k: v.to(device) for k, v in test_split["observed_masks"].items()}
    te_static = {k: v.to(device) for k, v in test_split["static"].items()}

    with generator.ema_scope():
        synth_test = generator.generate_series(te_streams, te_masks, te_static).cpu()
    assert synth_test.shape == (32, 288, 1)

    metrics = evaluate_downstream_probe(
        real_train_x=train_split["target"],
        real_train_y=train_split["labels"]["sepsis"],
        synth_test_x=synth_test,
        test_y=test_split["labels"]["sepsis"],
        real_test_x=test_split["target"],
        num_classes=2,
        seeds=(0, 1),
        epochs=12,
        batch_size=32,
        device=device,
    )
    print(
        f"[4/4] Heun ODE synthesis & 1D-CNN probe verified: shape={tuple(synth_test.shape)}, "
        f"AUROC={metrics['synth_auroc_mean']:.3f}, Real-Valid*={metrics['real_valid_auroc_mean']:.3f}"
    )
    print("All MOSAIC checks passed.")


if __name__ == "__main__":
    main()
