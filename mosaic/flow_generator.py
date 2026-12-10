"""Stage II clean-prediction flow-matching generator with 50-step Heun ODE sampling."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from mosaic.conditioning import (
    AIReadiStaticEncoder,
    MimicStaticEncoder,
    MultiModalTemporalEncoder,
)
from mosaic.delay_embedding import DelayEmbedder
from mosaic.jit_backbone import JiTBackbone


@dataclass
class MOSAICConfig:
    cohort: str = "mimic"  # "mimic" or "aireadi"
    modalities: Tuple[str, ...] = ("hr", "rr", "spo2")
    seq_len: int = 288
    img_size: int = 18
    patch_size: int = 2
    bottleneck_dim: int = 64
    hidden_size: int = 128
    depth: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    ae_num_layers: int = 3
    ae_max_len: int = 512
    num_queries_per_modality: int = 4
    missing_ratio_threshold: float = 1.0
    static_dim: int = 27
    ts_cond_mode: str = "cross_attn"      # "cross_attn", "mean_tokens", or "adaln"
    static_mode: str = "tokens_adaln"     # "tokens_adaln", "token_only", or "adaln_only"
    p_mean: float = 0.0                   # 0.0 on MIMIC-III/IV; 0.5 on AI-READI
    p_std: float = 1.2
    t_eps: float = 1e-5
    noise_scale: float = 1.0
    ema_decay: float = 0.999
    sampling_steps: int = 50
    sampling_method: str = "heun"         # "heun" (final step Euler) or "euler"


class MOSAICFlowGenerator(nn.Module):
    """Two-stage conditional flow-matching generator for unmeasured physiological signals."""

    def __init__(
        self,
        config: MOSAICConfig,
        stage1_ckpt_paths: Optional[Mapping[str, str | Path]] = None,
    ) -> None:
        super().__init__()
        if config.static_mode not in ("tokens_adaln", "token_only", "adaln_only"):
            raise ValueError(f"Unsupported static_mode: {config.static_mode!r}")
        if config.cohort not in ("mimic", "aireadi"):
            raise ValueError(f"cohort must be 'mimic' or 'aireadi', got {config.cohort!r}")

        self.cfg = config
        self.embedder = DelayEmbedder(
            seq_len=config.seq_len,
            delay=config.img_size,
            embedding=config.img_size,
        )

        self.temporal_encoder = MultiModalTemporalEncoder(
            modalities=config.modalities,
            n_queries=config.num_queries_per_modality,
            dim_in=config.hidden_size,
            dim_out=config.hidden_size,
            missing_ratio_threshold=config.missing_ratio_threshold,
            nhead_cross=config.num_heads,
            ae_d_model=config.hidden_size,
            ae_nhead=config.num_heads,
            ae_num_layers=config.ae_num_layers,
            ae_max_len=config.ae_max_len,
            ckpt_paths=stage1_ckpt_paths,
            ts_cond_mode=config.ts_cond_mode,
        )

        if config.cohort == "mimic":
            self.static_encoder: nn.Module = MimicStaticEncoder(
                static_dim=config.static_dim,
                hidden_size=config.hidden_size,
            )
            n_static_base = 1
        else:
            self.static_encoder = AIReadiStaticEncoder(
                hidden_size=config.hidden_size,
                nhead=config.num_heads,
                dropout=config.dropout,
            )
            n_static_base = 2

        n_ts_tokens = (
            0
            if config.ts_cond_mode == "adaln"
            else len(config.modalities) * config.num_queries_per_modality
        )
        n_static_tokens = n_static_base if config.static_mode in ("tokens_adaln", "token_only") else 0

        if config.ts_cond_mode == "adaln":
            self.ts_adaln_proj = nn.Linear(config.hidden_size, config.hidden_size)

        self.backbone = JiTBackbone(
            input_size=config.img_size,
            patch_size=config.patch_size,
            in_channels=1,
            hidden_size=config.hidden_size,
            depth=config.depth,
            num_heads=config.num_heads,
            attn_drop=config.dropout,
            proj_drop=config.dropout,
            bottleneck_dim=config.bottleneck_dim,
            in_context_len=n_ts_tokens + n_static_tokens,
            in_context_start=0,
        )

        self._ema_shadow: Optional[Dict[str, torch.Tensor]] = None

    def init_ema(self) -> None:
        self._ema_shadow = {
            name: param.detach().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update_ema(self) -> None:
        if self._ema_shadow is None:
            self.init_ema()
            return
        decay = self.cfg.ema_decay
        for name, param in self.named_parameters():
            if param.requires_grad and name in self._ema_shadow:
                self._ema_shadow[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    @contextmanager
    def ema_scope(self) -> Iterator[None]:
        if self._ema_shadow is None:
            yield
            return
        backup: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in self._ema_shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self._ema_shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in self.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])

    def sample_logit_normal_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(batch_size, device=device) * self.cfg.p_std + self.cfg.p_mean
        return torch.sigmoid(z)

    def encode_conditions(
        self,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
        static_inputs: Mapping[str, torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        ts_out = self.temporal_encoder(streams, observed_masks)
        if self.cfg.ts_cond_mode == "adaln":
            ts_tokens: Optional[torch.Tensor] = None
            ts_adaln: Optional[torch.Tensor] = self.ts_adaln_proj(ts_out)
        else:
            ts_tokens = ts_out
            ts_adaln = None

        if self.cfg.cohort == "mimic":
            st_tokens, st_ctx = self.static_encoder(
                static_inputs["static"],
                static_inputs["static_mask"],
            )
        else:
            st_tokens, st_ctx = self.static_encoder(
                numeric_values=static_inputs["numeric_values"],
                numeric_mask=static_inputs["numeric_mask"],
                binary_values=static_inputs["binary_values"],
                binary_mask=static_inputs["binary_mask"],
                medication_codes=static_inputs["medication_codes"],
                medication_mask=static_inputs["medication_mask"],
            )

        if self.cfg.static_mode == "tokens_adaln":
            parts = [p for p in (ts_tokens, st_tokens) if p is not None]
            cond_tokens = torch.cat(parts, dim=1) if parts else None
            adaln_ctx: Optional[torch.Tensor] = st_ctx
        elif self.cfg.static_mode == "token_only":
            parts = [p for p in (ts_tokens, st_tokens) if p is not None]
            cond_tokens = torch.cat(parts, dim=1) if parts else None
            adaln_ctx = None
        else:  # adaln_only
            cond_tokens = ts_tokens
            adaln_ctx = st_ctx

        if ts_adaln is not None:
            adaln_ctx = ts_adaln if adaln_ctx is None else adaln_ctx + ts_adaln

        return cond_tokens, adaln_ctx

    def forward_loss_2d(
        self,
        phi: torch.Tensor,
        phi_mask: torch.Tensor,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
        static_inputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute clean-prediction velocity MSE over valid cells of the 18x18 delay grid."""
        cond_tokens, adaln_ctx = self.encode_conditions(streams, observed_masks, static_inputs)

        bsz = phi.size(0)
        t = self.sample_logit_normal_t(bsz, phi.device).view(bsz, 1, 1, 1)
        eps = torch.randn_like(phi) * self.cfg.noise_scale

        z_t = phi_mask * (t * phi + (1.0 - t) * eps)
        denom = (1.0 - t).clamp_min(self.cfg.t_eps)
        v_target = phi_mask * (phi - z_t) / denom

        phi_pred = phi_mask * self.backbone(z_t, t.flatten(), cond_tokens=cond_tokens, adaln_embed=adaln_ctx)
        v_pred = (phi_pred - z_t) / denom

        sq_err = (v_pred - v_target) ** 2
        per_sample = sq_err.sum(dim=(1, 2, 3)) / phi_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return per_sample.mean()

    def forward(
        self,
        target_series: torch.Tensor,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
        static_inputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fold ``target_series`` ``(B, 288, 1)`` to 2D and compute flow-matching loss."""
        phi, phi_mask = self.embedder.ts_to_img(target_series, return_pad_mask=True)
        return self.forward_loss_2d(phi, phi_mask, streams, observed_masks, static_inputs)

    def _velocity(
        self,
        z: torch.Tensor,
        t_scalar: torch.Tensor,
        cond_tokens: Optional[torch.Tensor],
        adaln_ctx: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz = z.size(0)
        t_batch = t_scalar.expand(bsz)
        t_4d = t_scalar.view(1, 1, 1, 1)
        phi_pred = self.backbone(z, t_batch, cond_tokens=cond_tokens, adaln_embed=adaln_ctx)
        return (phi_pred - z) / (1.0 - t_4d).clamp_min(self.cfg.t_eps)

    @torch.no_grad()
    def generate_2d(
        self,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
        static_inputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Integrate the learned ODE over ``sampling_steps`` steps (Heun with final Euler)."""
        first_stream = next(iter(streams.values()))
        bsz = first_stream.size(0)
        device = first_stream.device

        cond_tokens, adaln_ctx = self.encode_conditions(streams, observed_masks, static_inputs)
        z = self.cfg.noise_scale * torch.randn(
            bsz, 1, self.cfg.img_size, self.cfg.img_size, device=device
        )
        timesteps = torch.linspace(0.0, 1.0, self.cfg.sampling_steps + 1, device=device)

        for i in range(self.cfg.sampling_steps - 1):
            t_cur = timesteps[i]
            t_nxt = timesteps[i + 1]
            dt = t_nxt - t_cur
            v1 = self._velocity(z, t_cur, cond_tokens, adaln_ctx)
            if self.cfg.sampling_method == "euler":
                z = z + dt * v1
            else:
                z_euler = z + dt * v1
                v2 = self._velocity(z_euler, t_nxt, cond_tokens, adaln_ctx)
                z = z + dt * 0.5 * (v1 + v2)

        t_last = timesteps[-2]
        t_end = timesteps[-1]
        v_last = self._velocity(z, t_last, cond_tokens, adaln_ctx)
        z = z + (t_end - t_last) * v_last
        return z

    @torch.no_grad()
    def generate_series(
        self,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
        static_inputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Generate 24-hour target traces unfolded back to ``(B, 288, 1)``."""
        z_img = self.generate_2d(streams, observed_masks, static_inputs)
        return self.embedder.img_to_ts(z_img)
