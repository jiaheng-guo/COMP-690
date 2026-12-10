"""Stage I per-modality missingness-aware Transformer masked autoencoder."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding over a regular length-L sequence grid."""

    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class IrregularTimeSeriesAE(nn.Module):
    """Per-modality Transformer masked autoencoder for gappy clinical time series.

    Both natural dataset dropouts (``observed_mask == 0``) and extra training hold-outs
    (``extra_mask == 1``) are replaced by one shared learnable ``[missing]`` vector
    before adding fixed sinusoidal positional encodings.
    """

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.special_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, input_dim)

    def encode(
        self,
        x: torch.Tensor,
        observed_mask: torch.Tensor,
        extra_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return latent sequence ``H`` of shape ``(B, L, d_model)``."""
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if observed_mask.ndim == 2:
            observed_mask = observed_mask.unsqueeze(-1)
        if x.shape != observed_mask.shape:
            raise ValueError(
                f"x and observed_mask must match in shape, got {tuple(x.shape)} vs {tuple(observed_mask.shape)}"
            )

        x = x.float()
        observed_mask = observed_mask.float()
        if extra_mask is None:
            extra_mask = torch.zeros_like(observed_mask)
        else:
            if extra_mask.ndim == 2:
                extra_mask = extra_mask.unsqueeze(-1)
            extra_mask = extra_mask.float()

        naturally_missing = ~(observed_mask > 0.0).any(dim=-1)
        newly_masked = (extra_mask > 0.0).any(dim=-1)
        use_missing_token = naturally_missing | newly_masked

        h = self.input_proj(x)
        missing_vec = self.special_token.expand(h.size(0), h.size(1), -1)
        h = torch.where(use_missing_token.unsqueeze(-1), missing_vec, h)
        h = self.pos_enc(h)
        return self.encoder(h)

    def forward(
        self,
        x: torch.Tensor,
        observed_mask: torch.Tensor,
        extra_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reconstruct ``x`` at every timestamp with output shape ``(B, L, C)``."""
        h = self.encode(x, observed_mask, extra_mask=extra_mask)
        return self.decoder(h)


def sample_extra_holdout_mask(
    observed_mask: torch.Tensor,
    mask_ratio: float = 0.30,
) -> torch.Tensor:
    """Sample extra hold-out mask ``M`` strictly from genuinely observed steps ``O``."""
    if not (0.0 <= mask_ratio < 1.0):
        raise ValueError(f"mask_ratio must lie in [0, 1), got {mask_ratio}")
    obs = observed_mask > 0.0
    if mask_ratio == 0.0:
        return torch.zeros_like(observed_mask, dtype=torch.float32)

    step_obs = obs.any(dim=-1) if obs.ndim == 3 else obs
    rand = torch.rand(step_obs.shape, device=observed_mask.device)
    holdout_steps = step_obs & (rand < mask_ratio)

    # Guarantee at least one held-out observed point per non-empty series for stable loss.
    for b in range(step_obs.size(0)):
        if step_obs[b].any() and not holdout_steps[b].any():
            valid_idx = torch.nonzero(step_obs[b], as_tuple=False).squeeze(-1)
            chosen = valid_idx[torch.randint(0, valid_idx.numel(), (1,), device=observed_mask.device)]
            holdout_steps[b, chosen] = True

    if observed_mask.ndim == 3:
        return (holdout_steps.unsqueeze(-1) & obs).float()
    return holdout_steps.float()


def masked_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    extra_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE strictly on extra held-out observed points ``M`` (ignoring natural gaps)."""
    if target.ndim == 2:
        target = target.unsqueeze(-1)
    if observed_mask.ndim == 2:
        observed_mask = observed_mask.unsqueeze(-1)
    if extra_mask.ndim == 2:
        extra_mask = extra_mask.unsqueeze(-1)

    eval_mask = ((observed_mask > 0.0) & (extra_mask > 0.0)).float()
    denom = eval_mask.sum().clamp_min(1.0)
    sq_err = (pred - target.float()) ** 2
    return (sq_err * eval_mask).sum() / denom
