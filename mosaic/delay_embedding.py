"""Invertible 1D-to-2D delay embedding for 24-hour physiological series."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def min_max_scale_series(
    values: np.ndarray,
    observed_mask: np.ndarray,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, float, float]:
    """Scale observed points of a 1D series into [-1, 1] and zero out missing slots."""
    obs = observed_mask.astype(bool)
    if not np.any(obs):
        return np.zeros_like(values, dtype=np.float32), 0.0, 1.0
    v_obs = values[obs].astype(np.float32)
    vmin = float(v_obs.min())
    vmax = float(v_obs.max())
    span = max(vmax - vmin, eps)
    scaled = np.zeros_like(values, dtype=np.float32)
    scaled[obs] = 2.0 * (v_obs - vmin) / span - 1.0
    return scaled, vmin, vmax


class DelayEmbedder:
    """Fold a length-T time series into a square (E, E) image with a binary valid mask.

    For T = 288 (24 hours at 5-minute spacing) with delay = 18 and embedding = 18,
    consecutive 18-step (90-minute) segments occupy the first 16 columns (16 * 18 = 288)
    and the remaining 2 columns are zero-padded and tracked by ``pad_mask``.
    """

    def __init__(self, seq_len: int = 288, delay: int = 18, embedding: int = 18) -> None:
        if seq_len <= 0 or delay <= 0 or embedding <= 0:
            raise ValueError("seq_len, delay, and embedding must all be positive.")
        self.seq_len = int(seq_len)
        self.delay = int(delay)
        self.embedding = int(embedding)

    def ts_to_img(
        self,
        signal: torch.Tensor,
        pad: bool = True,
        pad_value: float = 0.0,
        return_pad_mask: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Map ``signal`` of shape ``(B, T, C)`` or ``(B, T)`` to ``(B, C, E, E)``."""
        if signal.ndim == 2:
            signal = signal.unsqueeze(-1)
        if signal.ndim != 3:
            raise ValueError(f"Expected signal shape (B, T, C), got {tuple(signal.shape)}")

        batch, length, channels = signal.shape
        if length != self.seq_len:
            raise ValueError(f"Expected sequence length {self.seq_len}, got {length}")

        grid = torch.full(
            (batch, channels, self.embedding, self.embedding),
            fill_value=pad_value,
            dtype=signal.dtype,
            device=signal.device,
        )
        pad_mask = torch.zeros_like(grid)

        col = 0
        while col * self.delay + self.embedding <= length and col < self.embedding:
            start = col * self.delay
            end = start + self.embedding
            grid[:, :, :, col] = signal[:, start:end, :].permute(0, 2, 1)
            pad_mask[:, :, :, col] = 1.0
            col += 1

        if col < self.embedding and col * self.delay < length:
            start = col * self.delay
            rem = length - start
            grid[:, :, :rem, col] = signal[:, start:, :].permute(0, 2, 1)
            pad_mask[:, :, :rem, col] = 1.0
            col += 1

        if not pad:
            grid = grid[:, :, :, :col]
            pad_mask = pad_mask[:, :, :, :col]

        if return_pad_mask:
            return grid, pad_mask
        return grid

    def img_to_ts(self, img: torch.Tensor) -> torch.Tensor:
        """Invert ``ts_to_img`` from ``(B, C, E, W)`` back to ``(B, T, C)``."""
        if img.ndim != 4:
            raise ValueError(f"Expected image shape (B, C, H, W), got {tuple(img.shape)}")
        batch, channels, rows, cols = img.shape
        if rows != self.embedding:
            raise ValueError(f"Expected row count {self.embedding}, got {rows}")

        out = torch.zeros(
            (batch, channels, self.seq_len),
            dtype=img.dtype,
            device=img.device,
        )
        col = 0
        while col * self.delay + self.embedding <= self.seq_len and col < cols:
            start = col * self.delay
            end = start + self.embedding
            out[:, :, start:end] = img[:, :, :, col]
            col += 1

        if col < cols and col * self.delay < self.seq_len:
            start = col * self.delay
            rem = self.seq_len - start
            out[:, :, start:] = img[:, :, :rem, col]

        return out.permute(0, 2, 1)
