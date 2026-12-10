"""Stage II multimodal temporal query pooling and dual-route static encoders."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mosaic.stage1_mae import IrregularTimeSeriesAE


class MultiModalTemporalEncoder(nn.Module):
    """Pool frozen Stage I autoencoders into fixed-count tokens per temporal modality.

    Supports any native sequence length ``T_m`` (for example ``T_m = 288`` 5-minute steps
    on AI-READI and MIMIC-III, or ``T_m = 24`` hourly readings on MIMIC-IV) and three
    ablation modes:
      - ``cross_attn``: ``n_queries`` trainable query vectors cross-attend over frozen
        Stage I hidden states ``H^(m)`` -> ``(B, M * n_queries, dim_out)``.
      - ``mean_tokens``: adaptive average pooling along time -> ``(B, M * n_queries, dim_out)``.
      - ``adaln``: global time-and-modality average -> ``(B, dim_out)`` vector for AdaLN.
    """

    def __init__(
        self,
        modalities: Sequence[str] = ("hr", "rr", "spo2"),
        n_queries: int = 4,
        dim_in: int = 128,
        dim_out: int = 128,
        missing_ratio_threshold: float = 1.0,
        nhead_cross: int = 4,
        ae_input_dim: int = 1,
        ae_d_model: int = 128,
        ae_nhead: int = 4,
        ae_num_layers: int = 3,
        ae_max_len: int = 512,
        ckpt_paths: Optional[Mapping[str, str | Path]] = None,
        strict_load: bool = True,
        ts_cond_mode: str = "cross_attn",
    ) -> None:
        super().__init__()
        if len(modalities) == 0:
            raise ValueError("modalities cannot be empty.")
        if n_queries <= 0:
            raise ValueError(f"n_queries must be positive, got {n_queries}")
        if ts_cond_mode not in ("cross_attn", "mean_tokens", "adaln"):
            raise ValueError(f"Unknown ts_cond_mode: {ts_cond_mode!r}")

        self.modalities = tuple(modalities)
        self.n_queries = int(n_queries)
        self.dim_in = int(dim_in)
        self.dim_out = int(dim_out)
        self.missing_ratio_threshold = float(missing_ratio_threshold)
        self.ts_cond_mode = ts_cond_mode

        self.encoders = nn.ModuleDict(
            {
                m: IrregularTimeSeriesAE(
                    input_dim=ae_input_dim,
                    d_model=ae_d_model,
                    nhead=ae_nhead,
                    num_layers=ae_num_layers,
                    max_len=ae_max_len,
                )
                for m in self.modalities
            }
        )

        if ckpt_paths is not None:
            self.load_stage1_checkpoints(ckpt_paths, strict=strict_load)
        self.freeze_stage1()

        self.token_proj = nn.Identity() if ae_d_model == dim_in else nn.Linear(ae_d_model, dim_in)
        self.out_proj = nn.Identity() if dim_in == dim_out else nn.Linear(dim_in, dim_out)

        if ts_cond_mode == "cross_attn":
            self.query_banks = nn.ParameterDict(
                {m: nn.Parameter(torch.randn(1, n_queries, dim_in) * 0.02) for m in self.modalities}
            )
            self.cross_attns = nn.ModuleDict(
                {
                    m: nn.MultiheadAttention(embed_dim=dim_in, num_heads=nhead_cross, batch_first=True)
                    for m in self.modalities
                }
            )

        self.missing_fallback_tokens = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, n_queries, dim_out) * 0.02) for m in self.modalities}
        )

    def load_stage1_checkpoints(
        self,
        ckpt_paths: Mapping[str, str | Path],
        strict: bool = True,
    ) -> None:
        for m in self.modalities:
            if m not in ckpt_paths:
                raise ValueError(f"Missing Stage I checkpoint path for modality {m!r}")
            path = Path(ckpt_paths[m])
            raw = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(raw, dict) and "model_state_dict" in raw:
                state = raw["model_state_dict"]
            elif isinstance(raw, dict) and "state_dict" in raw:
                state = raw["state_dict"]
            else:
                state = raw
            self.encoders[m].load_state_dict(state, strict=strict)

    def freeze_stage1(self) -> None:
        for ae in self.encoders.values():
            ae.eval()
            for p in ae.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "MultiModalTemporalEncoder":
        super().train(mode)
        for ae in self.encoders.values():
            ae.eval()
        return self

    def _is_wholly_missing(self, observed_mask: torch.Tensor) -> torch.Tensor:
        if observed_mask.ndim == 2:
            obs_frac = observed_mask.float().mean(dim=1)
        else:
            obs_frac = observed_mask.float().mean(dim=(1, 2))
        missing_ratio = 1.0 - obs_frac
        return (obs_frac <= 0.0) | (missing_ratio >= self.missing_ratio_threshold)

    def forward(
        self,
        streams: Mapping[str, torch.Tensor],
        observed_masks: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        latent_seq: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for m in self.modalities:
                latent_seq[m] = self.encoders[m].encode(streams[m], observed_masks[m])

        if self.ts_cond_mode == "adaln":
            vecs = []
            for m in self.modalities:
                h = self.token_proj(latent_seq[m])
                pooled = self.out_proj(h.mean(dim=1))
                absent = self._is_wholly_missing(observed_masks[m])
                if absent.any():
                    fallback_vec = self.missing_fallback_tokens[m].mean(dim=1).expand(pooled.size(0), -1)
                    pooled = torch.where(absent.view(-1, 1), fallback_vec, pooled)
                vecs.append(pooled)
            return torch.stack(vecs, dim=0).mean(dim=0)

        pooled_groups = []
        for m in self.modalities:
            h = self.token_proj(latent_seq[m])
            if self.ts_cond_mode == "cross_attn":
                q = self.query_banks[m].expand(h.size(0), -1, -1)
                pooled, _ = self.cross_attns[m](query=q, key=h, value=h, need_weights=False)
            else:
                pooled = F.adaptive_avg_pool1d(h.transpose(1, 2), self.n_queries).transpose(1, 2)
            pooled = self.out_proj(pooled)

            absent = self._is_wholly_missing(observed_masks[m])
            if absent.any():
                fallback = self.missing_fallback_tokens[m].expand(h.size(0), -1, -1)
                pooled = torch.where(absent.view(-1, 1, 1), fallback, pooled)
            pooled_groups.append(pooled)

        return torch.cat(pooled_groups, dim=1)


class MimicStaticEncoder(nn.Module):
    """Encode MIMIC 27-d static clinical vector + 27-d mask into 1 token and 1 AdaLN vector."""

    def __init__(self, static_dim: int = 27, hidden_size: int = 128) -> None:
        super().__init__()
        self.static_dim = int(static_dim)
        self.num_tokens = 1
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.static_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(
        self,
        static_values: torch.Tensor,
        static_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        joined = torch.cat([static_values.float(), static_mask.float()], dim=1)
        vec = self.mlp(joined)
        return vec.unsqueeze(1), vec


class AIReadiStaticEncoder(nn.Module):
    """Encode AI-READI 18 static clinical fields (6 numeric, 6 binary, 6 medication) + masks."""

    def __init__(
        self,
        num_numeric: int = 6,
        num_binary: int = 6,
        medication_vocab_sizes: Sequence[int] = (8, 8, 8, 8, 7, 8),
        hidden_size: int = 128,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_tokens = 2
        self.numeric_mlp = nn.Sequential(
            nn.Linear(2 * num_numeric, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.binary_embeddings = nn.ModuleList([nn.Embedding(3, hidden_size) for _ in range(num_binary)])
        self.medication_embeddings = nn.ModuleList(
            [nn.Embedding(int(v) + 1, hidden_size) for v in medication_vocab_sizes]
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cat_encoder = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.cat_pool = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(
        self,
        numeric_values: torch.Tensor,
        numeric_mask: torch.Tensor,
        binary_values: torch.Tensor,
        binary_mask: torch.Tensor,
        medication_codes: torch.Tensor,
        medication_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_in = torch.cat([numeric_values.float(), numeric_mask.float()], dim=1)
        num_tok = self.numeric_mlp(num_in)

        bin_vals = binary_values.long().clamp(0, 1)
        bin_ids = torch.where(binary_mask <= 0.0, torch.full_like(bin_vals, 2), bin_vals)
        bin_toks = torch.stack([emb(bin_ids[:, i]) for i, emb in enumerate(self.binary_embeddings)], dim=1)

        med_codes = medication_codes.long()
        med_toks = []
        for i, emb in enumerate(self.medication_embeddings):
            missing_id = emb.num_embeddings - 1
            valid_id = med_codes[:, i].clamp(0, missing_id - 1)
            ids = torch.where(medication_mask[:, i] > 0.0, valid_id, torch.full_like(valid_id, missing_id))
            med_toks.append(emb(ids))
        med_toks_t = torch.stack(med_toks, dim=1)

        cat_seq = torch.cat([bin_toks, med_toks_t], dim=1)
        cat_tok = self.cat_pool(self.cat_encoder(cat_seq).mean(dim=1))

        tokens = torch.stack([num_tok, cat_tok], dim=1)
        context = tokens.mean(dim=1)
        return tokens, context
