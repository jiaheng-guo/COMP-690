"""2D patch-2 DiT/SiT Transformer backbone with 2D RoPE, SwiGLU, RMSNorm, and AdaLN."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_reshaped = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x_reshaped.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).reshape_as(x)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(var + self.eps)
        return (self.weight * normed).to(dtype)


class VisionRotaryEmbedding2D(nn.Module):
    """2D rotary position embedding with identity padding for prepended context tokens."""

    def __init__(
        self,
        dim: int,
        grid_size: int,
        num_context_tokens: int = 0,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        t = torch.arange(grid_size, dtype=torch.float32)
        angles = torch.einsum("i,j->ij", t, freqs)
        angles = angles.repeat_interleave(2, dim=-1)  # (G, dim)

        angles_h = angles[:, None, :].expand(grid_size, grid_size, -1)
        angles_w = angles[None, :, :].expand(grid_size, grid_size, -1)
        angles_2d = torch.cat([angles_h, angles_w], dim=-1).reshape(grid_size * grid_size, -1)

        cos_img = angles_2d.cos()
        sin_img = angles_2d.sin()

        if num_context_tokens > 0:
            d_rot = cos_img.size(-1)
            cos_pad = torch.ones(num_context_tokens, d_rot, dtype=cos_img.dtype)
            sin_pad = torch.zeros(num_context_tokens, d_rot, dtype=sin_img.dtype)
            cos_all = torch.cat([cos_pad, cos_img], dim=0)
            sin_all = torch.cat([sin_pad, sin_img], dim=0)
        else:
            cos_all = cos_img
            sin_all = sin_img

        self.register_buffer("freqs_cos", cos_all)
        self.register_buffer("freqs_sin", sin_all)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.freqs_cos + rotate_half(x) * self.freqs_sin


def build_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    mesh_w, mesh_h = np.meshgrid(grid_w, grid_h)

    def _encode_1d(pos: np.ndarray, dim: int) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
        omega = 1.0 / (10000.0**omega)
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb_w = _encode_1d(mesh_w, embed_dim // 2)
    emb_h = _encode_1d(mesh_h, embed_dim // 2)
    return np.concatenate([emb_w, emb_h], axis=1).astype(np.float32)


class BottleneckPatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 18,
        patch_size: int = 2,
        in_chans: int = 1,
        bottleneck_dim: int = 64,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.proj1 = nn.Conv2d(in_chans, bottleneck_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(bottleneck_dim, embed_dim, kernel_size=1, stride=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        inner = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * inner)
        self.w3 = nn.Linear(inner, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(x1) * x2))


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, rope: VisionRotaryEmbedding2D) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = rope(self.q_norm(q))
        k = rope(self.k_norm(k))
        drop_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class JiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = RoPEAttention(hidden_size, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio), drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope: VisionRotaryEmbedding2D) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class JiTBackbone(nn.Module):
    """Patch-2 2D Vision Transformer for clean-signal prediction on an 18x18 delay grid.

    Outcome labels are excluded from generation: ``null_embed`` provides a fixed
    unconditional bias vector added to the timestep and static AdaLN embeddings so
    no downstream diagnosis or mortality label ever enters training or inference.
    """

    def __init__(
        self,
        input_size: int = 18,
        patch_size: int = 2,
        in_channels: int = 1,
        hidden_size: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.1,
        proj_drop: float = 0.1,
        bottleneck_dim: int = 64,
        in_context_len: int = 13,
        in_context_start: int = 0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.null_embed = nn.Parameter(torch.zeros(1, hidden_size))
        self.x_embedder = BottleneckPatchEmbed(
            img_size=input_size,
            patch_size=patch_size,
            in_chans=in_channels,
            bottleneck_dim=bottleneck_dim,
            embed_dim=hidden_size,
        )

        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        if in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, in_context_len, hidden_size))

        half_head_dim = hidden_size // num_heads // 2
        grid_size = input_size // patch_size
        self.rope_patch = VisionRotaryEmbedding2D(half_head_dim, grid_size, num_context_tokens=0)
        self.rope_ctx = VisionRotaryEmbedding2D(half_head_dim, grid_size, num_context_tokens=in_context_len)

        self.blocks = nn.ModuleList(
            [
                JiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_drop=attn_drop if (depth // 4 <= i < depth * 3 // 4) else 0.0,
                    proj_drop=proj_drop if (depth // 4 <= i < depth * 3 // 4) else 0.0,
                )
                for i in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        pos = build_2d_sincos_pos_embed(self.hidden_size, self.x_embedder.grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos).unsqueeze(0))
        if self.in_context_len > 0:
            nn.init.normal_(self.in_context_posemb, std=0.02)
        nn.init.normal_(self.null_embed, std=0.02)

        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view(w1.size(0), -1))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view(w2.size(0), -1))
        nn.init.constant_(self.x_embedder.proj2.bias, 0.0)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0.0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0.0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0.0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0.0)
        nn.init.constant_(self.final_layer.linear.weight, 0.0)
        nn.init.constant_(self.final_layer.linear.bias, 0.0)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        c = self.out_channels
        g = self.x_embedder.grid_size
        x = tokens.reshape(tokens.size(0), g, g, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(tokens.size(0), c, g * p, g * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: Optional[torch.Tensor] = None,
        adaln_embed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c = self.t_embedder(t) + self.null_embed.expand(x.size(0), -1)
        if adaln_embed is not None:
            c = c + adaln_embed

        h = self.x_embedder(x) + self.pos_embed
        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                if cond_tokens is None:
                    raise ValueError("cond_tokens required when in_context_len > 0")
                ctx = cond_tokens + self.in_context_posemb
                h = torch.cat([ctx, h], dim=1)
            rope = self.rope_patch if i < self.in_context_start else self.rope_ctx
            h = block(h, c, rope=rope)

        if self.in_context_len > 0:
            h = h[:, self.in_context_len :]
        h = self.final_layer(h, c)
        return self._unpatchify(h)
