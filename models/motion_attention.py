"""Attention and embedding primitives used by the Motion Basis branch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_orthogonal_queries(num_queries: int, dim: int, scale: float = 0.02) -> torch.Tensor:
    if num_queries > dim:
        raise ValueError(
            f"Orthogonal query initialization requires num_queries <= dim, got "
            f"{num_queries} > {dim}."
        )
    queries = torch.empty(num_queries, dim)
    nn.init.orthogonal_(queries)
    return queries * scale


class FourierTimeEmbedding(nn.Module):
    """Continuous Fourier embedding for normalized absolute or delta times."""

    def __init__(self, dim: int, max_frequency: float = 64.0):
        super().__init__()
        if dim < 2:
            raise ValueError(f"Time embedding dim must be at least 2, got {dim}.")
        self.dim = int(dim)
        half_dim = dim // 2
        frequencies = torch.logspace(
            0.0,
            math.log10(float(max_frequency)),
            steps=half_dim,
            dtype=torch.float32,
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        angles = times.float().unsqueeze(-1) * self.frequencies
        angles = angles * (2.0 * math.pi)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding.to(dtype=times.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SDPAAttention(nn.Module):
    """Multi-head attention backed by scaled_dot_product_attention."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if memory is None:
            memory = query
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(memory))
        v = self._split_heads(self.v_proj(memory))
        if attn_bias is not None:
            attn_bias = attn_bias.to(device=q.device, dtype=q.dtype)
        hidden = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        hidden = hidden.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
        return self.out_proj(hidden)


class AssignmentAttention(nn.Module):
    """Explicit attention that also returns mean-head slot-to-patch assignments."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(memory))
        v = self._split_heads(self.v_proj(memory))

        # Slot extractors have only 24/8 queries, so explicit FP32 logits are
        # affordable and provide the exact geometry assignment required here.
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        weights_fp32 = torch.softmax(logits, dim=-1)
        weights = weights_fp32.to(dtype=v.dtype)
        dropped_weights = F.dropout(
            weights,
            p=self.dropout,
            training=self.training,
        )
        hidden = torch.matmul(dropped_weights, v)
        hidden = hidden.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
        assignment = weights_fp32.mean(dim=1).to(dtype=query.dtype)
        return self.out_proj(hidden), assignment


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = SDPAAttention(dim, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_mult, dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = query + self.attention(
            self.query_norm(query),
            self.memory_norm(memory),
            attn_bias=attn_bias,
        )
        return query + self.ffn(self.ffn_norm(query))


class AssignmentCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = AssignmentAttention(dim, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_mult, dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, assignment = self.attention(
            self.query_norm(query),
            self.memory_norm(memory),
        )
        query = query + attended
        query = query + self.ffn(self.ffn_norm(query))
        return query, assignment


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attention = SDPAAttention(dim, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_mult, dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized = self.attn_norm(tokens)
        tokens = tokens + self.attention(normalized)
        return tokens + self.ffn(self.ffn_norm(tokens))


class StaticWarpAttention(nn.Module):
    """Soft-warp context static tokens to target patches via one correspondence field.

    ``weights[i, j] = softmax(Q_i · K_j / sqrt(D))`` is interpreted as "target
    patch i is the continuation of context patch j", so ``weights @ memory``
    transports appearance across the fixed patch grid instead of fading it
    in/out in place.  This is the correspondence prior that lets a Lagrangian
    displacement be expressed on an Eulerian patch grid without any explicit
    flow supervision.

    A single full-dim QK field (rather than multi-head) is deliberate: a patch
    has one source it continues from, and it keeps the [T*N, N] attention
    matrix materialized in the model dtype instead of an FP32 per-head tensor
    (full-patch N=1369 makes the per-head version prohibitively large).
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        del num_heads  # single shared field; kept for call-site compatibility
        self.dim = int(dim)
        self.scale = self.dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self, query: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """query: [B, T*N, D] target patches; memory: [B, N, D] context static tokens."""
        q = self.q_proj(query)
        k = self.k_proj(memory)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = torch.softmax(logits, dim=-1)
        warped = torch.matmul(weights, memory)
        return warped, weights
