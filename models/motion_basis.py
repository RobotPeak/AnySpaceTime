"""Latent Motion Basis branch for sparse space-time novel-view synthesis.

This is the production dynamic model. Deprecated SLERP, retrieval, flow,
transport, and slot-memory variants are intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.full_patch_correspondence import (
    FullPatchCoefficientDecoder,
    FullPatchCorrespondenceEncoder,
)
from models.motion_attention import CrossAttentionBlock


@dataclass(frozen=True)
class MotionBasisConfig:
    selected_layers: tuple[int, ...] = (12, 16, 24)
    vggt_feature_dim: int = 2048
    hidden_dim: int = 768
    static_dim: int = 768
    num_heads: int = 12
    rank: int = 16
    num_correspondence_layers: int = 3
    full_patch_decoder_layers: int = 2
    ffn_mult: int = 2
    dropout: float = 0.0
    residual_gain_init: float = 0.1
    max_time_frequency: float = 64.0
    gradient_checkpointing: bool = False
    detach_static_tokens: bool = True

    # Architecture metadata retained for checkpoint compatibility.
    synthesis_method: str = "motion_basis"
    motion_memory_type: str = "full_patch"

    def validate(self) -> None:
        if not self.selected_layers:
            raise ValueError("selected_layers cannot be empty.")
        if self.rank < 1:
            raise ValueError("rank must be positive.")
        if self.num_correspondence_layers < 1:
            raise ValueError("num_correspondence_layers must be positive.")
        if self.full_patch_decoder_layers < 1:
            raise ValueError("full_patch_decoder_layers must be positive.")
        if self.synthesis_method != "motion_basis":
            raise ValueError("The model supports only motion_basis synthesis.")
        if self.motion_memory_type != "full_patch":
            raise ValueError("The production model supports only full_patch memory.")


class SceneMotionBasisExtractor(nn.Module):
    """Predict a scene-shared, normalized basis dictionary."""

    def __init__(
        self,
        hidden_dim: int = 768,
        static_dim: int = 768,
        rank: int = 16,
        num_heads: int = 12,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.static_dim = int(static_dim)
        self.rank = int(rank)
        self.basis_queries = nn.Parameter(
            torch.empty(rank, hidden_dim).normal_(std=0.02)
        )
        self.basis_attention = CrossAttentionBlock(
            hidden_dim,
            num_heads,
            ffn_mult=ffn_mult,
            dropout=dropout,
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, static_dim),
        )

    def forward(self, motion_memory_flat: torch.Tensor) -> torch.Tensor:
        batch = motion_memory_flat.shape[0]
        queries = self.basis_queries.unsqueeze(0).expand(batch, -1, -1)
        raw = self.output_projection(
            self.basis_attention(queries, motion_memory_flat)
        )
        return F.normalize(raw.float(), dim=-1, eps=1e-6).to(raw.dtype)


class MotionBasisCoefficientHead(nn.Module):
    """Predict signed local coefficients for the scene-level bases."""

    def __init__(self, hidden_dim: int, rank: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank),
        )
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, token_features: torch.Tensor) -> torch.Tensor:
        return self.head(token_features)


class MotionBasisBranch(nn.Module):
    """Full-patch correspondence with Motion Basis residual synthesis."""

    def __init__(self, config: MotionBasisConfig | None = None) -> None:
        super().__init__()
        self.config = config or MotionBasisConfig()
        self.config.validate()
        cfg = self.config

        # Attribute names intentionally match existing Motion Basis checkpoints.
        self.correspondence_encoder = FullPatchCorrespondenceEncoder(
            selected_layers=cfg.selected_layers,
            input_dim=cfg.vggt_feature_dim,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            num_blocks=cfg.num_correspondence_layers,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            gradient_checkpointing=cfg.gradient_checkpointing,
            max_time_frequency=cfg.max_time_frequency,
        )
        self.basis_extractor = SceneMotionBasisExtractor(
            hidden_dim=cfg.hidden_dim,
            static_dim=cfg.static_dim,
            rank=cfg.rank,
            num_heads=cfg.num_heads,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
        )
        self.coefficient_decoder = FullPatchCoefficientDecoder(
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.full_patch_decoder_layers,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            max_time_frequency=cfg.max_time_frequency,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        self.motion_basis_head = MotionBasisCoefficientHead(cfg.hidden_dim, cfg.rank)
        self.residual_gain = nn.Parameter(
            torch.tensor(float(cfg.residual_gain_init), dtype=torch.float32)
        )

    @staticmethod
    def normalized_grid_positions(
        batch: int,
        views: int,
        grid_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
        y = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / grid_h
        x = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / grid_w
        yy, xx = torch.meshgrid(y * 2.0 - 1.0, x * 2.0 - 1.0, indexing="ij")
        positions = torch.stack([xx, yy], dim=-1).reshape(
            1, 1, grid_h * grid_w, 2
        )
        return positions.expand(batch, views, -1, -1).to(dtype=dtype)

    def encode_context(
        self,
        layer_features,
        context_patch_rays: torch.Tensor,
        context_times: torch.Tensor,
        context_grid_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        cache = self.correspondence_encoder(
            layer_features=layer_features,
            context_patch_rays=context_patch_rays,
            context_times=context_times,
            context_grid_hw=context_grid_hw,
        )
        cache["motion_bases"] = self.basis_extractor(
            cache["motion_memory_flat"]
        )
        return cache

    def decode_target(
        self,
        context_cache: dict[str, torch.Tensor],
        static_tokens: torch.Tensor,
        static_patch_rays: torch.Tensor,
        target_times: torch.Tensor,
        static_grid_positions: torch.Tensor | None = None,
        static_grid_hw: tuple[int, int] | None = None,
        return_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, views, spatial_tokens, static_dim = static_tokens.shape
        if static_grid_positions is None:
            if static_grid_hw is None:
                raise ValueError("Provide static_grid_positions or static_grid_hw.")
            static_grid_positions = self.normalized_grid_positions(
                batch,
                views,
                static_grid_hw,
                static_tokens.device,
                static_tokens.dtype,
            )

        token_features = self.coefficient_decoder(
            motion_memory=context_cache["motion_memory"],
            static_tokens=static_tokens,
            context_times=context_cache["context_times"],
            target_times=target_times,
            spatial_rays=static_patch_rays,
            spatial_positions=static_grid_positions,
            return_source_query=False,
        )
        coefficients = self.motion_basis_head(token_features)
        motion_residual = torch.einsum(
            "bvtnr,brd->bvtnd", coefficients, context_cache["motion_bases"]
        )
        target_count = target_times.shape[1]
        static_expanded = static_tokens[:, :, None].expand(
            batch, views, target_count, spatial_tokens, static_dim
        )
        dynamic_tokens = static_expanded + self.residual_gain.to(
            dtype=motion_residual.dtype
        ) * motion_residual
        renderer_tokens = dynamic_tokens.permute(0, 2, 1, 3, 4).reshape(
            batch * target_count, views * spatial_tokens, static_dim
        )
        aux = {
            "motion_residual": dynamic_tokens - static_expanded,
            "residual_gain": self.residual_gain,
            "renderer_tokens": renderer_tokens,
            "alpha_mean": motion_residual.new_zeros((), dtype=torch.float32),
        }
        aux.update(motion_bases=context_cache["motion_bases"], basis_coefficients=coefficients)
        if return_diagnostics:
            aux.update(
                {
                    "token_correction_features": token_features,
                    "uses_source_patch_features": torch.tensor(
                        True, device=token_features.device
                    ),
                }
            )
        return dynamic_tokens, aux

    def forward(
        self,
        static_tokens: torch.Tensor,
        layer_features,
        context_patch_rays: torch.Tensor,
        static_patch_rays: torch.Tensor,
        context_times: torch.Tensor,
        target_times: torch.Tensor,
        context_grid_hw: tuple[int, int],
        static_grid_positions: torch.Tensor | None = None,
        static_grid_hw: tuple[int, int] | None = None,
        return_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cache = self.encode_context(
            layer_features,
            context_patch_rays,
            context_times,
            context_grid_hw,
        )
        return self.decode_target(
            cache,
            static_tokens,
            static_patch_rays,
            target_times,
            static_grid_positions,
            static_grid_hw,
            return_diagnostics,
        )


def same_time_identity_loss(
    motion_residual: torch.Tensor,
    context_times: torch.Tensor,
    target_times: torch.Tensor,
    tolerance: float = 1e-6,
) -> torch.Tensor:
    """Penalize residuals for source/target observations at the same time."""
    if motion_residual.ndim != 5:
        raise ValueError(
            "motion_residual must have shape B,V,T,N,D, got "
            f"{motion_residual.shape}."
        )
    batch, views, targets = motion_residual.shape[:3]
    if context_times.shape != (batch, views):
        raise ValueError(
            f"context_times must have shape {(batch, views)}, got {context_times.shape}."
        )
    if target_times.shape != (batch, targets):
        raise ValueError(
            f"target_times must have shape {(batch, targets)}, got {target_times.shape}."
        )
    same_time = (
        target_times[:, None, :] - context_times[:, :, None]
    ).abs() <= tolerance
    if not bool(same_time.any()):
        return motion_residual.sum() * 0.0
    per_pair = motion_residual.float().square().mean(dim=(-1, -2))
    weight = same_time.to(dtype=per_pair.dtype)
    return (per_pair * weight).sum() / weight.sum().clamp_min(1.0)
