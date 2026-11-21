"""Full-patch motion encoder and target decoder without slot compression."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models.motion_attention import (
    CrossAttentionBlock,
    FourierTimeEmbedding,
    SelfAttentionBlock,
)
from models.intermediate_features import MultiLayerFeatureFusion

class FullPatchCorrespondenceEncoder(nn.Module):
    """Preserve all patch tokens while exchanging frame-local and global information."""

    def __init__(
        self,
        selected_layers: Sequence[int] = (12, 16, 24),
        input_dim: int = 2048,
        hidden_dim: int = 768,
        num_heads: int = 12,
        num_blocks: int = 3,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        gradient_checkpointing: bool = False,
        max_time_frequency: float = 64.0,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError("Full-patch correspondence needs at least one block.")
        self.hidden_dim = int(hidden_dim)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.feature_fusion = MultiLayerFeatureFusion(
            selected_layers=selected_layers,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )
        self.time_embedding = FourierTimeEmbedding(
            hidden_dim, max_frequency=max_time_frequency
        )
        self.patch_ray_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.patch_time_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.patch_input_norm = nn.LayerNorm(hidden_dim)
        self.frame_blocks = nn.ModuleList(
            SelfAttentionBlock(
                hidden_dim,
                num_heads,
                ffn_mult=ffn_mult,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        )
        self.global_blocks = nn.ModuleList(
            SelfAttentionBlock(
                hidden_dim,
                num_heads,
                ffn_mult=ffn_mult,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        )

    def _checkpoint(self, function, *inputs):
        if self.gradient_checkpointing and self.training:
            return checkpoint(function, *inputs, use_reentrant=False)
        return function(*inputs)

    @staticmethod
    def _run_block(block: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
        return block(tokens)

    def forward(
        self,
        layer_features: Mapping[int | str, torch.Tensor] | Sequence[torch.Tensor],
        context_patch_rays: torch.Tensor,
        context_times: torch.Tensor,
        context_grid_hw: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        del context_grid_hw
        fused_features = self.feature_fusion(layer_features)
        expected_shape = (*fused_features.shape[:-1], 6)
        if context_patch_rays.shape != expected_shape:
            raise ValueError(
                f"context_patch_rays must have shape {expected_shape}, got "
                f"{context_patch_rays.shape}."
            )
        if context_times.shape != fused_features.shape[:2]:
            raise ValueError(
                f"context_times must have shape {fused_features.shape[:2]}, got "
                f"{context_times.shape}."
            )
        if fused_features.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden D={self.hidden_dim}, got {fused_features.shape[-1]}."
            )

        model_dtype = fused_features.dtype
        context_patch_rays = context_patch_rays.to(
            device=fused_features.device, dtype=model_dtype
        )
        time_embedding = self.time_embedding(context_times).to(dtype=model_dtype)
        geometry_features = self.patch_input_norm(
            fused_features
            + self.patch_ray_mlp(context_patch_rays)
            + self.patch_time_projection(time_embedding)[:, :, None, :]
        )

        batch, views, patches, hidden_dim = geometry_features.shape
        tokens = geometry_features.reshape(batch * views, patches, hidden_dim)
        for frame_block, global_block in zip(self.frame_blocks, self.global_blocks):
            tokens = self._checkpoint(self._run_block, frame_block, tokens)
            global_tokens = (
                tokens.reshape(batch, views, patches, hidden_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch, views * patches, hidden_dim)
            )
            global_tokens = self._checkpoint(
                self._run_block, global_block, global_tokens
            )
            tokens = (
                global_tokens.reshape(batch, views, patches, hidden_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch * views, patches, hidden_dim)
            )

        motion_memory = tokens.reshape(batch, views, patches, hidden_dim)
        motion_memory_flat = (
            motion_memory.permute(0, 2, 1, 3)
            .reshape(batch, views * patches, hidden_dim)
            .contiguous()
        )
        return {
            "fused_patch_features": fused_features,
            "geometry_patch_features": geometry_features,
            "context_time_embedding": time_embedding,
            "motion_memory": motion_memory,
            "motion_memory_flat": motion_memory_flat,
            "context_times": context_times,
        }


class FullPatchCoefficientDecoder(nn.Module):
    """Decode all target states with same-view full-patch cross-attention."""

    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        max_time_frequency: float = 64.0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("Full-patch decoder needs at least one layer.")
        self.hidden_dim = int(hidden_dim)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.time_embedding = FourierTimeEmbedding(
            hidden_dim, max_frequency=max_time_frequency
        )
        self.target_time_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.delta_time_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.spatial_ray_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.spatial_position_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            CrossAttentionBlock(
                hidden_dim,
                num_heads,
                ffn_mult=ffn_mult,
                dropout=dropout,
            )
            for _ in range(num_layers)
        )

    def _checkpoint(self, function, *inputs):
        if self.gradient_checkpointing and self.training:
            return checkpoint(function, *inputs, use_reentrant=False)
        return function(*inputs)

    @staticmethod
    def _run_layer(
        layer: nn.Module, query: torch.Tensor, memory: torch.Tensor
    ) -> torch.Tensor:
        return layer(query, memory)

    def forward(
        self,
        motion_memory: torch.Tensor,
        static_tokens: torch.Tensor,
        context_times: torch.Tensor,
        target_times: torch.Tensor,
        spatial_rays: torch.Tensor,
        spatial_positions: torch.Tensor,
        return_source_query: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if motion_memory.ndim != 4:
            raise ValueError(
                f"motion_memory must have shape B,V,N,D, got {motion_memory.shape}."
            )
        batch, views, patches, hidden_dim = motion_memory.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(
                f"Expected motion D={self.hidden_dim}, got {hidden_dim}."
            )
        if static_tokens.shape != motion_memory.shape:
            raise ValueError(
                "static_tokens and motion_memory must share B,V,N,D shapes; got "
                f"{static_tokens.shape} and {motion_memory.shape}."
            )
        if context_times.shape != (batch, views):
            raise ValueError(
                f"context_times must have shape {(batch, views)}, got "
                f"{context_times.shape}."
            )
        if target_times.ndim != 2 or target_times.shape[0] != batch:
            raise ValueError(f"target_times must have shape B,T, got {target_times.shape}.")
        if spatial_rays.shape != (batch, views, patches, 6):
            raise ValueError(
                f"spatial_rays must have shape {(batch, views, patches, 6)}, got "
                f"{spatial_rays.shape}."
            )
        if spatial_positions.shape != (batch, views, patches, 2):
            raise ValueError(
                f"spatial_positions must have shape {(batch, views, patches, 2)}, got "
                f"{spatial_positions.shape}."
            )

        model_dtype = motion_memory.dtype
        spatial_rays = spatial_rays.to(device=motion_memory.device, dtype=model_dtype)
        spatial_positions = spatial_positions.to(
            device=motion_memory.device, dtype=model_dtype
        )
        target_embedding = self.target_time_projection(
            self.time_embedding(target_times).to(dtype=model_dtype)
        )[:, None, :, None, :]
        source_target_delta = target_times[:, None, :] - context_times[:, :, None]
        delta_embedding = self.delta_time_projection(
            self.time_embedding(source_target_delta).to(dtype=model_dtype)
        )[:, :, :, None, :]

        source_query = (
            motion_memory[:, :, None, :, :]
            + static_tokens[:, :, None, :, :]
            + self.spatial_ray_mlp(spatial_rays)[:, :, None, :, :]
            + self.spatial_position_mlp(spatial_positions)[:, :, None, :, :]
            + target_embedding
            + delta_embedding
        )
        source_query = self.query_norm(source_query)
        query = source_query.reshape(
            batch * views, target_times.shape[1] * patches, hidden_dim
        )
        # Pre-attention target query, reused as the warp query so the soft-warp
        # field shares the exact conditioning of the coefficient decoder.
        warp_query = query
        memory = motion_memory.reshape(batch * views, patches, hidden_dim)
        for layer in self.layers:
            query = self._checkpoint(self._run_layer, layer, query, memory)
        output = query.reshape(
            batch,
            views,
            target_times.shape[1],
            patches,
            hidden_dim,
        )
        if return_source_query:
            return output, warp_query
        return output
