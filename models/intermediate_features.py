"""Fusion layers for selected VGGT intermediate patch features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn


class MultiLayerFeatureFusion(nn.Module):
    """Project selected VGGT layers and fuse them into the motion hidden space."""

    def __init__(
        self,
        selected_layers: Sequence[int] = (12, 16, 24),
        input_dim: int = 2048,
        hidden_dim: int = 768,
    ) -> None:
        super().__init__()
        if not selected_layers:
            raise ValueError("selected_layers must contain at least one VGGT layer.")
        self.selected_layers = tuple(int(layer) for layer in selected_layers)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.projections = nn.ModuleDict(
            {
                str(layer): nn.Sequential(
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, hidden_dim),
                )
                for layer in self.selected_layers
            }
        )
        fused_dim = hidden_dim * len(self.selected_layers)
        self.fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def _get_layer(
        self,
        layer_features: Mapping[int | str, torch.Tensor] | Sequence[torch.Tensor],
        layer: int,
        index: int,
    ) -> torch.Tensor:
        if isinstance(layer_features, Mapping):
            if layer in layer_features:
                return layer_features[layer]
            if str(layer) in layer_features:
                return layer_features[str(layer)]
            raise KeyError(
                f"Missing VGGT layer {layer}; got keys {tuple(layer_features.keys())}."
            )
        if len(layer_features) != len(self.selected_layers):
            raise ValueError(
                f"Expected {len(self.selected_layers)} layer tensors, "
                f"got {len(layer_features)}."
            )
        return layer_features[index]

    def forward(
        self,
        layer_features: Mapping[int | str, torch.Tensor] | Sequence[torch.Tensor],
    ) -> torch.Tensor:
        projected = []
        reference_shape = None
        for index, layer in enumerate(self.selected_layers):
            features = self._get_layer(layer_features, layer, index)
            if features.ndim != 4:
                raise ValueError(
                    f"VGGT layer {layer} must have shape B,V,P,C, got {features.shape}."
                )
            if features.shape[-1] != self.input_dim:
                raise ValueError(
                    f"VGGT layer {layer} has C={features.shape[-1]}, "
                    f"expected {self.input_dim}."
                )
            if reference_shape is None:
                reference_shape = features.shape[:-1]
            elif features.shape[:-1] != reference_shape:
                raise ValueError(
                    "All selected VGGT layers must share B,V,P; got "
                    f"{reference_shape} and {features.shape[:-1]}."
                )
            projected.append(self.projections[str(layer)](features))
        return self.fusion(torch.cat(projected, dim=-1))
