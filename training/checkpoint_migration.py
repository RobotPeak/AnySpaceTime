"""Function-preserving expansion of full-patch correspondence depth."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.full_patch_correspondence import FullPatchCorrespondenceEncoder
from models.motion_basis import MotionBasisBranch


class ProgressiveCorrespondenceEncoder(FullPatchCorrespondenceEncoder):
    """Gate newly appended frame/global pairs from an exact identity start."""

    def __init__(self, *args, source_layers: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.source_layers = int(source_layers)
        if not 1 <= self.source_layers <= len(self.frame_blocks):
            raise ValueError(
                f"source_layers must lie in [1, {len(self.frame_blocks)}], "
                f"got {self.source_layers}."
            )
        self.progressive_pair_gates = nn.Parameter(
            torch.zeros(len(self.frame_blocks) - self.source_layers)
        )

    def forward(
        self,
        layer_features,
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
                f"context_times must have shape {fused_features.shape[:2]}, "
                f"got {context_times.shape}."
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
        for index, (frame_block, global_block) in enumerate(
            zip(self.frame_blocks, self.global_blocks)
        ):
            pair_input = tokens
            candidate = self._checkpoint(self._run_block, frame_block, tokens)
            candidate = (
                candidate.reshape(batch, views, patches, hidden_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch, views * patches, hidden_dim)
            )
            candidate = self._checkpoint(self._run_block, global_block, candidate)
            candidate = (
                candidate.reshape(batch, views, patches, hidden_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch * views, patches, hidden_dim)
            )
            if index < self.source_layers:
                tokens = candidate
            else:
                gate = self.progressive_pair_gates[index - self.source_layers].to(
                    dtype=candidate.dtype
                )
                tokens = pair_input + gate * (candidate - pair_input)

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


def enable_progressive_expansion(
    motion_branch: MotionBasisBranch, source_layers: int
) -> None:
    """Replace the production encoder with its function-preserving variant."""
    cfg = motion_branch.config
    motion_branch.correspondence_encoder = ProgressiveCorrespondenceEncoder(
        selected_layers=cfg.selected_layers,
        input_dim=cfg.vggt_feature_dim,
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_blocks=cfg.num_correspondence_layers,
        ffn_mult=cfg.ffn_mult,
        dropout=cfg.dropout,
        gradient_checkpointing=cfg.gradient_checkpointing,
        max_time_frequency=cfg.max_time_frequency,
        source_layers=source_layers,
    )


def correspondence_block_index(parameter_name: str) -> int | None:
    for prefix in (
        "correspondence_encoder.frame_blocks.",
        "correspondence_encoder.global_blocks.",
    ):
        if parameter_name.startswith(prefix):
            index = parameter_name[len(prefix) :].split(".", 1)[0]
            return int(index) if index.isdigit() else None
    return None


def checkpoint_correspondence_layers(
    state_dict: dict[str, torch.Tensor],
) -> int:
    indices = {
        index
        for name in state_dict
        if (index := correspondence_block_index(name)) is not None
    }
    if not indices:
        raise ValueError("Checkpoint has no full-patch correspondence blocks.")
    expected = set(range(max(indices) + 1))
    if indices != expected:
        raise ValueError(
            f"Checkpoint correspondence indices are not contiguous: {sorted(indices)}"
        )
    return len(indices)


@torch.no_grad()
def _initialize_appended_layers(
    motion_branch: MotionBasisBranch, old_layers: int
) -> set[str]:
    encoder = motion_branch.correspondence_encoder
    names: set[str] = set()
    for stack_name in ("frame_blocks", "global_blocks"):
        blocks = getattr(encoder, stack_name)
        for index in range(old_layers, len(blocks)):
            blocks[index].load_state_dict(blocks[old_layers - 1].state_dict())
            prefix = f"correspondence_encoder.{stack_name}.{index}."
            names.update(
                name
                for name, _ in motion_branch.named_parameters()
                if name.startswith(prefix)
            )
    gate_name = "correspondence_encoder.progressive_pair_gates"
    if gate_name in dict(motion_branch.named_parameters()):
        encoder.progressive_pair_gates.zero_()
        names.add(gate_name)
    return names


def load_progressively_expanded_motion_basis(
    motion_branch: MotionBasisBranch,
    state_dict: dict[str, torch.Tensor],
) -> tuple[int, set[str]]:
    """Load a shallower checkpoint and initialize only appended block pairs."""
    old_layers = checkpoint_correspondence_layers(state_dict)
    new_layers = int(motion_branch.config.num_correspondence_layers)
    if new_layers < old_layers:
        raise ValueError(
            f"Cannot progressively shrink correspondence {old_layers} -> {new_layers}."
        )
    if new_layers == old_layers:
        motion_branch.load_state_dict(state_dict, strict=True)
        return old_layers, set()

    incompatible = motion_branch.load_state_dict(state_dict, strict=False)
    expected_missing = {
        name
        for name, _ in motion_branch.named_parameters()
        if (
            (
                correspondence_block_index(name) is not None
                and correspondence_block_index(name) >= old_layers
            )
            or name == "correspondence_encoder.progressive_pair_gates"
        )
    }
    if incompatible.unexpected_keys:
        raise ValueError(
            f"Unexpected checkpoint keys: {sorted(incompatible.unexpected_keys)}"
        )
    if set(incompatible.missing_keys) != expected_missing:
        raise ValueError(
            "Progressive load mismatch: missing keys are not exactly the "
            "appended correspondence parameters."
        )
    initialized = _initialize_appended_layers(motion_branch, old_layers)
    if initialized != expected_missing:
        raise RuntimeError("Progressive initialization parameter set changed.")
    return old_layers, expected_missing
