"""Shared architecture construction for training and inference."""
from models.motion_basis import MotionBasisBranch, MotionBasisConfig
from training.checkpoint_migration import enable_progressive_expansion


def build_motion_basis(cfg, device):
    """Build the production Motion Basis branch from an experiment config."""
    synthesis_method = str(cfg.model.get("synthesis_method", "motion_basis"))
    memory_type = str(cfg.model.get("motion_memory_type", "full_patch"))
    if synthesis_method != "motion_basis":
        raise ValueError(
            f"Only synthesis_method=motion_basis is supported, got {synthesis_method!r}."
        )
    if memory_type != "full_patch":
        raise ValueError(
            f"train_motion_basis only accepts motion_memory_type=full_patch, got {memory_type!r}."
        )
    config = MotionBasisConfig(
        synthesis_method=synthesis_method,
        selected_layers=tuple(cfg.model.selected_layers),
        hidden_dim=int(cfg.model.hidden_dim),
        static_dim=768,
        num_heads=12,
        rank=int(cfg.model.rank),
        num_correspondence_layers=int(cfg.model.correspondence_layers),
        full_patch_decoder_layers=int(cfg.model.get("full_patch_decoder_layers", 2)),
        residual_gain_init=float(cfg.model.residual_gain_init),
        gradient_checkpointing=bool(cfg.model.gradient_checkpointing),
        max_time_frequency=float(cfg.model.get("max_time_frequency", 64.0)),
    )
    motion_branch = MotionBasisBranch(config)
    progressive_cfg = cfg.training.get("progressive_expansion", {})
    if bool(progressive_cfg.get("enabled", False)):
        enable_progressive_expansion(
            motion_branch,
            source_layers=int(progressive_cfg.get("source_layers", 3)),
        )
    return motion_branch.to(device).train()

