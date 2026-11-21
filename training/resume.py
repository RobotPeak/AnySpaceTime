"""Restore optimizer progress without changing stage-initialization semantics."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral


def restore_training_state(checkpoint, optimizer, scheduler, cfg) -> int:
    """Restore a compatible stage and return its completed optimizer steps.

    The caller constructs the optimizer and scheduler for the original stage
    configuration and loads model weights separately. An explicit
    ``lr_schedule_steps`` allows extending the run while preserving the
    original schedule and its terminal learning rate.
    ``continuation_min_lr`` explicitly appends a cosine decay after that
    schedule completes, without resetting optimizer moments.
    Initializing a new stage from model weights does not use this helper.
    """
    for key in ("optimizer", "scheduler"):
        if key not in checkpoint or checkpoint[key] is None:
            raise ValueError(f"Cannot resume: checkpoint is missing {key} state.")

    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, Mapping) or not isinstance(
        saved_config.get("training"), Mapping
    ):
        raise ValueError("Cannot resume: checkpoint is missing its training config.")
    saved_training = saved_config["training"]
    current_training = cfg.training
    for key in ("lr", "min_lr", "warmup_steps"):
        if key not in saved_training or key not in current_training:
            raise ValueError(f"Cannot resume: missing training.{key} in stage config.")
        if saved_training[key] != current_training[key]:
            raise ValueError(
                f"Cannot resume: training.{key} changed from "
                f"{saved_training[key]!r} to {current_training[key]!r}; "
                "resume requires the original learning-rate schedule."
            )

    saved_total = int(saved_training["steps"])
    current_total = int(current_training.steps)
    saved_schedule = int(saved_training.get("lr_schedule_steps", saved_total))
    current_schedule = int(current_training.get("lr_schedule_steps", current_total))
    if current_total < saved_total or current_schedule != saved_schedule:
        raise ValueError(
            f"Cannot resume: training.steps changed or lr_schedule_steps is incompatible "
            f"(run {saved_total}->{current_total}, schedule {saved_schedule}->{current_schedule}); "
            "extensions must explicitly preserve the original lr_schedule_steps."
        )

    if "stage_step" in checkpoint:
        completed = checkpoint["stage_step"]
    elif saved_training.get("init_checkpoint"):
        raise ValueError(
            "Cannot resume this legacy stage-2 checkpoint without stage_step: "
            "its global step does not identify progress within the stage."
        )
    else:
        # Legacy first-stage checkpoints have no pre-existing global offset.
        completed = checkpoint.get("step")
    if isinstance(completed, bool) or not isinstance(completed, Integral):
        raise ValueError("Cannot resume: checkpoint stage_step must be an integer.")
    completed = int(completed)
    total = int(current_training.steps)
    if not 0 <= completed < total:
        raise ValueError(
            f"Cannot resume: stage_step={completed} must satisfy "
            f"0 <= stage_step < training.steps={total}."
        )

    continuation_floor = current_training.get("continuation_min_lr")
    saved_floor = saved_training.get("continuation_min_lr")
    if saved_floor is not None:
        if continuation_floor != saved_floor or current_total != saved_total:
            raise ValueError("Cannot resume: an existing continuation LR decay must retain its floor and end step.")
    elif continuation_floor is not None and completed < saved_schedule:
        raise ValueError("Cannot resume: continuation LR decay may only start after the original schedule completes.")

    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return completed
