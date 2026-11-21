"""Shared model, distributed, logging, and checkpoint utilities."""

from __future__ import annotations

import csv
import math
import os
import random
from datetime import timedelta
import tempfile
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf

from models.encoder_decoder import EncDec_VitB8
from models.motion_losses import temporal_pairwise_rms
from utils.checkpoint import load_checkpoint


class LPIPSPerceptualLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = lpips.LPIPS(net="vgg").eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.model(prediction * 2.0 - 1.0, target * 2.0 - 1.0).flatten()


def setup_distributed(timeout_seconds: int = 600) -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(seconds=timeout_seconds))
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_static_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    checkpoint_cfg = OmegaConf.create(
        {"checkpoint_path": checkpoint_path, "distributed": False}
    )
    model = EncDec_VitB8(
        freeze_vggt=True,
        pretrained_vggt=False,
        pretrained_patch_embed=False,
        attention_to_features_type="bidirectional_cross_attention",
    ).to(device)
    load_checkpoint(checkpoint_cfg, model, None, None, test_only=True, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.reconstructor.eval()
    model.renderer.train()
    return model


def configure_encoder_finetune(model: nn.Module, last_blocks: int) -> list[nn.Parameter]:
    """Train the final paired VGGT frame/global blocks after loading the base."""
    aggregator = model.reconstructor.vggt.aggregator
    depth = len(aggregator.frame_blocks)
    if depth != len(aggregator.global_blocks) or not 0 <= last_blocks <= depth:
        raise ValueError(f"encoder last_blocks must lie in [0, {depth}].")
    if last_blocks == 0:
        model.reconstructor.freeze_vggt = True
        model.reconstructor.eval()
        return []
    for stack in (aggregator.frame_blocks, aggregator.global_blocks):
        for block in stack[-last_blocks:]:
            block.requires_grad_(True)
    model.reconstructor.freeze_vggt = False
    model.reconstructor.train()
    return [p for p in model.reconstructor.parameters() if p.requires_grad]


def encoder_finetune_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Store only the trainable encoder weights; the frozen base is external."""
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.reconstructor.named_parameters()
        if parameter.requires_grad
    }


def load_encoder_finetune_state_dict(
    model: nn.Module, checkpoint: dict, *, required: bool
) -> None:
    expected = {
        name: parameter
        for name, parameter in model.reconstructor.named_parameters()
        if parameter.requires_grad
    }
    stored = checkpoint.get("encoder_finetune")
    if stored is None:
        if required:
            raise ValueError("Checkpoint is missing encoder_finetune weights.")
        return
    if set(stored) != set(expected):
        raise ValueError(
            "Encoder finetune state mismatch: "
            f"missing={sorted(set(expected) - set(stored))}, "
            f"unexpected={sorted(set(stored) - set(expected))}"
        )
    with torch.no_grad():
        for name, parameter in expected.items():
            parameter.copy_(stored[name].to(device=parameter.device, dtype=parameter.dtype))


def scale_patch_intrinsics(
    intrinsics: torch.Tensor,
    image_hw: tuple[int, int],
    grid_hw: tuple[int, int],
) -> torch.Tensor:
    result = intrinsics.clone()
    result[..., 0] *= float(grid_hw[1]) / float(image_hw[1])
    result[..., 2] *= float(grid_hw[1]) / float(image_hw[1])
    result[..., 1] *= float(grid_hw[0]) / float(image_hw[0])
    result[..., 3] *= float(grid_hw[0]) / float(image_hw[0])
    return result


def build_scheduler(optimizer, cfg):
    warmup = int(cfg.training.warmup_steps)
    total = int(cfg.training.get("lr_schedule_steps", cfg.training.steps))
    min_factor = float(cfg.training.min_lr) / float(cfg.training.lr)
    continuation_min_lr = cfg.training.get("continuation_min_lr")
    continuation_factor = None
    if continuation_min_lr is not None:
        if int(cfg.training.steps) <= total or not 0 < float(continuation_min_lr) <= float(cfg.training.min_lr):
            raise ValueError("continuation_min_lr requires an extended run and 0 < floor <= min_lr")
        continuation_factor = float(continuation_min_lr) / float(cfg.training.lr)

    def lr_factor(step: int) -> float:
        if continuation_factor is not None and step >= total:
            progress = min(float(step - total) / (int(cfg.training.steps) - total), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return continuation_factor + (min_factor - continuation_factor) * cosine
        if step < warmup:
            return max(float(step + 1) / max(warmup, 1), 1e-3)
        progress = float(step - warmup) / max(total - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def allreduce_gradients(parameters: list[nn.Parameter], world_size: int) -> None:
    if world_size == 1:
        return
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(world_size)


def reduce_metrics(
    metrics: dict[str, torch.Tensor], world_size: int
) -> dict[str, float]:
    result = {}
    for key, value in metrics.items():
        scalar = value.detach().float()
        if scalar.numel() != 1:
            continue
        if world_size > 1:
            dist.all_reduce(scalar, op=dist.ReduceOp.SUM)
            scalar.div_(world_size)
        result[key] = float(scalar.cpu())
    return result


def render_one_state(
    renderer: nn.Module,
    dynamic_state: torch.Tensor,
    target_rays: torch.Tensor,
) -> torch.Tensor:
    batch, views, tokens, hidden = dynamic_state.shape
    cameras = target_rays.shape[1]
    rec_tokens = dynamic_state.reshape(batch, 1, views * tokens, hidden)
    rec_tokens = rec_tokens.expand(batch, cameras, views * tokens, hidden)
    rec_tokens = rec_tokens.reshape(batch * cameras, views * tokens, hidden)
    return renderer(rec_tokens, target_rays)


def motion_grad_norm(parameters: list[nn.Parameter]) -> torch.Tensor:
    values = [
        parameter.grad.detach().float().square().sum()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not values:
        return parameters[0].new_zeros(())
    return torch.stack(values).sum().sqrt()


def temporal_diagnostics(
    dynamic_tokens: torch.Tensor,
    aux: dict[str, torch.Tensor],
    prediction: torch.Tensor | None = None,
    target: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    diagnostics = {
        "residual_temporal_rms": temporal_pairwise_rms(
            aux["motion_residual"], time_dim=2
        ),
        "dynamic_token_temporal_rms": temporal_pairwise_rms(
            dynamic_tokens, time_dim=2
        ),
    }
    diagnostics["coefficient_temporal_rms"] = temporal_pairwise_rms(aux["basis_coefficients"], time_dim=2)
    if (prediction is None) != (target is None):
        raise ValueError("prediction and target must both be provided or both omitted.")
    if prediction is not None:
        prediction_rms = temporal_pairwise_rms(prediction, time_dim=1)
        target_rms = temporal_pairwise_rms(target, time_dim=1)
        diagnostics.update(
            {
                "prediction_temporal_rms": prediction_rms,
                "target_temporal_rms": target_rms,
                "prediction_target_temporal_ratio": prediction_rms
                / target_rms.clamp_min(1e-12),
            }
        )
    return diagnostics


def save_checkpoint(
    path: Path,
    motion_branch: nn.Module,
    optimizer,
    scheduler,
    step: int,
    cfg,
    renderer_lora: nn.Module | None = None,
    stage_step: int | None = None,
    encoder_model: nn.Module | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "motion_branch": motion_branch.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if stage_step is not None:
        checkpoint["stage_step"] = int(stage_step)
    if renderer_lora is not None:
        from models.lora import lora_state_dict

        checkpoint["renderer_lora"] = lora_state_dict(renderer_lora)
    if encoder_model is not None:
        checkpoint["encoder_finetune"] = encoder_finetune_state_dict(encoder_model)
    # Keep the previous checkpoint readable if serialization or replacement
    # fails. A temporary file in the same directory permits atomic replacement.
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def append_metrics(path: Path, step: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"step": step, **metrics}
    write_header = not path.exists() or path.stat().st_size == 0
    fields = list(row)
    if not write_header:
        with path.open(newline="", encoding="utf-8") as handle:
            previous_fields = next(csv.reader(handle))
        fields = previous_fields + [key for key in row if key not in previous_fields]
        if fields != previous_fields:
            # A resumed older run may gain new source/mode diagnostics. Expand
            # its header without shifting the meaning of existing CSV cells.
            descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".csv.tmp")
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                with path.open(newline="", encoding="utf-8") as source, temporary.open(
                    "w", newline="", encoding="utf-8"
                ) as target:
                    writer = csv.DictWriter(target, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(csv.DictReader(source))
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
