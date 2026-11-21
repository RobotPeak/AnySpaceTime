"""Minimal LoRA adapters for fine-tuning the frozen image renderer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive.")
        if alpha <= 0.0:
            raise ValueError("LoRA alpha must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA dropout must lie in [0, 1).")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.lora_a = nn.Linear(
            base.in_features,
            self.rank,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.lora_b = nn.Linear(
            self.rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        update = self.lora_b(self.lora_a(self.dropout(inputs)))
        return base_output + update * self.scaling


def inject_lora_linear(
    module: nn.Module,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
) -> list[str]:
    """Replace every descendant Linear with LoRALinear and return module names."""

    replaced: list[str] = []

    def recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear):
                setattr(
                    parent,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced.append(full_name)
            else:
                recurse(child, full_name)

    recurse(module, "")
    if not replaced:
        raise ValueError("No Linear modules were found for LoRA injection.")
    return replaced


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [
        parameter
        for name, parameter in module.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    ]


def lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in module.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    }


def load_lora_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> None:
    parameters = dict(module.named_parameters())
    expected = {
        name
        for name in parameters
        if ".lora_a." in name or ".lora_b." in name
    }
    received = set(state_dict)
    if received != expected:
        missing = sorted(expected - received)
        unexpected = sorted(received - expected)
        raise ValueError(
            f"LoRA state mismatch; missing={missing}, unexpected={unexpected}"
        )
    with torch.no_grad():
        for name, value in state_dict.items():
            parameters[name].copy_(
                value.to(
                    device=parameters[name].device,
                    dtype=parameters[name].dtype,
                )
            )


def configure_renderer_lora(
    renderer: nn.Module,
    config,
    checkpoint: dict | None = None,
) -> tuple[list[nn.Parameter], list[str]]:
    """Inject renderer LoRA from config and optionally restore adapter weights."""

    lora_config = config.model.get("renderer_lora", None)
    enabled = lora_config is not None and bool(lora_config.get("enabled", False))
    if not enabled:
        if checkpoint is not None and "renderer_lora" in checkpoint:
            raise ValueError(
                "Checkpoint contains renderer_lora weights but config disables LoRA."
            )
        return [], []
    replaced = inject_lora_linear(
        renderer,
        rank=int(lora_config.get("rank", 8)),
        alpha=float(lora_config.get("alpha", lora_config.get("rank", 8))),
        dropout=float(lora_config.get("dropout", 0.0)),
    )
    parameters = lora_parameters(renderer)
    if checkpoint is not None:
        if "renderer_lora" not in checkpoint:
            raise ValueError("LoRA-enabled checkpoint is missing renderer_lora weights.")
        load_lora_state_dict(renderer, checkpoint["renderer_lora"])
    return parameters, replaced
