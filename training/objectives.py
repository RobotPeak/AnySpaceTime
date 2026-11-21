"""Image and latent training objectives."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from models.motion_basis import same_time_identity_loss
from models.motion_losses import (
    basis_effective_rank,
    basis_orthogonality_loss,
    spatial_group_sparsity_loss,
)


def image_reconstruction_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    perceptual_module: torch.nn.Module | None,
    l2_weight: float,
    perceptual_weight: float,
) -> dict[str, torch.Tensor]:
    """Compute chunk-local image losses for B,C,3,H,W tensors."""

    if prediction.shape != target.shape or prediction.ndim != 5:
        raise ValueError(
            f"Expected matching B,C,3,H,W tensors, got {prediction.shape} and "
            f"{target.shape}."
        )
    prediction_flat = prediction.reshape(-1, *prediction.shape[-3:]).float()
    target_flat = target.reshape(-1, *target.shape[-3:]).float()
    l2 = F.mse_loss(prediction_flat, target_flat)
    perceptual = l2.new_zeros(())
    if perceptual_weight > 0.0:
        if perceptual_module is None:
            raise ValueError("perceptual_module is required for nonzero LPIPS weight.")
        perceptual = perceptual_module(prediction_flat, target_flat).mean()
    return {
        "loss": float(l2_weight) * l2 + float(perceptual_weight) * perceptual,
        "loss_l2": l2.detach(),
        "loss_perceptual": perceptual.detach(),
    }

def full_latent_metrics(aux, context_times, target_times):
    """Compute latent constraints exactly once for a complete target-time grid."""

    residual = aux["motion_residual"]
    spatial_sparsity = spatial_group_sparsity_loss(residual)
    spatial_metrics = {
        "loss_residual_spatial_sparsity": spatial_sparsity.detach(),
        "residual_patch_mean_to_rms": spatial_sparsity.detach()
        / residual.detach().float().square().mean().sqrt().clamp_min(1e-12),
    }
    coefficients = aux["basis_coefficients"].detach().float()
    bases = aux["motion_bases"]
    identity = same_time_identity_loss(
        residual, context_times, target_times
    ).float()
    residual_l2 = residual.float().square().mean()
    basis_ortho = basis_orthogonality_loss(bases)
    normalized_bases = F.normalize(bases.detach().float(), dim=-1, eps=1e-6)
    gram = torch.matmul(normalized_bases, normalized_bases.transpose(-2, -1))
    rank = gram.shape[-1]
    off_diagonal = gram - torch.eye(
        rank, device=gram.device, dtype=gram.dtype
    )[None]
    result = {
        "identity": identity,
        "residual_l2": residual_l2,
        "spatial_sparsity": spatial_sparsity,
        "basis_ortho": basis_ortho,
        "metrics": {
            **spatial_metrics,
            "loss_identity": identity.detach(),
            "loss_residual_l2": residual_l2.detach(),
            "loss_basis_ortho": basis_ortho.detach(),
            "residual_gain": aux["residual_gain"].detach().float(),
            "residual_rms": residual.detach().float().square().mean().sqrt(),
            "same_time_residual_rms": identity.detach().sqrt(),
            "coefficient_mean": coefficients.mean(),
            "coefficient_rms": coefficients.square().mean().sqrt(),
            "coefficient_std": coefficients.std(unbiased=False),
            "coefficient_abs_max": coefficients.abs().max(),
            "coefficient_positive_fraction": (coefficients > 0).float().mean(),
            "basis_offdiag_cosine_abs": off_diagonal.abs().sum()
            / max(rank * (rank - 1) * bases.shape[0], 1),
            "basis_effective_rank": basis_effective_rank(bases),
        },
    }
    return result

def latent_regularization_loss(latent, loss_cfg):
    """Apply each full-grid latent constraint once, independently of rendering chunks."""
    spatial_weight = float(loss_cfg.get("spatial_sparsity_weight", 0.0))
    if not math.isfinite(spatial_weight) or spatial_weight < 0:
        raise ValueError("spatial_sparsity_weight must be finite and nonnegative.")
    return (
        float(loss_cfg.identity_weight) * latent["identity"]
        + float(loss_cfg.residual_weight) * latent["residual_l2"]
        + float(loss_cfg.basis_ortho_weight) * latent["basis_ortho"]
        + spatial_weight * latent["spatial_sparsity"]
    )

def gather_target_states(dynamic_tokens, aux, target_state_positions):
    """Gather per-sample target states from a shared sorted state-time axis."""

    batch, views, _, patches, hidden = dynamic_tokens.shape
    targets = target_state_positions.shape[1]
    token_index = target_state_positions[:, None, :, None, None].expand(
        batch, views, targets, patches, hidden
    )
    target_dynamic_tokens = dynamic_tokens.gather(2, token_index)
    residual = aux["motion_residual"]
    residual_index = target_state_positions[:, None, :, None, None].expand(
        batch, views, targets, residual.shape[3], residual.shape[4]
    )
    target_aux = {
        "motion_residual": residual.gather(2, residual_index),
        "residual_gain": aux["residual_gain"],
    }
    coefficients = aux["basis_coefficients"]
    coefficient_index = target_state_positions[:, None, :, None, None].expand(
        batch, views, targets, coefficients.shape[3], coefficients.shape[4]
    )
    target_aux.update(basis_coefficients=coefficients.gather(2, coefficient_index),
                      motion_bases=aux["motion_bases"])
    return target_dynamic_tokens, target_aux
