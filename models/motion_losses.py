"""Losses and diagnostics for latent Motion Basis training."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.motion_basis import same_time_identity_loss


def spatial_group_sparsity_loss(injected_residual: torch.Tensor) -> torch.Tensor:
    """Mean patch L2 norm / sqrt(D), on the already gain-scaled correction.

    B,V,T,N are spatial/observation groups; D is the feature dimension.
    vector_norm has a finite zero subgradient, unlike a bare sqrt(mean(x**2)).
    FP32 avoids overflow/underflow during mixed-precision training.
    """
    if injected_residual.ndim != 5 or any(size == 0 for size in injected_residual.shape):
        raise ValueError("Expected a nonempty injected residual with shape B,V,T,N,D.")
    return torch.linalg.vector_norm(injected_residual.float(), dim=-1).mean() / math.sqrt(
        injected_residual.shape[-1]
    )


def basis_orthogonality_loss(bases: torch.Tensor) -> torch.Tensor:
    """Return the mean squared off-diagonal cosine between scene bases.

    The calculation stays in FP32 because the basis vectors are normalized and
    the loss is used while the rest of the model may be running in BF16.
    """

    if bases.ndim != 3:
        raise ValueError(f"Expected bases with shape B,R,D, got {bases.shape}.")
    rank = bases.shape[1]
    if rank < 2:
        return bases.float().sum() * 0.0
    normalized = F.normalize(bases.float(), dim=-1, eps=1e-6)
    gram = torch.matmul(normalized, normalized.transpose(-2, -1))
    eye = torch.eye(rank, device=gram.device, dtype=gram.dtype)[None]
    off_diagonal = gram - eye
    return off_diagonal.square().sum() / (
        bases.shape[0] * rank * (rank - 1)
    )


def temporal_pairwise_rms(values: torch.Tensor, time_dim: int) -> torch.Tensor:
    """Measure RMS change across every unordered pair of target times."""

    if values.ndim < 2:
        raise ValueError(f"Temporal diagnostics require at least 2D input, got {values.shape}.")
    time_dim = time_dim % values.ndim
    if time_dim == 0:
        raise ValueError("time_dim cannot be the batch dimension.")
    values = values.detach().float().movedim(time_dim, 1)
    times = values.shape[1]
    if times < 2:
        return values.new_zeros(())
    pair_mask = torch.triu(
        torch.ones(times, times, device=values.device, dtype=torch.bool), diagonal=1
    )
    pair_differences = values[:, :, None] - values[:, None, :]
    return pair_differences[:, pair_mask].square().mean().sqrt()


def basis_effective_rank(bases: torch.Tensor) -> torch.Tensor:
    """Return entropy effective rank from CPU FP64 basis singular values."""

    output_device = bases.device
    normalized = F.normalize(
        bases.detach().to(device="cpu", dtype=torch.float64),
        dim=-1,
        eps=1e-12,
    )
    singular_values = torch.linalg.svdvals(normalized)
    eigenvalues = singular_values.square()
    probabilities = eigenvalues / eigenvalues.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    return entropy.exp().mean().to(device=output_device, dtype=torch.float32)


def _gaussian_window(
    channels: int,
    window_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    coordinate = torch.arange(window_size, device=device, dtype=torch.float32)
    coordinate = coordinate - window_size // 2
    kernel_1d = torch.exp(-(coordinate.square()) / (2.0 * 1.5**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.to(dtype=dtype).expand(channels, 1, -1, -1).contiguous()


def differentiable_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
) -> torch.Tensor:
    """Return mean SSIM for N,C,H,W tensors without detaching gradients."""

    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(
            f"SSIM expects matching N,C,H,W tensors, got {prediction.shape} and "
            f"{target.shape}."
        )
    channels = prediction.shape[1]
    window = _gaussian_window(
        channels, window_size, prediction.dtype, prediction.device
    )
    padding = window_size // 2
    mu_prediction = F.conv2d(
        prediction, window, padding=padding, groups=channels
    )
    mu_target = F.conv2d(target, window, padding=padding, groups=channels)
    mu_prediction_sq = mu_prediction.square()
    mu_target_sq = mu_target.square()
    mu_product = mu_prediction * mu_target
    sigma_prediction = (
        F.conv2d(prediction.square(), window, padding=padding, groups=channels)
        - mu_prediction_sq
    )
    sigma_target = (
        F.conv2d(target.square(), window, padding=padding, groups=channels)
        - mu_target_sq
    )
    sigma_cross = (
        F.conv2d(prediction * target, window, padding=padding, groups=channels)
        - mu_product
    )
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_product + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_prediction_sq + mu_target_sq + c1) * (
        sigma_prediction + sigma_target + c2
    )
    return (numerator / denominator.clamp_min(1e-8)).mean()


class MotionBasisLoss(nn.Module):
    """Full-grid image reconstruction with optional latent constraints."""

    def __init__(
        self,
        perceptual_module: nn.Module | None = None,
        mse_weight: float = 1.0,
        ssim_weight: float = 0.2,
        perceptual_weight: float = 0.1,
        identity_weight: float = 0.05,
        residual_weight: float = 1e-5,
        basis_ortho_weight: float = 0.0,
        perceptual_cameras_per_time: int = 2,
        spatial_sparsity_weight: float = 0.0,
    ):
        super().__init__()
        self.perceptual_module = perceptual_module
        self.mse_weight = float(mse_weight)
        self.ssim_weight = float(ssim_weight)
        self.perceptual_weight = float(perceptual_weight)
        self.identity_weight = float(identity_weight)
        self.residual_weight = float(residual_weight)
        self.basis_ortho_weight = float(basis_ortho_weight)
        self.spatial_sparsity_weight = float(spatial_sparsity_weight)
        if not math.isfinite(self.spatial_sparsity_weight) or self.spatial_sparsity_weight < 0:
            raise ValueError("spatial_sparsity_weight must be finite and nonnegative.")
        self.perceptual_cameras_per_time = int(perceptual_cameras_per_time)
        if self.perceptual_weight > 0.0 and perceptual_module is None:
            raise ValueError(
                "A frozen perceptual_module is required when perceptual_weight > 0."
            )
        if perceptual_module is not None:
            perceptual_module.eval()
            for parameter in perceptual_module.parameters():
                parameter.requires_grad_(False)

    @staticmethod
    def _flatten_images(images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 6:
            raise ValueError(f"Expected B,T,C,3,H,W images, got {images.shape}.")
        return images.reshape(-1, *images.shape[-3:])

    def _perceptual_selection(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        camera_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, times, cameras = prediction.shape[:3]
        count = min(self.perceptual_cameras_per_time, cameras)
        if camera_indices is None:
            camera_indices = torch.stack(
                [torch.randperm(cameras, device=prediction.device)[:count] for _ in range(times)]
            )
            camera_indices = camera_indices[None].expand(batch, -1, -1)
        if camera_indices.shape != (batch, times, count):
            raise ValueError(
                f"perceptual camera indices must be {(batch, times, count)}, "
                f"got {camera_indices.shape}."
            )
        gather_shape = (*camera_indices.shape, *prediction.shape[3:])
        gather_index = camera_indices[..., None, None, None].expand(gather_shape)
        prediction_subset = prediction.gather(2, gather_index)
        target_subset = target.gather(2, gather_index)
        return self._flatten_images(prediction_subset), self._flatten_images(target_subset)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        aux: dict[str, torch.Tensor],
        context_times: torch.Tensor,
        target_times: torch.Tensor,
        perceptual_camera_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}."
            )
        prediction_flat = self._flatten_images(prediction)
        target_flat = self._flatten_images(target)
        mse = F.mse_loss(prediction_flat.float(), target_flat.float())
        if self.ssim_weight > 0.0:
            ssim_loss = 1.0 - differentiable_ssim(
                prediction_flat.float(), target_flat.float()
            )
        else:
            with torch.no_grad():
                ssim_loss = 1.0 - differentiable_ssim(
                    prediction_flat.float(), target_flat.float()
                )

        perceptual = prediction.new_zeros((), dtype=torch.float32)
        if self.perceptual_weight > 0.0:
            perceptual_prediction, perceptual_target = self._perceptual_selection(
                prediction, target, perceptual_camera_indices
            )
            perceptual = self.perceptual_module(
                perceptual_prediction.float(), perceptual_target.float()
            ).mean()

        residual = aux["motion_residual"]
        if self.identity_weight > 0.0:
            identity = same_time_identity_loss(
                residual, context_times, target_times
            ).float()
        else:
            with torch.no_grad():
                identity = same_time_identity_loss(
                    residual, context_times, target_times
                ).float()
        residual_l2 = residual.float().square().mean()
        spatial_sparsity = spatial_group_sparsity_loss(residual)
        basis_ortho = basis_orthogonality_loss(aux["motion_bases"])
        total = (
            self.mse_weight * mse
            + self.ssim_weight * ssim_loss.float()
            + self.perceptual_weight * perceptual
            + self.identity_weight * identity
            + self.residual_weight * residual_l2
            + self.basis_ortho_weight * basis_ortho
            + self.spatial_sparsity_weight * spatial_sparsity
        )
        coefficients = aux["basis_coefficients"].detach().float()
        bases = aux["motion_bases"].detach().float()
        basis_cosine = torch.matmul(bases, bases.transpose(-2, -1))
        rank = basis_cosine.shape[-1]
        off_diagonal = basis_cosine - torch.eye(
            rank, device=basis_cosine.device, dtype=basis_cosine.dtype
        )[None]
        return {
            "loss": total,
            "loss_mse": mse.detach(),
            "loss_ssim": ssim_loss.detach().float(),
            "loss_perceptual": perceptual.detach(),
            "loss_identity": identity.detach(),
            "loss_residual_l2": residual_l2.detach(),
            "loss_residual_spatial_sparsity": spatial_sparsity.detach(),
            "loss_basis_ortho": basis_ortho.detach(),
            "psnr": (-10.0 * torch.log10(mse.detach().clamp_min(1e-10))),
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
        }
