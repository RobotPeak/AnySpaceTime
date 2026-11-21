"""Camera normalization and training batch preparation."""
from __future__ import annotations
import hashlib
import torch
from data import camera_utils, normalization
from training.runtime import scale_patch_intrinsics


def static_snapshot_batch(batch: dict[str, object]) -> dict[str, object]:
    """Freeze one synchronized snapshot into a synthetic static scene.

    Camera geometry and virtual query times stay valid; only RGB content is
    held constant. Each context RGB is selected by its actual camera ID.
    """
    targets = batch["target_images"]
    if targets.ndim != 6 or batch["target_c2w"].ndim != 4:
        raise ValueError("Static snapshots require fixed-camera B,T,V,C,H,W supervision.")
    matches = batch["context_camera_indices"][:, :, None] == batch["target_camera_indices"][:, None, :]
    if not bool((matches.sum(-1) == 1).all()):
        raise ValueError("Each context camera must map to one supervised camera.")
    positions = matches.long().argmax(-1)
    batch_indices = torch.arange(targets.shape[0])[:, None]
    for context_key, target_key in (("context_c2w", "target_c2w"),
                                    ("context_intrinsics", "target_intrinsics")):
        if not torch.allclose(batch[context_key], batch[target_key][batch_indices, positions], atol=1e-5, rtol=1e-5):
            raise ValueError("Static snapshot cameras must have consistent fixed poses and intrinsics.")
    snapshot = targets[:, targets.shape[1] // 2]
    result = dict(batch)
    result["context_images"] = snapshot[batch_indices, positions]
    result["target_images"] = snapshot[:, None].expand_as(targets)
    return result

def is_static_snapshot_step(seed: int, step: int, probability: float) -> bool:
    """Use one deterministic task per optimizer step across workers and ranks."""
    if not 0 <= probability <= 1:
        raise ValueError("static_snapshot_probability must lie in [0,1].")
    draw = int.from_bytes(hashlib.sha256(f"static_snapshot:{seed}:{step}".encode()).digest()[:8], "big") / 2**64
    return draw < probability

def prepare_batch(batch: dict[str, object], cfg, device: torch.device) -> dict[str, object]:
    """Normalize each scene independently and construct rays for a collated batch."""

    batch_size = batch["context_images"].shape[0]
    context_tokens = []
    context_patch_rays = []
    target_rays = []
    context_grid_hw = (37, 37)
    for index in range(batch_size):
        context_c2w = batch["context_c2w"][index].float()
        target_c2w = batch["target_c2w"][index].float()
        context_intrinsics = batch["context_intrinsics"][index].float()
        target_intrinsics = batch["target_intrinsics"][index].float()
        num_target_times = int(batch["target_images"][index].shape[0])
        # Moving-camera datasets resolve a pose per (time, camera) and carry a
        # leading time axis [T, V, ...]; fixed-camera datasets resolve [V, ...]
        # and reuse one pose across every time.  Flatten both to a single camera
        # axis for normalization / ray construction, then restore the time axis
        # so target_rays is uniformly [T, V, 6, H, W].
        moving = target_c2w.ndim == 4
        if moving:
            num_target_cameras = target_c2w.shape[1]
            flat_target_c2w = target_c2w.reshape(-1, 4, 4)
            flat_target_intrinsics = target_intrinsics.reshape(-1, 4)
        else:
            num_target_cameras = target_c2w.shape[0]
            flat_target_c2w = target_c2w
            flat_target_intrinsics = target_intrinsics
        ordered_c2w = torch.cat([context_c2w, flat_target_c2w], dim=0)
        ordered_intrinsics = torch.cat(
            [context_intrinsics, flat_target_intrinsics], dim=0
        )
        normalized_c2w, camera_scale, _ = normalization.normalize_extrinsics(
            ordered_c2w, num_cond_views=cfg.dataset.context_views
        )
        full_rays, camera_token = normalization.build_cam_cond(
            normalized_c2w,
            ordered_intrinsics,
            num_cond_views=cfg.dataset.context_views,
            tgt_hw=(cfg.dataset.image_size, cfg.dataset.image_size),
            camera_scale=camera_scale,
            zero_out_cam_cond_p=0.0,
            split="train",
        )
        context_tokens.append(camera_token[: cfg.dataset.context_views])
        rays = full_rays[cfg.dataset.context_views :]
        if moving:
            rays = rays.reshape(num_target_times, num_target_cameras, *rays.shape[1:])
        else:
            rays = rays.unsqueeze(0).expand(num_target_times, -1, -1, -1, -1)
        target_rays.append(rays)

        patch_intrinsics = scale_patch_intrinsics(
            context_intrinsics,
            (cfg.dataset.image_size, cfg.dataset.image_size),
            context_grid_hw,
        )
        patch_ks = camera_utils.get_K_matrices(patch_intrinsics)
        patch_rays = camera_utils.compute_plucker_rays(
            normalized_c2w[: cfg.dataset.context_views],
            patch_ks,
            context_grid_hw,
        )
        context_patch_rays.append(
            patch_rays.permute(0, 2, 3, 1).reshape(
                cfg.dataset.context_views, -1, 6
            )
        )

    tensor_keys = (
        "context_images",
        "target_images",
        "context_times",
        "target_times",
        "state_times",
        "supervision_times",
        "context_time_indices",
        "target_time_indices",
        "state_time_indices",
        "supervision_time_indices",
        "context_state_positions",
        "target_state_positions",
        "context_camera_indices",
        "target_camera_indices",
        "context_sampling_step",
    )
    result = {
        key: batch[key].to(device, non_blocking=True) for key in tensor_keys
    }
    result.update(
        {
            "context_camera_tokens": torch.stack(context_tokens).to(
                device, non_blocking=True
            ),
            "context_patch_rays": torch.stack(context_patch_rays).to(
                device, non_blocking=True
            ),
            "target_rays": torch.stack(target_rays).to(device, non_blocking=True),
            "context_grid_hw": context_grid_hw,
            "scene_name": batch["scene_name"],
            "context_sampling_mode": batch["context_sampling_mode"],
            "context_sampling_stage": batch["context_sampling_stage"],
        }
    )
    if "dataset_source" in batch:
        result["dataset_source"] = list(batch["dataset_source"])
    return result
