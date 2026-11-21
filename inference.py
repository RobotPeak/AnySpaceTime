"""Render calibrated space-time queries without target images or metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--input", type=Path, required=True, help="Calibrated scene JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video-fps", type=int, default=None, help="Also encode video with ffmpeg")
    return parser.parse_args()


def load_scene(path, cfg):
    """Validate already preprocessed RGBs, OpenCV c2w/K, and model-normalized times."""
    import numpy as np
    import torch
    from PIL import Image

    path = Path(path)
    scene = json.loads(path.read_text())
    if scene.get("time_convention") != "normalized":
        raise ValueError("time_convention must be 'normalized'; see README.md (Inference)")
    context, queries = scene["context"], scene["queries"]
    if len(context) != int(cfg.dataset.context_views) or not queries:
        raise ValueError("Context count must match checkpoint and queries must be nonempty")
    size = int(cfg.dataset.image_size)
    observations = context + queries
    poses = torch.tensor([row["c2w"] for row in observations], dtype=torch.float32)
    intrinsics = torch.tensor([row["intrinsics"] for row in observations], dtype=torch.float32)
    times = torch.tensor([row["time"] for row in observations], dtype=torch.float32)
    if poses.shape != (len(observations), 4, 4) or intrinsics.shape != (len(observations), 4):
        raise ValueError("Expected c2w [4,4] and intrinsics [fx,fy,cx,cy]")
    if times.shape != (len(observations),) or not all(
        bool(torch.isfinite(value).all()) for value in (poses, intrinsics, times)
    ):
        raise ValueError("Cameras and scalar times must be finite")
    rotations = poses[:, :3, :3]
    if not torch.allclose(poses[:, 3], torch.tensor([0., 0., 0., 1.]).expand(len(poses), -1), atol=1e-5):
        raise ValueError("Invalid homogeneous c2w bottom row")
    if not torch.allclose(rotations.transpose(-1, -2) @ rotations, torch.eye(3).expand(len(poses), -1, -1), atol=5e-3):
        raise ValueError("c2w rotations must be orthonormal")
    if not torch.allclose(torch.linalg.det(rotations), torch.ones(len(poses)), atol=5e-3):
        raise ValueError("c2w rotations must be right-handed")
    if not bool((intrinsics[:, :2] > 0).all()):
        raise ValueError("Focal lengths must be positive")
    images = []
    for row in context:
        with Image.open(path.parent / row["image"]) as image:
            if image.size != (size, size):
                raise ValueError(f"Expected {size}x{size} RGB; preprocess images and intrinsics together")
            array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
            images.append(torch.from_numpy(array).permute(2, 0, 1))
    return torch.stack(images), poses, intrinsics, times


def prepare_context(images, poses, intrinsics, times, device):
    """Normalize all poses using context cameras only; build context patch rays."""
    import torch
    from data import camera_utils, normalization
    from training.runtime import scale_patch_intrinsics

    count, _, height, width = images.shape
    poses, scale, _ = normalization.normalize_extrinsics(poses, num_cond_views=count)
    _, tokens = normalization.build_cam_cond(
        poses[:count], intrinsics[:count], num_cond_views=count,
        tgt_hw=(height, width), camera_scale=scale, zero_out_cam_cond_p=0, split="test",
    )
    grid = (37, 37)
    patch_k = scale_patch_intrinsics(intrinsics[:count], (height, width), grid)
    rays = camera_utils.compute_plucker_rays(poses[:count], camera_utils.get_K_matrices(patch_k), grid)
    batch = {
        "context_images": images[None].to(device),
        "context_camera_tokens": tokens[None].to(device),
        "context_patch_rays": rays.permute(0, 2, 3, 1).reshape(1, count, -1, 6).to(device),
        "context_times": times[:count][None].to(device),
        "context_grid_hw": grid,
    }
    return batch, poses[count:], intrinsics[count:], times[count:]


def render_queries(model, branch, batch, poses, intrinsics, times):
    """Encode context once and stream one target pose/time at a time."""
    import torch
    from data import camera_utils
    from training.runtime import render_one_state

    device = batch["context_images"].device
    height, width = batch["context_images"].shape[-2:]
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tokens, features = model.reconstructor(
            batch["context_images"], batch["context_camera_tokens"],
            return_intermediate_layers=branch.config.selected_layers,
        )
        context_cache = branch.encode_context(
            layer_features=features,
            context_patch_rays=batch["context_patch_rays"],
            context_times=batch["context_times"],
            context_grid_hw=batch["context_grid_hw"],
        )
        del features
    cached_time, states = None, None
    for pose, k, time in zip(poses, intrinsics, times):
        # Exit inference/autocast contexts before yielding to the caller.
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            query_time = float(time)
            if query_time != cached_time:
                # Keep only the last time's state to bound GPU memory. Adjacent
                # viewpoints at that time also reuse the coefficient decoding.
                states, _ = branch.decode_target(
                    context_cache=context_cache, static_tokens=tokens,
                    static_patch_rays=batch["context_patch_rays"],
                    target_times=time.reshape(1, 1).to(device),
                    static_grid_hw=batch["context_grid_hw"], return_diagnostics=False,
                )
                cached_time = query_time
            rays = camera_utils.compute_plucker_rays(
                pose[None].cpu(), camera_utils.get_K_matrices(k[None].cpu()), (height, width),
            )[None].to(device)
            prediction = render_one_state(model.renderer, states[:, :, 0], rays)[0, 0].float().cpu()
            if not bool(torch.isfinite(prediction).all()):
                raise ValueError("Non-finite rendering")
        yield prediction.clamp(0, 1)


def main():
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    if args.video_fps is not None and args.video_fps <= 0:
        raise ValueError("video-fps must be positive")
    import shutil
    if args.video_fps and not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for --video-fps")
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from models.builder import build_motion_basis
    from models.lora import configure_renderer_lora
    from training.runtime import (
        build_static_model, configure_encoder_finetune, load_encoder_finetune_state_dict,
    )

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Rendering requires CUDA and the installed xformers kernels")
    # Use only trusted checkpoints: the existing training format includes Python config data.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg = OmegaConf.create(checkpoint["config"])
    scene = load_scene(args.input, cfg)
    batch, poses, intrinsics, times = prepare_context(*scene, device)
    model = build_static_model(args.base_checkpoint, device)
    encoder = configure_encoder_finetune(model, int(cfg.model.get("encoder_finetune_last_blocks", 0)))
    load_encoder_finetune_state_dict(model, checkpoint, required=bool(encoder))
    configure_renderer_lora(model.renderer, cfg, checkpoint=checkpoint)
    branch = build_motion_basis(cfg, device)
    branch.load_state_dict(checkpoint["motion_branch"], strict=True)
    model.eval()
    branch.eval()
    args.output.mkdir(parents=True)
    metadata = {"complete": False,
                "synthesis_method": branch.config.synthesis_method, "num_queries": len(times),
                "precision": "bf16", "input": json.loads(args.input.read_text())}
    report = args.output / "render.json"
    report.write_text(json.dumps(metadata, indent=2) + "\n")
    for index, prediction in enumerate(render_queries(model, branch, batch, poses, intrinsics, times)):
        rgb = prediction.mul(255).round().byte().permute(1, 2, 0).numpy()
        Image.fromarray(rgb).save(args.output / f"{index:06d}.png")
        print(f"Rendered {index + 1}/{len(times)}", flush=True)
    if args.video_fps:
        import subprocess
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-framerate", str(args.video_fps),
            "-i", str(args.output / "%06d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(args.output / "render.mp4"),
        ], check=True)
    metadata["complete"] = True
    report.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
