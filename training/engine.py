"""Distributed dynamic training loop and checkpoint lifecycle."""
from __future__ import annotations
import argparse
import hashlib
import math
import os
import re
import time
from pathlib import Path
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from training.resume import restore_training_state
from models.lora import configure_renderer_lora
from training.checkpoint_migration import load_progressively_expanded_motion_basis
from training.runtime import (
    LPIPSPerceptualLoss,
    allreduce_gradients,
    append_metrics,
    build_scheduler,
    build_static_model,
    configure_encoder_finetune,
    cleanup_distributed,
    motion_grad_norm,
    load_encoder_finetune_state_dict,
    reduce_metrics,
    render_one_state,
    save_checkpoint,
    set_seed,
    setup_distributed,
    temporal_diagnostics,
)
from models.builder import build_motion_basis
from training.data import build_dataset, StepAnnotatedBatchSampler, next_batch
from training.batch import prepare_batch, static_snapshot_batch, is_static_snapshot_step
from training.objectives import (
    image_reconstruction_losses,
    full_latent_metrics,
    latent_regularization_loss,
    gather_target_states,
)


def safe_source_name(value: str) -> str:
    """Return a stable source label suitable for metric keys and filenames."""

    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    if not result:
        raise ValueError(f"dataset source name has no safe characters: {value!r}")
    return result

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--renderer-camera-chunk", type=int, default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--resume-checkpoint", default=None,
                        help="Resume optimizer and LR schedule of the same training run.")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.steps is not None:
        cfg.training.steps = args.steps
    if args.output_dir is not None:
        cfg.output.dir = args.output_dir
        if "wandb" in cfg:
            cfg.wandb.dir = str(Path(args.output_dir) / "wandb")
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.training.num_workers = args.num_workers
    if args.renderer_camera_chunk is not None:
        cfg.training.renderer_camera_chunk = args.renderer_camera_chunk
    if args.init_checkpoint is not None:
        cfg.training.init_checkpoint = args.init_checkpoint
        cfg.training.pop("resume_checkpoint", None)
    if args.resume_checkpoint is not None:
        if args.init_checkpoint is not None:
            parser.error("--resume-checkpoint and --init-checkpoint are mutually exclusive")
        cfg.training.resume_checkpoint = args.resume_checkpoint
    if args.wandb_name is not None:
        cfg.wandb.name = args.wandb_name
    if args.disable_wandb:
        cfg.wandb.enabled = False
    spatial_weight = float(cfg.loss.get("spatial_sparsity_weight", 0.0))
    if not math.isfinite(spatial_weight) or spatial_weight < 0:
        parser.error("loss.spatial_sparsity_weight must be finite and nonnegative")

    rank, _, world_size, device = setup_distributed(
        timeout_seconds=int(cfg.training.get("distributed_timeout_seconds", 600))
    )
    wandb_run = None
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        set_seed(int(cfg.seed) + rank)
        dataset = build_dataset(cfg)
        dataset_source_names = tuple(
            getattr(
                dataset,
                "source_names",
                (str(cfg.dataset.get("source", "syncam")),),
            )
        )
        # Retain the original CSV/W&B columns while adding arbitrary sources.
        logging_source_names = tuple(
            dict.fromkeys(
                ("syncam", "multicam", "egoexo4d", *dataset_source_names)
            )
        )
        source_metric_names = {
            name: safe_source_name(name) for name in logging_source_names
        }
        if len(set(source_metric_names.values())) != len(source_metric_names):
            raise ValueError(
                "dataset source names collide after metric-name sanitization: "
                f"{dataset_source_names}"
            )
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(cfg.seed),
            drop_last=True,
        )
        batch_sampler = StepAnnotatedBatchSampler(
            sampler, batch_size=int(cfg.training.batch_size), drop_last=True
        )
        # Keep worker-side sampling identical across capacity ablations. Model
        # construction consumes a different amount of RNG state at different
        # depths, so the loader must use an independent per-rank generator.
        loader_generator = torch.Generator()
        loader_generator.manual_seed(int(cfg.seed) + rank)
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.training.num_workers,
            pin_memory=True,
            persistent_workers=cfg.training.num_workers > 0,
            generator=loader_generator,
        )
        static_model = build_static_model(cfg.model.checkpoint, device)
        encoder_parameters = configure_encoder_finetune(
            static_model, int(cfg.model.get("encoder_finetune_last_blocks", 0))
        )
        resume_checkpoint_path = cfg.training.get("resume_checkpoint", None)
        init_checkpoint_path = resume_checkpoint_path or cfg.training.get("init_checkpoint", None)
        init_checkpoint = None
        step_offset = 0
        completed_stage_steps = 0
        if init_checkpoint_path:
            init_checkpoint_path = Path(str(init_checkpoint_path)).expanduser().resolve()
            if not init_checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Stage-2 init checkpoint does not exist: {init_checkpoint_path}"
                )
            init_checkpoint = torch.load(
                init_checkpoint_path, map_location="cpu", weights_only=False
            )
            step_offset = int(init_checkpoint.get("step", 0))
            load_encoder_finetune_state_dict(
                static_model,
                init_checkpoint,
                required=bool(resume_checkpoint_path and encoder_parameters),
            )
        renderer_lora_parameters, renderer_lora_modules = configure_renderer_lora(
            static_model.renderer, cfg, checkpoint=init_checkpoint
        )
        motion_branch = build_motion_basis(cfg, device)
        expansion_new_names: set[str] = set()
        expansion_cfg = None
        if init_checkpoint is not None:
            progressive_cfg = cfg.training.get("progressive_expansion", {})
            progressive_enabled = bool(progressive_cfg.get("enabled", False))
            if resume_checkpoint_path and progressive_enabled:
                raise ValueError("Resume currently requires a fixed model architecture.")
            if progressive_enabled:
                _, expansion_new_names = load_progressively_expanded_motion_basis(
                    motion_branch, init_checkpoint["motion_branch"]
                )
                expansion_cfg = progressive_cfg
            else:
                motion_branch.load_state_dict(
                    init_checkpoint["motion_branch"], strict=True
                )
        if world_size > 1:
            for parameter in motion_branch.parameters():
                dist.broadcast(parameter.data, src=0)
            for parameter in renderer_lora_parameters:
                dist.broadcast(parameter.data, src=0)
            for parameter in encoder_parameters:
                dist.broadcast(parameter.data, src=0)

        l2_weight = float(cfg.loss.get("l2_loss_weight", cfg.loss.get("mse_weight", 1.0)))
        perceptual_weight = float(
            cfg.loss.get("perceptual_loss_weight", cfg.loss.get("perceptual_weight", 0.0))
        )
        perceptual_module = (
            LPIPSPerceptualLoss().to(device) if perceptual_weight > 0.0 else None
        )
        motion_parameters = [
            parameter
            for parameter in motion_branch.parameters()
            if parameter.requires_grad
        ]
        parameters = [*motion_parameters, *renderer_lora_parameters, *encoder_parameters]
        if expansion_new_names:
            named_motion_parameters = dict(motion_branch.named_parameters())
            new_motion_parameters = [
                named_motion_parameters[name]
                for name in sorted(expansion_new_names)
                if named_motion_parameters[name].requires_grad
            ]
            new_parameter_ids = {id(parameter) for parameter in new_motion_parameters}
            old_motion_parameters = [
                parameter
                for parameter in motion_parameters
                if id(parameter) not in new_parameter_ids
            ]
            parameter_groups = [
                {
                    "params": old_motion_parameters,
                    "lr": float(expansion_cfg.get("old_lr", cfg.training.lr)),
                    "weight_decay": float(cfg.training.weight_decay),
                },
                {
                    "params": new_motion_parameters,
                    "lr": float(expansion_cfg.get("new_lr", cfg.training.lr)),
                    "weight_decay": float(cfg.training.weight_decay),
                },
            ]
        else:
            parameter_groups = [
                {
                    "params": motion_parameters,
                    "lr": float(cfg.training.lr),
                    "weight_decay": float(cfg.training.weight_decay),
                }
            ]
        renderer_lora_group_index = None
        if renderer_lora_parameters:
            lora_config = cfg.model.renderer_lora
            parameter_groups.append(
                {
                    "params": renderer_lora_parameters,
                    "lr": float(lora_config.get("lr", cfg.training.lr)),
                    "weight_decay": float(lora_config.get("weight_decay", 0.0)),
                }
            )
            renderer_lora_group_index = len(parameter_groups) - 1
        encoder_group_index = None
        if encoder_parameters:
            parameter_groups.append(
                {
                    "params": encoder_parameters,
                    "lr": float(cfg.model.get("encoder_lr", cfg.training.lr)),
                    "weight_decay": float(cfg.model.get("encoder_weight_decay", cfg.training.weight_decay)),
                }
            )
            encoder_group_index = len(parameter_groups) - 1
        optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(cfg.training.beta1, cfg.training.beta2),
            eps=cfg.training.eps,
        )
        scheduler = build_scheduler(optimizer, cfg)
        if resume_checkpoint_path:
            completed_stage_steps = restore_training_state(
                init_checkpoint, optimizer, scheduler, cfg
            )
            step_offset = int(init_checkpoint["step"]) - completed_stage_steps
        output_dir = Path(cfg.output.dir)
        metrics_dir = Path(cfg.output.get("metrics_dir", cfg.output.dir))
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, output_dir / "config.yaml")
            print(
                f"{motion_branch.config.synthesis_method} training: scenes={dataset.num_scenes} "
                f"batch_per_gpu={cfg.training.batch_size} world={world_size} "
                f"context_frames={cfg.dataset.context_views} "
                f"supervision_protocol={'task_dependent_targets' if cfg.dataset.get('unified_protocol', False) else 'configured_grid'} "
                f"renderer_lora_modules={len(renderer_lora_modules)} "
                f"renderer_lora_params={sum(p.numel() for p in renderer_lora_parameters)}",
                flush=True,
            )
            if resume_checkpoint_path:
                print(
                    f"Resume: checkpoint={init_checkpoint_path} "
                    f"completed_stage_steps={completed_stage_steps} "
                    f"remaining_steps={int(cfg.training.steps) - completed_stage_steps} "
                    "optimizer_state=restored scheduler_state=restored",
                    flush=True,
                )
            elif init_checkpoint is not None:
                print(
                    f"Stage-2 initialization: checkpoint={init_checkpoint_path} "
                    f"checkpoint_step={step_offset} additional_steps={cfg.training.steps} "
                    f"final_global_step={step_offset + int(cfg.training.steps)} "
                    "optimizer_state=fresh scheduler_state=fresh",
                    flush=True,
                )
            wandb_cfg = cfg.get("wandb", {})
            if bool(wandb_cfg.get("enabled", False)):
                try:
                    import wandb
                except ImportError as exc:
                    raise RuntimeError(
                        "wandb.enabled=true but the wandb package is not installed. "
                        "Install it with `pip install wandb`."
                    ) from exc
                wandb_dir = Path(
                    wandb_cfg.get("dir", str(output_dir / "wandb"))
                )
                wandb_dir.mkdir(parents=True, exist_ok=True)
                init_kwargs = {
                    "project": str(
                        wandb_cfg.get(
                            "project", os.environ.get("WANDB_PROJECT", "lagernvs")
                        )
                    ),
                    "name": str(
                        wandb_cfg.get("name", output_dir.name)
                    ),
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "dir": str(wandb_dir),
                    "mode": os.environ.get(
                        "WANDB_MODE", str(wandb_cfg.get("mode", "online"))
                    ),
                    "resume": "allow",
                    "settings": wandb.Settings(
                        init_timeout=int(wandb_cfg.get("init_timeout", 300))
                    ),
                }
                entity = wandb_cfg.get("entity", os.environ.get("WANDB_ENTITY"))
                run_id = wandb_cfg.get("id", os.environ.get("WANDB_RUN_ID"))
                tags = wandb_cfg.get("tags", [])
                if entity:
                    init_kwargs["entity"] = str(entity)
                if run_id:
                    init_kwargs["id"] = str(run_id)
                if tags:
                    init_kwargs["tags"] = list(tags)
                wandb_run = wandb.init(**init_kwargs)
                print(
                    f"W&B run: project={init_kwargs['project']} "
                    f"name={init_kwargs['name']} mode={init_kwargs['mode']}",
                    flush=True,
                )
        if world_size > 1:
            dist.barrier()

        if len(batch_sampler) == 0:
            raise ValueError("Dataset is too small for one complete distributed batch.")
        epoch, skipped_batches = divmod(completed_stage_steps, len(batch_sampler))
        sampler.set_epoch(epoch)
        batch_sampler.skip_batches = skipped_batches
        batch_sampler.set_start_step(step_offset + completed_stage_steps + 1)
        iterator = iter(loader)
        if world_size > 1:
            dist.barrier()
        static_probability = float(cfg.training.get("static_snapshot_probability", 0.0))
        static_residual_weight = float(cfg.loss.get("static_snapshot_residual_weight", 0.0))
        if not 0 <= static_probability <= 1 or static_residual_weight < 0:
            raise ValueError("Static snapshot probability must be in [0,1] and residual weight nonnegative.")
        if static_residual_weight and not static_probability:
            raise ValueError("Static residual supervision requires static snapshot steps.")
        training_start_time = time.monotonic()
        for stage_step in range(completed_stage_steps + 1, int(cfg.training.steps) + 1):
            step_start_time = time.monotonic()
            step = step_offset + stage_step
            cpu_batch, iterator, epoch = next_batch(
                iterator, loader, sampler, batch_sampler, epoch, step
            )
            if not bool((cpu_batch["context_sampling_step"] == step).all()):
                raise RuntimeError("Prefetched sample steps do not match the optimizer step.")
            is_static_snapshot = static_probability > 0 and is_static_snapshot_step(int(cfg.seed), step, static_probability)
            if is_static_snapshot:
                cpu_batch = static_snapshot_batch(cpu_batch)
            if stage_step <= int(cfg.training.get("verify_pair_steps", 0)) and rank == 0:
                digest = hashlib.sha256()
                for name, value in sorted(cpu_batch.items()):
                    digest.update(name.encode())
                    if torch.is_tensor(value):
                        value = value.detach().cpu().contiguous()
                        digest.update(str((tuple(value.shape), value.dtype)).encode())
                        digest.update(value.numpy().tobytes())
                    else:
                        digest.update(repr(value).encode())
                print(f"paired_batch step={step} sha256={digest.hexdigest()}", flush=True)
            batch = prepare_batch(cpu_batch, cfg, device)
            torch.cuda.reset_peak_memory_stats(device)
            batch_sources = batch.get(
                "dataset_source",
                [str(cfg.dataset.get("source", "syncam"))] * batch["context_images"].shape[0],
            )
            unique_sources = sorted(set(batch_sources))
            if len(unique_sources) != 1:
                raise RuntimeError(
                    f"each optimizer batch must use one dataset source, got {unique_sources}"
                )
            batch_source = unique_sources[0]

            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(bool(encoder_parameters)), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                static_tokens, layer_features = static_model.reconstructor(
                    batch["context_images"],
                    batch["context_camera_tokens"],
                    return_intermediate_layers=motion_branch.config.selected_layers,
                )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                supervise_all_states = bool(
                    cfg.dataset.get("supervise_all_state_times", False)
                )
                query_context_states = bool(
                    cfg.dataset.get("query_context_times_for_identity", False)
                )
                query_times = (
                    batch["state_times"]
                    if supervise_all_states or query_context_states
                    else batch["target_times"]
                )
                dynamic_tokens, aux = motion_branch(
                    static_tokens=(static_tokens if encoder_parameters else static_tokens.detach()),
                    layer_features=(
                        layer_features if encoder_parameters else
                        {key: value.detach() for key, value in layer_features.items()}
                    ),
                    context_patch_rays=batch["context_patch_rays"],
                    static_patch_rays=batch["context_patch_rays"],
                    context_times=batch["context_times"],
                    target_times=query_times,
                    context_grid_hw=batch["context_grid_hw"],
                    static_grid_hw=batch["context_grid_hw"],
                    return_diagnostics=False,
                )

            if supervise_all_states:
                # The image target is [B, 8 states, 8 views, 3, H, W].
                supervised_dynamic_tokens, supervised_aux = dynamic_tokens, aux
            elif query_context_states:
                supervised_dynamic_tokens, supervised_aux = gather_target_states(
                    dynamic_tokens, aux, batch["target_state_positions"]
                )
            else:
                supervised_dynamic_tokens, supervised_aux = dynamic_tokens, aux
            latent = full_latent_metrics(
                aux, batch["context_times"], query_times
            )
            latent_loss = latent_regularization_loss(latent, cfg.loss)
            static_residual_penalty = (static_residual_weight * latent["residual_l2"]
                                       if is_static_snapshot else latent_loss.new_zeros(()))
            if static_probability > 0:
                latent_loss = latent_loss + static_residual_penalty
            velocity_l1 = None
            velocity_l1_weight = float(cfg.loss.get("velocity_l1_weight", 0.0))
            if "velocity" in aux:
                velocity_l1 = aux["velocity"].float().abs().mean()
                if velocity_l1_weight != 0.0:
                    latent_loss = latent_loss + velocity_l1_weight * velocity_l1
            times = supervised_dynamic_tokens.shape[2]
            if times != batch["target_images"].shape[1]:
                raise RuntimeError(
                    "Motion-state and image-supervision time axes disagree: "
                    f"{times} versus {batch['target_images'].shape[1]}."
                )
            cameras = batch["target_rays"].shape[2]
            camera_chunk = max(
                1, int(cfg.training.get("renderer_camera_chunk", cameras))
            )
            total_cells = times * cameras
            total_chunks = times * ((cameras + camera_chunk - 1) // camera_chunk)
            chunk_index = 0
            accumulated = {
                "target_images_per_sample": latent_loss.new_tensor(float(total_cells)),
                "loss": latent_loss.detach(),
                "loss_l2": latent_loss.new_zeros(()),
                "loss_perceptual": latent_loss.new_zeros(()),
                **latent["metrics"],
                "loss_spatial_sparsity_weighted": spatial_weight * latent["spatial_sparsity"].detach(),
            }
            if static_probability > 0:
                accumulated["static_snapshot_fraction"] = latent_loss.new_tensor(float(is_static_snapshot))
                accumulated["loss_static_snapshot_residual"] = static_residual_penalty.detach()
            if velocity_l1 is not None:
                accumulated["velocity_l1"] = velocity_l1.detach()
                accumulated["velocity_rms"] = (
                    aux["velocity"].float().square().mean().sqrt().detach()
                )
            batch_context_modes = batch["context_sampling_mode"]
            for context_mode in ("time", "diagonal", "ordered_cycle", "random", "view", "synchronized", "asynchronous"):
                accumulated[f"context_{context_mode}_fraction"] = torch.tensor(
                    sum(mode == context_mode for mode in batch_context_modes)
                    / len(batch_context_modes),
                    device=device,
                )
            for key, label in (("context_time_indices", "unique_times"),
                               ("context_camera_indices", "unique_cameras")):
                accumulated[f"context_{label}"] = torch.tensor(
                    sum(row.unique().numel() for row in batch[key]) / len(batch_context_modes),
                    device=device,
                )
            if static_probability > 0:
                accumulated["context_rgb_unique_times"] = (
                    latent_loss.new_tensor(1.0) if is_static_snapshot
                    else accumulated["context_unique_times"]
                )
            for source_name in logging_source_names:
                metric_name = source_metric_names[source_name]
                accumulated[f"source_{metric_name}_fraction"] = torch.tensor(
                    sum(source == source_name for source in batch_sources)
                    / len(batch_sources),
                    device=device,
                )
            predictions = []
            for time_index in range(times):
                time_predictions = []
                for camera_start in range(0, cameras, camera_chunk):
                    camera_end = min(camera_start + camera_chunk, cameras)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        prediction = render_one_state(
                            static_model.renderer,
                            supervised_dynamic_tokens[:, :, time_index],
                            batch["target_rays"][:, time_index, camera_start:camera_end],
                        )
                    time_predictions.append(prediction.detach())
                    target = batch["target_images"][
                        :, time_index, camera_start:camera_end
                    ]
                    losses = image_reconstruction_losses(
                        prediction,
                        target,
                        perceptual_module,
                        l2_weight=l2_weight,
                        perceptual_weight=perceptual_weight,
                    )
                    cell_weight = float(camera_end - camera_start) / total_cells
                    scaled_loss = losses["loss"] * cell_weight
                    if chunk_index == 0:
                        scaled_loss = scaled_loss + latent_loss
                    chunk_index += 1
                    scaled_loss.backward(retain_graph=chunk_index < total_chunks)
                    accumulated["loss"] = (
                        accumulated["loss"] + losses["loss"].detach() * cell_weight
                    )
                    accumulated["loss_l2"] = (
                        accumulated["loss_l2"]
                        + losses["loss_l2"] * cell_weight
                    )
                    accumulated["loss_perceptual"] = (
                        accumulated["loss_perceptual"]
                        + losses["loss_perceptual"] * cell_weight
                    )
                predictions.append(torch.cat(time_predictions, dim=1))

            prediction_grid = torch.stack(predictions, dim=1)
            accumulated["psnr"] = -10.0 * torch.log10(
                accumulated["loss_l2"].clamp_min(1e-10)
            )
            accumulated.update(
                temporal_diagnostics(
                    supervised_dynamic_tokens,
                    supervised_aux,
                    prediction_grid,
                    batch["target_images"],
                )
            )
            accumulated["residual_temporal_to_rms"] = (
                accumulated["residual_temporal_rms"]
                / accumulated["residual_rms"].clamp_min(1e-12)
            )
            # aux['motion_residual'] already includes residual_gain.
            accumulated["injected_residual_rms"] = accumulated["residual_rms"]
            accumulated["injected_residual_temporal_rms"] = accumulated["residual_temporal_rms"]
            allreduce_gradients(parameters, world_size)
            accumulated["grad_norm"] = motion_grad_norm(parameters)
            torch.nn.utils.clip_grad_norm_(
                parameters, cfg.training.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            accumulated["lr"] = torch.tensor(
                optimizer.param_groups[0]["lr"], device=device
            )
            if renderer_lora_group_index is not None:
                accumulated["lr_renderer_lora"] = torch.tensor(
                    optimizer.param_groups[renderer_lora_group_index]["lr"],
                    device=device,
                )
            if encoder_group_index is not None:
                accumulated["lr_encoder"] = torch.tensor(
                    optimizer.param_groups[encoder_group_index]["lr"], device=device
                )
                accumulated["grad_norm_encoder"] = motion_grad_norm(encoder_parameters)
            accumulated["peak_memory_gb"] = torch.tensor(
                torch.cuda.max_memory_allocated(device) / 1024**3, device=device
            )
            torch.cuda.synchronize(device)
            accumulated["step_seconds"] = latent_loss.new_tensor(time.monotonic() - step_start_time, dtype=torch.float32)
            accumulated["elapsed_seconds"] = latent_loss.new_tensor(time.monotonic() - training_start_time, dtype=torch.float32)
            metrics = reduce_metrics(accumulated, world_size)

            if rank == 0 and (
                stage_step == completed_stage_steps + 1
                or step % cfg.training.log_every == 0
            ):
                basis_status = (f"ortho={metrics['loss_basis_ortho']:.4f} rank={metrics['basis_effective_rank']:.2f} "
                                if "basis_effective_rank" in metrics else "")
                print(
                    f"step={step} source={batch_source} task={batch_context_modes[0]} snapshot={int(is_static_snapshot)} loss={metrics['loss']:.6f} "
                    f"l2={metrics['loss_l2']:.6f} "
                    f"lpips={metrics['loss_perceptual']:.4f} "
                    f"identity={metrics['loss_identity']:.6f} "
                    f"spatial={metrics['loss_residual_spatial_sparsity']:.6f} "
                    f"psnr={metrics['psnr']:.3f} "
                    f"{basis_status}"
                    f"pred_time={metrics['prediction_temporal_rms']:.5f} "
                    f"gt_time={metrics['target_temporal_rms']:.5f} "
                    f"res_time/rms={metrics['residual_temporal_to_rms']:.3f} "
                    f"gain*res_time={metrics['injected_residual_temporal_rms']:.5f} "
                    f"ctx(t/d/c/r)={metrics['context_time_fraction']:.2f}/"
                    f"{metrics['context_diagonal_fraction']:.2f}/"
                    f"{metrics['context_ordered_cycle_fraction']:.2f}/"
                    f"{metrics['context_random_fraction']:.2f} "
                    f"sync={metrics['context_synchronized_fraction']:.2f} "
                    f"ctx_unique(t/c)={metrics['context_unique_times']:.0f}/"
                    f"{metrics['context_unique_cameras']:.0f} "
                    f"grad={metrics['grad_norm']:.4f} "
                    f"peak_mem={metrics['peak_memory_gb']:.1f}GB",
                    flush=True,
                )
                append_metrics(metrics_dir / "metrics.csv", step, metrics)
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "global_step": step,
                            **{f"train/{key}": value for key, value in metrics.items()},
                            **{
                                f"train_by_source/{source_metric_names[batch_source]}/{key}": value
                                for key, value in metrics.items()
                            },
                        },
                        step=step,
                    )


            if rank == 0 and bool(cfg.training.get("save_checkpoints", True)) and (
                stage_step % cfg.training.checkpoint_every == 0
                or stage_step == cfg.training.steps
            ):
                checkpoints_dir = output_dir / "checkpoints"
                checkpoints_dir.mkdir(parents=True, exist_ok=True)
                # Keep an immutable step-tagged checkpoint and update the
                # convenient latest pointer/file at the same save event.
                step_checkpoint = checkpoints_dir / f"checkpoint_step_{step:06d}.pt"
                latest_checkpoint = checkpoints_dir / "checkpoint_latest.pt"
                save_checkpoint(
                    step_checkpoint,
                    motion_branch,
                    optimizer,
                    scheduler,
                    step,
                    cfg,
                    renderer_lora=(
                        static_model.renderer
                        if renderer_lora_parameters
                        else None
                    ),
                    stage_step=stage_step,
                    encoder_model=(static_model if encoder_parameters else None),
                )
                latest_temporary = latest_checkpoint.with_suffix(".pt.tmp")
                latest_temporary.unlink(missing_ok=True)
                os.link(step_checkpoint, latest_temporary)
                os.replace(latest_temporary, latest_checkpoint)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed()
