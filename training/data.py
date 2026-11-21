"""Dataset construction and synchronized step sampling."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.data import Sampler
from data.mixed_dataset import StepScheduledMixedDataset
from data.sources.syncam_video_dataset import SynCamMotionDataset
from data.sources.egoexo4d_dataset import EgoExoMotionDataset
from data.sources.multicam_video_dataset import MultiCamMotionDataset
from data.sources.ace_dataset import ACERoomMotionDataset, ACETableMotionDataset
from data.sources.arkit_motion_dataset import ARKitMotionDataset, ARKitStaticSelector
from data.view_time_selector import ContextSamplingSchedule, SynchronizedViewTimeSelector
from data.unified_space_time import UnifiedTaskSchedule, UnifiedSpaceTimeSelector


def build_single_dataset(cfg) -> SynCamMotionDataset:
    sampled_views = int(
        cfg.dataset.get("num_sampled_views", cfg.dataset.get("target_cameras", 8))
    )
    schedule_config = cfg.dataset.get("context_sampling_schedule", None)
    context_sampling_schedule = None
    if schedule_config is not None:
        context_sampling_schedule = ContextSamplingSchedule(
            OmegaConf.to_container(schedule_config, resolve=True),
            step_seed=cfg.dataset.get("context_sampling_step_seed", None),
        )
    controlled = bool(cfg.dataset.get("unified_protocol", False))
    if controlled:
        if cfg.dataset.get("source", "syncam") not in ("syncam", "egoexo4d", "ace_room", "ace_table", "arkit") or schedule_config is not None:
            raise ValueError("Unified protocol requires a supported source and its own input-mode schedule")
        if cfg.dataset.get("supervise_all_state_times", False):
            raise ValueError("Unified task_targets requires supervise_all_state_times=false")
        context_sampling_schedule = UnifiedTaskSchedule(
            cfg.dataset.get("unified_task_cycle"),
            weights=cfg.dataset.get("input_mode_weights"),
            seed=cfg.dataset.get("context_sampling_step_seed", cfg.seed),
            source=cfg.dataset.get("name", cfg.dataset.get("source", "syncam")),
        )
        if cfg.dataset.get("source") == "arkit" and context_sampling_schedule.modes != ("view",):
            raise ValueError("ARKitScenes is static and supports only view input mode")
    elif cfg.dataset.get("input_mode_weights") is not None or cfg.dataset.get("task_targets") is not None:
        raise ValueError("input_mode_weights and task_targets require unified_protocol=true")
    selector_class = UnifiedSpaceTimeSelector if controlled else SynchronizedViewTimeSelector
    if controlled and cfg.dataset.get("source") == "arkit":
        selector_class = ARKitStaticSelector
    selector = selector_class(
        **({"task_targets": cfg.dataset.get("task_targets")} if controlled else {}),
        num_context=cfg.dataset.context_views,
        num_target_times=cfg.dataset.get("target_times", 8),
        num_sampled_views=sampled_views,
        min_time_stride=cfg.dataset.get("min_time_stride", 1),
        max_time_stride=cfg.dataset.get("max_time_stride", 1),
        path_points=cfg.dataset.path_points,
        context_positions=cfg.dataset.get("context_time_positions", None),
        target_positions=cfg.dataset.get("supervision_time_positions", None),
        min_time_span=cfg.dataset.get("min_time_span", None),
        max_time_span=cfg.dataset.get("max_time_span", None),
        min_time_gap=cfg.dataset.get("min_time_gap", 1),
        max_time_gap=cfg.dataset.get("max_time_gap", None),
        time_sampling_mode=cfg.dataset.get("time_sampling_mode", None),
        view_sampling_mode=cfg.dataset.get("view_sampling_mode", "random_points"),
        context_mode=cfg.dataset.get("context_sampling_mode", "random"),
        task=cfg.dataset.get("sampling_task", "interpolation"),
        random_context_view_replacement=cfg.dataset.get(
            "random_context_view_replacement", False
        ),
        balanced_context_view_replacement=cfg.dataset.get(
            "balanced_context_view_replacement", False
        ),
        target_sampling_mode=cfg.dataset.get("target_sampling_mode", "path_unseen"),
        target_context_overlap=cfg.dataset.get("target_context_overlap", 4 if controlled else 0),
        target_noncontext=cfg.dataset.get("target_noncontext", 4 if controlled else 0),
    )
    source = cfg.dataset.get("source", "syncam")
    dataset_cls = {
        "syncam": SynCamMotionDataset,
        "multicam": MultiCamMotionDataset,
        "egoexo4d": EgoExoMotionDataset,
        "ace_room": ACERoomMotionDataset,
        "ace_table": ACETableMotionDataset,
        "arkit": ARKitMotionDataset,
    }.get(source)
    if dataset_cls is None:
        raise ValueError(
            f"Unknown dataset.source {source!r}; expected syncam, multicam, "
            "egoexo4d, ace_room, or ace_table"
        )
    dataset = dataset_cls(
        root=cfg.dataset.root,
        split=cfg.dataset.split,
        image_size=(cfg.dataset.image_size, cfg.dataset.image_size),
        samples_per_epoch=cfg.dataset.samples_per_epoch,
        scene_start=cfg.dataset.scene_start,
        max_scenes=cfg.dataset.get("max_scenes", None),
        train_configuration=cfg.dataset.train_configuration,
        num_context=cfg.dataset.context_views,
        num_target_times=cfg.dataset.get("target_times", 8),
        num_target_cameras=sampled_views,
        min_time_stride=cfg.dataset.get("min_time_stride", 1),
        max_time_stride=cfg.dataset.get("max_time_stride", 1),
        path_points=cfg.dataset.path_points,
        context_positions=cfg.dataset.get("context_time_positions", None),
        target_positions=cfg.dataset.get("supervision_time_positions", None),
        time_normalization=cfg.dataset.get("time_normalization", "source_range"),
        min_time_span=cfg.dataset.get("min_time_span", None),
        max_time_span=cfg.dataset.get("max_time_span", None),
        min_time_gap=cfg.dataset.get("min_time_gap", 1),
        max_time_gap=cfg.dataset.get("max_time_gap", None),
        time_sampling_mode=cfg.dataset.get("time_sampling_mode", None),
        supervise_all_state_times=cfg.dataset.get(
            "supervise_all_state_times", False
        ),
        context_sampling_schedule=context_sampling_schedule,
        selector=selector,
    )
    split_manifest = cfg.dataset.get("split_manifest")
    if split_manifest:
        import json
        manifest = json.loads(Path(str(split_manifest)).read_text())
        split_key = str(cfg.dataset.get("manifest_partition", "train")) + "_scenes"
        expected = manifest[split_key]
        actual = [scene.name for scene in dataset.base.scenes]
        if actual != expected:
            raise ValueError(f"Dataset scenes do not match frozen {split_key} manifest")
    scene_fraction = float(cfg.dataset.get("scene_fraction", 1.0))
    if not 0.0 < scene_fraction <= 1.0:
        raise ValueError(f"scene_fraction must be in (0, 1], got {scene_fraction}")
    if scene_fraction < 1.0:
        scenes = dataset.base.scenes
        subset_seed = int(cfg.dataset.get("scene_subset_seed", cfg.seed))
        ranked = sorted(
            scenes,
            key=lambda scene: hashlib.sha256(
                f"{subset_seed}:{source}:{scene.name}".encode("utf-8")
            ).digest(),
        )
        selected = {scene.name for scene in ranked[: math.ceil(len(scenes) * scene_fraction)]}
        dataset.base.scenes = [scene for scene in scenes if scene.name in selected]
    if len(dataset) < dataset.num_scenes:
        raise ValueError(
            f"{source}: samples_per_epoch={len(dataset)} is smaller than "
            f"num_scenes={dataset.num_scenes}; some scenes would never be sampled."
        )
    return dataset

def build_dataset(cfg):
    mix_cfg = cfg.dataset.get("mix", None)
    if mix_cfg is None:
        return build_single_dataset(cfg)

    source_configs = list(mix_cfg.get("sources", []))
    if len(source_configs) < 2:
        raise ValueError("mixed training requires at least two dataset sources")
    base_dataset_cfg = OmegaConf.create(
        OmegaConf.to_container(cfg.dataset, resolve=True)
    )
    del base_dataset_cfg["mix"]
    sources = []
    names = []
    weights = []
    for source_override in source_configs:
        local_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        local_cfg.dataset = OmegaConf.merge(base_dataset_cfg, source_override)
        # A per-source mixture replaces inherited weights instead of retaining
        # unspecified parent modes through recursive dictionary merging.
        if "input_mode_weights" in source_override:
            local_cfg.dataset.input_mode_weights = source_override.input_mode_weights
        name = str(
            source_override.get("name", local_cfg.dataset.get("source", "dataset"))
        )
        sources.append(build_single_dataset(local_cfg))
        names.append(name)
        weights.append(float(source_override.get("weight", 1.0)))
    return StepScheduledMixedDataset(
        sources,
        names,
        weights=weights,
        block_steps=int(mix_cfg.get("block_steps", 1)),
        max_cycle_steps=int(mix_cfg.get("max_cycle_steps", 1024)),
    )

class StepAnnotatedBatchSampler(Sampler[list[tuple[int, int]]]):
    """Batch sampler that annotates every sample with its optimizer step.

    This keeps curriculum transitions exact even with worker prefetching:
    workers receive the future step together with each requested sample.
    """

    def __init__(self, sampler, batch_size: int, drop_last: bool = True):
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.start_step = 1
        self.skip_batches = 0

    def set_start_step(self, step: int) -> None:
        self.start_step = int(step)

    def __iter__(self):
        batch: list[tuple[int, int]] = []
        step = self.start_step
        batch_index = 0
        for sample_index in self.sampler:
            batch.append((int(sample_index), step))
            if len(batch) == self.batch_size:
                if batch_index >= self.skip_batches:
                    yield batch
                    step += 1
                batch_index += 1
                batch = []
        if batch and not self.drop_last and batch_index >= self.skip_batches:
            yield batch

    def __len__(self) -> int:
        length = len(self.sampler)
        if self.drop_last:
            return length // self.batch_size
        return (length + self.batch_size - 1) // self.batch_size

def next_batch(iterator, loader, sampler, batch_sampler, epoch, training_step):
    try:
        return next(iterator), iterator, epoch
    except StopIteration:
        epoch += 1
        sampler.set_epoch(epoch)
        batch_sampler.skip_batches = 0
        batch_sampler.set_start_step(training_step)
        iterator = iter(loader)
        return next(iterator), iterator, epoch
