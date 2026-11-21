"""Synchronized multi-camera video dataset for SynCamVideo.

The public SynCamVideo camera JSON stores Unreal transforms as row-vector
matrices: translation is in the final row and positions are in centimeters.
This module converts them to the convention used by LagerNVS:

* column-vector camera-to-world matrices;
* right-handed world coordinates;
* OpenCV camera coordinates (x right, y down, z forward);
* translation measured in meters;
* intrinsics represented as pixel-space ``(fx, fy, cx, cy)``.

Unlike the static NVS ``BaseDataset``, one item is a rectangular synchronized
grid with shape ``time x camera``.  Camera poses are returned once because all
SynCamVideo cameras are stationary.  Keeping this grid intact is essential for
supervising a camera-independent dynamic state at each target time.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import torch
import torch.nn.functional as F

from data import camera_utils
from data.camera_conventions import (
    parse_unreal_matrix,
    physical_intrinsics_fxfycxcy,
    unreal_matrix_to_opencv_c2w,
)
from data.view_time_selector import (
    ContextSamplingSchedule,
    SynchronizedViewTimeSelector,
    SparseSpaceTimeCoordinates,
)


DEFAULT_ROOT = Path("datasets/SynCamVideo-Dataset")


@dataclass(frozen=True)
class SynCamScene:
    """Filesystem record for one dynamic scene."""

    name: str
    directory: Path
    videos_directory: Path
    camera_path: Path


def _resolve_dataset_root(root: str | Path) -> Path:
    root = Path(root).expanduser().resolve()
    candidates = (root, root / "SynCamVideo-Dataset")
    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "val").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find SynCamVideo train/val under {root}; checked {candidates}"
    )


def _uniform_indices(total: int, count: int) -> torch.Tensor:
    if count == total:
        return torch.arange(total, dtype=torch.long)
    indices = torch.linspace(0, total - 1, count).round().long()
    if torch.unique(indices).numel() != count:
        raise RuntimeError(f"Uniform sampling produced duplicate indices: {indices.tolist()}")
    return indices


class SynCamVideoDataset(torch.utils.data.Dataset):
    """Return synchronized rectangular time-camera grids.

    Args:
        root: Outer download directory or the nested directory containing
            ``train`` and ``val``.
        split: ``train`` or ``val``.
        image_size: Output ``(height, width)``.  Images are center-cropped to
            preserve aspect ratio and intrinsics are adjusted consistently.
        num_cameras: Number of the ten synchronized cameras per item.
        num_times: Number of the 81 synchronized frames per item.
        sampling: ``random`` or ``uniform``.  Random sampling uses the current
            PyTorch worker RNG, so DataLoader worker seeding remains effective.
        camera_indices/time_indices: Optional explicit zero-based selections;
            when present, they override the corresponding count and sampling.
    """

    source_image_hw = (1280, 1280)
    source_num_frames = 81
    source_fps = 15.0
    source_num_cameras = 10
    focal_length_mm = 24.0
    sensor_hw_mm = (23.76, 23.76)
    camera_convention = "right-handed c2w; OpenCV local x-right y-down z-forward; meters"

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        num_cameras: int = 6,
        num_times: int = 8,
        sampling: str | None = None,
        camera_indices: Sequence[int] | None = None,
        time_indices: Sequence[int] | None = None,
        time_window_stride: int | None = None,
        train_configuration: str = "f24_aperture5",
        scene_start: int = 0,
        max_scenes: int | None = None,
        validate_stationary_cameras: bool = True,
    ):
        super().__init__()
        self.root = _resolve_dataset_root(root)
        self.split = split.lower()
        if self.split not in ("train", "val", "validation"):
            raise ValueError(f"Unsupported split: {split}")
        self.image_size = tuple(int(x) for x in image_size)
        if any(x <= 0 or x % 8 != 0 for x in self.image_size):
            raise ValueError("image_size values must be positive multiples of 8")
        self.num_cameras = int(num_cameras)
        self.num_times = int(num_times)
        self.sampling = sampling or ("random" if self.split == "train" else "uniform")
        if self.sampling not in ("random", "uniform"):
            raise ValueError(f"Unsupported sampling mode: {self.sampling}")
        self.explicit_camera_indices = self._validate_explicit_indices(
            camera_indices, self.source_num_cameras, "camera"
        )
        self.explicit_time_indices = self._validate_explicit_indices(
            time_indices, self.source_num_frames, "time"
        )
        self.time_window_stride = (
            None if time_window_stride is None else int(time_window_stride)
        )
        if self.time_window_stride is not None:
            if self.time_window_stride < 1:
                raise ValueError("time_window_stride must be positive")
            span = (self.num_times - 1) * self.time_window_stride + 1
            if span > self.source_num_frames:
                raise ValueError(
                    f"num_times={self.num_times} with stride={self.time_window_stride} "
                    f"requires {span} frames, but SynCamVideo has {self.source_num_frames}"
                )
            if self.explicit_time_indices is not None:
                raise ValueError(
                    "time_window_stride and explicit time_indices are mutually exclusive"
                )
        if self.explicit_camera_indices is None and not 1 <= self.num_cameras <= 10:
            raise ValueError("num_cameras must be between 1 and 10")
        if self.explicit_time_indices is None and not 1 <= self.num_times <= 81:
            raise ValueError("num_times must be between 1 and 81")
        self.validate_stationary_cameras = bool(validate_stationary_cameras)
        self._camera_cache: dict[Path, tuple[list[str], torch.Tensor]] = {}

        self.scenes = self._discover_scenes(train_configuration)
        start = max(0, int(scene_start))
        self.scenes = self.scenes[start:]
        if max_scenes is not None:
            self.scenes = self.scenes[: int(max_scenes)]
        if not self.scenes:
            raise RuntimeError(f"No SynCamVideo scenes found for split={self.split}")

        source_intrinsics = physical_intrinsics_fxfycxcy(
            self.source_image_hw,
            self.focal_length_mm,
            self.sensor_hw_mm,
        )
        crop_hw = camera_utils.get_full_res_crop_dims_constant_ar(
            self.source_image_hw, self.image_size
        )
        self.crop_hw = tuple(int(x) for x in crop_hw)
        self.output_intrinsics = torch.tensor(
            camera_utils.adjust_intrinsics_for_crop_and_resize(
                source_intrinsics,
                self.source_image_hw,
                self.crop_hw,
                self.image_size,
            ),
            dtype=torch.float32,
        )

    @staticmethod
    def _validate_explicit_indices(indices, total, label):
        if indices is None:
            return None
        result = torch.tensor(list(indices), dtype=torch.long)
        if result.ndim != 1 or result.numel() == 0:
            raise ValueError(f"Explicit {label} indices must be a non-empty sequence")
        if result.min() < 0 or result.max() >= total:
            raise IndexError(f"Explicit {label} indices must lie in [0, {total - 1}]")
        if torch.unique(result).numel() != result.numel():
            raise ValueError(f"Explicit {label} indices must not contain duplicates")
        return result

    def _discover_scenes(self, train_configuration: str) -> list[SynCamScene]:
        split_name = "val" if self.split == "validation" else self.split
        split_root = self.root / split_name
        if split_name == "train":
            search_root = split_root / train_configuration
            candidates = sorted(path for path in search_root.iterdir() if path.is_dir())
        else:
            candidates = sorted(path for path in split_root.iterdir() if path.is_dir())

        scenes = []
        for scene_dir in candidates:
            videos_dir = scene_dir / "videos"
            camera_path = scene_dir / "cameras" / "camera_extrinsics.json"
            if not videos_dir.is_dir() or not camera_path.is_file():
                continue
            video_paths = sorted(videos_dir.glob("cam*.mp4"))
            if len(video_paths) != self.source_num_cameras:
                continue
            relative_name = str(scene_dir.relative_to(split_root))
            scenes.append(
                SynCamScene(relative_name, scene_dir, videos_dir, camera_path)
            )
        return scenes

    def __len__(self) -> int:
        return len(self.scenes)

    def _select_indices(self, total: int, count: int, explicit) -> torch.Tensor:
        if explicit is not None:
            return explicit.clone()
        if self.sampling == "uniform":
            return _uniform_indices(total, count)
        return torch.randperm(total)[:count].sort().values

    def _resolve_scene_intrinsics(self, scene: SynCamScene) -> torch.Tensor:
        """Return the intrinsics used for a scene's observations.

        Fixed-camera datasets share one focal length across every camera, so
        this is the single ``[4]`` ``output_intrinsics`` row.  Datasets with
        per-camera focal lengths (Syn4D) override this to return ``[V, 4]``.
        """

        return self.output_intrinsics

    def _load_scene_cameras(self, scene: SynCamScene) -> tuple[list[str], torch.Tensor]:
        if scene.camera_path in self._camera_cache:
            return self._camera_cache[scene.camera_path]
        with scene.camera_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if len(payload) != self.source_num_frames:
            raise ValueError(
                f"{scene.camera_path} has {len(payload)} frames, expected {self.source_num_frames}"
            )
        first_key = "frame0"
        last_key = f"frame{self.source_num_frames - 1}"
        if first_key not in payload or last_key not in payload:
            raise KeyError(f"Camera JSON lacks {first_key} or {last_key}: {scene.camera_path}")
        camera_names = sorted(payload[first_key], key=lambda name: int(name[3:]))
        if len(camera_names) != self.source_num_cameras:
            raise ValueError(f"Expected ten cameras, found {camera_names}")

        cameras = []
        for camera_name in camera_names:
            first_matrix = parse_unreal_matrix(payload[first_key][camera_name])
            if self.validate_stationary_cameras:
                last_matrix = parse_unreal_matrix(payload[last_key][camera_name])
                if not torch.allclose(first_matrix, last_matrix, atol=1e-5, rtol=1e-5):
                    raise ValueError(
                        f"Camera {camera_name} moves between frame0 and frame80 in {scene.name}"
                    )
            c2w = unreal_matrix_to_opencv_c2w(first_matrix)
            rotation = c2w[:3, :3]
            if not torch.allclose(rotation.T @ rotation, torch.eye(3), atol=2e-4, rtol=2e-4):
                raise ValueError(f"Non-orthonormal rotation for {scene.name}/{camera_name}")
            if not torch.isclose(torch.det(rotation), torch.tensor(1.0), atol=2e-4, rtol=2e-4):
                raise ValueError(f"Mirrored camera rotation for {scene.name}/{camera_name}")
            cameras.append(c2w)
        result = camera_names, torch.stack(cameras)
        self._camera_cache[scene.camera_path] = result
        return result

    @staticmethod
    def _read_frames(video_path: Path, frame_indices: Sequence[int]) -> torch.Tensor:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frames = []
        try:
            for frame_index in frame_indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, frame_bgr = capture.read()
                if not ok or frame_bgr is None:
                    raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(frame_rgb).permute(2, 0, 1))
        finally:
            capture.release()
        return torch.stack(frames).float().div_(255.0)

    def _crop_and_resize(self, images: torch.Tensor) -> torch.Tensor:
        crop_h, crop_w = self.crop_hw
        source_h, source_w = images.shape[-2:]
        if (source_h, source_w) != self.source_image_hw:
            raise ValueError(
                f"Expected source images {self.source_image_hw}, got {(source_h, source_w)}"
            )
        top = (source_h - crop_h) // 2
        left = (source_w - crop_w) // 2
        images = images[..., top : top + crop_h, left : left + crop_w]
        if (crop_h, crop_w) != self.image_size:
            images = F.interpolate(
                images,
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return images.clamp_(0.0, 1.0)

    def __getitem__(self, index: int) -> dict[str, object]:
        scene = self.scenes[index]
        camera_positions = self._select_indices(
            self.source_num_cameras, self.num_cameras, self.explicit_camera_indices
        )
        if self.time_window_stride is None:
            time_indices = self._select_indices(
                self.source_num_frames, self.num_times, self.explicit_time_indices
            )
        else:
            span = (self.num_times - 1) * self.time_window_stride + 1
            if self.sampling == "random":
                start = int(torch.randint(self.source_num_frames - span + 1, (1,)))
            else:
                start = (self.source_num_frames - span) // 2
            time_indices = start + torch.arange(self.num_times) * self.time_window_stride
        camera_names, all_c2w = self._load_scene_cameras(scene)
        selected_names = [camera_names[int(position)] for position in camera_positions]

        per_camera = []
        for camera_name in selected_names:
            video_path = scene.videos_directory / f"{camera_name}.mp4"
            per_camera.append(self._read_frames(video_path, time_indices.tolist()))
        # Each per-camera tensor is T,C,H,W.  Stack on camera axis to preserve
        # the explicit synchronized T x V grid.
        images = torch.stack(per_camera, dim=1)
        t, v, channels, h, w = images.shape
        images = self._crop_and_resize(images.reshape(t * v, channels, h, w))
        images = images.reshape(t, v, channels, *self.image_size)

        c2w = all_c2w[camera_positions]
        intrinsics = self.output_intrinsics[None].expand(len(camera_positions), -1).clone()
        normalized_time = time_indices.float() / float(self.source_num_frames - 1)
        timestamps_seconds = time_indices.float() / self.source_fps
        return {
            "images": images,
            "c2w": c2w,
            "intrinsics": intrinsics,
            "time_indices": time_indices,
            "times": normalized_time,
            "timestamps_seconds": timestamps_seconds,
            "camera_indices": camera_positions,
            "camera_names": selected_names,
            "scene_name": scene.name,
            "fps": torch.tensor(self.source_fps, dtype=torch.float32),
            "source_image_hw": torch.tensor(self.source_image_hw, dtype=torch.long),
            "output_image_hw": torch.tensor(self.image_size, dtype=torch.long),
        }


class SynCamMotionDataset(torch.utils.data.Dataset):
    """Virtual dataset of scene-local sparse space-time tasks.

    ``selector`` owns the raw View-Time sampling policy.  This dataset only
    resolves the selected coordinates into frames, camera metadata and model
    tensors.  Sampling arguments remain as a compatibility fallback for
    callers that do not explicitly inject a selector.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        image_size: tuple[int, int] = (256, 256),
        samples_per_epoch: int = 4096,
        scene_start: int = 0,
        max_scenes: int | None = None,
        train_configuration: str = "f24_aperture5",
        num_context: int = 4,
        num_target_times: int = 2,
        num_target_cameras: int = 4,
        num_sampled_views: int | None = None,
        min_time_stride: int = 1,
        max_time_stride: int = 3,
        path_points: int = 8,
        context_positions: Sequence[int] | None = None,
        target_positions: Sequence[int] | None = None,
        time_normalization: str = "source_range",
        min_time_span: int | None = None,
        max_time_span: int | None = None,
        min_time_gap: int = 1,
        max_time_gap: int | None = None,
        time_sampling_mode: str | None = None,
        view_sampling_mode: str = "random_points",
        supervise_all_state_times: bool = False,
        context_sampling_schedule: ContextSamplingSchedule | None = None,
        selector: SynchronizedViewTimeSelector | None = None,
        base_cls: type = SynCamVideoDataset,
    ):
        self.base = base_cls(
            root=root,
            split=split,
            image_size=image_size,
            num_cameras=1,
            num_times=1,
            sampling="random",
            train_configuration=train_configuration,
            scene_start=scene_start,
            max_scenes=max_scenes,
        )
        self.samples_per_epoch = int(samples_per_epoch)
        if self.samples_per_epoch < 1:
            raise ValueError("samples_per_epoch must be positive.")
        self.selector = selector or SynchronizedViewTimeSelector(
            num_context=num_context,
            num_target_times=num_target_times,
            num_target_cameras=num_target_cameras,
            num_sampled_views=num_sampled_views,
            min_time_stride=min_time_stride,
            max_time_stride=max_time_stride,
            path_points=path_points,
            context_positions=context_positions,
            target_positions=target_positions,
            min_time_span=min_time_span,
            max_time_span=max_time_span,
            min_time_gap=min_time_gap,
            max_time_gap=max_time_gap,
            time_sampling_mode=time_sampling_mode,
            view_sampling_mode=view_sampling_mode,
        )
        self.num_context = self.selector.num_context
        self.num_target_times = self.selector.num_target_times
        self.num_target_cameras = self.selector.num_target_cameras
        self.path_points = self.selector.path_points
        self.time_normalization = str(time_normalization)
        self.supervise_all_state_times = bool(supervise_all_state_times)
        self.context_sampling_schedule = context_sampling_schedule
        if self.time_normalization not in ("source_range", "context_range"):
            raise ValueError(
                "time_normalization must be 'source_range' or 'context_range'."
            )

    @property
    def num_scenes(self) -> int:
        return len(self.base.scenes)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_coordinates(
        self, scene_index: int, coordinates: SparseSpaceTimeCoordinates
    ) -> dict[str, object]:
        scene = self.base.scenes[scene_index]
        scene_num_frames = int(
            getattr(scene, "num_frames", self.base.source_num_frames)
        )
        camera_names, all_c2w = self.base._load_scene_cameras(scene)
        state_time_indices = sorted(
            set(coordinates.context_times) | set(coordinates.target_times)
        )
        supervision_time_indices = (
            state_time_indices
            if self.supervise_all_state_times
            else list(coordinates.target_times)
        )
        times_by_camera: dict[int, set[int]] = {}
        for camera, time in zip(
            coordinates.context_cameras, coordinates.context_times
        ):
            times_by_camera.setdefault(camera, set()).add(time)
        for camera in coordinates.target_cameras:
            times_by_camera.setdefault(camera, set()).update(supervision_time_indices)

        image_by_coordinate: dict[tuple[int, int], torch.Tensor] = {}
        for camera, time_set in times_by_camera.items():
            times = sorted(time_set)
            frames = self.base._read_frames(
                scene.videos_directory / f"{camera_names[camera]}.mp4", times
            )
            frames = self.base._crop_and_resize(frames)
            image_by_coordinate.update(
                {(camera, time): frame for time, frame in zip(times, frames)}
            )

        context_images = torch.stack(
            [
                image_by_coordinate[(camera, time)]
                for camera, time in zip(
                    coordinates.context_cameras, coordinates.context_times
                )
            ]
        )
        target_images = torch.stack(
            [
                torch.stack(
                    [
                        image_by_coordinate[(camera, time)]
                        for camera in coordinates.target_cameras
                    ]
                )
                for time in supervision_time_indices
            ]
        )
        intrinsics = self.base._resolve_scene_intrinsics(scene)
        context_times = torch.tensor(coordinates.context_times).float()
        target_times = torch.tensor(coordinates.target_times).float()
        if self.time_normalization == "context_range":
            time_min = context_times.min()
            time_span = (context_times.max() - time_min).clamp_min(1.0)
            context_times = (context_times - time_min) / time_span
            target_times = (target_times - time_min) / time_span
        else:
            context_times = context_times / float(scene_num_frames - 1)
            target_times = target_times / float(scene_num_frames - 1)
        state_time_indices_tensor = torch.tensor(state_time_indices)
        if self.time_normalization == "context_range":
            state_times = (
                state_time_indices_tensor.float()
                - float(min(coordinates.context_times))
            ) / float(max(1, max(coordinates.context_times) - min(coordinates.context_times)))
        else:
            state_times = state_time_indices_tensor.float() / float(scene_num_frames - 1)
        context_state_positions = torch.tensor(
            [state_time_indices.index(time) for time in coordinates.context_times]
        )
        target_state_positions = torch.tensor(
            [state_time_indices.index(time) for time in coordinates.target_times]
        )
        supervision_times = (
            state_times if self.supervise_all_state_times else target_times
        )
        pose_result = self._resolve_camera_poses(
            all_c2w, intrinsics, coordinates, supervision_time_indices
        )
        return {
            "context_images": context_images,
            "target_images": target_images,
            **pose_result,
            "context_times": context_times,
            "target_times": target_times,
            "state_times": state_times,
            "supervision_times": supervision_times,
            "context_time_indices": torch.tensor(coordinates.context_times),
            "target_time_indices": torch.tensor(coordinates.target_times),
            "state_time_indices": state_time_indices_tensor,
            "supervision_time_indices": torch.tensor(supervision_time_indices),
            "context_state_positions": context_state_positions,
            "target_state_positions": target_state_positions,
            "context_camera_indices": torch.tensor(coordinates.context_cameras),
            "target_camera_indices": torch.tensor(coordinates.target_cameras),
            "scene_name": scene.name,
            "context_sampling_mode": coordinates.context_mode,
        }

    def _resolve_camera_poses(
        self,
        all_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        coordinates: SparseSpaceTimeCoordinates,
        supervision_time_indices: list[int],
    ) -> dict[str, torch.Tensor]:
        """Map (camera, time) coordinates to per-observation camera poses.

        Fixed-camera datasets resolve poses by camera index alone, so the
        returned tensors have shape ``[C, 4, 4]`` / ``[V, 4, 4]`` and intrinsics
        ``[C, 4]`` / ``[V, 4]``.  Moving-camera datasets override this hook to
        index ``all_c2w`` by ``(time, camera)`` and return ``[T, V, 4, 4]``
        target poses instead, where ``T == len(supervision_time_indices)`` so the
        target pose axis aligns with ``target_images``.
        """

        return {
            "context_c2w": all_c2w[list(coordinates.context_cameras)],
            "target_c2w": all_c2w[list(coordinates.target_cameras)],
            "context_intrinsics": intrinsics[None]
            .expand(len(coordinates.context_cameras), -1)
            .clone(),
            "target_intrinsics": intrinsics[None]
            .expand(len(coordinates.target_cameras), -1)
            .clone(),
        }

    def __getitem__(self, index: int) -> dict[str, object]:
        # DataLoader independently seeds torch in every worker. Drawing a seed
        # here gives fresh coordinates each epoch while index modulo scene count
        # retains deterministic full-scene coverage under DistributedSampler.
        # The step-annotated batch sampler passes ``(sample_index, step)``.
        # Plain integer indexing remains supported for legacy callers/tests.
        if isinstance(index, (tuple, list)):
            sample_index = int(index[0])
            training_step = int(index[1])
        else:
            sample_index = int(index)
            training_step = 0
        rng = random.Random(int(torch.randint(0, 2**31 - 1, ()).item()))
        selected_mode = self.selector.context_mode
        stage_name = "fixed"
        if self.context_sampling_schedule is not None:
            selected_mode, stage = self.context_sampling_schedule.sample_mode(
                rng, training_step
            )
            stage_name = stage.name
        scene_index = sample_index % self.num_scenes
        scene_num_frames = int(
            getattr(
                self.base.scenes[scene_index],
                "num_frames",
                self.base.source_num_frames,
            )
        )
        coordinates = self.selector.sample(
            rng,
            num_frames=scene_num_frames,
            num_cameras=self.base.source_num_cameras,
            context_mode=selected_mode,
        )
        sample = self._load_coordinates(scene_index, coordinates)
        sample["context_sampling_stage"] = stage_name
        sample["context_sampling_step"] = torch.tensor(training_step, dtype=torch.long)
        return sample
