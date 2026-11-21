"""Calibrated four-camera EgoExo4D loader for Motion Basis training.

The extracted RGB frames are synchronized 30 FPS GoPro views.  Each take has
static per-camera world poses and KANNALA-BRANDT K3 calibration in
``takes/<take>/trajectory/gopro_calibs.csv``.  We use cam01--cam04, rectify the
fisheye images to a centered square pinhole camera, and expose the result via
the same sparse space-time contract as SynCamVideo.
"""

from __future__ import annotations

import csv
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from data.sources.syncam_video_dataset import SynCamMotionDataset


DEFAULT_ROOT = Path("datasets/EgoExo4D")
FRAME_PATTERN = re.compile(r"frame_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
CAMERA_NAMES = ("cam01", "cam02", "cam03", "cam04")


@dataclass(frozen=True)
class EgoExo4DScene:
    name: str
    directory: Path
    videos_directory: Path
    camera_path: Path
    camera_names: tuple[str, ...]
    num_frames: int


def _quaternion_xyzw_to_rotation(values: list[float]) -> torch.Tensor:
    q = torch.tensor(values, dtype=torch.float64)
    q = q / q.norm().clamp_min(1e-12)
    x, y, z, w = q.unbind()
    rotation = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        )
    ).reshape(3, 3)
    return rotation.float()


class EgoExo4DVideoDataset(torch.utils.data.Dataset):
    """Static calibrated four-camera takes backed by extracted JPEG frames."""

    source_image_hw = (448, 796)
    source_fps = 30.0
    source_num_cameras = 4
    # Every scene carries its own true length; this is only a compatibility fallback.
    source_num_frames = 1
    rectification_cache_cameras = 16
    camera_convention = (
        "static c2w from EgoExo4D T_world_cam; OpenCV local x-right y-down "
        "z-forward; meters; fisheye rectified to pinhole"
    )

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        num_cameras: int = 1,
        num_times: int = 1,
        sampling: str | None = None,
        camera_indices=None,
        time_indices=None,
        time_window_stride: int | None = None,
        train_configuration: str | None = None,
        scene_start: int = 0,
        max_scenes: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        root = Path(root).expanduser().resolve()
        if root.name == "EgoExo4D_frames":
            self.dataset_root = root.parent
            self.frames_root = root
        else:
            self.dataset_root = root
            self.frames_root = root / "EgoExo4D_frames"
        self.takes_root = self.dataset_root / "takes"
        if not self.frames_root.is_dir() or not self.takes_root.is_dir():
            raise FileNotFoundError(
                f"Expected EgoExo4D_frames and takes under {self.dataset_root}"
            )
        self.root = self.frames_root
        self.split = str(split).lower()
        if self.split not in ("train", "val", "validation"):
            raise ValueError(f"Unsupported split: {split}")
        self.image_size = tuple(int(value) for value in image_size)
        if self.image_size[0] != self.image_size[1]:
            raise ValueError("EgoExo4D rectification currently requires square output")
        self.num_cameras = int(num_cameras)
        self.num_times = int(num_times)
        self.sampling = sampling or "random"
        self.explicit_camera_indices = camera_indices
        self.explicit_time_indices = time_indices
        self.time_window_stride = time_window_stride
        self.crop_hw = self.image_size
        self.output_intrinsics = None
        self._camera_cache: dict[Path, tuple[list[str], torch.Tensor]] = {}
        self._intrinsics_cache: dict[Path, torch.Tensor] = {}
        # Persist only small calibration matrices for all takes. Dense maps
        # are generated on demand and bounded to 32 MiB at 512x512 per worker.
        self._rectification_parameters: dict[
            tuple[Path, str], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._rectification_maps: OrderedDict[
            tuple[Path, str], tuple[np.ndarray, np.ndarray]
        ] = OrderedDict()

        scenes = self._discover_scenes()
        # Deterministic take-level holdout while retaining most data for training.
        split_at = max(1, int(round(0.95 * len(scenes))))
        scenes = scenes[split_at:] if self.split in ("val", "validation") else scenes[:split_at]
        scenes = scenes[max(0, int(scene_start)) :]
        if max_scenes is not None:
            scenes = scenes[: int(max_scenes)]
        if not scenes:
            raise RuntimeError(f"No calibrated EgoExo4D scenes for split={self.split}")
        self.scenes = scenes

    def _discover_scenes(self) -> list[EgoExo4DScene]:
        scenes = []
        for scene_dir in sorted(path for path in self.frames_root.iterdir() if path.is_dir()):
            calibration_path = (
                self.takes_root / scene_dir.name / "trajectory" / "gopro_calibs.csv"
            )
            camera_dirs = [scene_dir / name for name in CAMERA_NAMES]
            if not calibration_path.is_file() or not all(path.is_dir() for path in camera_dirs):
                continue
            with calibration_path.open("r", newline="", encoding="utf-8") as handle:
                calibrated = {row["cam_uid"] for row in csv.DictReader(handle)}
            if not set(CAMERA_NAMES).issubset(calibrated):
                continue
            frame_count = sum(
                1
                for path in camera_dirs[0].iterdir()
                if path.is_file() and FRAME_PATTERN.fullmatch(path.name)
            )
            if frame_count < 97:
                continue
            last_name = f"frame_{frame_count:06d}.jpg"
            if not all((path / "frame_000001.jpg").is_file() and (path / last_name).is_file() for path in camera_dirs):
                continue
            scenes.append(
                EgoExo4DScene(
                    name=scene_dir.name,
                    directory=scene_dir,
                    videos_directory=scene_dir,
                    camera_path=calibration_path,
                    camera_names=CAMERA_NAMES,
                    num_frames=frame_count,
                )
            )
        return scenes

    def __len__(self) -> int:
        return len(self.scenes)

    def _load_scene_cameras(
        self, scene: EgoExo4DScene
    ) -> tuple[list[str], torch.Tensor]:
        if scene.camera_path in self._camera_cache:
            return self._camera_cache[scene.camera_path]
        with scene.camera_path.open("r", newline="", encoding="utf-8") as handle:
            rows = {row["cam_uid"]: row for row in csv.DictReader(handle)}

        c2ws = []
        output_intrinsics = []
        source_h, source_w = self.source_image_hw
        output_h, output_w = self.image_size
        for camera_name in scene.camera_names:
            row = rows[camera_name]
            rotation = _quaternion_xyzw_to_rotation(
                [
                    float(row["qx_world_cam"]),
                    float(row["qy_world_cam"]),
                    float(row["qz_world_cam"]),
                    float(row["qw_world_cam"]),
                ]
            )
            c2w = torch.eye(4, dtype=torch.float32)
            c2w[:3, :3] = rotation
            c2w[:3, 3] = torch.tensor(
                [
                    float(row["tx_world_cam"]),
                    float(row["ty_world_cam"]),
                    float(row["tz_world_cam"]),
                ],
                dtype=torch.float32,
            )
            if not torch.isclose(torch.det(rotation), torch.tensor(1.0), atol=2e-4):
                raise ValueError(f"Invalid rotation for {scene.name}/{camera_name}")
            c2ws.append(c2w)

            calibration_w = float(row["image_width"])
            calibration_h = float(row["image_height"])
            sx, sy = source_w / calibration_w, source_h / calibration_h
            fx = float(row["intrinsics_0"]) * sx
            fy = float(row["intrinsics_1"]) * sy
            cx = float(row["intrinsics_2"]) * sx
            cy = float(row["intrinsics_3"]) * sy
            source_k = np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            distortion = np.array(
                [float(row[f"intrinsics_{index}"]) for index in range(4, 8)],
                dtype=np.float64,
            )
            # Match a centered 448x448 crop, then scale it to the requested square.
            output_focal = min(fx, fy) * output_h / source_h
            output_k = np.array(
                [
                    [output_focal, 0.0, output_w / 2.0],
                    [0.0, output_focal, output_h / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            self._rectification_parameters[(scene.directory, camera_name)] = (
                source_k, distortion, output_k
            )
            output_intrinsics.append(
                torch.tensor(
                    [output_focal, output_focal, output_w / 2.0, output_h / 2.0],
                    dtype=torch.float32,
                )
            )

        result = list(scene.camera_names), torch.stack(c2ws)
        self._camera_cache[scene.camera_path] = result
        self._intrinsics_cache[scene.camera_path] = torch.stack(output_intrinsics)
        return result

    def _resolve_scene_intrinsics(self, scene: EgoExo4DScene) -> torch.Tensor:
        if scene.camera_path not in self._intrinsics_cache:
            self._load_scene_cameras(scene)
        return self._intrinsics_cache[scene.camera_path]

    def _maps_for_camera(
        self, scene_directory: Path, camera_name: str
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (scene_directory, camera_name)
        if key in self._rectification_maps:
            self._rectification_maps.move_to_end(key)
            return self._rectification_maps[key]
        source_k, distortion, output_k = self._rectification_parameters[key]
        output_h, output_w = self.image_size
        maps = cv2.fisheye.initUndistortRectifyMap(
            source_k,
            distortion,
            np.eye(3, dtype=np.float64),
            output_k,
            (output_w, output_h),
            cv2.CV_32FC1,
        )
        self._rectification_maps[key] = maps
        while len(self._rectification_maps) > self.rectification_cache_cameras:
            self._rectification_maps.popitem(last=False)
        return maps

    def _read_frames(self, pseudo_video_path: Path, frame_indices) -> torch.Tensor:
        camera_name = pseudo_video_path.stem
        camera_dir = pseudo_video_path.parent / camera_name
        maps = self._maps_for_camera(pseudo_video_path.parent, camera_name)
        frames = []
        for frame_index in frame_indices:
            path = camera_dir / f"frame_{int(frame_index) + 1:06d}.jpg"
            frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise RuntimeError(f"Could not read EgoExo4D frame: {path}")
            rectified = cv2.remap(
                frame_bgr,
                maps[0],
                maps[1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            frame_rgb = cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(frame_rgb).permute(2, 0, 1))
        return torch.stack(frames).float().div_(255.0)

    def _crop_and_resize(self, images: torch.Tensor) -> torch.Tensor:
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(
                f"Expected rectified images {self.image_size}, got {tuple(images.shape[-2:])}"
            )
        return images.clamp_(0.0, 1.0)


class EgoExoMotionDataset(SynCamMotionDataset):
    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        *args,
        base_cls: type = EgoExo4DVideoDataset,
        **kwargs,
    ) -> None:
        super().__init__(root=root, *args, base_cls=base_cls, **kwargs)

    def _resolve_camera_poses(
        self,
        all_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        coordinates,
        supervision_time_indices: list[int],
    ) -> dict[str, torch.Tensor]:
        context_cameras = list(coordinates.context_cameras)
        target_cameras = list(coordinates.target_cameras)
        return {
            "context_c2w": all_c2w[context_cameras],
            "target_c2w": all_c2w[target_cameras],
            "context_intrinsics": intrinsics[context_cameras],
            "target_intrinsics": intrinsics[target_cameras],
        }
