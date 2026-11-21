"""MultiCamVideo (ReCamMaster) moving-camera dataset loader.

Directory layout is byte-for-byte identical to :mod:`data.sources.syncam_video_dataset`
(``train/{fXX_apertureY}/sceneN/{videos,cameras}`` and a flat ``val`` directory), so
discovery, frame reading and cropping are inherited unchanged.  The one difference is
semantic: the ten cameras *move*.  ``camera_extrinsics.json`` stores a distinct Unreal
row-vector matrix per frame per camera (81 frames), which this module parses into a
per-frame ``[T, V, 4, 4]`` camera-to-world tensor.

Focal length is encoded in the train configuration name (``f50_aperture2.4`` -> 50 mm);
sensor is the documented 23.76 mm filmback, matching SynCamVideo.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from data.camera_conventions import (
    parse_unreal_matrix,
    unreal_matrix_to_opencv_c2w,
)
from data.sources.syncam_video_dataset import (
    SynCamVideoDataset,
    SynCamMotionDataset,
)
from data.view_time_selector import SparseSpaceTimeCoordinates


DEFAULT_ROOT = Path("datasets/MultiCamVideo-Dataset")


def _focal_from_configuration(train_configuration: str) -> float:
    match = re.match(r"f(\d+)_aperture", str(train_configuration))
    if match is None:
        raise ValueError(
            f"Could not parse focal length from train_configuration "
            f"{train_configuration!r}; expected e.g. 'f50_aperture2.4'"
        )
    return float(match.group(1))


class MultiCamVideoDataset(SynCamVideoDataset):
    """SynCamVideo layout with per-frame (moving) camera poses."""

    source_image_hw = (1280, 1280)
    source_num_frames = 81
    source_fps = 15.0
    source_num_cameras = 10
    sensor_hw_mm = (23.76, 23.76)
    camera_convention = (
        "moving cameras; right-handed c2w; OpenCV local x-right y-down z-forward; meters"
    )

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        num_cameras: int = 6,
        num_times: int = 8,
        sampling: str | None = None,
        camera_indices=None,
        time_indices=None,
        time_window_stride: int | None = None,
        train_configuration: str = "f50_aperture2.4",
        scene_start: int = 0,
        max_scenes: int | None = None,
        validate_stationary_cameras: bool = False,
        focal_length_mm: float | None = None,
    ):
        self.focal_length_mm = (
            float(focal_length_mm)
            if focal_length_mm is not None
            else _focal_from_configuration(train_configuration)
        )
        super().__init__(
            root=root,
            split=split,
            image_size=image_size,
            num_cameras=num_cameras,
            num_times=num_times,
            sampling=sampling,
            camera_indices=camera_indices,
            time_indices=time_indices,
            time_window_stride=time_window_stride,
            train_configuration=train_configuration,
            scene_start=scene_start,
            max_scenes=max_scenes,
            validate_stationary_cameras=False,
        )

    def _load_scene_cameras(self, scene) -> tuple[list[str], torch.Tensor]:
        if scene.camera_path in self._camera_cache:
            return self._camera_cache[scene.camera_path]
        with scene.camera_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if len(payload) != self.source_num_frames:
            raise ValueError(
                f"{scene.camera_path} has {len(payload)} frames, "
                f"expected {self.source_num_frames}"
            )
        frame_keys = sorted(payload.keys(), key=lambda key: int(key[5:]))
        camera_names = sorted(payload[frame_keys[0]], key=lambda name: int(name[3:]))
        if len(camera_names) != self.source_num_cameras:
            raise ValueError(f"Expected ten cameras, found {camera_names}")

        frames = []
        for frame_key in frame_keys:
            poses = torch.stack(
                [
                    unreal_matrix_to_opencv_c2w(
                        parse_unreal_matrix(payload[frame_key][name])
                    )
                    for name in camera_names
                ]
            )
            frames.append(poses)
        result = camera_names, torch.stack(frames)  # [T, V, 4, 4]
        self._camera_cache[scene.camera_path] = result
        return result


class MultiCamMotionDataset(SynCamMotionDataset):
    """Sparse space-time task wrapper over the moving-camera MultiCamVideo base."""

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        *args,
        base_cls: type = MultiCamVideoDataset,
        **kwargs,
    ):
        super().__init__(root=root, *args, base_cls=base_cls, **kwargs)

    def _resolve_camera_poses(
        self,
        all_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        coordinates: SparseSpaceTimeCoordinates,
        supervision_time_indices: list[int],
    ) -> dict[str, torch.Tensor]:
        """Resolve per-(time, camera) poses for moving cameras.

        ``all_c2w`` is ``[T, V, 4, 4]``.  Context poses are indexed by each
        observation's own ``(camera, time)``; target poses are indexed over the
        supervision time axis so they align with ``target_images``.  Intrinsics
        remain a single shared ``[4]`` row because all ten cameras share one
        focal length.
        """

        context_c2w = torch.stack(
            [
                all_c2w[t, c]
                for c, t in zip(
                    coordinates.context_cameras, coordinates.context_times
                )
            ]
        )
        target_cameras = list(coordinates.target_cameras)
        target_c2w = torch.stack(
            [
                torch.stack([all_c2w[t, c] for c in target_cameras])
                for t in supervision_time_indices
            ]
        )
        return {
            "context_c2w": context_c2w,
            "target_c2w": target_c2w,
            "context_intrinsics": intrinsics[None]
            .expand(len(coordinates.context_cameras), -1)
            .clone(),
            "target_intrinsics": intrinsics[None, None]
            .expand(len(supervision_time_indices), len(target_cameras), -1)
            .clone(),
        }
