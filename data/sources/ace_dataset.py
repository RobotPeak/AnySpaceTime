"""ACE-Data-0 synchronized, calibrated eight-camera Motion Basis sources.

Room uses the released ZED exports and shared OpenCV ``T_c2w`` calibration
(millimeters, converted to meters). Table uses each take's eight-camera
Anipose TOML: Rodrigues ``rotation`` and ``translation`` map world to camera.
Table translations retain the TOML's native scale (its metadata has no units).
The four-camera omnidirectional JSON files are unrelated to the GoPro array.
Portrait exports of the affected Table GoPro are restored to calibration pixels.
Both streams are rectified with their OpenCV distortion model while resizing
to a centered crop. Frame counts come from MP4 headers, never Room's manifest
whose counts can describe the original video before the released crop.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from data.sources.syncam_video_dataset import SynCamMotionDataset


DEFAULT_ROOT = Path("datasets/ACE-Data-0")
ROOM_ROOT = DEFAULT_ROOT / "Room-scale"
TABLE_ROOT = DEFAULT_ROOT / "Table-scale"
ROOM_CAMERA_NAMES = tuple(f"zed_cam{i}" for i in range(8))


def _open_video(path: Path):
    # Do not let every DataLoader worker start an FFmpeg thread per CPU core.
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        capture = cv2.VideoCapture(
            str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
        )
    else:
        capture = cv2.VideoCapture(str(path))
    # Calibration refers to encoded pixels. Container display transforms must
    # not silently change the raster without updating the camera intrinsics.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return capture


@lru_cache(maxsize=8192)
def _probe_video(path: Path) -> tuple[int, float, int, int]:
    """Read only container metadata; cache it across train/val construction."""
    capture = _open_video(path)
    try:
        if not capture.isOpened():
            raise ValueError(f"unreadable video: {path}")
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            float(capture.get(cv2.CAP_PROP_FPS)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()


@dataclass(frozen=True)
class ACEScene:
    name: str
    directory: Path
    videos_directory: Path
    camera_path: Path
    camera_names: tuple[str, ...]
    video_paths: tuple[Path, ...]
    num_frames: int = 0
    video_rotations: tuple[int | None, ...] = ()


class _ACEVideoDataset(torch.utils.data.Dataset):
    source_image_hw = (1080, 1920)
    source_fps = 30.0
    source_num_cameras = 8
    source_num_frames = 1  # Every scene carries its actual synchronized length.
    scale_name: str
    min_frames = 97

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] = (512, 512),
        scene_start: int = 0,
        max_scenes: int | None = None,
        **_: object,
    ) -> None:
        super().__init__()
        root = Path(root).expanduser().resolve()
        self.root = root / self.scale_name if (root / self.scale_name).is_dir() else root
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        self.split = str(split).lower()
        if self.split not in ("train", "val", "validation", "all"):
            raise ValueError(f"Unsupported split: {split}")
        self.image_size = tuple(int(value) for value in image_size)
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions")
        self.crop_hw = self.image_size
        self._camera_cache = {}
        self._intrinsics_cache = {}
        self._calibration_cache = {}
        # Only maps, not video frames, persist. Bound memory for long runs with
        # many Table calibrations: 16 cameras = 32 MiB at 512 square per worker.
        self._rectification_maps = OrderedDict()
        self.excluded_scenes: dict[str, str] = {}

        candidates = self._discover_candidates()
        # Opening headers never decodes frames. A small pool hides network-disk
        # metadata latency without retaining captures in DataLoader workers.
        with ThreadPoolExecutor(max_workers=8) as pool:
            inspected = list(pool.map(self._inspect_scene, candidates))
        scenes = []
        for candidate, (scene, error) in zip(candidates, inspected):
            if scene is None:
                self.excluded_scenes[candidate.name] = error
            else:
                scenes.append(scene)
        self.total_valid_scenes = len(scenes)
        if self.excluded_scenes:
            warnings.warn(
                f"ACE {self.scale_name}: excluded {len(self.excluded_scenes)} takes; "
                f"first: {next(iter(self.excluded_scenes.items()))}",
                stacklevel=2,
            )
        # Stable take-level 5% holdout, spread over the take list instead of
        # reserving only the last recording sessions. No per-frame split.
        holdout_count = len(scenes) - max(1, int(round(0.95 * len(scenes))))
        ranked = sorted(scenes, key=lambda scene: hashlib.sha256(scene.name.encode()).digest())
        holdout = {scene.name for scene in ranked[:holdout_count]}
        if self.split != "all":
            is_val = self.split in ("val", "validation")
            scenes = [scene for scene in scenes if (scene.name in holdout) == is_val]
        scenes = scenes[max(0, int(scene_start)) :]
        if max_scenes is not None:
            scenes = scenes[: int(max_scenes)]
        if not scenes:
            raise RuntimeError(f"No complete calibrated ACE {self.scale_name} takes for {split}")
        self.scenes = scenes
        # SynCamMotionDataset supplies virtual <take>/<camera>.mp4 paths;
        # Table's actual storage has the camera and take directories reversed.
        self._video_lookup = {
            scene.videos_directory / f"{name}.mp4": (scene, index, path)
            for scene in scenes
            for index, (name, path) in enumerate(zip(scene.camera_names, scene.video_paths))
        }

    def __len__(self) -> int:
        return len(self.scenes)

    def _discover_candidates(self) -> list[ACEScene]:
        raise NotImplementedError

    def _read_calibration(self, scene: ACEScene) -> list[dict]:
        raise NotImplementedError

    def _inspect_scene(self, scene: ACEScene):
        try:
            if not all(path.is_file() for path in scene.video_paths):
                raise ValueError("missing one or more of the eight videos")
            calibrations = self._read_calibration(scene)
            if len(calibrations) != self.source_num_cameras:
                raise ValueError("incomplete eight-camera calibration")
            for calibration in calibrations:
                self._validate_calibration(calibration)
            metadata = [_probe_video(path) for path in scene.video_paths]
            counts = [item[0] for item in metadata]
            if min(counts) < self.min_frames:
                raise ValueError(f"fewer than {self.min_frames} synchronized frames: {counts}")
            if max(counts) - min(counts) > 1:
                raise ValueError(f"camera frame counts disagree: {counts}")
            rotations = []
            for name, (_, fps, width, height) in zip(scene.camera_names, metadata):
                if not np.isfinite(fps) or abs(fps - self.source_fps) > 0.01:
                    raise ValueError(f"expected 30 FPS synchronized exports, got {fps}")
                rotations.append(self._video_rotation(name, width, height))
            return replace(scene, num_frames=min(counts), video_rotations=tuple(rotations)), None
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
            return None, str(error)

    def _video_rotation(self, camera_name: str, width: int, height: int):
        if (height, width) != self.source_image_hw:
            raise ValueError(f"unexpected image size for {camera_name}: {(height, width)}")
        return None

    @staticmethod
    def _validate_calibration(calibration: dict) -> None:
        pose, k = calibration["c2w"], calibration["K"]
        if pose.shape != (4, 4) or k.shape != (3, 3):
            raise ValueError("invalid pose/intrinsics shape")
        if not all(np.isfinite(value).all() for value in (pose, k, calibration["dist"])):
            raise ValueError("non-finite calibration")
        rotation = pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=2e-4
        ):
            raise ValueError("camera rotation must be proper and orthonormal")
        if not np.allclose(pose[3], [0, 0, 0, 1]) or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("invalid homogeneous pose or focal length")
        if calibration["size"] != (1920, 1080):
            raise ValueError(f"unexpected calibration size: {calibration['size']}")

    def _load_scene_cameras(self, scene: ACEScene):
        if scene.camera_path not in self._camera_cache:
            calibrations = self._read_calibration(scene)
            self._calibration_cache[scene.camera_path] = calibrations
            self._camera_cache[scene.camera_path] = (
                list(scene.camera_names),
                torch.from_numpy(np.stack([item["c2w"] for item in calibrations])).float(),
            )
            self._intrinsics_cache[scene.camera_path] = torch.tensor(
                [self._output_intrinsics(item["K"]) for item in calibrations], dtype=torch.float32
            )
        return self._camera_cache[scene.camera_path]

    def _output_intrinsics(self, source_k: np.ndarray) -> list[float]:
        output_h, output_w = self.image_size
        source_h, source_w = self.source_image_hw
        scale = max(output_h / source_h, output_w / source_w)
        return [
            source_k[0, 0] * scale,
            source_k[1, 1] * scale,
            (source_k[0, 2] - source_w / 2) * scale + output_w / 2,
            (source_k[1, 2] - source_h / 2) * scale + output_h / 2,
        ]

    def _resolve_scene_intrinsics(self, scene: ACEScene) -> torch.Tensor:
        self._load_scene_cameras(scene)
        return self._intrinsics_cache[scene.camera_path]

    def _maps_for_camera(self, scene: ACEScene, camera_index: int):
        key = (scene.camera_path, camera_index)
        if key in self._rectification_maps:
            self._rectification_maps.move_to_end(key)
            return self._rectification_maps[key]
        self._load_scene_cameras(scene)
        calibration = self._calibration_cache[scene.camera_path][camera_index]
        fx, fy, cx, cy = self._output_intrinsics(calibration["K"])
        output_k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        maps = cv2.initUndistortRectifyMap(
            calibration["K"], calibration["dist"], np.eye(3), output_k,
            self.image_size[::-1], cv2.CV_32FC1,
        )
        self._rectification_maps[key] = maps
        if len(self._rectification_maps) > 16:
            self._rectification_maps.popitem(last=False)
        return maps

    def _read_frames(self, pseudo_video_path: Path, frame_indices) -> torch.Tensor:
        scene, camera_index, path = self._video_lookup[pseudo_video_path]
        indices = [int(index) for index in frame_indices]
        if not indices or min(indices) < 0 or max(indices) >= scene.num_frames:
            raise ValueError(f"frame indices outside synchronized take range: {indices}")
        maps = self._maps_for_camera(scene, camera_index)
        capture = _open_video(path)
        frames = {}
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Could not open ACE video: {path}")
            requested = sorted(set(indices))
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, requested[0]):
                raise RuntimeError(f"Could not seek ACE video: {path}")
            next_frame = requested[0]
            for frame_index in requested:
                # One seek per camera/window; sequentially decode the <=48
                # intervening frames instead of seeking to each B/P frame.
                while next_frame < frame_index:
                    if not capture.grab():
                        raise RuntimeError(f"Could not advance to frame {frame_index}: {path}")
                    next_frame += 1
                ok, frame = capture.read()
                next_frame += 1
                if not ok or frame is None:
                    raise RuntimeError(f"Could not read ACE frame {frame_index}: {path}")
                rotation = scene.video_rotations[camera_index]
                if rotation is not None:
                    frame = cv2.rotate(frame, rotation)
                rectified = cv2.remap(frame, *maps, interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)
                frames[frame_index] = torch.from_numpy(rgb).permute(2, 0, 1)
        finally:
            capture.release()
        return torch.stack([frames[index] for index in indices]).float().div_(255)

    def _crop_and_resize(self, images: torch.Tensor) -> torch.Tensor:
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError("ACE frames must already be rectified to image_size")
        return images


class ACERoomVideoDataset(_ACEVideoDataset):
    scale_name = "Room-scale"
    camera_convention = "static OpenCV c2w; OptiTrack Y-up world; millimeters converted to meters"

    def __init__(self, root: str | Path = ROOM_ROOT, **kwargs):
        super().__init__(root=root, **kwargs)

    def _discover_candidates(self):
        camera_path = self.root / "calibration" / "zed_extrinsics.json"
        if not camera_path.is_file():
            # Original upstream filename documented in calibration/README.md.
            camera_path = self.root / "calibration" / "zed_poses_0622.json"
        if not camera_path.is_file():
            raise FileNotFoundError(camera_path)
        scenes = []
        for directory in sorted(self.root.glob("take-*")):
            if not directory.is_dir():
                continue
            videos = directory / "timeline" / "videos"
            if not videos.is_dir():
                videos = directory / "videos_and_annotations"
            scenes.append(ACEScene(
                directory.name, directory, videos, camera_path, ROOM_CAMERA_NAMES,
                tuple(videos / f"{name}.mp4" for name in ROOM_CAMERA_NAMES),
            ))
        return scenes

    def _read_calibration(self, scene):
        with scene.camera_path.open(encoding="utf-8") as handle:
            cameras = json.load(handle)["cameras"]
        result = []
        for index in range(8):
            camera = cameras[str(index)]
            c2w = np.asarray(camera["T_c2w"], dtype=np.float64).copy()
            c2w[:3, 3] *= 0.001
            result.append({
                "c2w": c2w, "K": np.asarray(camera["K"], dtype=np.float64),
                "dist": np.asarray(camera["dist"], dtype=np.float64),
                "size": (int(camera["width"]), int(camera["height"])),
            })
        return result


class ACETableVideoDataset(_ACEVideoDataset):
    scale_name = "Table-scale"
    camera_convention = "static OpenCV c2w inverted from Anipose world-to-camera Rodrigues pose"

    def __init__(self, root: str | Path = TABLE_ROOT, **kwargs):
        super().__init__(root=root, **kwargs)

    def _video_rotation(self, camera_name: str, width: int, height: int):
        # Four released calibration groups contain an already-transposed
        # portrait export for this serial; the TOML still describes landscape
        # pixels. Restore only portrait exports, leaving landscape takes alone.
        # Verified against calibrated epipolar geometry on takes 0/42/75/182:
        # clockwise restoration gives median Sampson error 1.06/.53/.51/.47 px;
        # counterclockwise gives 379/173/202/196 px (SIFT + RANSAC matches).
        if camera_name == "C3531325662990" and (width, height) == (1080, 1920):
            return cv2.ROTATE_90_CLOCKWISE
        return super()._video_rotation(camera_name, width, height)

    @staticmethod
    def _toml_payload(path: Path):
        try:
            import tomllib
        except ModuleNotFoundError:
            try:
                import tomli as tomllib
            except ModuleNotFoundError as error:
                raise ImportError("ACE Table needs Python >=3.11 or the tomli package") from error
        with path.open("rb") as handle:
            return tomllib.load(handle)

    def _discover_candidates(self):
        hoi = self.root / "HOI" if (self.root / "HOI").is_dir() else self.root
        calibration_dir = hoi / "raw" / "camera_array_aniposelib"
        videos = hoi / "videos" / "gopro"
        if not calibration_dir.is_dir() or not videos.is_dir():
            raise FileNotFoundError(f"Expected raw/camera_array_aniposelib and videos/gopro under {hoi}")
        camera_names = tuple(sorted(path.name for path in videos.iterdir() if path.is_dir()))
        if len(camera_names) != 8:
            raise ValueError(f"ACE Table requires eight GoPro directories, found {camera_names}")
        takes = sorted({path.stem for name in camera_names for path in (videos / name).glob("take-*.mp4")})
        scenes = []
        for name in takes:
            path = calibration_dir / f"{name}.toml"
            if not path.is_file():
                self.excluded_scenes[name] = "missing per-take eight-camera Anipose TOML"
                continue
            scenes.append(ACEScene(
                name, videos / name, videos / name, path, camera_names,
                tuple(videos / camera / f"{name}.mp4" for camera in camera_names),
            ))
        return scenes

    def _read_calibration(self, scene):
        payload = self._toml_payload(scene.camera_path)
        result = []
        for name in scene.camera_names:
            camera = payload[name]
            if camera.get("fisheye", False):
                raise ValueError("Expected released pinhole GoPro calibration, got fisheye=true")
            rotation, _ = cv2.Rodrigues(np.asarray(camera["rotation"], dtype=np.float64))
            translation = np.asarray(camera["translation"], dtype=np.float64)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = rotation.T
            c2w[:3, 3] = -rotation.T @ translation
            result.append({
                "c2w": c2w, "K": np.asarray(camera["matrix"], dtype=np.float64),
                "dist": np.asarray(camera["distortions"], dtype=np.float64),
                "size": tuple(int(value) for value in camera["size"]),
            })
        return result


class _ACEMotionDataset(SynCamMotionDataset):
    def _resolve_camera_poses(self, all_c2w, intrinsics, coordinates, supervision_time_indices):
        context, target = list(coordinates.context_cameras), list(coordinates.target_cameras)
        return {
            "context_c2w": all_c2w[context], "target_c2w": all_c2w[target],
            "context_intrinsics": intrinsics[context], "target_intrinsics": intrinsics[target],
        }


class ACERoomMotionDataset(_ACEMotionDataset):
    def __init__(self, root: str | Path = ROOM_ROOT, *args, base_cls=ACERoomVideoDataset, **kwargs):
        super().__init__(root=root, *args, base_cls=base_cls, **kwargs)


class ACETableMotionDataset(_ACEMotionDataset):
    def __init__(self, root: str | Path = TABLE_ROOT, *args, base_cls=ACETableVideoDataset, **kwargs):
        super().__init__(root=root, *args, base_cls=base_cls, **kwargs)
