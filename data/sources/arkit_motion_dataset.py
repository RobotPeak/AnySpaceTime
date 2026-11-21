"""Static ARKitScenes NVS adapter for unified latent training.

Capture indices select distinct camera observations; model scene times are zero.
Native pixels and matching native OpenCV poses are used without display rotation.
"""
import os
import random
import json
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import numpy as np
import torch
from PIL import Image
from data.sources.arkit_utils import load_selected_images, read_trajectory, nearest_pose
from data.sources.syncam_video_dataset import SynCamMotionDataset
from data.unified_space_time import UnifiedSpaceTimeSelector
from data.view_time_selector import SparseSpaceTimeCoordinates

class ARKitStaticSelector(UnifiedSpaceTimeSelector):

    def sample(self, rng, *, num_frames, num_cameras, context_mode=None):
        if context_mode not in (None, 'view'):
            raise ValueError('ARKitScenes supports only view input mode')
        path = self._sample_time_path(rng, num_frames)
        candidates = [i for i in range(path[0], path[-1] + 1) if i not in path]
        count = self.target_counts('view', default_views=8)['views']
        if count > len(candidates):
            raise ValueError('ARKit view targets exceed available frames; reduce views or increase span')
        target = tuple(sorted(rng.sample(candidates, count)))
        return SparseSpaceTimeCoordinates(
            context_times=(0,) * 8,
            context_cameras=tuple(path),
            target_times=(0,),
            target_cameras=target,
            context_mode='view',
        )

class ARKitMotionDataset(SynCamMotionDataset):

    def __init__(self, root, split='train', image_size=(512, 512), samples_per_epoch=6800, scene_start=0, max_scenes=None, selector=None, **kwargs):
        split_dir = 'Training' if split == 'train' else 'Validation'
        pair_split = 'Training' if split == 'train' else 'Test'
        pairs = Path(os.environ.get('LAGERNVS_ARKIT_PAIRS_ROOT', 'datasets/arkitscenes_pairs')) / pair_split
        scenes = []
        frozen = Path(os.environ.get('LAGERNVS_ARKIT_INDEX_ROOT', 'datasets/arkit_indices')) / f'{split_dir}.json'
        if frozen.exists():
            index = json.loads(frozen.read_text())
            for row in index['scenes']:
                directory = Path(root) / split_dir / row['name']
                scenes.append(SimpleNamespace(name=row['name'], directory=directory, files=tuple(row['files']), num_frames=len(row['files'])))
        candidates = sorted(pairs.glob('*/selected_pairs.npz')) if split == 'train' else [d / 'selected_pairs.npz' for d in sorted((Path(root) / split_dir).iterdir()) if d.is_dir()]
        for pair in [] if frozen.exists() else candidates:
            directory = Path(root) / split_dir / pair.parent.name
            if not (directory / 'lowres_wide.traj').is_file() or not (directory / 'vga_wide').is_dir() or (not (directory / 'vga_wide_intrinsics').is_dir()):
                continue
            selected = load_selected_images(pair) if split == 'train' else {f.name for f in (directory / 'vga_wide').iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')}
            if selected is None:
                continue
            files = tuple(sorted(selected, key=lambda x: float(Path(x).stem.split('_')[-1])))
            rgb_names = {x.name for x in (directory / 'vga_wide').iterdir()}
            k_names = {x.name for x in (directory / 'vga_wide_intrinsics').iterdir()}
            files = tuple((f for f in files if f in rgb_names and Path(f).stem + '.pincam' in k_names))
            if len(files) < 49:
                continue
            scenes.append(SimpleNamespace(name=directory.name, directory=directory, files=files, num_frames=len(files)))
        scenes = scenes[scene_start:]
        if max_scenes is not None:
            scenes = scenes[:max_scenes]
        if not scenes:
            raise ValueError('No eligible ARKitScenes with >=49 selected calibrated RGB frames')
        self.base = SimpleNamespace(
            scenes=scenes,
            image_size=tuple(image_size),
            source_num_frames=1,
            source_num_cameras=1,
        )
        self.samples_per_epoch = samples_per_epoch
        self.num_context = 8
        self.num_target_times = 8
        self.num_target_cameras = 8
        self.path_points = 8
        self.supervise_all_state_times = False
        self.time_normalization = 'context_range'
        self.context_sampling_schedule = kwargs.get('context_sampling_schedule')
        self.selector = selector if selector is not None else ARKitStaticSelector(
            num_context=8,
            num_target_times=8,
            num_sampled_views=8,
            path_points=8,
            time_sampling_mode='bounded_range',
            min_time_span=16,
            max_time_span=48,
            min_time_gap=2,
            max_time_gap=8,
            target_sampling_mode='context_overlap',
            target_context_overlap=4,
            target_noncontext=4,
            context_mode='view',
        )
        self._trajectories = OrderedDict()

    def _load_coordinates(self, scene_index, coordinates):
        scene = self.base.scenes[scene_index]
        if scene.name not in self._trajectories:
            self._trajectories[scene.name] = read_trajectory(scene.directory / 'lowres_wide.traj')
            if len(self._trajectories) > 16:
                self._trajectories.popitem(last=False)
        stamps, poses = self._trajectories[scene.name]
        images = []
        c2ws = []
        intrinsics = []
        indices = list(coordinates.context_cameras) + list(coordinates.target_cameras)
        for i in indices:
            name = scene.files[i]
            stamp = float(Path(name).stem.split('_')[-1])
            w, h, fx, fy, cx, cy = np.loadtxt(scene.directory / 'vga_wide_intrinsics' / (Path(name).stem + '.pincam'))
            with Image.open(scene.directory / 'vga_wide' / name) as im:
                assert im.size == (int(w), int(h))
                side = min(int(w), int(h))
                left = (int(w) - side) // 2
                top = (int(h) - side) // 2
                im = im.convert('RGB').crop((left, top, left + side, top + side)).resize(
                    self.base.image_size[::-1],
                    Image.Resampling.LANCZOS,
                )
                images.append(torch.from_numpy(np.asarray(im, dtype=np.float32).copy() / 255).permute(2, 0, 1))
            sx = self.base.image_size[1] / side
            sy = self.base.image_size[0] / side
            intrinsics.append([fx * sx, fy * sy, (cx - left) * sx, (cy - top) * sy])
            c2ws.append(nearest_pose(stamp, stamps, poses))
        rgb = torch.stack(images)
        poses = torch.tensor(np.asarray(c2ws))
        k = torch.tensor(intrinsics, dtype=torch.float32)
        assert torch.isfinite(poses).all() and torch.isfinite(k).all()
        return dict(
            context_images=rgb[:8],
            target_images=rgb[8:][None],
            context_c2w=poses[:8],
            target_c2w=poses[8:],
            context_intrinsics=k[:8],
            target_intrinsics=k[8:],
            context_times=torch.zeros(8),
            target_times=torch.zeros(1),
            state_times=torch.zeros(1),
            supervision_times=torch.zeros(1),
            context_time_indices=torch.zeros(8, dtype=torch.long),
            target_time_indices=torch.zeros(1, dtype=torch.long),
            state_time_indices=torch.zeros(1, dtype=torch.long),
            supervision_time_indices=torch.zeros(1, dtype=torch.long),
            context_state_positions=torch.zeros(8, dtype=torch.long),
            target_state_positions=torch.zeros(1, dtype=torch.long),
            context_camera_indices=torch.tensor(coordinates.context_cameras),
            target_camera_indices=torch.tensor(coordinates.target_cameras),
            scene_name=scene.name,
            context_sampling_mode='view',
        )
