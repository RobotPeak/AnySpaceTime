# LagerNVS Dynamic

Feed-forward dynamic novel-view synthesis from sparse space-time observations, using Motion Basis with full-patch memory. This distribution includes training and inference.

## Installation and weights

Use Python 3.11 and a CUDA-capable Linux environment. Create an isolated environment, then run from this directory:

```bash
conda create -p /path/to/env_anyspacetime python=3.11 pip -y
conda activate /path/to/env_anyspacetime
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
```

If system-disk space is limited, put the environment on a data disk and set `TMPDIR` and `CONDA_PKGS_DIRS` to existing directories there before installation. `--no-cache-dir` avoids retaining downloaded wheels.

Requirements pin the tested direct dependencies, including PyTorch 2.8.0, torchvision 0.23.0 and xformers 0.0.32.post2. The Linux PyPI wheels used here include CUDA 12.8 runtime libraries; use a compatible NVIDIA driver and a BF16-capable GPU. A separate CUDA toolkit is not needed for these wheels. Install `ffmpeg` for optional video export. The LPIPS training loss may download pretrained VGG weights on first use; set `TORCH_HOME` to a data-disk directory to keep that cache off the system disk.

Place the [LagerNVS base weights](https://huggingface.co/facebook/lagernvs_general_512) at `checkpoints/lagernvs.pt`, or set `LAGERNVS_BASE`. Dynamic checkpoints contain branch/adapters and also require the base weights. A public dynamic checkpoint download is not yet provided. Only load trusted checkpoints and selection files.

## Data preparation

Obtain datasets separately under their own terms. Set `LAGERNVS_DATA` to a root containing:

```text
datasets/
  ARKitScenes/              # Training/, Validation/
  SynCamVideo-Dataset/       # train/, val/
  EgoExo4D/                 # takes/, EgoExo4D_frames/
  ACE-Data-0/
    Room-scale/
    Table-scale/
```

| Dataset | Configuration | Required assets and sampling |
| --- | --- | --- |
| ARKitScenes | [train_arkit.yaml](configs/train_arkit.yaml) | Per-scene `lowres_wide.traj`, `vga_wide/`, `vga_wide_intrinsics/`; static view synthesis with zero scene time |
| SynCamVideo | [train_syncam.yaml](configs/train_syncam.yaml) | Original synchronized videos and Unreal camera JSON, `f24_aperture5`; 10-camera dynamic sampling |
| Ego-Exo4D | [train_egoexo4d.yaml](configs/train_egoexo4d.yaml) | `EgoExo4D_frames/<take>/` and `takes/<take>/trajectory/gopro_calibs.csv`; four calibrated exocentric GoPro streams |
| ACE-Data-0 | [train_ace.yaml](configs/train_ace.yaml) | Only Room-scale and Table-scale; 8-camera dynamic sampling, Room:Table step weights 3:2 |

For ARKit, set `LAGERNVS_ARKIT_PAIRS_ROOT` to the directory containing `Training/<scene>/selected_pairs.npz` with a `selection` array of RGB filenames. Alternatively, set `LAGERNVS_ARKIT_INDEX_ROOT` to indexes `Training.json` and `Validation.json`, each containing `{"scenes": [{"name": "scene-id", "files": ["rgb-filename.png", "..."]}]}`. Filenames are relative to `vga_wide/`; preserve their order. Historical selection files are not bundled.

ACE Room requires `calibration/zed_extrinsics.json` (or `calibration/zed_poses_0622.json`) and per-take videos. ACE Table requires `HOI/raw/camera_array_aniposelib/` and `HOI/videos/gopro/`, or those paths directly under its root. Loaders expect prepared layouts, not arbitrary raw archives; see [source adapters](data/sources/).

## Training

```bash
export LAGERNVS_DATA=/path/to/datasets
export LAGERNVS_BASE=/path/to/lagernvs/model.pt
python train.py --config configs/train_syncam.yaml
torchrun --standalone --nproc_per_node=8 train.py --config configs/train_syncam.yaml
```

Choose one of the four configurations above. All use Motion Basis R24, 512 resolution and batch size 1 per GPU. Training duration is configurable in each YAML. They are per-dataset recipes, not a cross-dataset mixture or completed experiments. ACE uses one subset per step, synchronized across DDP ranks. GPU count and batch size change the sample budget.

Resume with `--resume-checkpoint /path/to/checkpoint_latest.pt`, keeping the same GPU count, batch size and training settings. Use `--init-checkpoint` only to initialize a new stage with a fresh optimizer/schedule; these flags are mutually exclusive. Checkpoints, resolved config and training-loss logs are written under `outputs/`.

## Sampling controls

Each dataset config defines `dataset.input_mode_weights`: nonnegative relative weights, normalized automatically. Dynamic defaults are `time: 20, view: 10, diagonal: 50, synchronized: 10, asynchronous: 10`; ARKit supports only `view: 1`. The choice is deterministic from source, seed and global step, shared across workers and DDP ranks. Ratios are sampling probabilities, not exact short-cycle quotas. Legacy `unified_task_cycle` still preserves its original order when weights are absent.

Modes use eight inputs: `view` shares one time; `time` shares one camera; `diagonal` pairs changing cameras and times; `synchronized` uses two cameras at four shared times; `asynchronous` uses two cameras at four staggered times each. Changing camera IDs does not guarantee a physically continuous camera trajectory. Time span/gap bounds describe the eight-point sampling grid; individual camera streams can have larger gaps.

`dataset.task_targets` sets `{times, views, seen_times}` per mode. For example, `diagonal: {times: 6, views: 2, seen_times: 2}` supervises 12 images, at two observed and four unobserved times. `view` requires one observed time; `time` requires one camera and unseen times only. Other modes use held-out cameras; synchronized inputs have at most four distinct seen times. ARKit uses one zero time and configurable target views. Counts must fit available frames/cameras; no target duplicates are added to fill a quota. With fewer than eight available input cameras, enable `balanced_context_view_replacement`.

Targets are decoded from the sampled coordinates, and RGB losses are averaged over the actual target grid. Modes may have different grid sizes, but all samples in one optimizer step share a mode and shape. ACE subsets may override `input_mode_weights` and `task_targets` under their `dataset.mix.sources` entries; subset weights and input-mode weights are independent. Keep these settings and the seed unchanged when resuming a run.

## Inference

Prepare `scene.json` with `"time_convention": "normalized"`, a `context` list and a `queries` list. Target RGB images are not required; poses and intrinsics must already be calibrated.

| Field | Context entry | Query entry |
| --- | --- | --- |
| `image` | RGB path relative to the JSON, or an absolute path | Omitted |
| `c2w` | 4×4 camera-to-world matrix | Same format |
| `intrinsics` | `[fx, fy, cx, cy]` in image pixels | Same format |
| `time` | Normalized scalar time | Same convention |

Use a right-handed world and OpenCV camera axes (x-right, y-down, z-forward), with shared translation units. Supply exactly the checkpoint's context count (8 here), at its square resolution (512 here). Adjust intrinsics consistently when cropping/resizing. Camera normalization uses the context baseline.

For the provided `context_range` configs, normalize both context and query frame indices as follows:

```python
start = min(context_frame_indices)
span = max(max(context_frame_indices) - start, 1)
normalized_time = (frame_index - start) / span
```

Use a common frame-index unit, not raw seconds or independently normalized clips. Older `source_range` checkpoints use `frame_index / (source_num_frames - 1)`; static observations use zero time. Convert NumPy arrays to lists when writing JSON.

```bash
python inference.py --checkpoint checkpoints/dynamic.pt \
  --base-checkpoint checkpoints/lagernvs.pt --input scene.json \
  --output outputs/render --video-fps 24
```

For fixed-time/varying-view rendering, keep query times equal and vary poses. For fixed-pose/varying-time rendering, keep full poses and intrinsics equal and vary times; a repeated camera ID need not imply a fixed pose.

Spatial tokens, motion tokens and bases are computed once per input set and reused for all queries. Consecutive queries at the same time also reuse adapted tokens; only the last time is cached to bound memory. Outputs are numbered PNGs, `render.json`, and optional `render.mp4`. Query order controls video order; use a new output directory for each invocation. Rendering requires BF16 CUDA and xformers.

Verified in a fresh Python 3.11 environment with the pinned requirements, CUDA 12.8 wheels and RTX 4090 D GPUs: Motion Basis inference at 512 resolution with eight context images, all five input modes in short SynCam training, and short ARKit, Ego-Exo4D and ACE Room/Table training. Saving checkpoints, restoring optimizer/scheduler state, and two-GPU ACE training were exercised. These are execution checks, not full training runs or paper-quality reproduction; bitwise-identical sampling after resume is not guaranteed.

## License

Based on [LagerNVS](https://github.com/facebookresearch/lagernvs) and [VGGT](https://github.com/facebookresearch/vggt). The [FAIR Noncommercial Research License](LICENSE) is retained for LagerNVS-derived material. Bundled third-party components also carry their own terms: [VGGT](LICENSE.VGGT.txt), [Apache-2.0](LICENSE.Apache-2.0.txt), [timm](LICENSE.timm.txt), [PyTorch3D BSD](LICENSE.PyTorch3D.txt), and [DiT CC-BY-NC-4.0](LICENSE.DiT-CC-BY-NC-4.0.txt). See [third-party notices](THIRD_PARTY_NOTICES.txt) for scope and attribution.

**Release issue:** the source cited by `RMSNorm` in `models/layers/attention.py` declares [GPL-3.0](LICENSE.GPL-3.0.txt). Its compatibility with the FAIR noncommercial distribution terms remains unresolved; adding license texts does not resolve that issue. See the notices before public redistribution.

Repository organization was informed by [FL4N](https://github.com/cvlab-kaist/FL4N); its model and evaluation code are not included. External datasets, dependencies and downloaded weights retain their respective terms.
