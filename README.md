<div align="center">

<h1>AnySpaceTime: Feed-Forward Spacetime Novel View Synthesis from Arbitrary Observations</h1>

<p>
  <a href="https://robotpeak.github.io/AnySpaceTime/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.04781"><img src="https://img.shields.io/badge/arXiv-2612.04781-b31b1b" alt="arXiv:2612.04781"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#datasets">Datasets</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a>
</p>

</div>

**AnySpaceTime** synthesizes target views at query times from calibrated RGB observations. It extends a pretrained static NVS backbone with a Motion Basis branch and a LoRA-adapted renderer.

- **Static visual prior.** A frozen spatial encoder provides features from the reference images.
- **Factorized temporal adaptation.** Reference-dependent motion bases and target-time coefficients form a low-rank residual on the spatial tokens.
- **Reusable context encoding.** Spatial features, motion memory and bases are computed once per input set. Consecutive viewpoints at the same time also reuse the adapted tokens.

This repository provides Motion Basis training and inference, with reference training configurations for four dataset families. The configurations are examples, not exact paper-reproduction recipes.

<a id="quick-start"></a>
## ⚡ Quick Start

### Installation

```bash
git clone https://github.com/RobotPeak/AnySpaceTime.git
cd AnySpaceTime
conda create -n anyspacetime python=3.11 pip -y
conda activate anyspacetime
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
```

Use Linux, a BF16-capable NVIDIA GPU and a driver compatible with CUDA 12.8. The tested requirements include PyTorch 2.8.0, torchvision 0.23.0 and xformers 0.0.32.post2. Their Linux PyPI wheels include the CUDA runtime; a separate CUDA toolkit is not required. Install `ffmpeg` for optional video export.

<details>
<summary>Install on a data disk</summary>

```bash
mkdir -p /path/to/data-disk/conda_pkgs /path/to/data-disk/tmp
export CONDA_PKGS_DIRS=/path/to/data-disk/conda_pkgs
export TMPDIR=/path/to/data-disk/tmp
conda create -p /path/to/data-disk/env_anyspacetime python=3.11 pip -y
conda activate /path/to/data-disk/env_anyspacetime
python -m pip install --no-cache-dir -r requirements.txt
```

The LPIPS training loss may download pretrained VGG weights on first use. Set `TORCH_HOME` to a data-disk directory to relocate that cache.

</details>

### Model Weights

Download the [LagerNVS base weights](https://huggingface.co/facebook/lagernvs_general_512) and place the model file at `checkpoints/lagernvs.pt`, or set `LAGERNVS_BASE` to its path. Dynamic weights contain the motion branch and adapters and require these base weights as well.

Download the [AnySpaceTime dynamic weights](https://huggingface.co/CastlePeak/AnySpaceTime/tree/main) and save the file as `checkpoints/dynamic.pt` for the inference example below. Only load trusted checkpoints and selection files.

<a id="datasets"></a>
## 📁 Dataset Preparation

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

<a id="training"></a>
## 🏋️ Training

Set the data and base-model paths, then choose a dataset configuration:

```bash
export LAGERNVS_DATA=/path/to/datasets
export LAGERNVS_BASE=/path/to/lagernvs/model.pt

# Single GPU
python train.py --config configs/train_syncam.yaml

# Multiple GPUs: adjust the process count to your available GPUs
torchrun --standalone --nproc_per_node=8 train.py --config configs/train_syncam.yaml
```

The four configurations use Motion Basis R24, 512 resolution and batch size 1 per GPU. Training duration is configured in each YAML. ACE uses one subset per step, synchronized across DDP ranks; GPU count and batch size change the sample budget. Outputs are written under `outputs/`.

Resume with `--resume-checkpoint /path/to/checkpoint_latest.pt`, keeping the same GPU count, batch size and training settings. Use `--init-checkpoint` to start a new stage with a fresh optimizer and schedule. The two flags are mutually exclusive.

<details>
<summary>Input-mode ratios and task-dependent supervision</summary>

Each dataset config defines `dataset.input_mode_weights`: nonnegative relative weights, normalized automatically. Dynamic defaults are `time: 20, view: 10, diagonal: 50, synchronized: 10, asynchronous: 10`; ARKit supports only `view: 1`. The choice is deterministic from source, seed and global step, shared across workers and DDP ranks. Ratios are sampling probabilities, not exact short-cycle quotas. Legacy `unified_task_cycle` still preserves its original order when weights are absent.

Modes use eight inputs: `view` shares one time; `time` shares one camera; `diagonal` pairs changing cameras and times; `synchronized` uses two cameras at four shared times; `asynchronous` uses two cameras at four staggered times each. Changing camera IDs does not guarantee a physically continuous camera trajectory. Time span/gap bounds describe the eight-point sampling grid; individual camera streams can have larger gaps.

`dataset.task_targets` sets `{times, views, seen_times}` per mode. For example, `diagonal: {times: 6, views: 2, seen_times: 2}` supervises 12 images, at two observed and four unobserved times. `view` requires one observed time; `time` requires one camera and unseen times only. Other modes use held-out cameras; synchronized inputs have at most four distinct seen times. ARKit uses one zero time and configurable target views. Counts must fit available frames/cameras; no target duplicates are added to fill a quota. With fewer than eight available input cameras, enable `balanced_context_view_replacement`.

Targets are decoded from the sampled coordinates, and RGB losses are averaged over the actual target grid. Modes may have different grid sizes, but all samples in one optimizer step share a mode and shape. ACE subsets may override `input_mode_weights` and `task_targets` under their `dataset.mix.sources` entries; subset weights and input-mode weights are independent. Keep these settings and the seed unchanged when resuming a run.

</details>

<a id="inference"></a>
## 🎬 Inference

Provide calibrated context images and target camera/time queries in `scene.json` using the format below. For the reference configurations, inputs are eight RGB images at 512 × 512 resolution. Target RGB images are not needed.

```bash
python inference.py \
  --checkpoint checkpoints/dynamic.pt \
  --base-checkpoint checkpoints/lagernvs.pt \
  --input scene.json \
  --output outputs/render
```

Add `--video-fps 24` to encode the PNG sequence as a video using FFmpeg. Query order controls video order; choose a new output directory for each invocation.

| Output | Description |
| --- | --- |
| `000000.png`, `000001.png`, … | One rendered image per query |
| `render.json` | Input specification and completion status |
| `render.mp4` | Optional video export |

For **fixed-time, varying-view** rendering, keep query times equal and vary camera poses. For **fixed-pose, varying-time** rendering, keep poses and intrinsics equal and vary times. A repeated camera ID alone does not guarantee a fixed pose.

<details>
<summary>Scene JSON, camera conventions and time normalization</summary>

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


</details>

## Citation

If you use AnySpaceTime, please cite [the paper](https://arxiv.org/abs/2612.04781).

```bibtex
@misc{li2026anyspacetimefeedforwardspacetimenovel,
  title={AnySpaceTime: Feed-Forward Spacetime Novel View Synthesis from Arbitrary Observations},
  author={Qingshan Li and Wenbo Li and King Man Tam and Bohao Zhang and Mingde Yao and Wenge Rong and Si Liu and Linjiang Huang},
  year={2026},
  eprint={2612.04781},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.04781},
}
```

## 📄 License

The [FAIR Noncommercial Research License](LICENSE) is retained for LagerNVS-derived material. Third-party components, external datasets and downloaded weights retain their respective terms and source notices.

The upstream file cited by `RMSNorm` in [models/layers/attention.py](models/layers/attention.py) declares GPL-3.0. Its compatibility with the FAIR noncommercial distribution terms remains unresolved.

## 🙏 Acknowledgements

This project is built upon several excellent open-source projects:

- [VGGT](https://github.com/facebookresearch/vggt)
- [LagerNVS](https://github.com/facebookresearch/lagernvs)

We thank the authors for releasing their code and models to the community.
