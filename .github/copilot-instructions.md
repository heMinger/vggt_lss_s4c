# Copilot instructions (vggt_lss_s4c_DA3_v3)

## Scope / big picture
- This repo is a modified S4C/BehindTheScenes-style pipeline for self-supervised semantic scene completion on KITTI-360.
- Entry points are Hydra configs + Ignite distributed training:
  - Training: `train.py` → selects a training function by `config.model` (typically `bts`).
  - Evaluation: `eval.py` → selects an evaluation function by `config.model`.
- Core components:
  - Dataset construction: `datasets/data_util.py` (driven by `configs/data/*.yaml`).
  - Model: `models/bts/model/models_bts.py` (`BTSNet`), wrapped by `models/bts/trainer.py` (`BTSWrapper`).
  - Training loop & checkpointing: `utils/base_trainer.py` (Ignite Engines + TensorBoard + checkpoints).

## Environment + primary workflows
- Create env: `conda env create -f environment.yml && conda activate s4c`.
- Download pretrained backbone (used when `use_backbone: true`): `./download_backbone.sh`.
- Run training with Hydra config name (experiment YAML under `configs/`):
  - `python train.py -cn exp_kitti_360`
  - Add overrides as needed, e.g. `batch_size=1`, `data.depth_source=da3`.
- Run evaluation (same config style):
  - `python eval.py -cn exp_kitti_360`

## Config conventions (Hydra)
- Experiment configs live in `configs/exp_*.yaml` and extend `configs/default.yaml`.
- Dataset paths and modalities are set in `configs/data/kitti_360.yaml`.
  - This repo uses absolute paths in that file by default (edit for your machine).
- Outputs:
  - `config.output_path` (e.g. `out/kitti_360`) is the *base folder*.
  - `utils/base_trainer.py` creates a timestamped run folder inside it.
- Distributed training uses Ignite `idist.Parallel` (see `train.py`, `utils/base_trainer.py`).
  - Common overrides: `backend=nccl nproc_per_node=2 with_amp=true`.
- If you see missing-file errors for repo-relative paths like `datasets/...`, run with `hydra.job.chdir=false` (Hydra may change the working directory by default).

## Data / batch dictionary contract (don’t break)
The training wrapper expects specific keys in each batch (see `models/bts/trainer.py`):
- `imgs`: list/stackable images in range `[-1, 1]`.
- `poses`, `projs`: camera transforms/projections.
- Optional:
  - `depths`: list of depth maps.
  - `segs_gt`: pseudo segmentation labels when `segmentation_mode` is enabled.
- Required by this fork:
  - `vggt_inputs`: image tensor(s) in `[0, 1]` used as input to VGGT.

## Fork-specific model behavior (VGGT + DA3 depth)
- `BTSNet` uses Facebook VGGT features (see `models/bts/model/models_bts.py`).
  - The pretrained path is currently hardcoded to a local HuggingFace cache; if you change this, make it configurable (config/env var) rather than adding more absolute paths.
- LSS/voxel lifting context mode:
  - `model_conf.lss_context_mode: vggt_features` (default) uses VGGT feature maps.
  - `legacy_rgb_seg` uses legacy RGB+seg stacking.
- Depth pseudo-GT source is controlled by `data.depth_source` in `configs/data/kitti_360.yaml`:
  - `lidar` (sparse)
  - `da3` (Depth-Anything-3 PNGs) with `data.depth_da3_path` and `data.depth_da3_scale`.
  - Quick loader sanity check: `python verify_da3_depth.py`.

## Debugging / quick sanity scripts
- Model encode + feature lifting sanity: `python tmp_smoke_test.py`.
- SSC head forward/backward sanity: `python scripts/smoke_test_ssc_head.py`.
- Single-image demo for checkpoints: `python scripts/images/gen_img_custom.py --img <img> --model <checkpoint_dir> --plot`.

## Benchmarks / evaluation helpers
- SSCBench KITTI-360 evaluation scripts live under `scripts/benchmarks/sscbench/`:
  - `evaluate_model_sscbench.py` evaluates a checkpoint.
  - `evaluate_saved_outputs.py` evaluates a folder of `<frame_id>.npy` predictions.

## Checkpointing expectations
- Checkpoints are written as `training*.pt` under the run folder.
- Best-checkpoint saving is configured in experiment YAMLs via `save_best`.
- `utils/base_trainer.py` is intentionally configured to avoid deleting older checkpoints; don’t change checkpoint retention semantics unless explicitly requested.
