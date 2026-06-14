# CV Final Task 2: ACT on CALVIN

This repository contains the code and final report for the computer vision final task on LeRobot ACT zero-shot generalization on CALVIN.

The repository intentionally excludes datasets, third-party source trees, model checkpoints, and trained weights. The committed `outputs/report/` and `outputs/eval/` directories only contain lightweight result tables, JSON summaries, and figures used by the report.

## Contents

- `scripts/`: data conversion, ACT training, offline Action L1 evaluation, CALVIN rollout evaluation, task-conditioned state augmentation, and result summarization scripts.
- `environment.yml`: Conda environment used for the experiments.
- `final_report_neurips/`: English NeurIPS-style LaTeX report and compiled PDF.
- `outputs/report/`: lightweight CSV/Markdown/PNG report artifacts.
- `outputs/eval/`: lightweight JSON evaluation summaries.
- `report.md`: experiment log and analysis summary.

## Data and Weights

Not included in this repository:

- CALVIN datasets and converted LeRobot datasets.
- `outputs/train/` checkpoints and pretrained model directories.
- Large binary weight files such as `.safetensors`, `.pt`, `.pth`, `.ckpt`, and `.bin`.
- External dependencies such as LeRobot and CALVIN source trees.

Expected datasets should be prepared locally in LeRobot v3 format before training or evaluation.

## Environment

```bash
conda env create -f environment.yml
conda activate lerobot_act
```

Install a compatible LeRobot version separately, for example from the official LeRobot repository. The experiments were run with the ACT policy implementation and LeRobot Dataset v3 format.

## Main Workflow

### 1. Convert CALVIN data to LeRobot v3

Use the conversion scripts in `scripts/` according to the available CALVIN source layout. The final experiments use converted B-only, ABC mixed, D full, D uniform200, and task-conditioned variants.

```bash
python scripts/convert_lerobot_v21_splits_fast_to_v3.py --help
python scripts/make_lerobot_v3_episode_subset.py --help
python scripts/add_task_onehot_to_state_v3.py --help
```

### 2. Train ACT

```bash
python scripts/train_act.py \
  --dataset-repo-id <repo-id> \
  --dataset-root <dataset-root> \
  --output-dir outputs/train/<run-name> \
  --job-name <run-name> \
  --steps 2000 \
  --batch-size 8 \
  --num-workers 4 \
  --save-freq 1000 \
  --log-freq 100 \
  --lr 3e-5
```

### 3. Offline Action L1 evaluation

```bash
python scripts/eval_action_l1.py \
  --policy-path <checkpoint>/pretrained_model \
  --dataset-repo-id <repo-id> \
  --dataset-root <dataset-root> \
  --output-json outputs/eval/<result>.json \
  --batch-size 128 \
  --num-workers 4 \
  --device cuda
```

### 4. CALVIN simulator rollout

```bash
python scripts/eval_calvin_rollout_act.py \
  --policy-path <checkpoint>/pretrained_model \
  --dataset-path <calvin-task-D-path> \
  --output-json outputs/eval/<rollout-result>.json \
  --num-sequences 100 \
  --ep-len 360 \
  --task-map-json <task-map-json> \
  --base-state-dim 15 \
  --device cuda
```

## Final Report

The final English report is available at:

```text
final_report_neurips/main.pdf
```

Build it with:

```bash
cd final_report_neurips
latexmk -pdf -interaction=nonstopmode main.tex
```

## Main Results Summary

- ABC mixed training improves zero-shot D offline Action L1 over B-only under the 2k-step budget.
- Task-conditioned state augmentation reduces offline D uniform200 Action L1 and improves sampled CALVIN-D rollout.
- The best sampled online checkpoint is ABC-taskcond 7k, which reaches an average sequence length of 0.51 over 100 sampled D rollout sequences.
- Sampled rollout results are not official CALVIN 1000-sequence leaderboard numbers.
