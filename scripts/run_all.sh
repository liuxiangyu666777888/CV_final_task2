#!/usr/bin/env bash
set -euo pipefail

CALVIN_ROOT=${CALVIN_ROOT:-/data/calvin}

python scripts/convert_calvin_to_lerobot.py \
  --sources B="${CALVIN_ROOT}/env_B/training" \
  --repo-id local/calvin_b \
  --root data/lerobot/calvin_b \
  --fps 30 \
  --image-size 200 200 \
  --use-videos

python scripts/convert_calvin_to_lerobot.py \
  --sources A="${CALVIN_ROOT}/env_A/training" B="${CALVIN_ROOT}/env_B/training" C="${CALVIN_ROOT}/env_C/training" \
  --repo-id local/calvin_abc \
  --root data/lerobot/calvin_abc \
  --fps 30 \
  --image-size 200 200 \
  --use-videos

python scripts/convert_calvin_to_lerobot.py \
  --sources D="${CALVIN_ROOT}/env_D/validation" \
  --repo-id local/calvin_d_val \
  --root data/lerobot/calvin_d_val \
  --fps 30 \
  --image-size 200 200 \
  --use-videos

python scripts/train_act.py \
  --dataset-repo-id local/calvin_b \
  --dataset-root data/lerobot/calvin_b \
  --output-dir outputs/train/act_calvin_b \
  --job-name act_calvin_b \
  --steps 100000 \
  --batch-size 64 \
  --chunk-size 32 \
  --n-action-steps 32 \
  --lr 1e-5 \
  --wandb

python scripts/train_act.py \
  --dataset-repo-id local/calvin_abc \
  --dataset-root data/lerobot/calvin_abc \
  --output-dir outputs/train/act_calvin_abc \
  --job-name act_calvin_abc \
  --steps 100000 \
  --batch-size 64 \
  --chunk-size 32 \
  --n-action-steps 32 \
  --lr 1e-5 \
  --wandb

python scripts/eval_action_l1.py \
  --policy-path outputs/train/act_calvin_b/checkpoints/last/pretrained_model \
  --dataset-repo-id local/calvin_d_val \
  --dataset-root data/lerobot/calvin_d_val \
  --output-json outputs/eval/act_b_on_d.json \
  --batch-size 32

python scripts/eval_action_l1.py \
  --policy-path outputs/train/act_calvin_abc/checkpoints/last/pretrained_model \
  --dataset-repo-id local/calvin_d_val \
  --dataset-root data/lerobot/calvin_d_val \
  --output-json outputs/eval/act_abc_on_d.json \
  --batch-size 32

python scripts/analyze_results.py \
  --eval-json outputs/eval/act_b_on_d.json outputs/eval/act_abc_on_d.json \
  --output-dir outputs/report

