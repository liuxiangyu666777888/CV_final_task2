#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-2}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"

SOURCE_ROOT="data/hf/local/calvin_splitB_v3"
TRAIN_ROOT="data/hf/local/calvin_splitB_hpo_train_v3"
VAL_ROOT="data/hf/local/calvin_splitB_hpo_val_v3"
HPO_ROOT="outputs/train/hpo_b_val"
EVAL_DIR="outputs/eval/hpo_b_val"
REPORT_DIR="outputs/report/hpo_b_val"

mkdir -p "$HPO_ROOT" "$EVAL_DIR" "$REPORT_DIR"

if [[ ! -f "$TRAIN_ROOT/meta/info.json" ]]; then
  "$PYTHON_BIN" scripts/make_lerobot_v3_episode_subset.py \
    --source-root "$SOURCE_ROOT" \
    --repo-id local/calvin_splitB_hpo_train_v3 \
    --root "$TRAIN_ROOT" \
    --start-episode 0 \
    --num-episodes 500 \
    --overwrite
fi

if [[ ! -f "$VAL_ROOT/meta/info.json" ]]; then
  "$PYTHON_BIN" scripts/make_lerobot_v3_episode_subset.py \
    --source-root "$SOURCE_ROOT" \
    --repo-id local/calvin_splitB_hpo_val_v3 \
    --root "$VAL_ROOT" \
    --start-episode 500 \
    --num-episodes 100 \
    --overwrite
fi

for bs in 2 4 8; do
  for lr in 3e-6 1e-5 3e-5; do
    trial="bs${bs}_lr${lr}"
    out_dir="$HPO_ROOT/$trial"
    if [[ ! -d "$out_dir/checkpoints/002000/pretrained_model" ]]; then
      CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" scripts/train_act.py \
        --dataset-repo-id local/calvin_splitB_hpo_train_v3 \
        --dataset-root "$TRAIN_ROOT" \
        --output-dir "$out_dir" \
        --job-name "hpo_b_val_${trial}" \
        --steps 2000 \
        --batch-size "$bs" \
        --num-workers 4 \
        --save-freq 1000 \
        --log-freq 100 \
        --lr "$lr"
    fi

    for step in 001000 002000; do
      eval_json="$EVAL_DIR/${trial}_step${step}.json"
      if [[ ! -f "$eval_json" ]]; then
        CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" scripts/eval_action_l1.py \
          --policy-path "$out_dir/checkpoints/$step/pretrained_model" \
          --dataset-repo-id local/calvin_splitB_hpo_val_v3 \
          --dataset-root "$VAL_ROOT" \
          --output-json "$eval_json" \
          --batch-size 128 \
          --num-workers 4 \
          --max-batches 50
      fi
    done
  done
done

"$PYTHON_BIN" scripts/summarize_hpo_results.py \
  --hpo-root "$HPO_ROOT" \
  --eval-dir "$EVAL_DIR" \
  --output-dir "$REPORT_DIR" \
  --experiment-name hpo_b_val_act \
  --mode offline
