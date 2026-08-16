#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/scenes_v2}"
NO_IASC_DATA_DIR="${NO_IASC_DATA_DIR:-$REPO_ROOT/data/scenes_v2_nonconfusable}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

cd "$REPO_ROOT"

train_lcaf() {
    local run_name="$1"
    local run_data="$2"
    shift 2
    local checkpoint="$OUTPUT_DIR/checkpoints_v2/$run_name/best.pt"
    if [ -f "$checkpoint" ]; then
        echo "[SKIP] $run_name: $checkpoint exists"
        return
    fi
    python scripts/train_v2.py \
        --model lcaf_v2 \
        --ckpt_name "$run_name" \
        --data_dir "$run_data" \
        --output_dir "$OUTPUT_DIR" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --num_points 1024 \
        --num_workers "$NUM_WORKERS" \
        --seed "$SEED" \
        "$@"
}

train_baseline() {
    local model_name="$1"
    local checkpoint="$OUTPUT_DIR/checkpoints_v2/$model_name/best.pt"
    if [ -f "$checkpoint" ]; then
        echo "[SKIP] $model_name: $checkpoint exists"
        return
    fi
    python scripts/train_v2.py \
        --model "$model_name" \
        --ckpt_name "$model_name" \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --num_points 1024 \
        --num_workers "$NUM_WORKERS" \
        --seed "$SEED"
}

train_lcaf graspmind_final "$DATA_DIR" --no_refine
train_lcaf graspmind_with_refinement "$DATA_DIR" --with_refinement
train_lcaf graspmind_no_rgb "$DATA_DIR" --no_refine --no_rgb
train_lcaf graspmind_no_grasp "$DATA_DIR" --no_refine --no_grasp
train_lcaf graspmind_no_infonce "$DATA_DIR" --no_refine --no_infonce
train_lcaf graspmind_no_consistency "$DATA_DIR" --no_refine --no_consistency
train_lcaf graspmind_no_iasc "$NO_IASC_DATA_DIR" --no_refine

train_baseline anygrasp_lang
train_baseline clip_fusion

echo "Ablation suite complete: $OUTPUT_DIR/checkpoints_v2"

