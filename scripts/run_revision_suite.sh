#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/scenes_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

cd "$REPO_ROOT"

train_variant() {
    local run_name="$1"
    shift
    local checkpoint="$OUTPUT_DIR/checkpoints_v2/$run_name/best.pt"
    if [ -f "$checkpoint" ]; then
        echo "[SKIP] $run_name: $checkpoint exists"
        return
    fi
    python scripts/train_v2.py \
        --model lcaf_v2 \
        --ckpt_name "$run_name" \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --num_points 1024 \
        --num_workers "$NUM_WORKERS" \
        --seed "$SEED" \
        "$@"
}

# Training-data scaling.
train_variant data_10 --no_refine --train_fraction 0.10
train_variant data_25 --no_refine --train_fraction 0.25
train_variant data_50 --no_refine --train_fraction 0.50
train_variant data_75 --no_refine --train_fraction 0.75

# Grasp-loss sensitivity for the final single-stage model.
train_variant lambda_grasp_03 --no_refine --lambda_grasp 0.3
train_variant lambda_grasp_05 --no_refine --lambda_grasp 0.5
train_variant lambda_grasp_10 --no_refine --lambda_grasp 1.0

# Top-K sensitivity belongs to the optional refinement variant.
train_variant refinement_k64 --with_refinement --topk_refine 64
train_variant refinement_k128 --with_refinement --topk_refine 128
train_variant refinement_k256 --with_refinement --topk_refine 256

FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$OUTPUT_DIR/checkpoints_v2/graspmind_final/best.pt}"
python scripts/revision_experiments_v2.py \
    --checkpoint "$FINAL_CHECKPOINT" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR/revision_experiments" \
    --num_points 1024 \
    --max_scenes "${MAX_SCENES:-500}" \
    --seed "$SEED"

echo "Revision experiment suite complete: $OUTPUT_DIR"

