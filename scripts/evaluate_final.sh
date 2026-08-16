#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/scenes_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs}"
CHECKPOINT="${CHECKPOINT:-$OUTPUT_DIR/checkpoints_v2/graspmind_final/best.pt}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

cd "$REPO_ROOT"
python scripts/evaluate_v2.py \
    --checkpoints "$CHECKPOINT" \
    --model_names "GraspMind" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR/evaluation" \
    --num_points 1024 \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --seed "$SEED"

