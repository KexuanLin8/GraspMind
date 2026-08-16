#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/scenes_v2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_POINTS="${NUM_POINTS:-1024}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"

cd "$REPO_ROOT"
python scripts/train_v2.py \
    --model lcaf_v2 \
    --ckpt_name graspmind_final \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --lang_encoder clip \
    --feat_dim 256 \
    --num_points "$NUM_POINTS" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr 8e-4 \
    --weight_decay 1e-4 \
    --num_workers "$NUM_WORKERS" \
    --patience 20 \
    --save_every 10 \
    --lambda_grasp 1.0 \
    --lambda_consistency 0.2 \
    --lambda_infonce 0.1 \
    --lambda_stage1 0.5 \
    --no_refine \
    --seed "$SEED"

