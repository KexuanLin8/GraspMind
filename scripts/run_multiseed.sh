#!/usr/bin/env bash
# GraspMind - Step 4: Multi-seed training for Ours (CLIP+CA)
# Trains with seed=42, 123, 456 and collects results.
#
# Usage:
#   cd ~/GraspMind && bash scripts/run_multiseed.sh

set -euo pipefail

DATA_DIR="$HOME/GraspMind/data/scenes_multiobj"
BASE_OUT="$HOME/GraspMind/outputs_baselines"
EPOCHS=200
BATCH=32
NP=1024
FD=256
LR=1e-3
PAT=30

SEEDS=(42 123 456)

echo "============================================================"
echo "  GraspMind - Multi-Seed Training (CLIP+CrossAttn)"
echo "  Seeds: ${SEEDS[*]}"
echo "  Epochs: $EPOCHS"
echo "============================================================"

for SEED in "${SEEDS[@]}"; do
    OUT_DIR="${BASE_OUT}/clip_crossattn_seed${SEED}"
    LOG_FILE="${BASE_OUT}/clip_crossattn_seed${SEED}_train.log"
    echo ""
    echo ">>> Training with seed=${SEED} -> ${OUT_DIR}"
    echo ""
    python3 scripts/train.py --model clip_crossattn --data_dir "$DATA_DIR" --output_dir "$OUT_DIR" --epochs "$EPOCHS" --batch_size "$BATCH" --num_points "$NP" --feat_dim "$FD" --lr "$LR" --patience "$PAT" --seed "$SEED" 2>&1 | tee "$LOG_FILE"
    echo ""
    echo "  seed=${SEED} done."
done

echo ""
echo "============================================================"
echo "  All seeds complete!"
echo "  Now run: python3 scripts/aggregate_seeds.py"
echo "============================================================"
