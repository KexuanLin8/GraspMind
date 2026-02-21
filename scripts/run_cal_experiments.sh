#!/bin/bash
# ============================================================
# GraspMind - Contrastive Affordance Loss (CAL) Experiments
#
# Usage:
#   cd ~/GraspMind && bash scripts/run_cal_experiments.sh
# ============================================================

set -e

DATA_DIR=~/GraspMind/data/scenes_multiobj
BASE_OUTPUT=~/GraspMind/outputs_baselines
EPOCHS=200
BATCH_SIZE=32
NUM_POINTS=1024
FEAT_DIM=256
LR=1e-3
PATIENCE=30

mkdir -p $BASE_OUTPUT

echo "============================================================"
echo "  GraspMind - CAL Experiments"
echo "============================================================"
echo "  Data:    $DATA_DIR"
echo "  Output:  $BASE_OUTPUT"
echo "  Epochs:  $EPOCHS"
echo "============================================================"

echo ""
echo ">>> [1/3] Ours: CLIP+CA+CAL (cal_weight=0.1)"
cd ~/GraspMind && python3 scripts/train.py --model clip_crossattn --data_dir $DATA_DIR --output_dir $BASE_OUTPUT/clip_crossattn_cal --epochs $EPOCHS --batch_size $BATCH_SIZE --num_points $NUM_POINTS --feat_dim $FEAT_DIM --lr $LR --patience $PATIENCE --cal_weight 0.1 2>&1 | tee $BASE_OUTPUT/clip_crossattn_cal_train.log

echo ""
echo ">>> [2a] Generating random multi-object data (no IASC)..."
cd ~/GraspMind && python3 data/generate_multiobj_no_iasc.py --src_dir ~/GraspMind/data/scenes --out_dir ~/GraspMind/data/scenes_multiobj_random --num_scenes 8000 --seed 123

echo ""
echo ">>> [2b] CLIP+CA+CAL w/o IASC (random scenes)"
cd ~/GraspMind && python3 scripts/train.py --model clip_crossattn --data_dir ~/GraspMind/data/scenes_multiobj_random --output_dir $BASE_OUTPUT/clip_crossattn_no_iasc --epochs $EPOCHS --batch_size $BATCH_SIZE --num_points $NUM_POINTS --feat_dim $FEAT_DIM --lr $LR --patience $PATIENCE --cal_weight 0.1 2>&1 | tee $BASE_OUTPUT/clip_crossattn_no_iasc_train.log

echo ""
echo ">>> [3/3] CLIP+CA w/o CAL (ablation)"
cd ~/GraspMind && python3 scripts/train.py --model clip_crossattn --data_dir $DATA_DIR --output_dir $BASE_OUTPUT/clip_crossattn_no_cal --epochs $EPOCHS --batch_size $BATCH_SIZE --num_points $NUM_POINTS --feat_dim $FEAT_DIM --lr $LR --patience $PATIENCE --cal_weight 0 2>&1 | tee $BASE_OUTPUT/clip_crossattn_no_cal_train.log

echo ""
echo "============================================================"
echo "  CAL experiments complete!"
echo "  Results in: $BASE_OUTPUT"
echo "============================================================"
