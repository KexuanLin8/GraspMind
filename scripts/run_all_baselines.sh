#!/bin/bash
# ============================================================
# GraspMind - 运行所有 Baseline 实验
#
# 使用方法:
#   chmod +x scripts/run_all_baselines.sh
#   bash scripts/run_all_baselines.sh
#
# 实验列表:
#   1. Full Model (lcaf) - 我们的完整模型 (已训练)
#   2. CLIP + Concat      - CLIP 语言编码器 + 特征拼接
#   3. CLIP + Cross-Attn  - CLIP 语言编码器 + Cross-Attention
#   4. FiLM Conditioning  - FiLM 融合策略
#   5. Where2Act-style    - 纯几何, 无语言
#   6. LCAF + PTv2        - Point Transformer V2 backbone
#
# 加上原有消融:
#   7. w/o Language (已训练)
#   8. w/o Cross-Attn (已训练)
#   9. w/o IASC (已训练)
# ============================================================

set -e  # 出错即停

DATA_DIR=~/GraspMind/data/scenes_multiobj
BASE_OUTPUT=~/GraspMind/outputs_baselines

EPOCHS=100
BATCH_SIZE=32
NUM_POINTS=1024
FEAT_DIM=256
LR=1e-3
PATIENCE=30

mkdir -p $BASE_OUTPUT

echo "============================================================"
echo "  GraspMind Baseline Experiments"
echo "============================================================"
echo "  Data:    $DATA_DIR"
echo "  Output:  $BASE_OUTPUT"
echo "  Epochs:  $EPOCHS"
echo "============================================================"

# --- Baseline 1: CLIP + Concat ---
echo ""
echo ">>> [1/5] CLIP + Concat"
python3 scripts/train.py \
    --model clip_concat \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/clip_concat \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    2>&1 | tee $BASE_OUTPUT/clip_concat_train.log

# --- Baseline 2: CLIP + Cross-Attn (no CAL, for baseline comparison) ---
echo ""
echo ">>> [2/5] CLIP + Cross-Attention (no CAL)"
python3 scripts/train.py \
    --model clip_crossattn \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/clip_crossattn \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    --cal_weight 0 \
    2>&1 | tee $BASE_OUTPUT/clip_crossattn_train.log

# --- Ours: CLIP + Cross-Attn + Contrastive Affordance Loss ---
echo ""
echo ">>> [2b] Ours: CLIP + Cross-Attention + CAL (cal_weight=0.1)"
python3 scripts/train.py \
    --model clip_crossattn \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/clip_crossattn_cal \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    --cal_weight 0.1 \
    2>&1 | tee $BASE_OUTPUT/clip_crossattn_cal_train.log

# --- Baseline 3: FiLM ---
echo ""
echo ">>> [3/5] FiLM Conditioning"
python3 scripts/train.py \
    --model film \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/film \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    2>&1 | tee $BASE_OUTPUT/film_train.log

# --- Baseline 4: Where2Act (no language) ---
echo ""
echo ">>> [4/5] Where2Act-style (geometry only)"
python3 scripts/train.py \
    --model where2act \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/where2act \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    2>&1 | tee $BASE_OUTPUT/where2act_train.log

# --- Backbone: LCAF + Point Transformer V2 ---
# 注意: PTv2 显存开销大, batch_size 减小到 16
echo ""
echo ">>> [5/5] LCAF + Point Transformer V2 (batch_size=16)"
python3 scripts/train.py \
    --model lcaf_ptv2 \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/lcaf_ptv2 \
    --epochs $EPOCHS \
    --batch_size 16 \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    2>&1 | tee $BASE_OUTPUT/lcaf_ptv2_train.log

# --- Ablation: CLIP+CA w/o IASC ---
# Step 1: 生成随机多物体数据 (无 IASC 对抗性设计)
echo ""
echo ">>> [6a] Generating random multi-object data (no IASC)..."
python3 data/generate_multiobj_no_iasc.py \
    --src_dir ~/GraspMind/data/scenes \
    --out_dir ~/GraspMind/data/scenes_multiobj_random \
    --num_scenes 8000 \
    --seed 123

# Step 2: 在随机数据上训练 CLIP+CA+CAL (消融 IASC)
echo ""
echo ">>> [6b] CLIP+CA+CAL w/o IASC (random multi-object scenes)"
python3 scripts/train.py \
    --model clip_crossattn \
    --data_dir ~/GraspMind/data/scenes_multiobj_random \
    --output_dir $BASE_OUTPUT/clip_crossattn_no_iasc \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    --cal_weight 0.1 \
    2>&1 | tee $BASE_OUTPUT/clip_crossattn_no_iasc_train.log

# --- Ablation: w/o CAL (CLIP+CA without contrastive loss) ---
echo ""
echo ">>> [7] CLIP+CA w/o CAL (ablation for contrastive loss)"
python3 scripts/train.py \
    --model clip_crossattn \
    --data_dir $DATA_DIR \
    --output_dir $BASE_OUTPUT/clip_crossattn_no_cal \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --num_points $NUM_POINTS \
    --feat_dim $FEAT_DIM \
    --lr $LR \
    --patience $PATIENCE \
    --cal_weight 0 \
    2>&1 | tee $BASE_OUTPUT/clip_crossattn_no_cal_train.log

echo ""
echo "============================================================"
echo "  All baselines + ablation complete!"
echo "  Results in: $BASE_OUTPUT"
echo "============================================================"
echo ""
