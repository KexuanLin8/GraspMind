#!/bin/bash
set -euo pipefail

# ============================================================
# GraspMind Multi-Object Pipeline
# 从头开始: 数据 → 训练 → 消融 → 评估 → 可视化
# ============================================================

echo "============================================================"
echo "  GraspMind Multi-Object Complete Pipeline"
echo "============================================================"

PROJ=~/GraspMind
DATA_SRC=$PROJ/data/scenes                    # 原始单物体数据
DATA_MULTI=$PROJ/data/scenes_multiobj          # 多物体合成数据
DATA_OBJONLY=$PROJ/data/scenes_multiobj_objonly # IASC消融数据

OUT_FULL=$PROJ/outputs_multi                   # 全模型输出
OUT_NOLANG=$PROJ/outputs_multi_no_lang         # 消融: 无语言
OUT_NOCA=$PROJ/outputs_multi_no_ca             # 消融: 无cross-attn
OUT_NOIASC=$PROJ/outputs_multi_no_iasc         # 消融: 无IASC

# ============================================================
# Step 1: 生成多物体合成数据
# ============================================================
echo ""
echo ">>> Step 1: Generate multi-object dataset"
cd $PROJ/data
python3 generate_multiobj.py --num_scenes 3000 --objs_per_scene 5

# ============================================================
# Step 2: 生成 IASC 消融数据 (object_level only)
# ============================================================
echo ""
echo ">>> Step 2: Generate IASC ablation data"
python3 generate_multiobj_ablation.py

# ============================================================
# Step 3: 训练全模型
# ============================================================
echo ""
echo ">>> Step 3: Train full model on multi-object data"
cd $PROJ
CUDA_VISIBLE_DEVICES=0 python3 scripts/train.py \
    --epochs 100 \
    --batch_size 32 \
    --num_points 1024 \
    --data_dir $DATA_MULTI \
    --output_dir $OUT_FULL

# ============================================================
# Step 4: 消融训练 (并行在两张卡上)
# ============================================================
echo ""
echo ">>> Step 4: Ablation training (parallel on 2 GPUs)"

# 4a. no_lang
CUDA_VISIBLE_DEVICES=0 nohup python3 scripts/train.py \
    --epochs 100 --batch_size 32 --num_points 1024 \
    --data_dir $DATA_MULTI \
    --ablation no_lang \
    --output_dir $OUT_NOLANG \
    > $OUT_NOLANG/train.log 2>&1 &
PID_NOLANG=$!

# 4b. no_cross_attn
CUDA_VISIBLE_DEVICES=1 nohup python3 scripts/train.py \
    --epochs 100 --batch_size 32 --num_points 1024 \
    --data_dir $DATA_MULTI \
    --ablation no_cross_attn \
    --output_dir $OUT_NOCA \
    > $OUT_NOCA/train.log 2>&1 &
PID_NOCA=$!

echo "  no_lang PID: $PID_NOLANG"
echo "  no_ca   PID: $PID_NOCA"
echo "  Waiting for ablation training..."
wait $PID_NOLANG $PID_NOCA
echo "  Ablation training done!"

# 4c. no_iasc (object_level only data)
echo ""
echo ">>> Step 4c: no-IASC ablation training"
CUDA_VISIBLE_DEVICES=0 python3 scripts/train.py \
    --epochs 100 --batch_size 32 --num_points 1024 \
    --data_dir $DATA_OBJONLY \
    --output_dir $OUT_NOIASC

# ============================================================
# Step 5: 评估所有模型
# ============================================================
echo ""
echo ">>> Step 5: Evaluate all models"

echo "--- Full model ---"
python3 scripts/evaluate.py \
    --checkpoint $OUT_FULL/checkpoints/best.pt \
    --data_dir $DATA_MULTI

echo "--- no_lang ---"
python3 scripts/evaluate.py \
    --checkpoint $OUT_NOLANG/checkpoints/best.pt \
    --data_dir $DATA_MULTI

echo "--- no_cross_attn ---"
python3 scripts/evaluate.py \
    --checkpoint $OUT_NOCA/checkpoints/best.pt \
    --data_dir $DATA_MULTI

echo "--- no_iasc (评估多粒度测试集) ---"
python3 scripts/evaluate.py \
    --checkpoint $OUT_NOIASC/checkpoints/best.pt \
    --data_dir $DATA_MULTI

# ============================================================
# Step 6: Oracle Hit Rate 评估
# ============================================================
echo ""
echo ">>> Step 6: Oracle grasp evaluation"
python3 scripts/grasp_eval.py \
    --checkpoint $OUT_FULL/checkpoints/best.pt \
    --data_dir $DATA_MULTI

# ============================================================
# Step 7: 论文可视化
# ============================================================
echo ""
echo ">>> Step 7: Paper visualizations"
python3 scripts/visualize_multiobj.py \
    --checkpoint $OUT_FULL/checkpoints/best.pt \
    --checkpoint_no_lang $OUT_NOLANG/checkpoints/best.pt \
    --data_dir $DATA_MULTI

echo ""
echo "============================================================"
echo "  Pipeline Complete!"
echo "============================================================"
echo "  Results:  $OUT_FULL"
echo "  Figures:  $PROJ/outputs/paper_figures_multi/"
echo "============================================================"
