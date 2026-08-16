#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/scenes_v2_nonconfusable}"
NUM_SCENES="${NUM_SCENES:-25000}"
SEED="${SEED:-42}"

cd "$REPO_ROOT"
python data/generate_multiobj_v2.py \
    --out_dir "$DATA_DIR" \
    --num_scenes "$NUM_SCENES" \
    --objs_per_scene_min 4 \
    --objs_per_scene_max 6 \
    --points_per_obj 400 \
    --num_grasps_per_obj 60 \
    --gripper_width 0.08 \
    --scene_policy nonconfusable \
    --seed "$SEED"

