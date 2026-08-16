#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_DATA="${SMOKE_DATA:-$REPO_ROOT/data/scenes_v2_smoke}"
SMOKE_OUTPUT="${SMOKE_OUTPUT:-$REPO_ROOT/outputs/smoke}"

cd "$REPO_ROOT"
python data/generate_multiobj_v2.py \
    --out_dir "$SMOKE_DATA" \
    --num_scenes 100 \
    --objs_per_scene_min 4 \
    --objs_per_scene_max 6 \
    --points_per_obj 400 \
    --num_grasps_per_obj 60 \
    --scene_policy iasc \
    --quick_test \
    --seed 42

python scripts/train_v2.py \
    --model lcaf_v2 \
    --ckpt_name smoke_test \
    --data_dir "$SMOKE_DATA" \
    --output_dir "$SMOKE_OUTPUT" \
    --lang_encoder clip \
    --no_refine \
    --quick_test \
    --seed 42

test -f "$SMOKE_OUTPUT/checkpoints_v2/smoke_test/best.pt"
echo "Smoke test passed."

