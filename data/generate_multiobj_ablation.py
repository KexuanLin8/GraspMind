"""
GraspMind - 多物体场景 IASC 消融数据生成

生成只用 object_level 指令的多物体数据 (用于 no-IASC 消融对比)

核心区别: 所有指令都退化为 "Pick up the {category}."
- 没有颜色、空间、部件、功能等高级描述
- 模型只能靠物体类别来定位, 体现 IASC 课程化的价值

用法:
    python3 generate_multiobj_ablation.py
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_generator import YCB_OBJECT_INFO, ALL_YCB_OBJECTS
from generate_multiobj import (
    load_object_library,
    place_objects_on_table,
    generate_multiobj_affordance,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--multiobj_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes_multiobj"))
    parser.add_argument("--out_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes_multiobj_objonly"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    multiobj_dir = Path(args.multiobj_dir)
    out_dir = Path(args.out_dir)

    print("=" * 60)
    print("  Multi-Object IASC Ablation (object_level only)")
    print("=" * 60)

    # 复用多物体数据的点云和标注 (symlink)
    for subdir in ["pointcloud", "annotations"]:
        dst = out_dir / subdir
        src = multiobj_dir / subdir
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(src), str(dst))
            print(f"  Linked: {subdir}")

    # 加载多物体配置
    with open(str(multiobj_dir / "iasc_configs.json")) as f:
        orig_configs = json.load(f)

    # 退化所有指令为 object_level
    new_configs = []
    for cfg in orig_configs:
        target = cfg.get("target_object", "")
        info = YCB_OBJECT_INFO.get(target, {})
        category = info.get("category", "object")

        new_cfg = dict(cfg)
        new_cfg["instruction"] = f"Pick up the {category}."
        new_cfg["instruction_type"] = "object_level"
        new_configs.append(new_cfg)

    # 保存
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    with open(str(out_dir / "iasc_configs.json"), "w") as f:
        json.dump(new_configs, f, indent=2)

    # 复制 dataset_index
    with open(str(multiobj_dir / "dataset_index.json")) as f:
        index = json.load(f)
    with open(str(out_dir / "dataset_index.json"), "w") as f:
        json.dump(index, f, indent=2)

    print(f"\n  Total scenes: {len(new_configs)}")
    print(f"  All instructions → object_level")
    print(f"  Sample: \"{new_configs[0]['instruction']}\"")
    print(f"  Output: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
