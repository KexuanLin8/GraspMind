"""
GraspMind - 生成 Object-Only 数据集 (IASC 消融用)

只生成 object_level 指令，不使用 IASC 课程化策略。
与完整 IASC 数据集对比，证明多粒度课程的有效性。

做法: 复用已有的点云数据，只替换指令和标注。

用法:
    python3 generate_object_only.py
"""

import os
import sys
import json
import shutil
from pathlib import Path
from typing import Dict, List
import numpy as np

# 复用已有的 IASC 工具
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_generator import YCB_OBJECT_INFO


def main():
    data_dir = Path.home() / "GraspMind" / "data" / "scenes"
    output_dir = Path.home() / "GraspMind" / "data" / "scenes_object_only"

    print("=" * 60)
    print("  Generating Object-Only Dataset (IASC Ablation)")
    print("=" * 60)

    # 加载原始配置
    config_path = data_dir / "iasc_configs.json"
    with open(str(config_path)) as f:
        original_configs = json.load(f)

    index_path = data_dir / "dataset_index.json"
    with open(str(index_path)) as f:
        original_index = json.load(f)

    total = original_index["total_scenes"]
    print(f"  Original scenes: {total}")

    # 创建输出目录结构
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "annotations").mkdir(exist_ok=True)

    # 软链接点云和 RGB 目录 (复用，不复制)
    for subdir in ["pointcloud", "rgb", "depth"]:
        src = data_dir / subdir
        dst = output_dir / subdir
        if src.exists() and not dst.exists():
            os.symlink(str(src), str(dst))
            print(f"  Linked {subdir}/")

    # 生成 object-only 配置
    # 所有指令统一为 "Pick up the {object}."
    object_only_configs = []
    for cfg in original_configs:
        target = cfg.get("target_object", "object")

        # 从 YCB_OBJECT_INFO 获取类别名
        category = target
        for key, info in YCB_OBJECT_INFO.items():
            if key == target or info.get("category", "") == target:
                category = info.get("category", target)
                break

        new_cfg = {
            "scene_id": cfg["scene_id"],
            "target_object": cfg.get("target_object", "object"),
            "instruction": f"Pick up the {category}.",
            "instruction_type": "object_level",
            "objects": cfg.get("objects", []),
            "difficulty": "easy",
        }
        # 保留原始的 target_position 如果有
        if "target_position" in cfg:
            new_cfg["target_position"] = cfg["target_position"]

        object_only_configs.append(new_cfg)

    # 统计
    print(f"\n  Generated {len(object_only_configs)} object-only configs")
    print(f"  All instructions are object_level")

    # 保存
    with open(str(output_dir / "iasc_configs.json"), "w") as f:
        json.dump(object_only_configs, f, indent=2)

    # 复制 index
    new_index = original_index.copy()
    new_index["instruction_distribution"] = {"object_level": total}
    with open(str(output_dir / "dataset_index.json"), "w") as f:
        json.dump(new_index, f, indent=2)

    # 软链接 annotations (affordance 标签不变，只是指令变了)
    src_annot = data_dir / "annotations"
    dst_annot = output_dir / "annotations"
    if src_annot.exists():
        # 删除之前创建的空目录
        if dst_annot.exists() and not dst_annot.is_symlink():
            dst_annot.rmdir()
        if not dst_annot.exists():
            os.symlink(str(src_annot), str(dst_annot))
            print(f"  Linked annotations/")

    # 验证
    sample = object_only_configs[0]
    print(f"\n  Sample config:")
    print(f"    scene_id: {sample['scene_id']}")
    print(f"    instruction: {sample['instruction']}")
    print(f"    type: {sample['instruction_type']}")

    print(f"\n  Output: {output_dir}")
    print(f"\n{'=' * 60}")
    print(f"  Object-Only dataset ready!")
    print(f"  Now train with: python3 scripts/train.py --data_dir {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
