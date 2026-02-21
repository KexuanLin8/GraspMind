"""
GraspMind - 随机多物体场景生成 (w/o IASC 消融)

与 generate_multiobj.py 的唯一区别:
  物体选择完全随机, 不使用 IASC 的对抗性策略

生成的数据用于 "w/o IASC" 消融实验:
  - 保留全部 6 种指令粒度 (object, attribute, spatial, part, functional, mixed)
  - 保留多物体合成流程 (place_objects_on_table)
  - 只是物体组合不再有针对性的对抗设计

用法:
    python3 generate_multiobj_no_iasc.py
    python3 generate_multiobj_no_iasc.py --num_scenes 8000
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
    generate_instruction,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Object Scene Generator (Random, no IASC)")
    parser.add_argument("--src_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--out_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes_multiobj_random"))
    parser.add_argument("--num_scenes", type=int, default=8000)
    parser.add_argument("--objs_per_scene", type=int, default=5)
    parser.add_argument("--num_points_per_obj", type=int, default=400)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def select_random_objects(available, n):
    """纯随机选择物体, 不做任何对抗性设计."""
    selected = np.random.choice(available, n, replace=False).tolist()
    target_idx = np.random.randint(0, n)
    return selected, target_idx


def main():
    args = parse_args()
    np.random.seed(args.seed)

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)

    print("=" * 60)
    print("  GraspMind Multi-Object (RANDOM, no IASC)")
    print("=" * 60)
    print(f"  Source:     {src_dir}")
    print(f"  Output:     {out_dir}")
    print(f"  Scenes:     {args.num_scenes}")
    print(f"  Objs/scene: {args.objs_per_scene}")

    # 创建输出目录
    for subdir in ["pointcloud", "annotations", "configs"]:
        (out_dir / subdir).mkdir(parents=True, exist_ok=True)

    # 加载原始单物体配置
    with open(str(src_dir / "iasc_configs.json")) as f:
        orig_configs = json.load(f)

    # Step 1: 建立物体点云库 (和 generate_multiobj.py 一样)
    print("\n  [Step 1] Building object point cloud library...")
    library = load_object_library(src_dir, orig_configs)

    print(f"  Objects in library: {len(library)}")
    for obj_id, pcs in sorted(library.items()):
        info = YCB_OBJECT_INFO.get(obj_id, {})
        print(f"    {obj_id:<30} ({info.get('category', '?'):>10}) x {len(pcs)} samples")

    available_objects = [k for k, v in library.items() if len(v) >= 3]
    if len(available_objects) < args.objs_per_scene:
        print(f"  WARNING: Only {len(available_objects)} objects, "
              f"reducing objs_per_scene")
        args.objs_per_scene = min(args.objs_per_scene, len(available_objects))

    # Step 2: 生成场景 (物体选择完全随机)
    print(f"\n  [Step 2] Generating {args.num_scenes} RANDOM multi-object scenes...")

    type_distribution = {
        "object_level": 0.20,
        "attribute_level": 0.20,
        "spatial_level": 0.15,
        "part_level": 0.20,
        "functional_level": 0.15,
        "mixed": 0.10,
    }
    types = list(type_distribution.keys())
    probs = list(type_distribution.values())

    all_configs = []
    start_time = time.time()

    for scene_id in range(args.num_scenes):
        # 指令类型 (相同分布)
        inst_type = np.random.choice(types, p=probs)

        # *** 核心区别: 纯随机物体选择 ***
        selected_objs, target_idx = select_random_objects(
            available_objects, args.objs_per_scene
        )
        target_obj = selected_objs[target_idx]

        # 选择点云样本
        object_pcs = []
        for obj_id in selected_objs:
            samples = library[obj_id]
            pc = samples[np.random.randint(len(samples))]
            object_pcs.append(pc)

        # 合成多物体场景
        combined_pc, obj_labels, obj_ranges = place_objects_on_table(
            object_pcs,
            num_points_per_obj=args.num_points_per_obj,
            table_size=0.5,
        )

        # 生成 affordance
        target_label = target_idx + 1
        affordance = generate_multiobj_affordance(combined_pc, obj_labels, target_label)

        # 生成指令 (相同指令生成逻辑)
        instruction = generate_instruction(
            target_obj, selected_objs, target_idx, inst_type
        )

        # 保存
        np.save(str(out_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"),
                combined_pc)
        np.save(str(out_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"),
                affordance)
        np.save(str(out_dir / "annotations" / f"{scene_id:06d}_object_labels.npy"),
                obj_labels)

        cfg = {
            "scene_id": scene_id,
            "objects": selected_objs,
            "target_idx": target_idx,
            "target_object": target_obj,
            "target_info": YCB_OBJECT_INFO.get(target_obj, {}),
            "instruction": instruction,
            "instruction_type": inst_type,
            "num_objects": args.objs_per_scene,
            "object_ranges": obj_ranges,
        }
        all_configs.append(cfg)

        if (scene_id + 1) % 500 == 0 or scene_id == args.num_scenes - 1:
            elapsed = time.time() - start_time
            speed = (scene_id + 1) / elapsed
            print(f"  [{scene_id+1:>5}/{args.num_scenes}] speed={speed:.0f}/s | "
                  f"inst_type={inst_type}")

    # 保存索引
    index = {
        "total_scenes": args.num_scenes,
        "objs_per_scene": args.objs_per_scene,
        "points_per_obj": args.num_points_per_obj,
        "total_points_per_scene": args.objs_per_scene * args.num_points_per_obj + 200,
        "multi_object": True,
        "iasc": False,  # 标记: 无 IASC
    }
    with open(str(out_dir / "dataset_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    with open(str(out_dir / "iasc_configs.json"), "w") as f:
        json.dump(all_configs, f, indent=2)

    # 统计
    elapsed = time.time() - start_time
    type_counts = defaultdict(int)
    for cfg in all_configs:
        type_counts[cfg["instruction_type"]] += 1

    print(f"\n{'=' * 60}")
    print(f"  Random Multi-Object Dataset Complete!")
    print(f"{'=' * 60}")
    print(f"  Scenes:     {args.num_scenes}")
    print(f"  Objs/scene: {args.objs_per_scene}")
    print(f"  IASC:       OFF (random selection)")
    print(f"  Time:       {elapsed:.1f}s")
    print(f"\n  Instruction distribution:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t:<20} {c:>5} ({c/args.num_scenes:.0%})")
    print(f"\n  Output: {out_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
