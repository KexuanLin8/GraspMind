"""
GraspMind - 完整数据生成 Pipeline
整合 场景生成 + IASC 对抗性课程 + 数据采集

用法:
    # 生成 3000 个场景的完整训练数据
    python3 run_pipeline.py --num_scenes 3000 --num_envs 64

    # 快速测试（少量数据）
    python3 run_pipeline.py --num_scenes 50 --num_envs 16 --quick_test

输出目录:
    ~/GraspMind/data/scenes/
    ├── rgb/           PNG 图像
    ├── depth/         numpy 深度图
    ├── pointcloud/    numpy 点云
    ├── configs/       每场景 JSON 配置
    ├── preview/       预览图
    └── index.json     总索引
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch

# 添加当前目录到 path
sys.path.insert(0, str(Path(__file__).parent))

from scene_generator import DataCollector, SceneConfig, YCB_OBJECT_INFO
from iasc_curriculum import (
    IASCGenerator,
    generate_curriculum_dataset,
    print_dataset_stats,
)


def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind Full Data Pipeline")
    parser.add_argument("--num_scenes", type=int, default=3000, help="总场景数")
    parser.add_argument("--num_envs", type=int, default=64, help="GPU 并行环境数")
    parser.add_argument("--num_objects", type=int, default=5, help="每场景物体数")
    parser.add_argument("--image_size", type=int, default=256, help="图像分辨率")
    parser.add_argument("--difficulty", type=str, default="medium",
                        choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--quick_test", action="store_true", help="快速测试模式")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.quick_test:
        args.num_scenes = min(args.num_scenes, 50)
        args.num_envs = min(args.num_envs, 16)
        print("[Quick test mode]")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 60)
    print("  GraspMind Data Generation Pipeline")
    print("=" * 60)
    print(f"  Scenes:      {args.num_scenes}")
    print(f"  Objects:     {args.num_objects}/scene")
    print(f"  Difficulty:  {args.difficulty}")
    print(f"  Image size:  {args.image_size}")
    print(f"  GPU envs:    {args.num_envs}")
    print(f"  Save dir:    {args.save_dir}")
    print("=" * 60)

    # ============================================
    # Step 1: 生成 IASC 场景配置
    # ============================================
    print("\n[Step 1/3] Generating IASC scene configurations...")
    t0 = time.time()

    configs = generate_curriculum_dataset(
        num_scenes=args.num_scenes,
        num_objects=args.num_objects,
        seed=args.seed,
        difficulty=args.difficulty,
    )
    print_dataset_stats(configs)
    print(f"  Config generation: {time.time()-t0:.1f}s")

    # ============================================
    # Step 2: 创建环境 & 采集数据
    # ============================================
    print("\n[Step 2/3] Collecting scene data with GPU parallel simulation...")
    t1 = time.time()

    collector = DataCollector(
        num_envs=args.num_envs,
        save_dir=args.save_dir,
        image_size=args.image_size,
    )

    all_records = []
    num_batches = (len(configs) + args.num_envs - 1) // args.num_envs

    for batch_idx in range(num_batches):
        batch_start = batch_idx * args.num_envs
        batch_end = min(batch_start + args.num_envs, len(configs))
        batch_configs = configs[batch_start:batch_end]

        # 采集数据
        records = collector.collect_batch(batch_configs)
        all_records.extend(records[:len(batch_configs)])

        # 前几个批次生成预览
        if batch_idx < 3:
            for i, rec in enumerate(records[:min(4, len(batch_configs))]):
                collector.generate_preview(rec, batch_start + i)

        # 进度
        done = batch_end
        elapsed = time.time() - t1
        speed = done / elapsed if elapsed > 0 else 0
        eta = (len(configs) - done) / speed if speed > 0 else 0

        if (batch_idx + 1) % max(1, num_batches // 20) == 0 or batch_idx == num_batches - 1:
            print(
                f"  [{done:>5}/{len(configs)}] "
                f"{speed:.1f} scenes/s | "
                f"Elapsed: {elapsed:.0f}s | "
                f"ETA: {eta:.0f}s"
            )

    collector.close()
    print(f"  Data collection: {time.time()-t1:.1f}s")

    # ============================================
    # Step 3: 保存索引和统计
    # ============================================
    print("\n[Step 3/3] Saving index and statistics...")
    t2 = time.time()

    save_dir = Path(args.save_dir)

    # 按指令类型统计
    type_stats = {}
    for rec in all_records:
        t = rec.get("instruction_type", "unknown")
        type_stats[t] = type_stats.get(t, 0) + 1

    # 保存完整索引
    index = {
        "total_scenes": len(all_records),
        "num_objects_per_scene": args.num_objects,
        "image_size": args.image_size,
        "difficulty": args.difficulty,
        "instruction_type_distribution": type_stats,
        "generation_args": vars(args),
        "scenes": [],
    }

    for rec in all_records:
        scene_entry = {
            "scene_id": rec.get("scene_id", -1),
            "instruction": rec.get("instruction", ""),
            "instruction_type": rec.get("instruction_type", ""),
            "target_object": rec.get("target_object", ""),
            "num_objects": rec.get("num_objects", 0),
            "config_path": rec.get("config_path", ""),
        }
        # 添加相机数据路径
        for key in rec:
            if key.startswith("cam_"):
                cam_info = rec[key]
                scene_entry[key] = {
                    "rgb_path": cam_info.get("rgb_path", ""),
                    "depth_path": cam_info.get("depth_path", ""),
                    "pointcloud_path": cam_info.get("pointcloud_path", ""),
                    "num_points": cam_info.get("num_points", 0),
                }
        index["scenes"].append(scene_entry)

    index_path = save_dir / "dataset_index.json"
    with open(str(index_path), "w") as f:
        json.dump(index, f, indent=2)

    # 保存 IASC 配置（用于论文分析）
    iasc_path = save_dir / "iasc_configs.json"
    with open(str(iasc_path), "w") as f:
        json.dump([c.to_dict() for c in configs], f, indent=2)

    total_time = time.time() - t0

    # ============================================
    # 最终报告
    # ============================================
    print(f"\n{'=' * 60}")
    print(f"  Pipeline Complete!")
    print(f"{'=' * 60}")
    print(f"  Total scenes:    {len(all_records)}")
    print(f"  Total time:      {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Speed:           {len(all_records)/total_time:.1f} scenes/s")
    print(f"\n  Instruction type distribution:")
    for t, count in sorted(type_stats.items()):
        bar = "█" * int(40 * count / len(all_records))
        print(f"    {t:25s} {count:5d} ({100*count/len(all_records):5.1f}%) {bar}")

    # 检查磁盘使用
    total_size = sum(
        f.stat().st_size for f in save_dir.rglob("*") if f.is_file()
    )
    print(f"\n  Disk usage:      {total_size / 1024**2:.1f} MB")
    print(f"  Index saved to:  {index_path}")
    print(f"  Preview images:  {save_dir / 'preview'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
