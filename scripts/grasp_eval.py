"""
GraspMind - 抓取成功率评估 (Oracle-Based + Live Simulation)

两种评估模式:
1. Oracle Evaluation: 模型预测的 top-k 点是否落在目标物体附近
   → 标准做法，无需复杂控制器
2. Live Simulation: 在实时仿真中获取 RGBD → 模型预测 → 判断命中
   → 证明 end-to-end 可行性

指标:
- Hit Rate@k: top-k 预测点中，至少一个在目标物体半径内的比例
- Mean Distance: top-1 预测点到目标物体中心的平均距离
- Per-Granularity breakdown

用法:
    python3 grasp_eval.py --checkpoint ~/GraspMind/outputs/checkpoints/best.pt
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.hlg_module import HLGModule


def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind Grasp Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs"))
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--hit_radius", type=float, default=0.08,
                        help="判断命中的半径 (m)")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--num_envs", type=int, default=64,
                        help="Live simulation 并行环境数")
    parser.add_argument("--live_trials", type=int, default=200,
                        help="Live simulation 试验数")
    return parser.parse_args()


# ============================================================
# Mode 1: Oracle Evaluation (基于已有数据)
# ============================================================

def oracle_evaluation(
    model: LCAFNetwork,
    data_dir: Path,
    device: str,
    num_points: int = 1024,
    hit_radius: float = 0.08,
    top_k: int = 5,
) -> Dict:
    """
    Oracle 评估: 用保存的数据评估模型的目标定位能力

    对每个场景:
    1. 加载点云 + 指令
    2. 加载 GT 目标物体位置
    3. 模型预测 affordance → 选 top-k 点
    4. 检查 top-k 是否命中目标 (距离 < hit_radius)
    """
    # 加载配置
    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)
    with open(str(data_dir / "dataset_index.json")) as f:
        index = json.load(f)

    config_map = {c["scene_id"]: c for c in configs}

    # 使用验证集
    total = index["total_scenes"]
    split_idx = int(total * 0.85)
    val_ids = list(range(split_idx, total))

    model.eval()

    # 统计
    overall = {"hit@1": 0, "hit@3": 0, "hit@5": 0, "total": 0, "distances": []}
    per_type = defaultdict(lambda: {"hit@1": 0, "hit@3": 0, "hit@5": 0, "total": 0, "distances": []})
    random_baseline = {"hit@1": 0, "hit@3": 0, "hit@5": 0, "total": 0, "distances": []}

    for sid in val_ids:
        cfg = config_map.get(sid, {})
        instruction = cfg.get("instruction", "Pick up the object.")
        inst_type = cfg.get("instruction_type", "object_level")

        # 加载点云
        pc_path = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        if not pc_path.exists():
            continue

        raw_pc = np.load(str(pc_path)).astype(np.float32)
        valid = np.linalg.norm(raw_pc, axis=-1) > 0.01
        valid &= np.isfinite(raw_pc).all(axis=-1)
        valid_pc = raw_pc[valid] if valid.sum() > 10 else raw_pc

        if len(valid_pc) >= num_points:
            idx = np.random.choice(len(valid_pc), num_points, replace=False)
        else:
            idx = np.random.choice(len(valid_pc), num_points, replace=True)
        pc = valid_pc[idx]

        # 获取目标位置 (从 affordance GT 中推断: 最高 affordance 点的位置)
        aff_path = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
        if aff_path.exists():
            raw_aff = np.load(str(aff_path)).astype(np.float32)
            valid_aff = raw_aff[valid] if len(raw_aff) == len(raw_pc) else raw_aff
            sampled_aff = valid_aff[idx]

            # 目标位置 = affordance 最高点的加权中心
            if sampled_aff.max() > 0.1:
                weights = np.clip(sampled_aff - 0.5, 0, 1)
                if weights.sum() > 0:
                    target_pos = np.average(pc, weights=weights, axis=0)
                else:
                    target_pos = pc[sampled_aff.argmax()]
            else:
                target_pos = pc.mean(axis=0)
        else:
            # 从 config 获取
            if "target_position" in cfg:
                target_pos = np.array(cfg["target_position"], dtype=np.float32)
            else:
                target_pos = pc.mean(axis=0)

        # 模型预测
        xyz = torch.from_numpy(pc).unsqueeze(0).float().to(device)
        tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(xyz, tokens)
            aff_pred = pred["affordance"][0].cpu().numpy()

        # Top-k 预测点
        top_indices = np.argsort(aff_pred)[::-1][:top_k]
        top_positions = pc[top_indices]

        # 计算到目标的距离
        top_dists = np.linalg.norm(top_positions - target_pos, axis=-1)

        # Hit@k
        overall["total"] += 1
        overall["distances"].append(float(top_dists[0]))
        if top_dists[0] < hit_radius:
            overall["hit@1"] += 1
        if min(top_dists[:3]) < hit_radius:
            overall["hit@3"] += 1
        if min(top_dists[:top_k]) < hit_radius:
            overall["hit@5"] += 1

        # Per-type
        per_type[inst_type]["total"] += 1
        per_type[inst_type]["distances"].append(float(top_dists[0]))
        if top_dists[0] < hit_radius:
            per_type[inst_type]["hit@1"] += 1
        if min(top_dists[:3]) < hit_radius:
            per_type[inst_type]["hit@3"] += 1
        if min(top_dists[:top_k]) < hit_radius:
            per_type[inst_type]["hit@5"] += 1

        # 随机 baseline
        rand_indices = np.random.choice(len(pc), top_k, replace=False)
        rand_positions = pc[rand_indices]
        rand_dists = np.linalg.norm(rand_positions - target_pos, axis=-1)

        random_baseline["total"] += 1
        random_baseline["distances"].append(float(rand_dists[0]))
        if rand_dists[0] < hit_radius:
            random_baseline["hit@1"] += 1
        if min(rand_dists[:3]) < hit_radius:
            random_baseline["hit@3"] += 1
        if min(rand_dists[:top_k]) < hit_radius:
            random_baseline["hit@5"] += 1

    # 汇总结果
    def compute_rates(d):
        n = max(d["total"], 1)
        return {
            "hit@1": d["hit@1"] / n,
            "hit@3": d["hit@3"] / n,
            "hit@5": d["hit@5"] / n,
            "mean_dist": float(np.mean(d["distances"])) if d["distances"] else 0,
            "median_dist": float(np.median(d["distances"])) if d["distances"] else 0,
            "total": d["total"],
        }

    results = {
        "overall": compute_rates(overall),
        "random_baseline": compute_rates(random_baseline),
        "per_type": {t: compute_rates(v) for t, v in per_type.items()},
    }

    return results


# ============================================================
# Mode 2: Live Simulation Evaluation
# ============================================================

def live_simulation_evaluation(
    model: LCAFNetwork,
    device: str,
    num_envs: int = 64,
    num_trials: int = 200,
    num_points: int = 1024,
    hit_radius: float = 0.08,
) -> Dict:
    """
    Live simulation: 从实时仿真获取观测 → 模型预测 → 评估

    证明模型在未见过的场景上也能工作
    """
    import gymnasium as gym
    import mani_skill.envs

    print(f"  Creating live env with {num_envs} envs...")
    env = gym.make(
        "PickSingleYCB-v1",
        num_envs=num_envs,
        sim_backend="gpu",
        obs_mode="rgbd",
        render_mode="rgb_array",
    )

    model.eval()
    total_hit1 = 0
    total_hit5 = 0
    total_trials = 0
    distances = []

    action_dim = env.unwrapped.single_action_space.shape[0]

    num_rounds = (num_trials + num_envs - 1) // num_envs

    for round_idx in range(num_rounds):
        obs, _ = env.reset()

        # 让物体稳定
        zero_action = torch.zeros(num_envs, action_dim, device=device)
        for _ in range(20):
            obs, _, _, _, _ = env.step(zero_action)

        # 从 RGBD 提取点云
        sensor_data = obs["sensor_data"]["base_camera"]
        depth = sensor_data["depth"]  # (B, H, W, 1)
        # 获取相机内参
        intrinsic = obs["sensor_param"]["base_camera"]["intrinsic_cv"]  # (B, 3, 3)
        cam2world = obs["sensor_param"]["base_camera"]["cam2world_gl"]  # (B, 4, 4)

        B, H, W, _ = depth.shape

        for env_idx in range(min(num_envs, num_trials - total_trials)):
            # 深度转点云
            d = depth[env_idx, :, :, 0].cpu().numpy()  # (H, W)
            K = intrinsic[env_idx].cpu().numpy()  # (3, 3)
            c2w = cam2world[env_idx].cpu().numpy()  # (4, 4)

            # 生成像素坐标网格
            u, v = np.meshgrid(np.arange(W), np.arange(H))
            z = d.astype(np.float32)

            # 过滤无效深度
            valid = (z > 0.01) & (z < 5.0) & np.isfinite(z)

            if valid.sum() < 100:
                continue

            # 反投影到相机坐标系
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]

            x_cam = (u[valid] - cx) * z[valid] / fx
            y_cam = (v[valid] - cy) * z[valid] / fy
            z_cam = z[valid]

            # 相机坐标 → 世界坐标 (OpenGL convention: y-up, z-back)
            pts_cam = np.stack([x_cam, -y_cam, -z_cam, np.ones_like(z_cam)], axis=-1)
            pts_world = (c2w @ pts_cam.T).T[:, :3]

            # 采样
            if len(pts_world) >= num_points:
                idx = np.random.choice(len(pts_world), num_points, replace=False)
            else:
                idx = np.random.choice(len(pts_world), num_points, replace=True)
            pc = pts_world[idx].astype(np.float32)

            # 获取目标物体位置 (从 state 中)
            goal_pos = obs["extra"]["goal_pos"][env_idx].cpu().numpy()

            # 生成指令 (简单的 object level)
            instruction = "Pick up the object."

            # 模型预测
            xyz = torch.from_numpy(pc).unsqueeze(0).float().to(device)
            tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(xyz, tokens)
                aff = pred["affordance"][0].cpu().numpy()

            # Top-k
            top_idx = np.argsort(aff)[::-1][:5]
            top_pos = pc[top_idx]
            top_dists = np.linalg.norm(top_pos - goal_pos, axis=-1)

            dist1 = top_dists[0]
            distances.append(float(dist1))

            if dist1 < hit_radius:
                total_hit1 += 1
            if min(top_dists) < hit_radius:
                total_hit5 += 1

            total_trials += 1

        if total_trials >= num_trials:
            break

        if (round_idx + 1) % 2 == 0:
            sr1 = total_hit1 / max(total_trials, 1)
            print(f"  [{total_trials:>4}] Hit@1: {sr1:.1%}")

    env.close()

    n = max(total_trials, 1)
    return {
        "hit@1": total_hit1 / n,
        "hit@5": total_hit5 / n,
        "mean_dist": float(np.mean(distances)) if distances else 0,
        "total_trials": total_trials,
    }


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  GraspMind - Grasp Evaluation")
    print("=" * 60)
    print(f"  Checkpoint:   {args.checkpoint}")
    print(f"  Hit radius:   {args.hit_radius}m")
    print(f"  Top-k:        {args.top_k}")

    # 加载模型
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    model = LCAFNetwork(
        feat_dim=saved_args.get("feat_dim", 256),
        num_points=saved_args.get("num_points", args.num_points),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Model loaded (epoch {ckpt.get('epoch', '?')})")

    data_dir = Path(args.data_dir)

    # ===== Oracle Evaluation =====
    print(f"\n{'=' * 50}")
    print(f"  Oracle Evaluation (saved data)")
    print(f"{'=' * 50}")

    oracle_results = oracle_evaluation(
        model, data_dir, device,
        num_points=args.num_points,
        hit_radius=args.hit_radius,
        top_k=args.top_k,
    )

    ours = oracle_results["overall"]
    rand = oracle_results["random_baseline"]

    print(f"\n  {'Method':<25} {'Hit@1':>8} {'Hit@3':>8} {'Hit@5':>8} {'Mean Dist':>10}")
    print(f"  {'-' * 62}")
    print(f"  {'GraspMind (ours)':<25} {ours['hit@1']:>7.1%} {ours['hit@3']:>7.1%} "
          f"{ours['hit@5']:>7.1%} {ours['mean_dist']:>9.4f}m")
    print(f"  {'Random':<25} {rand['hit@1']:>7.1%} {rand['hit@3']:>7.1%} "
          f"{rand['hit@5']:>7.1%} {rand['mean_dist']:>9.4f}m")

    print(f"\n  Per-Granularity Hit@1:")
    for inst_type in sorted(oracle_results["per_type"].keys()):
        vals = oracle_results["per_type"][inst_type]
        print(f"    {inst_type:<20} Hit@1={vals['hit@1']:.1%}  "
              f"Hit@5={vals['hit@5']:.1%}  "
              f"Dist={vals['mean_dist']:.4f}m  (n={vals['total']})")

    # ===== Live Simulation =====
    print(f"\n{'=' * 50}")
    print(f"  Live Simulation Evaluation")
    print(f"{'=' * 50}")

    live_results = live_simulation_evaluation(
        model, device,
        num_envs=args.num_envs,
        num_trials=args.live_trials,
        num_points=args.num_points,
        hit_radius=args.hit_radius,
    )

    print(f"\n  Live Simulation:")
    print(f"    Hit@1:     {live_results['hit@1']:.1%}")
    print(f"    Hit@5:     {live_results['hit@5']:.1%}")
    print(f"    Mean Dist: {live_results['mean_dist']:.4f}m")
    print(f"    Trials:    {live_results['total_trials']}")

    # 保存
    output_dir = Path(args.output_dir)
    all_results = {
        "oracle": oracle_results,
        "live_simulation": live_results,
        "config": {
            "hit_radius": args.hit_radius,
            "top_k": args.top_k,
            "checkpoint": args.checkpoint,
        },
    }
    results_path = output_dir / "grasp_eval_results.json"
    with open(str(results_path), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n  Results saved to {results_path}")
    print(f"\n{'=' * 60}")


if __name__ == "__main__":
    main()
