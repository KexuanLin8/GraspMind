"""
GraspMind - 数据生成主脚本
利用 GPU 并行仿真大规模生成抓取训练数据

用法:
    python3 generate_data.py --num_envs 256 --num_episodes 1000 --num_objects 5

数据输出:
    ~/GraspMind/data/
    ├── scenes/          # 场景配置 (JSON)
    ├── rgb/             # RGB 图像
    ├── depth/           # 深度图
    ├── pointcloud/      # 点云数据
    └── annotations/     # 抓取标注 + 语言指令
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym

# 确保能导入 ManiSkill
import mani_skill.envs

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind 数据生成")
    parser.add_argument("--num_envs", type=int, default=256, help="GPU 并行环境数量")
    parser.add_argument("--num_episodes", type=int, default=100, help="生成的 episode 数量")
    parser.add_argument("--num_objects", type=int, default=5, help="每场景物体数量")
    parser.add_argument("--obs_mode", type=str, default="rgbd", choices=["rgbd", "state", "pointcloud"])
    parser.add_argument("--save_dir", type=str, default=str(Path.home() / "GraspMind" / "data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env_id", type=str, default="PickSingleYCB-v1", help="ManiSkill 环境 ID")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def setup_directories(save_dir: str):
    """创建数据保存目录"""
    dirs = {
        "rgb": os.path.join(save_dir, "rgb"),
        "depth": os.path.join(save_dir, "depth"),
        "pointcloud": os.path.join(save_dir, "pointcloud"),
        "scenes": os.path.join(save_dir, "scenes"),
        "annotations": os.path.join(save_dir, "annotations"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def depth_to_pointcloud(depth: torch.Tensor, intrinsic: torch.Tensor) -> torch.Tensor:
    """
    将深度图转换为点云
    
    Args:
        depth: [B, H, W, 1] 深度图
        intrinsic: [B, 3, 3] 相机内参
    
    Returns:
        points: [B, H*W, 3] 点云
    """
    B, H, W, _ = depth.shape
    depth = depth.squeeze(-1)  # [B, H, W]

    # 生成像素坐标网格
    v, u = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=torch.float32),
        torch.arange(W, device=depth.device, dtype=torch.float32),
        indexing="ij",
    )
    u = u.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
    v = v.unsqueeze(0).expand(B, -1, -1)

    # 反投影: pixel -> camera coordinates
    fx = intrinsic[:, 0, 0].view(B, 1, 1)
    fy = intrinsic[:, 1, 1].view(B, 1, 1)
    cx = intrinsic[:, 0, 2].view(B, 1, 1)
    cy = intrinsic[:, 1, 2].view(B, 1, 1)

    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth

    points = torch.stack([x, y, z], dim=-1)  # [B, H, W, 3]
    points = points.reshape(B, H * W, 3)

    # 过滤无效点（深度为 0 或过远）
    valid = (depth.reshape(B, H * W) > 0.01) & (depth.reshape(B, H * W) < 5.0)
    # 对无效点设置为 0
    points[~valid] = 0.0

    return points, valid


def extract_observations(obs: dict, save_idx: int, dirs: dict, device: str):
    """
    从 ManiSkill 观测中提取并保存数据
    
    Args:
        obs: ManiSkill 环境返回的观测字典
        save_idx: 当前保存索引
        dirs: 保存目录字典
        device: 设备
    
    Returns:
        data_records: 本批次数据记录列表
    """
    records = []
    sensor_data = obs.get("sensor_data", {})
    sensor_param = obs.get("sensor_param", {})

    # 遍历所有相机
    for cam_name in sensor_data:
        cam_data = sensor_data[cam_name]
        cam_param = sensor_param.get(cam_name, {})

        rgb = cam_data.get("rgb", None)      # [B, H, W, 3]
        depth = cam_data.get("depth", None)   # [B, H, W, 1]

        if rgb is None or depth is None:
            continue

        B = rgb.shape[0]
        intrinsic = cam_param.get("intrinsic_cv", None)  # [B, 3, 3]
        extrinsic = cam_param.get("extrinsic_cv", None)  # [B, 4, 4]

        # 深度图转点云
        if intrinsic is not None:
            points, valid_mask = depth_to_pointcloud(depth, intrinsic)
        else:
            points, valid_mask = None, None

        # 保存每个环境的数据
        for env_i in range(min(B, 16)):  # 每批次最多保存 16 个环境的图像
            idx = save_idx + env_i
            record = {
                "idx": idx,
                "camera": cam_name,
                "rgb_path": f"rgb/{idx:06d}_{cam_name}.pt",
                "depth_path": f"depth/{idx:06d}_{cam_name}.pt",
            }

            # 保存 RGB (uint8, 节省空间)
            rgb_i = rgb[env_i].cpu()  # [H, W, 3]
            torch.save(rgb_i, os.path.join(dirs["rgb"], f"{idx:06d}_{cam_name}.pt"))

            # 保存 Depth (float16, 节省空间)
            depth_i = depth[env_i].cpu().half()  # [H, W, 1]
            torch.save(depth_i, os.path.join(dirs["depth"], f"{idx:06d}_{cam_name}.pt"))

            # 保存点云
            if points is not None:
                pc_i = points[env_i].cpu().half()  # [H*W, 3]
                mask_i = valid_mask[env_i].cpu()
                # 只保存有效点
                valid_pc = pc_i[mask_i]
                torch.save(valid_pc, os.path.join(dirs["pointcloud"], f"{idx:06d}_{cam_name}.pt"))
                record["pointcloud_path"] = f"pointcloud/{idx:06d}_{cam_name}.pt"
                record["num_valid_points"] = int(mask_i.sum().item())

            # 保存相机参数
            if intrinsic is not None:
                record["intrinsic"] = intrinsic[env_i].cpu().tolist()
            if extrinsic is not None:
                record["extrinsic"] = extrinsic[env_i].cpu().tolist()

            records.append(record)

    return records


def generate_language_instructions(object_names: list, target_idx: int) -> dict:
    """
    为场景生成多粒度语言指令
    
    Args:
        object_names: 场景中物体名称列表
        target_idx: 目标物体索引
    
    Returns:
        instructions: 不同粒度的语言指令字典
    """
    target = object_names[target_idx]
    # 简化的物体名映射（后续用 LLM 生成更丰富的指令）
    name_map = {
        "002_master_chef_can": "can",
        "003_cracker_box": "cracker box",
        "004_sugar_box": "sugar box",
        "005_tomato_soup_can": "soup can",
        "006_mustard_bottle": "mustard bottle",
        "007_tuna_fish_can": "tuna can",
        "008_pudding_box": "pudding box",
        "009_gelatin_box": "gelatin box",
        "010_potted_meat_can": "meat can",
        "011_banana": "banana",
        "013_apple": "apple",
        "014_lemon": "lemon",
        "017_orange": "orange",
        "019_pitcher_base": "pitcher",
        "021_bleach_cleanser": "bottle",
        "024_bowl": "bowl",
        "025_mug": "mug",
    }

    target_name = name_map.get(target, target)

    instructions = {
        "object_level": f"Pick up the {target_name}.",
        "attribute_level": None,  # 后续由 IASC 模块生成
        "spatial_level": None,    # 需要物体位置信息
        "part_level": None,       # 需要 PartNet 部件信息
        "functional_level": None, # 需要功能知识库
    }

    return instructions


def run_grasp_trial(env, obs, max_steps: int = 50) -> dict:
    """
    运行一次简单的抓取试验（向目标物体移动并闭合夹爪）
    用于生成抓取成功/失败的标注
    
    Args:
        env: ManiSkill 环境
        obs: 当前观测
        max_steps: 最大步数
    
    Returns:
        trial_result: 包含抓取结果的字典
    """
    # 简化版：使用随机动作做试抓
    # 后续会替换为基于目标位姿的控制策略
    results = {
        "steps": 0,
        "success": False,
        "final_gripper_pos": None,
    }

    for step in range(max_steps):
        # 随机动作（后续替换为启发式策略）
        action = torch.randn(env.num_envs, env.action_space.shape[0], device=env.device) * 0.1
        obs, reward, terminated, truncated, info = env.step(action)
        results["steps"] = step + 1

        if terminated.any() or truncated.any():
            break

    return results


def main():
    args = parse_args()

    print("=" * 60)
    print("  GraspMind Data Generation")
    print("=" * 60)
    print(f"  Parallel envs:  {args.num_envs}")
    print(f"  Episodes:        {args.num_episodes}")
    print(f"  Objects/scene:   {args.num_objects}")
    print(f"  Obs mode:        {args.obs_mode}")
    print(f"  Save dir:        {args.save_dir}")
    print("=" * 60)

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 创建保存目录
    dirs = setup_directories(args.save_dir)

    # 创建 ManiSkill 环境
    print("\n[1/3] Creating environment...")
    env = gym.make(
        args.env_id,
        num_envs=args.num_envs,
        sim_backend="gpu",
        obs_mode=args.obs_mode,
        render_mode="rgb_array",
    )
    print(f"  Environment: {args.env_id}")
    print(f"  Num envs: {env.unwrapped.num_envs}")
    print(f"  Obs mode: {args.obs_mode}")

    # 数据生成循环
    print("\n[2/3] Generating data...")
    all_records = []
    total_saved = 0
    start_time = time.time()

    for episode in range(args.num_episodes):
        # 重置环境（所有并行环境同时重置）
        obs, info = env.reset(seed=args.seed + episode)

        # 让物体自然下落稳定（运行几步物理仿真）
        for _ in range(20):
            action = torch.zeros(args.num_envs, env.action_space.shape[0], device=args.device)
            obs, _, _, _, _ = env.step(action)

        # 提取并保存观测数据
        if args.obs_mode == "rgbd":
            records = extract_observations(obs, total_saved, dirs, args.device)
            all_records.extend(records)
            total_saved += min(args.num_envs, 16)

        # 进度报告
        if (episode + 1) % 10 == 0:
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed
            print(
                f"  Episode {episode + 1}/{args.num_episodes} | "
                f"Saved: {total_saved} | "
                f"Speed: {eps_per_sec:.1f} eps/s | "
                f"Time: {elapsed:.1f}s"
            )

    # 保存元数据
    print("\n[3/3] Saving metadata...")
    metadata = {
        "total_records": len(all_records),
        "num_episodes": args.num_episodes,
        "num_envs": args.num_envs,
        "obs_mode": args.obs_mode,
        "env_id": args.env_id,
        "seed": args.seed,
        "generation_time": time.time() - start_time,
    }

    with open(os.path.join(args.save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    with open(os.path.join(args.save_dir, "records.json"), "w") as f:
        json.dump(all_records, f, indent=2)

    env.close()

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  Data generation complete!")
    print(f"  Total records: {len(all_records)}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Saved to: {args.save_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
