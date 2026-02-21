"""
GraspMind - 环境验证脚本
快速验证 ManiSkill3 GPU 并行仿真 + 渲染的完整流程
同时保存几张示例图像确认渲染质量

用法:
    python3 verify_env.py
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
import mani_skill.envs


def verify_gpu_parallel():
    """验证 GPU 并行仿真"""
    print("=" * 60)
    print("  GraspMind Environment Verification")
    print("=" * 60)

    # 测试不同并行度
    for num_envs in [1, 64, 256, 512]:
        try:
            env = gym.make(
                "PickSingleYCB-v1",
                num_envs=num_envs,
                sim_backend="gpu",
                obs_mode="rgbd",
                render_mode="rgb_array",
            )
            obs, _ = env.reset()

            # 测速：跑 100 步
            start = time.time()
            for _ in range(100):
                action = torch.randn(num_envs, env.action_space.shape[0], device="cuda") * 0.1
                obs, _, _, _, _ = env.step(action)
            torch.cuda.synchronize()
            elapsed = time.time() - start
            fps = num_envs * 100 / elapsed

            print(f"  [{num_envs:>4} envs] 100 steps in {elapsed:.2f}s | FPS: {fps:,.0f}")

            # 保存示例图像（仅第一轮）
            if num_envs == 1:
                save_dir = Path.home() / "GraspMind" / "outputs" / "visualizations"
                save_dir.mkdir(parents=True, exist_ok=True)

                sensor_data = obs["sensor_data"]
                for cam_name, cam_data in sensor_data.items():
                    if "rgb" in cam_data:
                        rgb = cam_data["rgb"][0].cpu().numpy()  # [H, W, 3]
                        # 保存为 numpy 文件
                        np.save(str(save_dir / f"sample_{cam_name}_rgb.npy"), rgb)
                        print(f"  Saved sample image: {cam_name} {rgb.shape}")

                    if "depth" in cam_data:
                        depth = cam_data["depth"][0].cpu().numpy()  # [H, W, 1]
                        np.save(str(save_dir / f"sample_{cam_name}_depth.npy"), depth)
                        print(f"  Saved sample depth: {cam_name} {depth.shape}")

            env.close()

        except Exception as e:
            print(f"  [{num_envs:>4} envs] FAILED: {e}")

    print()
    print("  Verification complete!")
    print("=" * 60)


def verify_observation_structure():
    """验证观测数据结构"""
    print("\n--- Observation Structure ---")
    env = gym.make(
        "PickSingleYCB-v1",
        num_envs=4,
        sim_backend="gpu",
        obs_mode="rgbd",
        render_mode="rgb_array",
    )
    obs, info = env.reset()

    def print_dict(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                print(f"{prefix}{k}:")
                print_dict(v, prefix + "  ")
            elif isinstance(v, torch.Tensor):
                print(f"{prefix}{k}: {v.shape} ({v.dtype})")
            else:
                print(f"{prefix}{k}: {type(v).__name__}")

    print_dict(obs)
    env.close()


def verify_action_space():
    """验证动作空间"""
    print("\n--- Action Space ---")
    env = gym.make(
        "PickSingleYCB-v1",
        num_envs=1,
        sim_backend="gpu",
        obs_mode="state",
        render_mode=None,
    )
    print(f"  Action space: {env.action_space}")
    print(f"  Action shape: {env.action_space.shape}")
    print(f"  Action range: [{env.action_space.low[0]:.1f}, {env.action_space.high[0]:.1f}]")
    env.close()


if __name__ == "__main__":
    verify_gpu_parallel()
    verify_observation_structure()
    verify_action_space()
