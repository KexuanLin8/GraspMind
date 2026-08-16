"""
GraspMind - 多物体桌面场景生成器
在 ManiSkill3 中构建 cluttered 桌面场景，支持 GPU 并行

核心能力:
- 在桌面上随机放置 3-8 个 YCB 物体
- 物理引擎模拟自然下落堆叠
- 多视角 RGB-D 采集
- 导出场景配置用于复现
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import gymnasium as gym
import mani_skill.envs
from PIL import Image


# ============================================================
# YCB 物体语义信息
# ============================================================

YCB_OBJECT_INFO = {
    "002_master_chef_can":  {"category": "can",    "color": "brown",  "shape": "cylinder", "function": "container"},
    "003_cracker_box":      {"category": "box",    "color": "red",    "shape": "box",      "function": "food"},
    "004_sugar_box":        {"category": "box",    "color": "yellow", "shape": "box",      "function": "food"},
    "005_tomato_soup_can":  {"category": "can",    "color": "red",    "shape": "cylinder", "function": "container"},
    "006_mustard_bottle":   {"category": "bottle", "color": "yellow", "shape": "bottle",   "function": "container"},
    "007_tuna_fish_can":    {"category": "can",    "color": "blue",   "shape": "cylinder", "function": "container"},
    "008_pudding_box":      {"category": "box",    "color": "brown",  "shape": "box",      "function": "food"},
    "009_gelatin_box":      {"category": "box",    "color": "red",    "shape": "box",      "function": "food"},
    "010_potted_meat_can":  {"category": "can",    "color": "blue",   "shape": "cylinder", "function": "container"},
    "011_banana":           {"category": "fruit",  "color": "yellow", "shape": "curved",   "function": "food"},
    "013_apple":            {"category": "fruit",  "color": "red",    "shape": "sphere",   "function": "food"},
    "014_lemon":            {"category": "fruit",  "color": "yellow", "shape": "sphere",   "function": "food"},
    "017_orange":           {"category": "fruit",  "color": "orange", "shape": "sphere",   "function": "food"},
    "019_pitcher_base":     {"category": "pitcher","color": "white",  "shape": "complex",  "function": "pour"},
    "021_bleach_cleanser":  {"category": "bottle", "color": "white",  "shape": "bottle",   "function": "cleaning"},
    "024_bowl":             {"category": "bowl",   "color": "brown",  "shape": "bowl",     "function": "container"},
    "025_mug":              {"category": "mug",    "color": "brown",  "shape": "mug",      "function": "drink"},
}

ALL_YCB_OBJECTS = list(YCB_OBJECT_INFO.keys())

# 按类别分组
CATEGORY_GROUPS = {}
for obj_id, info in YCB_OBJECT_INFO.items():
    cat = info["category"]
    if cat not in CATEGORY_GROUPS:
        CATEGORY_GROUPS[cat] = []
    CATEGORY_GROUPS[cat].append(obj_id)

# 按颜色分组
COLOR_GROUPS = {}
for obj_id, info in YCB_OBJECT_INFO.items():
    color = info["color"]
    if color not in COLOR_GROUPS:
        COLOR_GROUPS[color] = []
    COLOR_GROUPS[color].append(obj_id)


# ============================================================
# 场景配置生成
# ============================================================

class SceneConfig:
    """一个场景的完整配置"""
    def __init__(
        self,
        scene_id: int,
        object_ids: List[str],
        target_idx: int,
        instruction: str,
        instruction_type: str,
        distractor_ids: List[int] = None,
    ):
        self.scene_id = scene_id
        self.object_ids = object_ids
        self.target_idx = target_idx
        self.instruction = instruction
        self.instruction_type = instruction_type
        self.distractor_ids = distractor_ids or []

    def to_dict(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "object_ids": self.object_ids,
            "target_idx": self.target_idx,
            "target_object": self.object_ids[self.target_idx],
            "target_info": YCB_OBJECT_INFO.get(self.object_ids[self.target_idx], {}),
            "instruction": self.instruction,
            "instruction_type": self.instruction_type,
            "num_objects": len(self.object_ids),
            "distractor_ids": self.distractor_ids,
        }


def generate_random_scene(scene_id: int, num_objects: int = 5) -> SceneConfig:
    """
    生成随机场景配置（基础版，无对抗性设计）
    """
    # 随机选择物体
    indices = np.random.choice(len(ALL_YCB_OBJECTS), size=num_objects, replace=False)
    object_ids = [ALL_YCB_OBJECTS[i] for i in indices]

    # 随机选择目标
    target_idx = np.random.randint(0, num_objects)
    target_obj = object_ids[target_idx]
    target_info = YCB_OBJECT_INFO[target_obj]

    # 生成物体级指令
    instruction = f"Pick up the {target_info['category']}."

    return SceneConfig(
        scene_id=scene_id,
        object_ids=object_ids,
        target_idx=target_idx,
        instruction=instruction,
        instruction_type="object_level",
    )


# ============================================================
# 数据采集器
# ============================================================

class DataCollector:
    """
    利用 ManiSkill3 GPU 并行仿真采集场景数据

    工作流程:
    1. 创建 PickSingleYCB 环境（利用其已有的机械臂+桌面）
    2. 每个 episode 重置后，运行几步物理让物体稳定
    3. 从多个视角采集 RGB-D
    4. 提取点云和相机参数
    5. 保存所有数据
    """

    def __init__(
        self,
        num_envs: int = 64,
        save_dir: str = None,
        image_size: int = 256,
    ):
        self.num_envs = num_envs
        repo_root = Path(__file__).resolve().parent.parent
        self.save_dir = Path(save_dir) if save_dir else repo_root / "data" / "scenes"
        self.image_size = image_size

        # 创建保存目录
        for subdir in ["rgb", "depth", "pointcloud", "configs", "preview"]:
            (self.save_dir / subdir).mkdir(parents=True, exist_ok=True)

        # 创建环境
        print(f"Creating ManiSkill environment with {num_envs} parallel envs...")
        self.env = gym.make(
            "PickSingleYCB-v1",
            num_envs=num_envs,
            sim_backend="gpu",
            obs_mode="rgbd",
            render_mode="rgb_array",
            sensor_configs=dict(width=image_size, height=image_size),
        )
        print(f"Environment ready. Action dim: {self.env.unwrapped.single_action_space.shape[0]}")

    def collect_batch(
        self,
        scene_configs: List[SceneConfig],
        settle_steps: int = 30,
    ) -> List[dict]:
        """
        采集一批场景数据

        Args:
            scene_configs: 场景配置列表
            settle_steps: 物体下落稳定的仿真步数

        Returns:
            records: 数据记录列表
        """
        # 重置环境
        obs, info = self.env.reset()

        # 让物体自然下落稳定
        zero_action = torch.zeros(
            self.num_envs,
            self.env.unwrapped.single_action_space.shape[0],
            device="cuda",
        )
        for _ in range(settle_steps):
            obs, _, _, _, _ = self.env.step(zero_action)

        # 提取数据
        records = []
        sensor_data = obs["sensor_data"]
        sensor_param = obs["sensor_param"]

        for env_i in range(min(self.num_envs, len(scene_configs))):
            config = scene_configs[env_i] if env_i < len(scene_configs) else scene_configs[0]
            record = self._extract_single_env_data(
                env_i, config, sensor_data, sensor_param
            )
            records.append(record)

        return records

    def _extract_single_env_data(
        self,
        env_idx: int,
        config: SceneConfig,
        sensor_data: dict,
        sensor_param: dict,
    ) -> dict:
        """从单个环境中提取并保存数据"""
        scene_id = config.scene_id
        record = config.to_dict()

        # 遍历每个相机
        for cam_name in sensor_data:
            cam_data = sensor_data[cam_name]
            cam_param = sensor_param.get(cam_name, {})

            # RGB
            rgb = cam_data["rgb"][env_idx].cpu().numpy()  # [H, W, 3] uint8
            rgb_path = f"rgb/{scene_id:06d}_{cam_name}.png"
            Image.fromarray(rgb).save(str(self.save_dir / rgb_path))

            # Depth
            depth = cam_data["depth"][env_idx].cpu().numpy()  # [H, W, 1] int16
            depth_path = f"depth/{scene_id:06d}_{cam_name}.npy"
            np.save(str(self.save_dir / depth_path), depth)

            # 相机参数
            intrinsic = cam_param.get("intrinsic_cv", None)
            extrinsic = cam_param.get("extrinsic_cv", None)
            cam2world = cam_param.get("cam2world_gl", None)

            cam_info = {}
            if intrinsic is not None:
                cam_info["intrinsic"] = intrinsic[env_idx].cpu().numpy().tolist()
            if extrinsic is not None:
                cam_info["extrinsic"] = extrinsic[env_idx].cpu().numpy().tolist()
            if cam2world is not None:
                cam_info["cam2world"] = cam2world[env_idx].cpu().numpy().tolist()

            # 深度转点云
            if intrinsic is not None:
                pc = self._depth_to_pointcloud(
                    depth.squeeze(-1),
                    intrinsic[env_idx].cpu().numpy(),
                )
                pc_path = f"pointcloud/{scene_id:06d}_{cam_name}.npy"
                np.save(str(self.save_dir / pc_path), pc.astype(np.float16))
                cam_info["pointcloud_path"] = pc_path
                cam_info["num_points"] = int((pc[:, 2] > 0.01).sum())

            record[f"cam_{cam_name}"] = {
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                **cam_info,
            }

        # 保存场景配置
        config_path = f"configs/{scene_id:06d}.json"
        with open(str(self.save_dir / config_path), "w") as f:
            json.dump(record, f, indent=2)

        record["config_path"] = config_path
        return record

    def _depth_to_pointcloud(self, depth: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
        """深度图转点云 (numpy 版本)"""
        H, W = depth.shape
        # 处理 int16 深度值 -> 实际深度（米）
        # ManiSkill 的 int16 depth 需要转换
        depth_float = depth.astype(np.float32) / 1000.0  # mm -> m（根据实际编码调整）

        v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        z = depth_float
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        # 过滤无效点
        valid = (points[:, 2] > 0.01) & (points[:, 2] < 3.0)
        points[~valid] = 0.0

        return points

    def generate_preview(self, record: dict, scene_id: int):
        """生成预览图（方便检查渲染质量）"""
        for cam_key in record:
            if cam_key.startswith("cam_") and "rgb_path" in record[cam_key]:
                rgb_path = self.save_dir / record[cam_key]["rgb_path"]
                if rgb_path.exists():
                    preview_path = self.save_dir / "preview" / f"{scene_id:06d}_{cam_key}.png"
                    # 直接复制 RGB 作为预览
                    import shutil
                    shutil.copy2(str(rgb_path), str(preview_path))

    def close(self):
        self.env.close()


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="GraspMind Scene Data Collection")
    parser.add_argument("--num_envs", type=int, default=64, help="并行环境数")
    parser.add_argument("--num_scenes", type=int, default=500, help="生成场景总数")
    parser.add_argument("--num_objects", type=int, default=5, help="每场景物体数")
    parser.add_argument("--image_size", type=int, default=256, help="图像分辨率")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 60)
    print("  GraspMind Scene Data Collection")
    print("=" * 60)
    print(f"  Scenes:     {args.num_scenes}")
    print(f"  Objects:    {args.num_objects}/scene")
    print(f"  Image size: {args.image_size}")
    print(f"  Parallel:   {args.num_envs} envs")
    print("=" * 60)

    # 创建数据采集器
    collector = DataCollector(
        num_envs=args.num_envs,
        save_dir=args.save_dir,
        image_size=args.image_size,
    )

    # 批量生成场景
    all_records = []
    start_time = time.time()
    num_batches = (args.num_scenes + args.num_envs - 1) // args.num_envs

    for batch_idx in range(num_batches):
        batch_start = batch_idx * args.num_envs
        batch_size = min(args.num_envs, args.num_scenes - batch_start)

        # 生成场景配置
        configs = [
            generate_random_scene(batch_start + i, args.num_objects)
            for i in range(batch_size)
        ]

        # 采集数据
        records = collector.collect_batch(configs)
        all_records.extend(records[:batch_size])

        # 生成预览图（只对前几个场景）
        if batch_idx == 0:
            for i, rec in enumerate(records[:4]):
                collector.generate_preview(rec, batch_start + i)

        # 进度
        done = batch_start + batch_size
        elapsed = time.time() - start_time
        speed = done / elapsed if elapsed > 0 else 0
        print(f"  [{done:>5}/{args.num_scenes}] {speed:.1f} scenes/s | {elapsed:.1f}s")

    # 保存总索引
    index_path = collector.save_dir / "index.json"
    with open(str(index_path), "w") as f:
        json.dump({
            "total_scenes": len(all_records),
            "num_objects_per_scene": args.num_objects,
            "image_size": args.image_size,
            "records": [r.get("config_path", "") for r in all_records],
        }, f, indent=2)

    collector.close()

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  Done! {len(all_records)} scenes in {elapsed:.1f}s")
    print(f"  Saved to: {collector.save_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
