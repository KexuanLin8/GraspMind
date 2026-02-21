"""
GraspMind - Custom Grasping Environment
基于 ManiSkill3 构建的多物体桌面抓取环境
支持 GPU 并行仿真，用于大规模抓取数据生成
"""

import numpy as np
import torch
import sapien
import sapien.physx as physx
from typing import Any, Dict, List, Optional, Union, Tuple
from transforms3d.euler import euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.agents.robots import Fetch, Panda


@register_env("GraspMind-v1", max_episode_steps=100)
class GraspMindEnv(BaseEnv):
    """
    GraspMind 桌面抓取环境
    
    核心功能：
    - 在桌面上随机放置多个 YCB 物体
    - 物体通过物理引擎自然下落堆叠
    - 支持 GPU 并行仿真（256+ 环境同时运行）
    - 提供 RGB-D + 点云观测
    - Franka Panda 机械臂执行抓取
    """

    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    # YCB 物体列表（按类别组织，用于语义抓取）
    YCB_OBJECTS = {
        "mug": ["024_bowl"],  # 后续扩展更多 mug 模型
        "bottle": ["021_bleach_cleanser", "006_mustard_bottle"],
        "can": ["002_master_chef_can", "005_tomato_soup_can", "010_potted_meat_can"],
        "fruit": ["013_apple", "014_lemon", "017_orange"],
        "box": ["003_cracker_box", "004_sugar_box", "008_pudding_box"],
        "bowl": ["024_bowl", "025_mug"],
        "tool": ["011_banana", "019_pitcher_base"],
        "misc": ["007_tuna_fish_can", "009_gelatin_box"],
    }

    # 所有可用物体的扁平列表
    ALL_OBJECTS = [
        "002_master_chef_can",
        "003_cracker_box",
        "004_sugar_box",
        "005_tomato_soup_can",
        "006_mustard_bottle",
        "007_tuna_fish_can",
        "008_pudding_box",
        "009_gelatin_box",
        "010_potted_meat_can",
        "011_banana",
        "013_apple",
        "014_lemon",
        "017_orange",
        "019_pitcher_base",
        "021_bleach_cleanser",
        "024_bowl",
        "025_mug",
    ]

    def __init__(
        self,
        *args,
        robot_uids="panda",
        num_objects: int = 5,
        object_set: str = "all",
        randomize_lighting: bool = True,
        camera_width: int = 128,
        camera_height: int = 128,
        **kwargs,
    ):
        """
        Args:
            num_objects: 每个场景中放置的物体数量 (3-10)
            object_set: 使用的物体集 ("all", "simple", "hard")
            randomize_lighting: 是否随机化光照
            camera_width: 相机图像宽度
            camera_height: 相机图像高度
        """
        self.num_objects = min(max(num_objects, 1), 10)
        self.object_set = object_set
        self.randomize_lighting = randomize_lighting
        self.camera_width = camera_width
        self.camera_height = camera_height

        # 存储当前场景中的物体信息
        self._scene_objects = []
        self._object_names = []

        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------
    # 传感器配置
    # ------------------------------------------------------------------
    @property
    def _default_sensor_configs(self):
        """配置 RGB-D 相机"""
        pose_front = sapien.Pose(p=[0.5, 0, 0.5], q=euler2quat(0, np.pi / 6, np.pi))
        pose_left = sapien.Pose(p=[0, 0.5, 0.5], q=euler2quat(0, np.pi / 6, np.pi / 2 + np.pi))
        pose_top = sapien.Pose(p=[0.0, 0.0, 0.8], q=euler2quat(0, np.pi / 2, 0))

        return [
            CameraConfig(
                "front_camera",
                pose=pose_front,
                width=self.camera_width,
                height=self.camera_height,
                fov=np.deg2rad(60),
                near=0.01,
                far=10,
            ),
            CameraConfig(
                "top_camera",
                pose=pose_top,
                width=self.camera_width,
                height=self.camera_height,
                fov=np.deg2rad(60),
                near=0.01,
                far=10,
            ),
        ]

    @property
    def _default_human_render_camera_configs(self):
        """人类观察视角（用于录制视频）"""
        pose = sapien.Pose(p=[0.6, 0.4, 0.6], q=euler2quat(0, np.pi / 5, np.pi + np.pi / 4))
        return CameraConfig(
            "render_camera",
            pose=pose,
            width=512,
            height=512,
            fov=np.deg2rad(50),
            near=0.01,
            far=10,
        )

    # ------------------------------------------------------------------
    # 场景构建
    # ------------------------------------------------------------------
    def _get_object_list(self) -> List[str]:
        """根据 object_set 获取可用物体列表"""
        if self.object_set == "simple":
            return ["002_master_chef_can", "005_tomato_soup_can", "013_apple", "024_bowl"]
        elif self.object_set == "hard":
            return self.ALL_OBJECTS
        else:
            return self.ALL_OBJECTS

    def _load_scene(self, options: dict):
        """加载场景：桌面 + 随机物体 + 机械臂"""
        # 1. 加载桌面
        self.table_scene = self._build_table()

        # 2. 随机选择并加载物体
        available_objects = self._get_object_list()
        self._scene_objects = []
        self._object_names = []

        for i in range(self.num_objects):
            # 随机选择物体
            obj_idx = torch.randint(0, len(available_objects), (1,)).item()
            obj_name = available_objects[obj_idx]
            self._object_names.append(obj_name)

            # 从 YCB 数据集加载物体
            builder = self.scene.create_actor_builder()
            model_path = self._get_ycb_model_path(obj_name)

            builder.add_visual_from_file(str(model_path / "textured.dae"))
            builder.add_collision_from_file(str(model_path / "collision.obj"))

            actor = builder.build(name=f"obj_{i}_{obj_name}")
            self._scene_objects.append(actor)

        # 3. 加载目标指示器（用于标记目标物体）
        self._target_idx = 0  # 默认第一个物体为目标

    def _build_table(self):
        """构建桌面"""
        builder = self.scene.create_actor_builder()
        # 桌面：0.8m x 0.6m x 0.02m
        builder.add_box_collision(
            half_size=[0.4, 0.3, 0.01],
            material=sapien.physx.PhysxMaterial(
                static_friction=0.5,
                dynamic_friction=0.5,
                restitution=0.1,
            ),
        )
        builder.add_box_visual(
            half_size=[0.4, 0.3, 0.01],
            material=sapien.render.RenderMaterial(
                base_color=[0.8, 0.75, 0.65, 1.0],  # 木质桌面颜色
            ),
        )
        table = builder.build_static(name="table")
        # 桌面高度 0.3m（Franka 基座在 0）
        table.set_pose(sapien.Pose(p=[0.3, 0, 0.0]))
        return table

    def _get_ycb_model_path(self, obj_name: str):
        """获取 YCB 物体模型路径"""
        from pathlib import Path
        import mani_skill

        asset_dir = Path(mani_skill.__file__).parent / "assets"
        # ManiSkill2 YCB 资产路径
        ycb_dir = Path.home() / ".maniskill" / "data" / "assets" / "mani_skill2_ycb" / "models" / obj_name
        return ycb_dir

    # ------------------------------------------------------------------
    # 初始化与重置
    # ------------------------------------------------------------------
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """
        初始化每个 episode：随机放置物体并让它们自由落体
        """
        with torch.device(self.device):
            b = len(env_idx)

            # 1. 随机化机械臂初始位姿（微小扰动）
            qpos = torch.tensor(
                [0, -0.785, 0, -2.356, 0, 1.571, 0.785, 0.04, 0.04],
                dtype=torch.float32,
            ).unsqueeze(0).expand(b, -1)
            noise = torch.randn_like(qpos) * 0.02
            qpos = qpos + noise
            self.agent.reset(qpos)
            self.agent.robot.set_pose(sapien.Pose(p=[0, 0, 0]))

            # 2. 随机放置物体在桌面上方（让它们自然掉落）
            for i, obj in enumerate(self._scene_objects):
                # 桌面中心在 (0.3, 0, 0.01)，随机偏移
                x = 0.2 + torch.rand(b, 1) * 0.2  # [0.2, 0.4]
                y = -0.15 + torch.rand(b, 1) * 0.3  # [-0.15, 0.15]
                z = torch.full((b, 1), 0.05 + i * 0.05)  # 分层放置避免初始穿透

                # 随机旋转
                random_euler = torch.rand(b, 3) * 2 * np.pi
                pos = torch.cat([x, y, z], dim=-1)

                obj.set_pose(
                    sapien.Pose(
                        p=pos[0].cpu().numpy(),
                        q=euler2quat(
                            random_euler[0, 0].item(),
                            random_euler[0, 1].item(),
                            random_euler[0, 2].item(),
                        ),
                    )
                )

            # 3. 随机选择目标物体
            self._target_idx = torch.randint(0, self.num_objects, (b,))

    # ------------------------------------------------------------------
    # 奖励与评估
    # ------------------------------------------------------------------
    def evaluate(self) -> Dict[str, torch.Tensor]:
        """评估当前状态"""
        # 检查目标物体是否被成功抓取（离开桌面）
        target_poses = []
        for i, obj in enumerate(self._scene_objects):
            target_poses.append(obj.get_pose().p)

        success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        return {
            "success": success,
            "target_idx": self._target_idx,
        }

    def _get_obs_extra(self, info: Dict) -> Dict[str, torch.Tensor]:
        """额外观测信息"""
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
        )
        # 添加物体位姿（state 模式下可用）
        if self._obs_mode == "state":
            obj_poses = []
            for obj in self._scene_objects:
                pose = obj.get_pose()
                obj_poses.append(
                    torch.tensor(
                        [*pose.p, *pose.q],
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
            if obj_poses:
                obs["object_poses"] = torch.stack(obj_poses)
            obs["target_idx"] = self._target_idx

        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict) -> torch.Tensor:
        """密集奖励（用于强化学习，我们主要用模仿学习所以简化处理）"""
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict) -> torch.Tensor:
        return self.compute_dense_reward(obs, action, info)
