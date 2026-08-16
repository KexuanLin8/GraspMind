"""
GraspMind v2 - 真闭环抓取评估脚本

完整 pipeline:
    Reset env → wait_for_settle
        → capture RGBD (multi-view)
        → reconstruct point cloud
        → LCAFv2.predict_grasps → top-K grasps
        → for each grasp (in score order):
            plan: home → pre-grasp (mplib)
            execute: pre-grasp → grasp (Cartesian)
            close gripper
            lift: grasp → grasp + 15cm
        → evaluate: target lifted? wrong obj? collision?

三大指标:
    Reach Rate      - pre-grasp 是否可达 (motion planning 成功)
    OSR  (Object Selection Rate) - 抓取的物体是不是 target
    GSR  (Grasp Success Rate)    - 物体是否成功抬起 ≥10cm
    Combined Success = OSR × GSR

Output: <OUTPUT_DIR>/closed_loop/{model_name}_results.json
      含 per-granularity 拆分 + 失败模式分类
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# --- Optional ManiSkill / mplib imports ---
try:
    import sapien
    import gymnasium as gym
    import mani_skill.envs
    from transforms3d.euler import euler2quat
    from transforms3d.quaternions import mat2quat, quat2mat
    MANISKILL_AVAILABLE = True
except ImportError:
    MANISKILL_AVAILABLE = False
    print("[WARN] ManiSkill/sapien not installed - closed-loop sim will use mock mode")

try:
    import mplib
    MPLIB_AVAILABLE = True
except ImportError:
    MPLIB_AVAILABLE = False

# Import our env (only if maniskill available)
if MANISKILL_AVAILABLE:
    from envs.grasp_env_v2 import GraspMindV2Env

# Models
from models import LCAFv2Network, build_v2


# ============================================================
# Motion Planner (mplib wrapper)
# ============================================================

class PandaMotionPlanner:
    """
    包装 mplib 的 Franka Panda 运动规划器.

    主要接口:
        plan_to_pose(target_pose, current_qpos) → trajectory
        plan_screw_to_pose(target_pose, current_qpos) → trajectory  # 笛卡尔直线
    """

    def __init__(self, urdf_path: Optional[str] = None):
        if not MPLIB_AVAILABLE:
            self.planner = None
            print("[WARN] mplib not available; motion planning disabled")
            return

        # 默认 URDF 路径 (ManiSkill 内置的 Panda)
        if urdf_path is None:
            try:
                import mani_skill
                urdf_path = str(
                    Path(mani_skill.__file__).parent / "assets" / "robots"
                    / "panda" / "panda_v2.urdf"
                )
                if not Path(urdf_path).exists():
                    urdf_path = str(
                        Path(mani_skill.__file__).parent / "assets" / "robots"
                        / "panda" / "panda.urdf"
                    )
            except Exception:
                urdf_path = None

        if urdf_path is None or not Path(urdf_path).exists():
            print(f"[WARN] No Panda URDF found, planner disabled")
            self.planner = None
            return

        try:
            self.planner = mplib.Planner(
                urdf=urdf_path,
                move_group="panda_hand",
                joint_vel_limits=np.ones(7) * 1.0,
                joint_acc_limits=np.ones(7) * 1.0,
            )
        except Exception as e:
            print(f"[WARN] Failed to init mplib planner: {e}")
            self.planner = None

    def plan_to_pose(
        self,
        target_pose_xyz_quat: np.ndarray,
        current_qpos: np.ndarray,
        time_step: float = 0.05,
    ) -> Dict:
        """
        Plan from current_qpos to target pose (7-D: xyz+quat[wxyz]).

        Returns: {"status": "Success"/"Failed", "position": (T, 7), ...}
        """
        if self.planner is None:
            return {"status": "Failed", "reason": "planner_unavailable"}
        try:
            res = self.planner.plan_qpos_to_pose(
                target_pose_xyz_quat, current_qpos,
                time_step=time_step,
                use_point_cloud=False,
            )
            return res
        except Exception as e:
            return {"status": "Failed", "reason": str(e)}

    def plan_screw_to_pose(
        self,
        target_pose_xyz_quat: np.ndarray,
        current_qpos: np.ndarray,
        time_step: float = 0.05,
    ) -> Dict:
        """笛卡尔直线运动 (适合 pre-grasp → grasp)"""
        if self.planner is None:
            return {"status": "Failed", "reason": "planner_unavailable"}
        try:
            res = self.planner.plan_screw(
                target_pose_xyz_quat, current_qpos,
                time_step=time_step,
            )
            return res
        except Exception as e:
            return {"status": "Failed", "reason": str(e)}


# ============================================================
# Point Cloud Reconstruction
# ============================================================

def depth_to_world_pc(
    depth: np.ndarray,
    rgb: np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    max_depth: float = 3.0,
    min_depth: float = 0.05,
) -> Dict[str, np.ndarray]:
    """
    深度图 → 世界坐标系点云 + 对应 RGB.

    Args:
        depth: (H, W) 或 (H, W, 1), float meters (or mm int16, auto-convert)
        rgb:   (H, W, 3) uint8
        intrinsic: (3, 3)
        cam2world: (4, 4) OpenGL convention (y-up, z-back)
    """
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.dtype != np.float32 and depth.dtype != np.float64:
        depth = depth.astype(np.float32)
        if depth.max() > 100:
            depth = depth / 1000.0  # mm → m

    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (depth > min_depth) & (depth < max_depth) & np.isfinite(depth)
    if valid.sum() == 0:
        return {"xyz": np.zeros((0, 3), dtype=np.float32),
                "rgb": np.zeros((0, 3), dtype=np.float32)}

    z = depth[valid]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    x_cam = (u[valid] - cx) * z / fx
    y_cam = (v[valid] - cy) * z / fy

    # OpenGL → CV: y-up → y-down, z-back → z-forward
    pts_cam = np.stack([x_cam, -y_cam, -z, np.ones_like(z)], axis=-1)  # (M, 4)
    pts_world = (cam2world @ pts_cam.T).T[:, :3]

    rgb_pts = rgb[valid].astype(np.float32) / 255.0

    return {"xyz": pts_world.astype(np.float32), "rgb": rgb_pts}


def sample_point_cloud(
    xyz: np.ndarray, rgb: np.ndarray, n: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    M = len(xyz)
    if M >= n:
        idx = np.random.choice(M, n, replace=False)
    elif M > 0:
        idx = np.random.choice(M, n, replace=True)
    else:
        return (np.zeros((n, 3), dtype=np.float32),
                np.zeros((n, 3), dtype=np.float32))
    return xyz[idx], rgb[idx]


# ============================================================
# Closed-loop Executor
# ============================================================

class ClosedLoopExecutor:
    """
    给定 model + env, 跑一个完整的 grasp episode.
    """

    def __init__(self, model: torch.nn.Module, env, planner: PandaMotionPlanner,
                  num_points: int = 1024, lift_height: float = 0.15,
                  pre_grasp_offset: float = 0.08, gripper_close_steps: int = 15,
                  lift_steps: int = 30, settle_steps: int = 20,
                  max_grasp_attempts: int = 3):
        self.model = model
        self.env = env
        self.planner = planner
        self.num_points = num_points
        self.lift_height = lift_height
        self.pre_grasp_offset = pre_grasp_offset
        self.gripper_close_steps = gripper_close_steps
        self.lift_steps = lift_steps
        self.settle_steps = settle_steps
        self.max_grasp_attempts = max_grasp_attempts
        self.device = next(model.parameters()).device

    # --------------------------------------------------------
    def reconstruct_point_cloud(self, obs: dict) -> Tuple[np.ndarray, np.ndarray]:
        """从 obs 中重建世界坐标点云"""
        if "sensor_data" not in obs:
            return (np.zeros((self.num_points, 3), dtype=np.float32),
                    np.full((self.num_points, 3), 0.5, dtype=np.float32))

        sensor_data = obs["sensor_data"]
        sensor_param = obs.get("sensor_param", {})

        all_xyz, all_rgb = [], []
        for cam_name in sensor_data:
            cam_data = sensor_data[cam_name]
            cam_param = sensor_param.get(cam_name, {})

            rgb = cam_data.get("rgb")
            depth = cam_data.get("depth")
            if rgb is None or depth is None:
                continue

            rgb_np = rgb[0].cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)[0]
            depth_np = depth[0].cpu().numpy() if hasattr(depth, "cpu") else np.asarray(depth)[0]

            K = cam_param.get("intrinsic_cv")
            c2w = cam_param.get("cam2world_gl")
            if K is None or c2w is None:
                continue
            K_np = K[0].cpu().numpy() if hasattr(K, "cpu") else np.asarray(K)[0]
            c2w_np = c2w[0].cpu().numpy() if hasattr(c2w, "cpu") else np.asarray(c2w)[0]

            pcd = depth_to_world_pc(depth_np, rgb_np, K_np, c2w_np)
            all_xyz.append(pcd["xyz"])
            all_rgb.append(pcd["rgb"])

        if all_xyz:
            xyz = np.concatenate(all_xyz, axis=0)
            rgb = np.concatenate(all_rgb, axis=0)
        else:
            xyz = np.zeros((0, 3), dtype=np.float32)
            rgb = np.zeros((0, 3), dtype=np.float32)

        # 过滤桌面外的点
        mask = (xyz[:, 0] > -0.05) & (xyz[:, 0] < 0.7) & \
               (xyz[:, 1] > -0.4) & (xyz[:, 1] < 0.4) & \
               (xyz[:, 2] > -0.05) & (xyz[:, 2] < 0.6)
        xyz = xyz[mask]
        rgb = rgb[mask]

        return sample_point_cloud(xyz, rgb, n=self.num_points)

    # --------------------------------------------------------
    def predict_grasps(self, xyz: np.ndarray, rgb: np.ndarray,
                        instruction: str, top_k: int = 10):
        """模型推理获得 top-K 抓取"""
        xyz_t = torch.from_numpy(xyz).float().unsqueeze(0).to(self.device)
        rgb_t = torch.from_numpy(rgb).float().unsqueeze(0).to(self.device)
        res = self.model.predict_grasps(xyz_t, instruction, rgb=rgb_t, top_k=top_k)
        return res

    # --------------------------------------------------------
    def execute_grasp(
        self,
        grasp_pos: np.ndarray,        # (3,) world frame, grasp center
        grasp_rot: np.ndarray,        # (3, 3) rotation matrix
        grasp_width: float,
        current_qpos: np.ndarray,     # (9,) Panda joint angles
    ) -> Dict[str, Any]:
        """
        执行一次抓取尝试. 返回:
            {
                "reach_success": bool,  # pre-grasp 是否到达
                "plan_status": str,
                "executed": bool,
            }
        """
        # 抓取方向 (approach 是 z 轴 = R[:, 2])
        approach = grasp_rot[:, 2]
        # Pre-grasp: 沿 -approach 退 pre_grasp_offset
        pre_pos = grasp_pos - approach * self.pre_grasp_offset

        # 把 rotation 转 quaternion (wxyz)
        quat = mat2quat(grasp_rot)

        pre_pose = np.concatenate([pre_pos, quat])  # 7
        grasp_pose = np.concatenate([grasp_pos, quat])

        # Plan home → pre-grasp
        plan_pre = self.planner.plan_to_pose(pre_pose, current_qpos)
        if plan_pre["status"] != "Success":
            return {
                "reach_success": False,
                "plan_status": plan_pre["status"],
                "executed": False,
            }

        # Execute pre-grasp trajectory (开夹爪)
        self._execute_trajectory(plan_pre["position"], gripper="open")

        # 当前 qpos 重新读取
        cur_q = self._get_qpos()

        # Plan screw pre-grasp → grasp
        plan_g = self.planner.plan_screw_to_pose(grasp_pose, cur_q)
        if plan_g["status"] != "Success":
            return {
                "reach_success": True,  # pre-grasp 到了
                "plan_status": plan_g["status"],
                "executed": False,
            }
        self._execute_trajectory(plan_g["position"], gripper="open")

        # 闭合夹爪
        self._close_gripper(steps=self.gripper_close_steps, width=grasp_width)

        # 抬升
        cur_q = self._get_qpos()
        lift_pose = grasp_pose.copy()
        lift_pose[2] += self.lift_height
        plan_lift = self.planner.plan_screw_to_pose(lift_pose, cur_q)
        if plan_lift["status"] == "Success":
            self._execute_trajectory(plan_lift["position"], gripper="close")
        else:
            # 尝试关节空间
            plan_lift = self.planner.plan_to_pose(lift_pose, cur_q)
            if plan_lift["status"] == "Success":
                self._execute_trajectory(plan_lift["position"], gripper="close")

        return {
            "reach_success": True,
            "plan_status": "Success",
            "executed": True,
        }

    # --------------------------------------------------------
    def _get_qpos(self) -> np.ndarray:
        """读取当前 Panda 关节角度 (9 维: 7 arm + 2 gripper)"""
        agent = self.env.unwrapped.agent
        qpos = agent.robot.get_qpos()
        if hasattr(qpos, "cpu"):
            qpos = qpos[0].cpu().numpy()
        return np.array(qpos, dtype=np.float32)

    def _execute_trajectory(self, traj: np.ndarray, gripper: str = "open"):
        """
        把规划的轨迹 (T, 7) 关节角度依次下发给环境.
        gripper: "open" / "close" / "hold"
        """
        device = next(self.model.parameters()).device
        n_envs = self.env.unwrapped.num_envs
        action_dim = self.env.unwrapped.single_action_space.shape[0]
        for q in traj:
            # 构造 9-D action (7 arm + 2 gripper)
            if action_dim == 8:
                # delta joint position + gripper
                action = np.zeros(action_dim, dtype=np.float32)
                action[:7] = q[:7]
                action[7] = 0.04 if gripper == "open" else 0.0
            else:
                # 简化: 直接用关节目标 + gripper
                action = np.zeros(action_dim, dtype=np.float32)
                action[:min(7, action_dim)] = q[:min(7, action_dim)]
                if action_dim >= 8:
                    action[7] = 0.04 if gripper == "open" else 0.0
            action_t = torch.tensor(action, dtype=torch.float32, device=device).unsqueeze(0).expand(n_envs, -1)
            self.env.step(action_t)

    def _close_gripper(self, steps: int = 15, width: float = 0.04):
        """缓慢闭合夹爪"""
        device = next(self.model.parameters()).device
        n_envs = self.env.unwrapped.num_envs
        action_dim = self.env.unwrapped.single_action_space.shape[0]
        cur_q = self._get_qpos()
        for s in range(steps):
            t = (s + 1) / steps
            grip = 0.04 * (1 - t) + max(width / 2.0 * 0.5, 0.0) * t
            action = np.zeros(action_dim, dtype=np.float32)
            action[:min(7, action_dim)] = cur_q[:min(7, action_dim)]
            if action_dim >= 8:
                action[7] = grip
            action_t = torch.tensor(action, dtype=torch.float32, device=device).unsqueeze(0).expand(n_envs, -1)
            self.env.step(action_t)

    # --------------------------------------------------------
    def run_episode(
        self, instruction: str, target_obj_name: str, target_idx: int = 0,
    ) -> Dict[str, Any]:
        """跑一个完整 episode, 返回结果字典."""
        # Reset
        obs, _ = self.env.reset(options={"target_idx": target_idx})

        # Settle
        n_envs = self.env.unwrapped.num_envs
        action_dim = self.env.unwrapped.single_action_space.shape[0]
        zero_act = torch.zeros(n_envs, action_dim, device=self.device)
        for _ in range(self.settle_steps):
            obs, _, _, _, _ = self.env.step(zero_act)

        # Capture & reconstruct
        xyz, rgb = self.reconstruct_point_cloud(obs)

        # Model inference
        try:
            preds = self.predict_grasps(xyz, rgb, instruction, top_k=10)
        except Exception as e:
            return {
                "success": False, "reach": False, "osr": False, "gsr": False,
                "failure": "inference_error",
                "error_msg": str(e),
            }

        # 尝试 top-K grasps
        cur_q = self._get_qpos()
        reach_succ = False
        executed = False
        execution_result = {"reach_success": False, "plan_status": "Failed", "executed": False}

        for k in range(min(self.max_grasp_attempts, len(preds["topk_positions"]))):
            pos = preds["topk_positions"][k].cpu().numpy()
            rot = preds["topk_rotations"][k].cpu().numpy()
            wid = float(preds["topk_widths"][k].cpu().item())

            execution_result = self.execute_grasp(pos, rot, wid, cur_q)
            if execution_result["reach_success"]:
                reach_succ = True
            if execution_result["executed"]:
                executed = True
                break  # 成功执行一次就停

        # Settle and evaluate
        for _ in range(20):
            obs, _, _, _, _ = self.env.step(zero_act)

        eval_out = self.env.unwrapped.evaluate()
        success = bool(eval_out["success"][0].item())
        wrong_lift = bool(eval_out["wrong_obj_lifted"][0].item())
        fell = bool(eval_out["target_fell"][0].item())

        # Failure mode
        if success:
            fmode = "success"
        elif not executed and not reach_succ:
            fmode = "motion_planning_failed"
        elif executed and wrong_lift:
            fmode = "wrong_object"
        elif executed and not success:
            fmode = "grasp_slipped"
        elif fell:
            fmode = "object_fell"
        else:
            fmode = "no_lift"

        return {
            "success":      success,
            "reach":        reach_succ,
            "osr":          success or (executed and not wrong_lift),
            "gsr":          success,
            "wrong_obj":    wrong_lift,
            "fell":         fell,
            "executed":     executed,
            "failure_mode": fmode,
            "instruction":  instruction,
        }


# ============================================================
# Mock executor (无 ManiSkill 时的 Oracle 评估退化)
# ============================================================

class OracleExecutor:
    """
    没有 ManiSkill 时的退化模式: 在保存的 v2 数据上跑 Oracle 评估
    (类似旧版的 oracle_evaluation, 但加入 grasp pose 检查).
    """

    def __init__(self, model: torch.nn.Module, data_dir: Path,
                  num_points: int = 1024, hit_radius: float = 0.05):
        self.model = model
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        self.hit_radius = hit_radius
        self.device = next(model.parameters()).device

        with open(self.data_dir / "iasc_configs.json") as f:
            self.configs = json.load(f)
        with open(self.data_dir / "dataset_index.json") as f:
            self.index = json.load(f)

        total = self.index["total_scenes"]
        split_idx = int(total * 0.85)
        self.val_ids = list(range(split_idx, total))

    def run_episode(self, instruction: str = "", target_obj_name: str = "",
                     target_idx: int = 0, scene_id: int = None) -> Dict[str, Any]:
        if scene_id is None:
            scene_id = np.random.choice(self.val_ids)

        cfg = next((c for c in self.configs if c["scene_id"] == scene_id), {})
        instruction = cfg.get("instruction", instruction or "Pick up the object.")

        pc_path = self.data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
        if not pc_path.exists():
            return {"success": False, "failure_mode": "no_data"}
        pc_data = np.load(str(pc_path)).astype(np.float32)
        if pc_data.shape[1] >= 6:
            xyz, rgb = pc_data[:, :3], pc_data[:, 3:6]
        else:
            xyz, rgb = pc_data[:, :3], np.full((len(pc_data), 3), 0.5)
        idx = np.random.choice(len(xyz), self.num_points,
                                 replace=len(xyz) < self.num_points)
        xyz, rgb = xyz[idx], rgb[idx]

        target_center = np.array(cfg["target_center"], dtype=np.float32)

        # Inference
        with torch.no_grad():
            xyz_t = torch.from_numpy(xyz).float().unsqueeze(0).to(self.device)
            rgb_t = torch.from_numpy(rgb).float().unsqueeze(0).to(self.device)
            preds = self.model.predict_grasps(
                xyz_t, instruction, rgb=rgb_t, top_k=5,
            )

        # 检查 top-1 grasp 是否在 target 附近 (OSR)
        top1_pos = preds["topk_positions"][0].cpu().numpy()
        dist = np.linalg.norm(top1_pos - target_center)
        osr = bool(dist < self.hit_radius * 2)

        # grasp pose 质量 (rotation 是否合理: approach z 分量是否朝下)
        rot = preds["topk_rotations"][0].cpu().numpy()
        approach = rot[:, 2]
        # Approach 应朝向物体 (大致向下或侧向)
        gsr_plausible = bool(approach[2] < 0.3)  # 不能从下往上抓

        success = osr and gsr_plausible
        return {
            "success":  success,
            "reach":    True,
            "osr":      osr,
            "gsr":      gsr_plausible,
            "wrong_obj": (not osr),
            "fell":     False,
            "executed": True,
            "failure_mode": "success" if success else ("wrong_target" if not osr else "implausible_grasp"),
            "instruction": instruction,
            "target_dist": float(dist),
        }


# ============================================================
# Main
# ============================================================


def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind v2 Closed-loop Eval")
    parser.add_argument("--model", type=str, default="lcaf_v2",
                        choices=["lcaf_v2", "anygrasp_lang", "lgd", "clip_fusion"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--run_name", type=str, default=None,
                        help="Name used for the output JSON file. Defaults to --model.")
    parser.add_argument("--data_dir", type=str,
                        default=str(project_root / "data" / "scenes_v2"))
    parser.add_argument("--output_dir", type=str,
                        default=str(project_root / "outputs"))
    parser.add_argument("--num_trials", type=int, default=600,
                        help="每个粒度跑 num_trials / 6 次")
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--mode", type=str, default="auto",
                        choices=["auto", "closed_loop", "oracle"])
    parser.add_argument("--per_granularity", action="store_true", default=True)
    parser.add_argument("--num_objects", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model(args, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    state = ckpt["model_state_dict"]
    trained_with_fallback = any(k.startswith("lang_encoder._fallback.") for k in state)

    if trained_with_fallback:
        import models.baselines as baselines_mod
        import models.baselines_v2 as baselines_v2_mod
        import models.lcaf_v2 as lcaf_v2_mod

        class _ForceFallbackCLIPTextEncoder(baselines_mod.CLIPTextEncoder):
            def __init__(self, feat_dim: int = 256, freeze: bool = True):
                torch.nn.Module.__init__(self)
                self.feat_dim = feat_dim
                self.freeze = freeze
                self._clip_available = False
                self._fallback = baselines_mod.LanguageEncoder(feat_dim=feat_dim)
                self.proj = torch.nn.Identity()

        old_base = baselines_mod.CLIPTextEncoder
        old_v2 = baselines_v2_mod.CLIPTextEncoder
        old_lcaf = lcaf_v2_mod.CLIPTextEncoder
        baselines_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
        baselines_v2_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
        lcaf_v2_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
        try:
            if args.model == "lcaf_v2":
                model = LCAFv2Network(
                    feat_dim=saved.get("feat_dim", 256),
                    num_points=saved.get("num_points", args.num_points),
                    lang_encoder_type=saved.get("lang_encoder", "clip"),
                    use_rgb=not saved.get("no_rgb", False),
                    use_refinement=not saved.get("no_refine", False),
                ).to(device)
            else:
                model = build_v2(
                    args.model, feat_dim=saved.get("feat_dim", 256),
                    num_points=saved.get("num_points", args.num_points),
                    use_rgb=not saved.get("no_rgb", False),
                ).to(device)
        finally:
            baselines_mod.CLIPTextEncoder = old_base
            baselines_v2_mod.CLIPTextEncoder = old_v2
            lcaf_v2_mod.CLIPTextEncoder = old_lcaf
    else:
        if args.model == "lcaf_v2":
            model = LCAFv2Network(
                feat_dim=saved.get("feat_dim", 256),
                num_points=saved.get("num_points", args.num_points),
                lang_encoder_type=saved.get("lang_encoder", "clip"),
                use_rgb=not saved.get("no_rgb", False),
                use_refinement=not saved.get("no_refine", False),
            ).to(device)
        else:
            model = build_v2(
                args.model, feat_dim=saved.get("feat_dim", 256),
                num_points=saved.get("num_points", args.num_points),
                use_rgb=not saved.get("no_rgb", False),
            ).to(device)

    model.load_state_dict(state)
    model.eval()
    return model


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print(f"  GraspMind v2 Closed-Loop Evaluation")
    print(f"  Model:      {args.model}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Trials:     {args.num_trials}")
    print(f"  Mode:       {args.mode}")
    print("=" * 60)

    # Load model
    model = load_model(args, args.checkpoint, device)
    print(f"  Model loaded.")

    # Determine mode
    use_closed = (args.mode == "closed_loop") or (
        args.mode == "auto" and MANISKILL_AVAILABLE and MPLIB_AVAILABLE
    )

    if use_closed:
        print(f"  Running in CLOSED-LOOP mode")
        env = gym.make(
            "GraspMindV2-v1",
            num_envs=1,
            num_objects=args.num_objects,
            sim_backend="gpu" if torch.cuda.is_available() else "cpu",
            obs_mode="rgbd",
            render_mode="rgb_array",
            sensor_configs=dict(width=128, height=128),
        )
        planner = PandaMotionPlanner()
        executor = ClosedLoopExecutor(
            model=model, env=env, planner=planner,
            num_points=args.num_points,
        )
    else:
        print(f"  Running in ORACLE mode (no ManiSkill/mplib)")
        executor = OracleExecutor(
            model=model, data_dir=Path(args.data_dir),
            num_points=args.num_points,
        )

    # 准备测试 instructions (按 granularity)
    with open(Path(args.data_dir) / "iasc_configs.json") as f:
        all_configs = json.load(f)

    # 仅用验证集
    with open(Path(args.data_dir) / "dataset_index.json") as f:
        idx_info = json.load(f)
    val_start = int(idx_info["total_scenes"] * 0.85)
    val_configs = [c for c in all_configs if c["scene_id"] >= val_start]

    # 按 granularity 分组
    by_gran: Dict[str, List[dict]] = defaultdict(list)
    for c in val_configs:
        by_gran[c.get("instruction_type", "object_level")].append(c)

    granularities = ["object_level", "attribute_level", "spatial_level",
                       "part_level", "functional_level", "mixed"]
    trials_per = max(args.num_trials // len(granularities), 10)

    # Run trials
    results = defaultdict(list)
    failure_modes = defaultdict(lambda: defaultdict(int))

    t_start = time.time()
    total = 0
    for gran in granularities:
        configs = by_gran[gran]
        if not configs:
            continue
        n_run = min(trials_per, len(configs))
        sample = np.random.choice(len(configs), n_run, replace=(n_run > len(configs)))

        for i, ci in enumerate(sample):
            cfg = configs[ci]
            instruction = cfg["instruction"]
            target_obj = cfg["target_object"]
            target_idx = cfg["target_idx"]
            scene_id = cfg["scene_id"]

            try:
                if use_closed:
                    res = executor.run_episode(
                        instruction=instruction,
                        target_obj_name=target_obj,
                        target_idx=target_idx,
                    )
                else:
                    res = executor.run_episode(
                        instruction=instruction,
                        target_obj_name=target_obj,
                        target_idx=target_idx,
                        scene_id=scene_id,
                    )
            except Exception as e:
                res = {
                    "success": False, "reach": False, "osr": False, "gsr": False,
                    "failure_mode": "runtime_error", "error_msg": str(e),
                    "instruction": instruction,
                }

            res["granularity"] = gran
            res["scene_id"] = scene_id
            results[gran].append(res)
            failure_modes[gran][res.get("failure_mode", "unknown")] += 1
            total += 1

            if total % 20 == 0:
                elapsed = time.time() - t_start
                gsr = sum(1 for r in sum(results.values(), []) if r.get("success", False)) / max(total, 1)
                print(f"  [{total:>4}] {gran:<18} | "
                      f"running GSR={gsr:.1%} | "
                      f"elapsed={elapsed/60:.1f}min")

    elapsed = time.time() - t_start

    # ============================================
    # 汇总结果
    # ============================================
    summary = {"per_granularity": {}, "overall": {}, "failure_modes": dict(failure_modes)}

    all_res = sum(results.values(), [])
    n = len(all_res)
    summary["overall"] = {
        "reach_rate": sum(1 for r in all_res if r.get("reach", False)) / max(n, 1),
        "osr":        sum(1 for r in all_res if r.get("osr", False)) / max(n, 1),
        "gsr":        sum(1 for r in all_res if r.get("gsr", False)) / max(n, 1),
        "combined_success": sum(1 for r in all_res if r.get("success", False)) / max(n, 1),
        "n_trials": n,
    }

    for gran, lst in results.items():
        nn = len(lst)
        summary["per_granularity"][gran] = {
            "reach_rate": sum(1 for r in lst if r.get("reach", False)) / max(nn, 1),
            "osr":        sum(1 for r in lst if r.get("osr", False)) / max(nn, 1),
            "gsr":        sum(1 for r in lst if r.get("gsr", False)) / max(nn, 1),
            "combined_success": sum(1 for r in lst if r.get("success", False)) / max(nn, 1),
            "n_trials": nn,
        }

    # 保存
    out_dir = Path(args.output_dir) / "closed_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_name = args.run_name or args.model
    out_path = out_dir / f"{result_name}_results.json"

    full_dump = {
        "config": vars(args),
        "summary": summary,
        "mode": "closed_loop" if use_closed else "oracle",
        "elapsed_min": elapsed / 60,
        "all_results": all_res,
    }
    with open(str(out_path), "w") as f:
        json.dump(full_dump, f, indent=2, default=str)

    # 打印
    print(f"\n{'=' * 60}")
    print(f"  Closed-Loop Evaluation Complete!")
    print(f"{'=' * 60}")
    print(f"  Mode:    {'CLOSED-LOOP (mplib)' if use_closed else 'ORACLE'}")
    print(f"  Trials:  {n}")
    print(f"  Time:    {elapsed/60:.1f} min")
    print(f"\n  Overall:")
    for k, v in summary["overall"].items():
        if k != "n_trials":
            print(f"    {k:<20}: {v:.1%}")
    print(f"\n  Per-Granularity:")
    print(f"    {'Granularity':<20} {'Reach':>8} {'OSR':>8} {'GSR':>8} {'Combined':>10}")
    for g in granularities:
        if g in summary["per_granularity"]:
            d = summary["per_granularity"][g]
            print(f"    {g:<20} {d['reach_rate']:>7.1%} {d['osr']:>7.1%} "
                  f"{d['gsr']:>7.1%} {d['combined_success']:>9.1%}")

    print(f"\n  Failure mode distribution:")
    all_fail: Dict[str, int] = defaultdict(int)
    for g, fm in failure_modes.items():
        for mode, cnt in fm.items():
            all_fail[mode] += cnt
    for mode, cnt in sorted(all_fail.items(), key=lambda x: -x[1]):
        print(f"    {mode:<25} {cnt:>5} ({cnt/n:.1%})")

    print(f"\n  Saved to: {out_path}")


if __name__ == "__main__":
    main()
