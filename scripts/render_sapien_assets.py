#!/usr/bin/env python3
"""
GraspMind - Render high-quality SAPIEN scene images for paper.

从多个自定义视角渲染仿真场景, 展示机械臂 + 桌面 + 物体全貌.

用法:
    cd ~/GraspMind && python3 scripts/render_sapien_assets.py
    cd ~/GraspMind && python3 scripts/render_sapien_assets.py --image_size 1024
"""

import sys
import argparse
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def render_scene(image_size=512):
    import torch
    import gymnasium as gym
    import mani_skill.envs
    import sapien
    from PIL import Image

    print("  Creating ManiSkill environment...")
    env = gym.make(
        "PickSingleYCB-v1",
        num_envs=1,
        sim_backend="gpu",
        obs_mode="rgbd",
        render_mode="rgb_array",
        sensor_configs=dict(width=image_size, height=image_size),
    )

    obs, info = env.reset()

    zero_action = torch.zeros(
        1, env.unwrapped.single_action_space.shape[0], device="cuda"
    )
    for _ in range(50):
        obs, _, _, _, _ = env.step(zero_action)

    # ---- Method 1: use env.render() for the default viewer angle ----
    frame = env.render()
    images = {}
    if isinstance(frame, np.ndarray):
        images["render_default"] = frame
    elif hasattr(frame, 'cpu'):
        f = frame.cpu().numpy()
        if f.ndim == 4:
            f = f[0]
        images["render_default"] = f

    # ---- Method 2: extract from sensor cameras ----
    sensor_data = obs["sensor_data"]
    for cam_name in sensor_data:
        rgb = sensor_data[cam_name]["rgb"][0].cpu().numpy()
        images[f"sensor_{cam_name}"] = rgb

    # ---- Method 3: add custom cameras via SAPIEN scene ----
    try:
        base_env = env.unwrapped
        scene = base_env.scene

        # Define multiple viewpoints:
        # (name, eye_position, target_position)
        viewpoints = [
            ("side_front",   [0.8,  0.3, 0.6],  [0.0, 0.0, 0.1]),
            ("side_left",    [0.0,  0.9, 0.5],  [0.0, 0.0, 0.1]),
            ("front_low",    [0.7,  0.0, 0.35], [0.0, 0.0, 0.15]),
            ("diagonal",     [0.6,  0.5, 0.55], [0.0, 0.0, 0.1]),
            ("three_quarter",[0.55, 0.45,0.5],  [0.0, 0.0, 0.12]),
        ]

        for vp_name, eye, target in viewpoints:
            try:
                eye = np.array(eye, dtype=np.float32)
                target = np.array(target, dtype=np.float32)

                forward = target - eye
                forward = forward / np.linalg.norm(forward)
                world_up = np.array([0, 0, 1], dtype=np.float32)
                right = np.cross(forward, world_up)
                right = right / (np.linalg.norm(right) + 1e-8)
                up = np.cross(right, forward)
                up = up / (np.linalg.norm(up) + 1e-8)

                R = np.stack([right, -up, forward], axis=1)

                from scipy.spatial.transform import Rotation
                quat_scipy = Rotation.from_matrix(R).as_quat()  # [x,y,z,w]
                quat_sapien = np.array([quat_scipy[3], quat_scipy[0],
                                        quat_scipy[1], quat_scipy[2]])

                pose = sapien.Pose(p=eye, q=quat_sapien)

                cam = scene.add_camera(
                    name=f"paper_{vp_name}",
                    width=image_size, height=image_size,
                    fovy=np.deg2rad(50),
                    near=0.01, far=10.0,
                )
                cam.set_local_pose(pose)
                scene.update_render()
                cam.take_picture()

                rgba = cam.get_picture("Color")
                if hasattr(rgba, 'cpu'):
                    rgba = rgba.cpu().numpy()
                elif hasattr(rgba, 'torch'):
                    rgba = rgba.torch().cpu().numpy()

                if rgba.dtype == np.float32 or rgba.dtype == np.float64:
                    rgba = np.clip(rgba * 255, 0, 255).astype(np.uint8)

                if rgba.shape[-1] == 4:
                    rgb = rgba[:, :, :3]
                else:
                    rgb = rgba

                images[vp_name] = rgb
                scene.remove_camera(cam)

            except Exception as e:
                print(f"    Warning: viewpoint '{vp_name}' failed: {e}")
                continue

    except Exception as e:
        print(f"  Custom camera method failed: {e}")
        print("  Falling back to render() only.")

    env.close()
    return images


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--output_dir", default=str(H / "paper" / "figures"))
    parser.add_argument("--image_size", type=int, default=512)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Render SAPIEN Scene (Multiple Viewpoints)")
    print(f"  Resolution: {args.image_size}x{args.image_size}")
    print("=" * 60)

    from PIL import Image
    images = render_scene(image_size=args.image_size)

    for name, rgb in images.items():
        if rgb is None:
            continue
        if rgb.ndim == 4:
            rgb = rgb[0]
        if rgb.dtype != np.uint8:
            if rgb.max() <= 1.0:
                rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            else:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if rgb.shape[-1] == 4:
            rgb = rgb[:, :, :3]

        out_path = out_dir / f"sim_{name}.png"
        Image.fromarray(rgb).save(str(out_path))
        print(f"  -> {out_path}  ({rgb.shape})")

    print(f"\n  Total: {len(images)} views saved to {out_dir}")
    print("  Recommended for architecture figure: sim_three_quarter.png or sim_diagonal.png")


if __name__ == "__main__":
    main()
