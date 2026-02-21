#!/usr/bin/env python3
"""
GraspMind - Render architecture figure assets from real data.

生成三张小图用于论文架构图:
  1. point_cloud_scene.png   — 3D 点云场景 (带物体颜色)
  2. affordance_map.png      — affordance 热力图点云
  3. grasp_poses.png         — top-k 抓取位姿 + 简化夹爪可视化

用法:
    cd ~/GraspMind && python3 scripts/render_arch_fig_assets.py
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import Normalize
from matplotlib import cm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8,
        "font.size": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
    })


def load_model(ckpt_path, device="cpu"):
    p = Path(ckpt_path)
    if not p.exists():
        return None
    ckpt = torch.load(str(p), map_location=device, weights_only=False)
    sa = ckpt.get("args", {})
    model_name = sa.get("model", "lcaf")
    feat_dim = sa.get("feat_dim", 256)
    num_points = sa.get("num_points", 1024)
    if model_name == "lcaf":
        model = LCAFNetwork(feat_dim=feat_dim, num_points=num_points)
    else:
        model = build_model(model_name, feat_dim=feat_dim, num_points=num_points)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def style_3d_axis(ax, elev, azim):
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlim(-0.3, 0.3)
    ax.set_ylim(-0.3, 0.3)
    ax.set_zlim(-0.05, 0.2)
    ax.set_xlabel('X', fontsize=7, labelpad=-3)
    ax.set_ylabel('Y', fontsize=7, labelpad=-3)
    ax.set_zlabel('Z', fontsize=7, labelpad=-3)
    ax.tick_params(labelsize=5, pad=-3)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#E0E0E0')
    ax.yaxis.pane.set_edgecolor('#E0E0E0')
    ax.zaxis.pane.set_edgecolor('#E0E0E0')
    ax.grid(True, alpha=0.15, linewidth=0.3)


def render_pointcloud_scene(pc, labels, out_path, elev=25, azim=-60):
    """渲染带物体颜色区分的3D点云场景图."""
    fig = plt.figure(figsize=(4, 3.2), dpi=200)
    ax = fig.add_subplot(111, projection='3d')

    unique_labels = np.unique(labels)
    obj_colors = ['#B0B0B0', '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
                  '#9B59B6', '#1ABC9C', '#E67E22', '#34495E']

    for lbl in unique_labels:
        mask = labels == lbl
        pts = pc[mask]
        c = obj_colors[int(lbl) % len(obj_colors)]
        s = 2 if lbl == 0 else 10
        alpha = 0.1 if lbl == 0 else 0.85
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=c, s=s, alpha=alpha, edgecolors='none', depthshade=True)

    style_3d_axis(ax, elev, azim)
    plt.tight_layout(pad=0.3)
    fig.savefig(str(out_path), dpi=200, bbox_inches='tight',
                pad_inches=0.05, transparent=True)
    plt.close(fig)
    print(f"  -> {out_path}")


def render_affordance_map(pc, aff, labels, out_path, elev=25, azim=-60):
    """渲染 affordance 热力图点云."""
    fig = plt.figure(figsize=(4, 3.2), dpi=200)
    ax = fig.add_subplot(111, projection='3d')

    bg = labels == 0
    fg = ~bg

    if bg.any():
        ax.scatter(pc[bg, 0], pc[bg, 1], pc[bg, 2],
                   c='#D5D5D5', s=2, alpha=0.08, edgecolors='none', depthshade=True)

    if fg.any():
        order = np.argsort(aff[fg])
        norm = Normalize(vmin=0, vmax=max(aff.max(), 0.3))
        colors = cm.jet(norm(aff[fg][order]))
        ax.scatter(pc[fg][order, 0], pc[fg][order, 1], pc[fg][order, 2],
                   c=colors, s=10, alpha=0.88, edgecolors='none', depthshade=True)

    style_3d_axis(ax, elev, azim)

    sm = cm.ScalarMappable(cmap='jet', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.06, aspect=15)
    cbar.ax.tick_params(labelsize=5)
    cbar.set_label('Affordance', fontsize=7)

    plt.tight_layout(pad=0.3)
    fig.savefig(str(out_path), dpi=200, bbox_inches='tight',
                pad_inches=0.05, transparent=True)
    plt.close(fig)
    print(f"  -> {out_path}")


def quat_to_rotation(quat):
    """四元数 (w,x,y,z) → 3x3 旋转矩阵."""
    w, x, y, z = quat
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z),   2*(y*z-w*x)],
        [2*(x*z-w*y),     2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def draw_gripper(ax, position, quat, color='#E74C3C', alpha=0.7,
                 finger_length=0.025, finger_width=0.004,
                 grip_width=0.018, wrist_length=0.02):
    """
    在 3D 轴上绘制简化平行夹爪.
    
    结构:
        wrist (竖直杆)
          |
        base (横杆)
       /    \
    左指    右指
    """
    R = quat_to_rotation(quat)
    p = np.array(position)

    local_approach = np.array([0, 0, -1])
    local_left = np.array([-1, 0, 0])
    local_up = np.array([0, 1, 0])

    approach = R @ local_approach
    left = R @ local_left
    up = R @ local_up

    # Wrist top
    wrist_top = p + approach * (-wrist_length)
    # Base center = position
    base_center = p
    # Left/right finger roots
    left_root = base_center + left * (grip_width / 2)
    right_root = base_center - left * (grip_width / 2)
    # Finger tips
    left_tip = left_root + approach * finger_length
    right_tip = right_root + approach * finger_length

    lw = 2.2

    # Wrist bar
    ax.plot([wrist_top[0], base_center[0]],
            [wrist_top[1], base_center[1]],
            [wrist_top[2], base_center[2]],
            color=color, linewidth=lw+0.5, alpha=alpha, solid_capstyle='round')

    # Base bar (horizontal)
    ax.plot([left_root[0], right_root[0]],
            [left_root[1], right_root[1]],
            [left_root[2], right_root[2]],
            color=color, linewidth=lw+0.5, alpha=alpha, solid_capstyle='round')

    # Left finger
    hw = finger_width / 2
    for offset_val in [-hw, hw]:
        offset = up * offset_val
        ax.plot([left_root[0]+offset[0], left_tip[0]+offset[0]],
                [left_root[1]+offset[1], left_tip[1]+offset[1]],
                [left_root[2]+offset[2], left_tip[2]+offset[2]],
                color=color, linewidth=lw, alpha=alpha, solid_capstyle='round')

    # Right finger
    for offset_val in [-hw, hw]:
        offset = up * offset_val
        ax.plot([right_root[0]+offset[0], right_tip[0]+offset[0]],
                [right_root[1]+offset[1], right_tip[1]+offset[1]],
                [right_root[2]+offset[2], right_tip[2]+offset[2]],
                color=color, linewidth=lw, alpha=alpha, solid_capstyle='round')

    # Fill finger plates using Poly3DCollection
    for root, tip in [(left_root, left_tip), (right_root, right_tip)]:
        verts = [
            root - up * hw, root + up * hw,
            tip + up * hw, tip - up * hw,
        ]
        poly = Poly3DCollection([verts], alpha=alpha * 0.4, facecolor=color,
                                edgecolor=color, linewidths=0.3)
        ax.add_collection3d(poly)


def render_grasp_poses(pc, aff, grasp_poses, xyz, labels, out_path,
                       top_k=3, elev=25, azim=-60):
    """渲染 top-k 抓取位姿: 点云 + 简化平行夹爪."""
    fig = plt.figure(figsize=(4, 3.2), dpi=200)
    ax = fig.add_subplot(111, projection='3d')

    bg = labels == 0
    fg = ~bg

    # Background (table) very faint
    if bg.any():
        ax.scatter(pc[bg, 0], pc[bg, 1], pc[bg, 2],
                   c='#D5D5D5', s=1.5, alpha=0.08, edgecolors='none', depthshade=True)

    # Objects: subtle coloring to not distract from grippers
    if fg.any():
        norm = Normalize(vmin=0, vmax=max(aff.max(), 0.3))
        colors = cm.Blues(norm(aff[fg]) * 0.5 + 0.2)
        ax.scatter(pc[fg, 0], pc[fg, 1], pc[fg, 2],
                   c=colors, s=5, alpha=0.4, edgecolors='none', depthshade=True)

    # Draw grippers at top-k positions
    top_idx = np.argsort(aff)[-top_k:]
    gripper_colors = ['#C0392B', '#E67E22', '#27AE60']

    for rank, idx in enumerate(reversed(top_idx)):
        gp = grasp_poses[idx]
        pos = xyz[idx] + gp[:3]  # position + offset
        quat = gp[3:7]
        quat = quat / (np.linalg.norm(quat) + 1e-8)

        c = gripper_colors[rank % len(gripper_colors)]

        # Shift gripper slightly above the grasp point for visibility
        vis_pos = pos.copy()
        vis_pos[2] += 0.015

        draw_gripper(ax, vis_pos, quat, color=c, alpha=0.85)

        # Small dot at actual grasp point
        ax.scatter([pos[0]], [pos[1]], [pos[2]],
                   c=c, s=25, marker='o', zorder=10,
                   edgecolors='white', linewidths=0.5)

    style_3d_axis(ax, elev, azim)
    plt.tight_layout(pad=0.3)
    fig.savefig(str(out_path), dpi=200, bbox_inches='tight',
                pad_inches=0.05, transparent=True)
    plt.close(fig)
    print(f"  -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--ckpt", default=str(
        H / "outputs_baselines" / "clip_crossattn" / "checkpoints" / "best.pt"))
    parser.add_argument("--data_dir", default=str(H / "data" / "scenes_multiobj"))
    parser.add_argument("--output_dir", default=str(H / "paper" / "figures"))
    parser.add_argument("--scene_id", type=int, default=50)
    parser.add_argument("--elev", type=float, default=28)
    parser.add_argument("--azim", type=float, default=-55)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    print("=" * 60)
    print("  Render Architecture Figure Assets")
    print("=" * 60)

    data_dir = Path(args.data_dir)
    sid = args.scene_id
    pc_path = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
    aff_path = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
    label_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"

    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)
    config_map = {c["scene_id"]: c for c in configs}
    cfg = config_map.get(sid, {})
    inst = cfg.get("instruction", "Pick up the red box on the left.")

    pc = np.load(str(pc_path)).astype(np.float32)
    aff_gt = np.load(str(aff_path)).astype(np.float32)
    labels = np.load(str(label_path)).astype(np.int32) if label_path.exists() else np.zeros(len(pc), dtype=np.int32)

    n = 1024
    if len(pc) >= n:
        idx = np.random.choice(len(pc), n, replace=False)
    else:
        idx = np.random.choice(len(pc), n, replace=True)
    pc_s, aff_gt_s, labels_s = pc[idx], aff_gt[idx], labels[idx]

    print(f"  Scene {sid}: \"{inst}\"")
    print(f"  Points: {len(pc_s)}, Objects: {len(np.unique(labels_s)) - 1}")

    # 1. Point cloud scene
    render_pointcloud_scene(pc_s, labels_s,
                            out_dir / "point_cloud_scene.png",
                            elev=args.elev, azim=args.azim)

    # 2 & 3. Need model predictions
    model = load_model(args.ckpt, device)
    if model is not None:
        xyz_t = torch.from_numpy(pc_s).unsqueeze(0).to(device)
        tokens = model.lang_encoder.tokenize_batch([inst]).to(device)

        with torch.no_grad():
            pred = model(xyz_t, tokens)
            aff_pred = pred["affordance"].squeeze(0).cpu().numpy()
            grasp_pred = pred["grasp_poses"].squeeze(0).cpu().numpy()

        render_affordance_map(pc_s, aff_pred, labels_s,
                              out_dir / "affordance_map.png",
                              elev=args.elev, azim=args.azim)

        render_grasp_poses(pc_s, aff_pred, grasp_pred, pc_s, labels_s,
                           out_dir / "grasp_poses.png",
                           top_k=3, elev=args.elev, azim=args.azim)
    else:
        print("  Model not found, using GT affordance for heatmap")
        render_affordance_map(pc_s, aff_gt_s, labels_s,
                              out_dir / "affordance_map.png",
                              elev=args.elev, azim=args.azim)

    print("\n  Done! Assets saved to:", out_dir)


if __name__ == "__main__":
    main()
