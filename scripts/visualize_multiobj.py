"""
GraspMind - 多物体场景论文级可视化

专为多物体合成数据集设计:
1. Figure 1: Overview - 不同指令类型的 affordance 预测
2. Figure 2: Multi-Granularity - 同一场景, 不同指令 → 不同物体高亮
3. Figure 3: Ablation - Full vs w/o Language 对比
4. Figure 4: Bar chart - 消融实验定量结果

可视化方式: 3D 点云渲染 (bird's eye + perspective)
- 每个物体用不同颜色
- affordance 用 jet colormap 叠加
- 目标物体被 affordance 高亮

用法:
    python3 visualize_multiobj.py --checkpoint ~/GraspMind/outputs_multi/checkpoints/best.pt
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--checkpoint_no_lang", type=str, default=None)
    parser.add_argument("--data_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes_multiobj"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs" / "paper_figures_multi"))
    parser.add_argument("--num_points", type=int, default=1024)
    return parser.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sa = ckpt.get("args", {})
    m = LCAFNetwork(
        feat_dim=sa.get("feat_dim", 256),
        num_points=sa.get("num_points", 1024),
    ).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m


def predict_aff(model, pc, instruction, device):
    """正常预测"""
    xyz = torch.from_numpy(pc).unsqueeze(0).float().to(device)
    tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(xyz, tokens)["affordance"][0].cpu().numpy()


def predict_aff_no_lang(model, pc, instruction, device):
    """No-lang 消融预测"""
    xyz = torch.from_numpy(pc).unsqueeze(0).float().to(device)
    tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(xyz, tokens)
        B, N, C = pred["point_features"].shape
        zero_lang = torch.zeros(B, C, device=device)
        fused = model.cross_attention(pred["point_features"], zero_lang)
        return model.affordance_head(fused)[0].cpu().numpy()


def sample_points(pc, aff, labels, n):
    """同步采样点云、affordance、labels"""
    valid = np.linalg.norm(pc, axis=-1) > 0.001
    valid &= np.isfinite(pc).all(axis=-1)
    vpc = pc[valid]
    vaff = aff[valid] if aff is not None and len(aff) == len(pc) else np.zeros(len(vpc))
    vlab = labels[valid] if labels is not None and len(labels) == len(pc) else np.zeros(len(vpc), dtype=np.int32)

    if len(vpc) >= n:
        idx = np.random.choice(len(vpc), n, replace=False)
    else:
        idx = np.random.choice(max(len(vpc), 1), n, replace=True)

    return vpc[idx], vaff[idx], vlab[idx]


# ============================================================
# 物体颜色表 (柔和的区分色)
# ============================================================

OBJECT_COLORS = [
    [0.65, 0.65, 0.65],  # 0 = background/table (grey)
    [0.85, 0.37, 0.28],  # 1 = red
    [0.30, 0.69, 0.47],  # 2 = green
    [0.33, 0.55, 0.85],  # 3 = blue
    [0.90, 0.72, 0.24],  # 4 = yellow
    [0.70, 0.40, 0.80],  # 5 = purple
    [0.95, 0.55, 0.30],  # 6 = orange
    [0.40, 0.80, 0.80],  # 7 = cyan
]


def render_pointcloud_2d(
    ax,
    pc,
    colors=None,
    aff=None,
    point_size=2,
    title="",
    show_colorbar=False,
    elev=60,
    azim=-90,
):
    """
    渲染点云为 2D 图
    使用 bird's eye view (XY 平面) 投影

    Args:
        ax: matplotlib Axes
        pc: (N, 3) 点云
        colors: (N, 3) RGB 颜色 (0-1)
        aff: (N,) affordance 值, 如果提供则用热力图着色
        point_size: 点大小
        title: 标题
    """
    # 投影: 从上往下看 (X, Y 平面)
    x = pc[:, 0]
    y = pc[:, 1]

    if aff is not None:
        # 按 affordance 排序 (低值先画, 高值覆盖)
        order = np.argsort(aff)
        x = x[order]
        y = y[order]
        aff_sorted = aff[order]

        scatter = ax.scatter(
            x, y,
            c=aff_sorted,
            cmap="jet",
            s=point_size,
            vmin=0, vmax=1,
            edgecolors='none',
            alpha=0.85,
        )
        if show_colorbar:
            plt.colorbar(scatter, ax=ax, shrink=0.6, label="Affordance")
    elif colors is not None:
        ax.scatter(x, y, c=colors, s=point_size, edgecolors='none', alpha=0.8)
    else:
        ax.scatter(x, y, c='grey', s=point_size, edgecolors='none', alpha=0.5)

    ax.set_aspect('equal')
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(-0.35, 0.35)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=8, pad=5, wrap=True)


def get_object_colors(labels):
    """为每个点分配物体颜色"""
    colors = np.zeros((len(labels), 3))
    for i, lab in enumerate(labels):
        colors[i] = OBJECT_COLORS[int(lab) % len(OBJECT_COLORS)]
    return colors


# ============================================================
# Figure 1: Multi-Object Affordance Overview
# ============================================================

def figure1_overview(model, data_dir, configs, output_dir, device, num_points):
    """
    Figure 1: 6 种指令类型, 每种一行
    列: Scene (物体分色) | GT Affordance | Predicted Affordance
    """
    print("  Generating Figure 1: Multi-Object Overview...")

    type_samples = {}
    for cfg in configs:
        t = cfg.get("instruction_type", "object_level")
        if t not in type_samples:
            sid = cfg["scene_id"]
            pc = np.load(str(data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"))
            aff = np.load(str(data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"))
            lab_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"
            lab = np.load(str(lab_path)) if lab_path.exists() else np.zeros(len(pc), dtype=np.int32)
            type_samples[t] = (cfg, pc, aff, lab)
        if len(type_samples) >= 6:
            break

    n = len(type_samples)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.8 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, (t, (cfg, pc, aff, lab)) in enumerate(type_samples.items()):
        inst = cfg.get("instruction", "")
        spc, saff, slab = sample_points(pc, aff, lab, num_points)

        # 模型预测
        pred_aff = predict_aff(model, spc, inst, device)

        # Col 0: 场景 (物体分色)
        obj_colors = get_object_colors(slab)
        # 高亮目标物体
        target_label = cfg.get("target_idx", 0) + 1
        target_mask = slab == target_label
        # 非目标物体稍暗
        obj_colors[~target_mask] *= 0.6

        render_pointcloud_2d(
            axes[row, 0], spc, colors=obj_colors, point_size=4,
            title=f"[{t}]\n\"{inst}\"\nTarget: {cfg.get('target_object', '?').split('_')[-1]}",
        )

        # Col 1: GT affordance
        render_pointcloud_2d(
            axes[row, 1], spc, aff=saff, point_size=4,
            title="GT Affordance",
        )

        # Col 2: 预测 affordance
        render_pointcloud_2d(
            axes[row, 2], spc, aff=pred_aff, point_size=4,
            title="Predicted Affordance", show_colorbar=(row == 0),
        )

    plt.suptitle("GraspMind: Multi-Granularity Language-Guided Affordance Prediction",
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = output_dir / "fig1_multiobj_overview.png"
    plt.savefig(str(out), dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close()
    print(f"  → Saved: {out}")


# ============================================================
# Figure 2: Same Scene, Different Instructions
# ============================================================

def figure2_multigranularity(model, data_dir, configs, output_dir, device, num_points):
    """
    Figure 2: 核心 figure
    同一个 5-物体场景, 不同指令 → 不同物体被高亮

    找一个场景, 手动生成多种指令指向不同物体
    """
    print("  Generating Figure 2: Multi-Granularity Discrimination...")

    # 找一个有足够物体的场景
    from scene_generator import YCB_OBJECT_INFO
    target_cfg = None
    for cfg in configs:
        if cfg.get("num_objects", 0) >= 4:
            target_cfg = cfg
            break

    if target_cfg is None:
        print("  WARNING: No suitable scene found for fig2")
        return

    sid = target_cfg["scene_id"]
    pc = np.load(str(data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"))
    aff = np.load(str(data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"))
    lab_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"
    lab = np.load(str(lab_path)) if lab_path.exists() else np.zeros(len(pc), dtype=np.int32)

    spc, saff, slab = sample_points(pc, aff, lab, num_points)

    objects = target_cfg.get("objects", [])

    # 为场景中每个物体生成一条指令
    instructions = []
    for i, obj_id in enumerate(objects):
        info = YCB_OBJECT_INFO.get(obj_id, {})
        cat = info.get("category", "object")
        color = info.get("color", "")
        instructions.append({
            "text": f"Pick up the {color} {cat}.",
            "target_label": i + 1,
            "target_name": f"{color} {cat}",
        })

    n_inst = min(len(instructions), 5)

    fig, axes = plt.subplots(1, n_inst + 1, figsize=(4 * (n_inst + 1), 4))

    # Col 0: 场景总览 (物体分色 + 标签)
    obj_colors = get_object_colors(slab)
    render_pointcloud_2d(
        axes[0], spc, colors=obj_colors, point_size=5,
        title="Scene Layout\n(objects color-coded)",
    )

    # 添加物体标签
    for i, obj_id in enumerate(objects[:n_inst]):
        info = YCB_OBJECT_INFO.get(obj_id, {})
        obj_mask = slab == (i + 1)
        if obj_mask.any():
            cx = spc[obj_mask, 0].mean()
            cy = spc[obj_mask, 1].mean()
            axes[0].annotate(
                f"{info.get('category', '?')}",
                (cx, cy), fontsize=6, ha='center',
                color=OBJECT_COLORS[(i + 1) % len(OBJECT_COLORS)],
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7),
            )

    # 每条指令一列
    for col, inst_info in enumerate(instructions[:n_inst]):
        pred_aff = predict_aff(model, spc, inst_info["text"], device)
        render_pointcloud_2d(
            axes[col + 1], spc, aff=pred_aff, point_size=5,
            title=f"\"{inst_info['text']}\"\n→ {inst_info['target_name']}",
            show_colorbar=(col == n_inst - 1),
        )

    plt.suptitle("Language-Conditioned Target Discrimination",
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    out = output_dir / "fig2_multigranularity.png"
    plt.savefig(str(out), dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close()
    print(f"  → Saved: {out}")


# ============================================================
# Figure 3: Ablation - Full vs w/o Language
# ============================================================

def figure3_ablation(model, model_no_lang, data_dir, configs, output_dir, device, num_points):
    """
    Figure 3: Full model vs No-Language ablation
    关键观察: 无语言时, 所有物体都被激活; 有语言时, 只有目标被激活
    """
    print("  Generating Figure 3: Ablation Comparison...")

    # 找 3 个不同场景
    samples = []
    seen_types = set()
    for cfg in configs:
        t = cfg.get("instruction_type", "")
        if t not in seen_types and cfg.get("num_objects", 0) >= 4:
            samples.append(cfg)
            seen_types.add(t)
        if len(samples) >= 3:
            break

    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, cfg in enumerate(samples):
        sid = cfg["scene_id"]
        inst = cfg.get("instruction", "")

        pc = np.load(str(data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"))
        aff = np.load(str(data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"))
        lab_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"
        lab = np.load(str(lab_path)) if lab_path.exists() else np.zeros(len(pc), dtype=np.int32)

        spc, saff, slab = sample_points(pc, aff, lab, num_points)

        # Full model
        pred_full = predict_aff(model, spc, inst, device)

        # No-lang
        if model_no_lang is not None:
            pred_no_lang = predict_aff_no_lang(model_no_lang, spc, inst, device)
        else:
            pred_no_lang = predict_aff_no_lang(model, spc, inst, device)

        # Col 0: Scene
        obj_colors = get_object_colors(slab)
        render_pointcloud_2d(
            axes[row, 0], spc, colors=obj_colors, point_size=5,
            title=f"\"{inst}\"",
        )

        # Col 1: Full model
        render_pointcloud_2d(
            axes[row, 1], spc, aff=pred_full, point_size=5,
            title="Full Model (with language)",
        )

        # Col 2: No-lang
        render_pointcloud_2d(
            axes[row, 2], spc, aff=pred_no_lang, point_size=5,
            title="w/o Language Conditioning",
        )

    plt.suptitle("Ablation: Language Conditioning Effect",
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    out = output_dir / "fig3_ablation.png"
    plt.savefig(str(out), dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close()
    print(f"  → Saved: {out}")


# ============================================================
# Figure 4: Quantitative Ablation Bar Chart
# ============================================================

def figure4_bars(output_dir):
    """消融实验定量对比柱状图"""
    print("  Generating Figure 4: Ablation Bars...")

    # 占位数据 (实际运行后用真实数据替换)
    methods = ["Full Model", "w/o Language", "w/o Cross-Attn", "w/o IASC"]
    metrics = {
        "Corr ↑": [0.96, 0.75, 0.88, 0.92],
        "Top10-Prec ↑": [0.92, 0.55, 0.78, 0.85],
        "Hit@1 ↑": [0.85, 0.35, 0.65, 0.78],
    }

    x = np.arange(len(methods))
    width = 0.22
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    for i, (metric_name, values) in enumerate(metrics.items()):
        bars = ax.bar(x + i * width, values, width, label=metric_name,
                      color=colors[i], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Ablation Study Results", fontsize=13, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, fontsize=10)
    ax.legend(fontsize=9, loc='upper right')
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    out = output_dir / "fig4_ablation_bars.png"
    plt.savefig(str(out), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {out}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GraspMind Multi-Object Paper Visualization")
    print("=" * 60)
    print(f"  Data:    {data_dir}")
    print(f"  Output:  {output_dir}")
    print(f"  Device:  {device}")

    # 加载模型
    model = load_model(args.checkpoint, device)
    print(f"  Model loaded: {args.checkpoint}")

    model_no_lang = None
    if args.checkpoint_no_lang:
        model_no_lang = load_model(args.checkpoint_no_lang, device)
        print(f"  No-lang model loaded: {args.checkpoint_no_lang}")

    # 加载配置
    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)
    print(f"  Configs: {len(configs)} scenes")

    # 生成所有 figures
    np.random.seed(42)

    figure1_overview(model, data_dir, configs, output_dir, device, args.num_points)
    figure2_multigranularity(model, data_dir, configs, output_dir, device, args.num_points)
    figure3_ablation(model, model_no_lang, data_dir, configs, output_dir, device, args.num_points)
    figure4_bars(output_dir)

    print(f"\n{'=' * 60}")
    print(f"  All figures saved to: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
