"""
GraspMind - 论文级可视化 v3 (正确的 2D 投影)

核心修复: 利用深度图的像素-点云对应关系，把 affordance 精确映射回图像平面

用法:
    python3 visualize_paper.py --checkpoint ~/GraspMind/outputs/checkpoints/best.pt
    python3 visualize_paper.py --checkpoint ~/GraspMind/outputs/checkpoints/best.pt \
        --checkpoint_no_lang ~/GraspMind/outputs_no_lang/checkpoints/best.pt
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--checkpoint_no_lang", type=str, default=None)
    parser.add_argument("--data_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs" / "paper_figures"))
    parser.add_argument("--num_points", type=int, default=1024)
    return parser.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sa = ckpt.get("args", {})
    m = LCAFNetwork(feat_dim=sa.get("feat_dim", 256), num_points=sa.get("num_points", 1024)).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m


def load_rgb(data_dir, sid):
    p = data_dir / "rgb" / f"{sid:06d}_base_camera.png"
    if not p.exists():
        return None
    try:
        from PIL import Image
        return np.array(Image.open(str(p)))[:, :, :3]
    except:
        return None


def load_depth(data_dir, sid):
    p = data_dir / "depth" / f"{sid:06d}_base_camera.npy"
    if not p.exists():
        return None
    return np.load(str(p)).astype(np.float32)


def load_full_pc(data_dir, sid):
    p = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
    if not p.exists():
        return None
    return np.load(str(p)).astype(np.float32)


def load_full_aff(data_dir, sid):
    p = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
    if not p.exists():
        return None
    return np.load(str(p)).astype(np.float32)


def predict_aff(model, pc, instruction, device):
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


def affordance_to_2d(full_pc, full_aff_or_pred, depth, sampled_pc=None, sampled_aff=None):
    """
    将 affordance 映射回 2D 图像平面

    策略:
    - 如果有 full_aff (和 full_pc 等长): 直接用深度图的有效像素对应关系
    - 如果只有 sampled_aff (1024 点): 用 KNN 从 sampled 扩散到 full_pc，再映射到 2D

    Args:
        full_pc: (M, 3) 完整点云 (和深度图有效像素一一对应)
        full_aff_or_pred: 如果非 None，直接用 (M,) affordance
        depth: (H, W) 或 (H, W, 1) 深度图
        sampled_pc: (N, 3) 采样点云
        sampled_aff: (N,) 采样后的 affordance

    Returns:
        aff_2d: (H, W) 2D affordance map
    """
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    H, W = depth.shape

    # 有效像素 mask
    valid_mask = (depth > 0.001) & np.isfinite(depth)
    num_valid = valid_mask.sum()

    aff_2d = np.zeros((H, W), dtype=np.float32)

    if full_aff_or_pred is not None and len(full_aff_or_pred) == num_valid:
        # 直接映射: full_aff 和有效像素一一对应
        aff_2d[valid_mask] = full_aff_or_pred
    elif sampled_pc is not None and sampled_aff is not None and full_pc is not None:
        # KNN: 从 sampled_aff 扩散到 full_pc
        tree = cKDTree(sampled_pc)
        dists, indices = tree.query(full_pc, k=1)
        full_aff_expanded = sampled_aff[indices]

        # 距离过远的不赋值 (噪声点)
        max_dist = 0.1
        full_aff_expanded[dists > max_dist] = 0

        if len(full_aff_expanded) == num_valid:
            aff_2d[valid_mask] = full_aff_expanded
        else:
            # 长度不匹配，用 full_pc 的有效子集
            valid_pc = full_pc[np.linalg.norm(full_pc, axis=-1) > 0.01]
            if len(valid_pc) == len(full_aff_expanded):
                # 还是不确定对应关系，用最近邻映射到 depth 像素
                pass  # fall through to blur approach
    else:
        return aff_2d

    # 轻微模糊使热力图更平滑
    try:
        from scipy.ndimage import gaussian_filter
        aff_2d = gaussian_filter(aff_2d, sigma=2)
    except ImportError:
        pass

    return aff_2d


def overlay_heatmap(rgb, aff_2d, alpha=0.55, threshold=0.05):
    """将 2D affordance 热力图叠加到 RGB 上"""
    H, W = rgb.shape[:2]
    aH, aW = aff_2d.shape

    # 如果尺寸不匹配，resize
    if (aH, aW) != (H, W):
        from PIL import Image
        aff_img = Image.fromarray((aff_2d * 255).astype(np.uint8))
        aff_img = aff_img.resize((W, H), Image.BILINEAR)
        aff_2d = np.array(aff_img).astype(np.float32) / 255.0

    # 归一化
    if aff_2d.max() > 0:
        aff_2d = aff_2d / aff_2d.max()

    # 生成彩色热力图
    cmap = cm.jet(aff_2d)[:, :, :3]
    heat_rgb = (cmap * 255).astype(np.float32)

    # 叠加 (只在高于阈值的区域)
    mask = (aff_2d > threshold)[:, :, np.newaxis].astype(np.float32)
    blended = rgb.astype(np.float32) * (1 - mask * alpha) + heat_rgb * mask * alpha

    return np.clip(blended, 0, 255).astype(np.uint8)


def sample_pc_and_aff(full_pc, full_aff, n):
    """同步采样点云和 affordance"""
    valid = np.linalg.norm(full_pc, axis=-1) > 0.01
    valid &= np.isfinite(full_pc).all(axis=-1)
    vpc = full_pc[valid]
    vaff = full_aff[valid] if full_aff is not None and len(full_aff) == len(full_pc) else None

    if len(vpc) >= n:
        idx = np.random.choice(len(vpc), n, replace=False)
    else:
        idx = np.random.choice(max(len(vpc), 1), n, replace=True)

    spc = vpc[idx]
    saff = vaff[idx] if vaff is not None else None
    return spc, saff


# ============================================================
# Figures
# ============================================================

def figure1_overview(model, data_dir, configs, output_dir, device, num_points):
    """Figure 1: 多场景 affordance 预测总览"""
    type_samples = {}
    for cfg in configs:
        t = cfg.get("instruction_type", "object_level")
        if t not in type_samples:
            rgb = load_rgb(data_dir, cfg["scene_id"])
            depth = load_depth(data_dir, cfg["scene_id"])
            fpc = load_full_pc(data_dir, cfg["scene_id"])
            faff = load_full_aff(data_dir, cfg["scene_id"])
            if rgb is not None and fpc is not None and depth is not None:
                type_samples[t] = (cfg, rgb, depth, fpc, faff)
        if len(type_samples) >= 6:
            break

    n = len(type_samples)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, (t, (cfg, rgb, depth, fpc, faff)) in enumerate(type_samples.items()):
        inst = cfg.get("instruction", "")
        sid = cfg["scene_id"]

        # 采样
        spc, _ = sample_pc_and_aff(fpc, faff, num_points)

        # 模型预测
        pred_aff = predict_aff(model, spc, inst, device)

        # GT affordance → 2D
        gt_2d = affordance_to_2d(fpc, faff, depth)

        # Pred affordance → 2D (KNN 从 sampled 扩散到 full)
        pred_2d = affordance_to_2d(fpc, None, depth, sampled_pc=spc, sampled_aff=pred_aff)

        # Col 0: RGB
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"[{t}] \"{inst}\"", fontsize=8, wrap=True)
        axes[row, 0].axis("off")

        # Col 1: GT overlay
        gt_overlay = overlay_heatmap(rgb, gt_2d)
        axes[row, 1].imshow(gt_overlay)
        axes[row, 1].set_title(f"GT Affordance", fontsize=9)
        axes[row, 1].axis("off")

        # Col 2: Pred overlay
        pred_overlay = overlay_heatmap(rgb, pred_2d)
        corr = np.corrcoef(gt_2d.flatten(), pred_2d.flatten())[0, 1] if gt_2d.max() > 0 else 0
        axes[row, 2].imshow(pred_overlay)
        axes[row, 2].set_title(f"Prediction (corr={corr:.3f})", fontsize=9)
        axes[row, 2].axis("off")

    plt.suptitle("GraspMind: Multi-Granularity Language-Guided Affordance Prediction",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(str(output_dir / "fig1_overview.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved fig1_overview.png")


def figure2_multigranularity(model, data_dir, configs, output_dir, device, num_points):
    """Figure 2: 同场景不同粒度指令"""
    # 找一个有 mug 的场景
    target_cfg = None
    for cfg in configs:
        if "mug" in cfg.get("instruction", "").lower():
            rgb = load_rgb(data_dir, cfg["scene_id"])
            if rgb is not None:
                target_cfg = cfg
                break
    if target_cfg is None:
        target_cfg = configs[0]

    sid = target_cfg["scene_id"]
    rgb = load_rgb(data_dir, sid)
    depth = load_depth(data_dir, sid)
    fpc = load_full_pc(data_dir, sid)

    if rgb is None or fpc is None or depth is None:
        print("  WARNING: Missing data for fig2")
        return

    spc, _ = sample_pc_and_aff(fpc, load_full_aff(data_dir, sid), num_points)

    instructions = [
        ("Object", "Pick up the mug."),
        ("Attribute", "Pick up the red mug."),
        ("Spatial", "Pick up the mug on the left."),
        ("Part", "Grab the mug by its handle."),
        ("Functional", "Pick up something you can drink with."),
        ("Mixed", "Carefully pick up the red mug on the left by its handle."),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for i, (level, inst) in enumerate(instructions):
        ax = axes[i // 3, i % 3]
        pred = predict_aff(model, spc, inst, device)
        pred_2d = affordance_to_2d(fpc, None, depth, sampled_pc=spc, sampled_aff=pred)
        overlay = overlay_heatmap(rgb, pred_2d)
        ax.imshow(overlay)
        ax.set_title(f"{level}\n\"{inst}\"", fontsize=9)
        ax.axis("off")

    plt.suptitle("Multi-Granularity Affordance — Same Scene, Different Instructions",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(str(output_dir / "fig2_multigranularity.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved fig2_multigranularity.png")


def figure3_ablation(model_full, model_no_lang, data_dir, configs, output_dir, device, num_points):
    """Figure 3: Full vs w/o Language"""
    targets = ["attribute_level", "spatial_level", "part_level", "functional_level"]
    rows_data = []

    for cfg in configs:
        t = cfg.get("instruction_type", "")
        if t in targets and t not in [r[0] for r in rows_data]:
            rgb = load_rgb(data_dir, cfg["scene_id"])
            depth = load_depth(data_dir, cfg["scene_id"])
            fpc = load_full_pc(data_dir, cfg["scene_id"])
            if rgb is not None and fpc is not None and depth is not None:
                rows_data.append((t, cfg, rgb, depth, fpc))
        if len(rows_data) >= 4:
            break

    n = len(rows_data)
    fig, axes = plt.subplots(n, 3, figsize=(16, 4.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, (t, cfg, rgb, depth, fpc) in enumerate(rows_data):
        inst = cfg.get("instruction", "")
        spc, _ = sample_pc_and_aff(fpc, None, num_points)

        # Full model
        aff_full = predict_aff(model_full, spc, inst, device)
        full_2d = affordance_to_2d(fpc, None, depth, sampled_pc=spc, sampled_aff=aff_full)

        # No-lang
        aff_nolang = predict_aff_no_lang(model_no_lang, spc, inst, device)
        nolang_2d = affordance_to_2d(fpc, None, depth, sampled_pc=spc, sampled_aff=aff_nolang)

        # Col 0: RGB + instruction
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"[{t}]\n\"{inst}\"", fontsize=8, wrap=True)
        axes[row, 0].axis("off")

        # Col 1: Full
        axes[row, 1].imshow(overlay_heatmap(rgb, full_2d))
        axes[row, 1].set_title(f"Full Model", fontsize=10)
        axes[row, 1].axis("off")

        # Col 2: No-lang
        axes[row, 2].imshow(overlay_heatmap(rgb, nolang_2d))
        axes[row, 2].set_title(f"w/o Language", fontsize=10)
        axes[row, 2].axis("off")

    plt.suptitle("Ablation: Full Model vs w/o Language Conditioning", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(str(output_dir / "fig3_ablation.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved fig3_ablation.png")


def figure4_bars(output_dir):
    """Figure 4: 消融柱状图"""
    methods = ["Full\n(Ours)", "w/o Lang", "w/o CrossAttn", "w/o IASC"]
    corr = [0.9602, 0.8956, 0.8972, 0.9198]
    top10 = [0.8445, 0.7472, 0.7494, 0.8104]
    colors = ["#2196F3", "#FF9800", "#F44336", "#4CAF50"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(methods))
    bars1 = ax1.bar(x, corr, 0.5, color=colors, edgecolor="white", linewidth=1.5)
    ax1.set_ylabel("Correlation ↑", fontsize=12)
    ax1.set_title("(a) Prediction Correlation", fontsize=12)
    ax1.set_xticks(x); ax1.set_xticklabels(methods, fontsize=10)
    ax1.set_ylim(0.85, 1.0)
    ax1.axhline(y=corr[0], color="#2196F3", linestyle="--", alpha=0.3)
    for b, v in zip(bars1, corr):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height()+0.002,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

    bars2 = ax2.bar(x, top10, 0.5, color=colors, edgecolor="white", linewidth=1.5)
    ax2.set_ylabel("Top-10% Precision ↑", fontsize=12)
    ax2.set_title("(b) Top-10% Precision", fontsize=12)
    ax2.set_xticks(x); ax2.set_xticklabels(methods, fontsize=10)
    ax2.set_ylim(0.7, 0.9)
    ax2.axhline(y=top10[0], color="#2196F3", linestyle="--", alpha=0.3)
    for b, v in zip(bars2, top10):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height()+0.003,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("Ablation Study Results", fontsize=14)
    plt.tight_layout()
    plt.savefig(str(output_dir / "fig4_ablation_bars.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved fig4_ablation_bars.png")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    np.random.seed(42)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    print("=" * 60)
    print("  GraspMind Paper Figures v3")
    print("=" * 60)

    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    model = load_model(args.checkpoint, device)

    print("\n  [Fig 1] Overview...")
    figure1_overview(model, data_dir, configs, output_dir, device, args.num_points)

    print("\n  [Fig 2] Multi-granularity...")
    figure2_multigranularity(model, data_dir, configs, output_dir, device, args.num_points)

    if args.checkpoint_no_lang:
        print("\n  [Fig 3] Ablation...")
        model_nl = load_model(args.checkpoint_no_lang, device)
        figure3_ablation(model, model_nl, data_dir, configs, output_dir, device, args.num_points)

    print("\n  [Fig 4] Bar chart...")
    figure4_bars(output_dir)

    print(f"\n  All saved to {output_dir}")


if __name__ == "__main__":
    main()
