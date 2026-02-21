#!/usr/bin/env python3
"""
GraspMind - Step 2: Failure Case Analysis

在验证集上跑推理, 找出 corr 最低的场景, 可视化点云 + GT + 预测对比.
自动分析失败原因 (物体相似度、指令复杂度等).

用法:
    cd ~/GraspMind && python3 scripts/failure_analysis.py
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

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 9,
        "font.size": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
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


def compute_corr(pred, gt):
    if pred.std() < 1e-6 or gt.std() < 1e-6:
        return 0.0
    c = float(np.corrcoef(pred, gt)[0, 1])
    return c if not np.isnan(c) else 0.0


def diagnose_failure(cfg, corr, aff_gt, aff_pred, labels):
    """Heuristic failure reason analysis."""
    reasons = []
    inst = cfg.get("instruction", "")
    itype = cfg.get("instruction_type", "")
    n_objs = cfg.get("num_objects", 0)

    if "mixed" in itype:
        reasons.append("Complex mixed-granularity instruction")
    if "spatial" in itype:
        reasons.append("Spatial reasoning required")
    if "part" in itype:
        reasons.append("Fine-grained part localization needed")

    # Check if multiple objects of same category
    objs = cfg.get("objects", [])
    from data.scene_generator import YCB_OBJECT_INFO
    categories = [YCB_OBJECT_INFO.get(o, {}).get("category", "") for o in objs]
    if len(categories) != len(set(categories)):
        reasons.append("Ambiguous scene (duplicate categories)")

    # Check if prediction is uniformly low/high
    if aff_pred.std() < 0.05:
        reasons.append("Model outputs near-uniform predictions")

    target_mask = (aff_gt > 0.1)
    if target_mask.sum() > 0:
        pred_on_target = aff_pred[target_mask].mean()
        pred_on_distractor = aff_pred[~target_mask & (labels > 0)].mean() if (~target_mask & (labels > 0)).sum() > 0 else 0
        if pred_on_distractor > pred_on_target * 0.8:
            reasons.append("High activation on distractor objects")

    if len(reasons) == 0:
        reasons.append("General prediction error")

    return reasons


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--ckpt", default=str(H / "outputs_baselines" / "clip_crossattn" / "checkpoints" / "best.pt"))
    parser.add_argument("--data_dir", default=str(H / "data" / "scenes_multiobj"))
    parser.add_argument("--output_dir", default=str(H / "outputs" / "paper_figures_v6"))
    parser.add_argument("--num_failures", type=int, default=3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_style()

    print("=" * 60)
    print("  GraspMind - Failure Case Analysis")
    print("=" * 60)

    model = load_model(args.ckpt, device)
    if model is None:
        print("  Model not found!"); return

    data_dir = Path(args.data_dir)
    with open(str(data_dir / "dataset_index.json")) as f:
        index = json.load(f)
    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    config_map = {c["scene_id"]: c for c in configs}
    total = index["total_scenes"]
    val_start = int(total * 0.85)
    val_ids = list(range(val_start, total))

    # Evaluate all validation scenes
    print(f"  Evaluating {len(val_ids)} validation scenes...")
    scene_results = []

    for sid in val_ids:
        pc_path = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        aff_path = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
        label_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"

        if not pc_path.exists() or not aff_path.exists():
            continue

        pc = np.load(str(pc_path)).astype(np.float32)
        aff_gt = np.load(str(aff_path)).astype(np.float32)
        labels = np.load(str(label_path)).astype(np.int32) if label_path.exists() else np.zeros(len(pc), dtype=np.int32)

        # Sample
        n = 1024
        if len(pc) >= n:
            idx = np.random.choice(len(pc), n, replace=False)
        elif len(pc) > 0:
            idx = np.random.choice(len(pc), n, replace=True)
        else:
            continue

        pc_s, aff_s, labels_s = pc[idx], aff_gt[idx], labels[idx]
        cfg = config_map.get(sid, {})
        inst = cfg.get("instruction", "Pick up the object.")

        xyz_t = torch.from_numpy(pc_s).unsqueeze(0).to(device)
        tokens = model.lang_encoder.tokenize_batch([inst]).to(device)

        with torch.no_grad():
            pred = model(xyz_t, tokens)
            aff_pred = pred["affordance"].squeeze(0).cpu().numpy()

        corr = compute_corr(aff_pred, aff_s)
        scene_results.append({
            "scene_id": sid, "corr": corr, "instruction": inst,
            "cfg": cfg, "pc_s": pc_s, "aff_gt": aff_s,
            "aff_pred": aff_pred, "labels_s": labels_s,
        })

    # Sort by corr ascending (worst first)
    scene_results.sort(key=lambda x: x["corr"])
    worst = scene_results[:args.num_failures]

    print(f"\n  Worst {args.num_failures} scenes:")
    for r in worst:
        print(f"    Scene {r['scene_id']:>5d} | corr={r['corr']:.4f} | {r['instruction']}")

    # Visualize
    n_fail = len(worst)
    fig, axes = plt.subplots(2, n_fail, figsize=(5 * n_fail, 8),
                             gridspec_kw={"height_ratios": [1, 1]})
    if n_fail == 1:
        axes = axes.reshape(2, 1)

    for col, r in enumerate(worst):
        pc_s = r["pc_s"]
        aff_gt = r["aff_gt"]
        aff_pred = r["aff_pred"]
        labels_s = r["labels_s"]
        cfg = r["cfg"]
        inst = r["instruction"]
        corr = r["corr"]

        reasons = diagnose_failure(cfg, corr, aff_gt, aff_pred, labels_s)
        itype = cfg.get("instruction_type", "unknown").replace("_level", "")

        for row, (aff_data, title) in enumerate([
            (aff_gt, "Ground Truth"),
            (aff_pred, "Prediction"),
        ]):
            ax = axes[row, col]
            bg = labels_s == 0
            fg = ~bg
            vmax = max(aff_data.max(), 0.3)
            if bg.any():
                ax.scatter(pc_s[bg, 0], pc_s[bg, 1], c='#D5D0C8', s=6, alpha=0.3,
                           edgecolors='none', rasterized=True, zorder=1)
            if fg.any():
                order = np.argsort(aff_data[fg])
                sc = ax.scatter(pc_s[fg][order, 0], pc_s[fg][order, 1],
                                c=aff_data[fg][order], cmap='viridis', s=12,
                                vmin=0, vmax=vmax, alpha=0.88,
                                edgecolors='white', linewidths=0.15,
                                rasterized=True, zorder=2)
            ax.set_aspect('equal')
            ax.set_xlim(-0.38, 0.38)
            ax.set_ylim(-0.38, 0.38)
            ax.axis('off')

            if row == 0:
                short_inst = inst if len(inst) < 50 else inst[:47] + "..."
                ax.set_title(f"[{itype}] \"{short_inst}\"\ncorr = {corr:.3f}",
                             fontsize=8.5, fontweight='bold', pad=4)
                ax.text(0.02, 0.02, title, transform=ax.transAxes,
                        fontsize=7.5, fontweight='bold', color='white',
                        bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.7))
            else:
                reason_str = "\n".join(f"• {r}" for r in reasons)
                ax.set_title(f"{title}\n{reason_str}", fontsize=7.5, pad=4)

    fig.suptitle("Failure Case Analysis", fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(h_pad=1.0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig8_failure_analysis.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches='tight', pad_inches=0.1)
    out_pdf = out_dir / "fig8_failure_analysis.pdf"
    fig.savefig(str(out_pdf), bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f"\n  -> {out_path}")
    print(f"  -> {out_pdf}")


if __name__ == "__main__":
    main()
