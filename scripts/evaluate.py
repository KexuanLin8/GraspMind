"""
GraspMind - 评估 + 可视化脚本

生成论文需要的所有实验结果:
1. 主表: 各项指标 (MSE, MAE, Corr, Top10-Prec, AUC)
2. 分粒度表: 每种指令级别的性能
3. 可视化: affordance 热力图 (matplotlib 渲染)
4. 消融对比表

用法:
    python3 evaluate.py --checkpoint ~/GraspMind/outputs/checkpoints/best.pt
    python3 evaluate.py --checkpoint ~/GraspMind/outputs/checkpoints/best.pt --visualize --num_vis 20
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.hlg_module import HLGModule


# ============================================================
# 导入训练脚本中的 Dataset 和 collate_fn
# ============================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import GraspMindDataset, collate_fn, compute_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--num_vis", type=int, default=20,
                        help="可视化样本数")
    return parser.parse_args()


# ============================================================
# 评估
# ============================================================

@torch.no_grad()
def evaluate(model, dataloader, device, ablation="none"):
    """完整评估"""
    model.eval()

    all_metrics = defaultdict(list)
    per_type_metrics = defaultdict(lambda: defaultdict(list))
    all_preds = []
    all_targets = []

    for batch in dataloader:
        xyz = batch["pointcloud"].to(device)
        aff_gt = batch["affordance_gt"].to(device)

        tokens = model.lang_encoder.tokenize_batch(
            batch["instruction"]
        ).to(device)

        if ablation == "no_lang":
            tokens = torch.zeros_like(tokens)

        predictions = model(xyz, tokens)
        aff_pred = predictions["affordance"]

        if ablation == "no_cross_attn":
            aff_pred = model.affordance_head(predictions["point_features"])

        # 整体指标
        metrics = compute_metrics(aff_pred, aff_gt)
        for k, v in metrics.items():
            all_metrics[k].append(v)

        # 分粒度指标
        for i, inst_type in enumerate(batch["instruction_type"]):
            single = compute_metrics(aff_pred[i:i+1], aff_gt[i:i+1])
            for k, v in single.items():
                per_type_metrics[inst_type][k].append(v)

        all_preds.append(aff_pred.cpu())
        all_targets.append(aff_gt.cpu())

    # 汇总
    overall = {k: float(np.mean(v)) for k, v in all_metrics.items()}
    per_type = {}
    for inst_type, metrics_dict in per_type_metrics.items():
        per_type[inst_type] = {k: float(np.mean(v)) for k, v in metrics_dict.items()}

    return overall, per_type, torch.cat(all_preds), torch.cat(all_targets)


def print_results_table(overall: Dict, per_type: Dict, title: str = "GraspMind"):
    """打印格式化的结果表"""

    print(f"\n{'=' * 75}")
    print(f"  {title} - Overall Results")
    print(f"{'=' * 75}")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-' * 35}")
    for k, v in overall.items():
        print(f"  {k:<20} {v:>10.4f}")

    print(f"\n{'=' * 75}")
    print(f"  Per-Granularity Results")
    print(f"{'=' * 75}")

    # Header
    types = sorted(per_type.keys())
    metrics_keys = ["mse", "mae", "corr", "top10_prec", "auc_approx"]

    header = f"  {'Type':<20}"
    for k in metrics_keys:
        header += f" {k:>10}"
    print(header)
    print(f"  {'-' * (20 + 11 * len(metrics_keys))}")

    for t in types:
        row = f"  {t:<20}"
        for k in metrics_keys:
            val = per_type[t].get(k, 0)
            row += f" {val:>10.4f}"
        print(row)

    print(f"{'=' * 75}")


# ============================================================
# 可视化
# ============================================================

def visualize_affordance(
    model, dataset, device, output_dir: Path, num_samples: int = 20
):
    """生成 affordance 热力图可视化"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("  matplotlib not available. Skipping visualization.")
        return

    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    for count, idx in enumerate(indices):
        sample = dataset[idx]
        xyz = sample["pointcloud"].unsqueeze(0).to(device)
        instruction = sample["instruction"]
        aff_gt = sample["affordance_gt"].numpy()

        tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(xyz, tokens)
            aff_pred = pred["affordance"][0].cpu().numpy()

        xyz_np = sample["pointcloud"].numpy()

        # 绘图: GT vs Prediction
        fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                                  subplot_kw={"projection": "3d"})

        for ax, data, title in [
            (axes[0], aff_gt, "Ground Truth"),
            (axes[1], aff_pred, "Prediction"),
        ]:
            # 颜色映射
            norm = Normalize(vmin=0, vmax=max(data.max(), 0.01))
            colors = plt.cm.jet(norm(data))

            ax.scatter(
                xyz_np[:, 0], xyz_np[:, 1], xyz_np[:, 2],
                c=colors, s=2, alpha=0.8,
            )
            ax.set_title(f"{title}\nmax={data.max():.3f}", fontsize=11)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

        fig.suptitle(
            f"Scene {sample['scene_id']} | {instruction}\n"
            f"Corr: {np.corrcoef(aff_gt, aff_pred)[0,1]:.3f}",
            fontsize=12,
        )
        plt.tight_layout()

        save_path = vis_dir / f"vis_{count:03d}_scene{sample['scene_id']}.png"
        plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
        plt.close()

        if (count + 1) % 5 == 0:
            print(f"    Visualized {count+1}/{len(indices)}")

    print(f"  Saved {len(indices)} visualizations to {vis_dir}")


# ============================================================
# 生成 LaTeX 表格（论文用）
# ============================================================

def generate_latex_table(overall: Dict, per_type: Dict, filename: str):
    """生成论文用的 LaTeX 表格"""
    types = sorted(per_type.keys())
    metrics = ["corr", "top10_prec", "auc_approx", "mse"]
    nice_names = {
        "corr": "Corr $\\uparrow$",
        "top10_prec": "Top-10\\% $\\uparrow$",
        "auc_approx": "AUC $\\uparrow$",
        "mse": "MSE $\\downarrow$",
    }

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-granularity affordance prediction results.}",
        "\\label{tab:per_granularity}",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        "Instruction Level & " + " & ".join(nice_names.get(m, m) for m in metrics) + " \\\\",
        "\\midrule",
    ]

    type_nice = {
        "object_level": "Object",
        "attribute_level": "Attribute",
        "spatial_level": "Spatial",
        "part_level": "Part",
        "functional_level": "Functional",
        "mixed": "Mixed",
    }

    for t in types:
        vals = per_type[t]
        row = type_nice.get(t, t)
        for m in metrics:
            v = vals.get(m, 0)
            row += f" & {v:.4f}"
        row += " \\\\"
        lines.append(row)

    lines.append("\\midrule")
    overall_row = "\\textbf{Overall}"
    for m in metrics:
        v = overall.get(m, 0)
        overall_row += f" & \\textbf{{{v:.4f}}}"
    overall_row += " \\\\"
    lines.append(overall_row)

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    with open(filename, "w") as f:
        f.write("\n".join(lines))

    print(f"  LaTeX table saved to {filename}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  GraspMind Evaluation")
    print("=" * 60)
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Data dir:   {args.data_dir}")

    # 加载模型
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})

    model = LCAFNetwork(
        feat_dim=saved_args.get("feat_dim", 256),
        num_points=saved_args.get("num_points", args.num_points),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  Model loaded from epoch {ckpt.get('epoch', '?')}")

    # 数据集
    val_dataset = GraspMindDataset(
        data_dir=args.data_dir,
        split="val",
        num_points=args.num_points,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # 评估
    print("\n  Running evaluation...")
    overall, per_type, preds, targets = evaluate(model, val_loader, device)

    # 打印结果
    print_results_table(overall, per_type, "GraspMind (Full)")

    # 保存结果
    output_dir = Path(args.output_dir)
    results = {
        "overall": overall,
        "per_type": per_type,
        "checkpoint": args.checkpoint,
        "epoch": ckpt.get("epoch", -1),
    }
    results_path = output_dir / "evaluation_results.json"
    with open(str(results_path), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")

    # LaTeX 表格
    latex_path = output_dir / "paper" / "tables" / "per_granularity.tex"
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    generate_latex_table(overall, per_type, str(latex_path))

    # 可视化
    if args.visualize:
        print("\n  Generating visualizations...")
        visualize_affordance(model, val_dataset, device, output_dir, args.num_vis)

    print(f"\n{'=' * 60}")
    print(f"  Evaluation complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
