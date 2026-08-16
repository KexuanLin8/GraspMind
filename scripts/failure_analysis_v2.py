"""
GraspMind v2 - Failure Mode Analysis & Visualization

分析 closed_loop_grasp.py 输出的 results.json, 生成:
1. 失败模式分布柱状图 (per-granularity stacked bar)
2. 典型失败案例的点云 + affordance 可视化
3. LaTeX 表格 (per-granularity success/failure breakdown)

用法:
    python3 failure_analysis_v2.py \
        --results outputs_v2/closed_loop/lcaf_v2_results.json \
        --output_dir outputs_v2/failure_analysis
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List

import numpy as np


# ============================================================
# 失败模式分类
# ============================================================

FAILURE_MODES = [
    "success",
    "wrong_object",          # 抓错物体
    "motion_planning_failed", # 不可达
    "grasp_slipped",         # 抓住但滑落
    "object_fell",           # 物体掉桌外
    "no_lift",               # 没抬起
    "implausible_grasp",     # Oracle: 抓取方向不合理
    "wrong_target",          # Oracle: 选错目标
    "runtime_error",         # 代码错误
    "inference_error",
    "no_data",
    "unknown",
]


def categorize_failures(results: List[Dict]) -> Dict[str, int]:
    counts = defaultdict(int)
    for r in results:
        mode = r.get("failure_mode", "unknown")
        if mode not in FAILURE_MODES:
            mode = "unknown"
        counts[mode] += 1
    return dict(counts)


# ============================================================
# 可视化
# ============================================================

def plot_failure_modes(summary: Dict, save_path: Path):
    """每个粒度的 success / failure 堆叠柱状图"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available, skipping plot")
        return

    granularities = ["object_level", "attribute_level", "spatial_level",
                       "part_level", "functional_level", "mixed"]
    gran_data = summary.get("per_granularity", {})

    failure_modes = summary.get("failure_modes", {})

    # 收集每个粒度的失败模式分布
    mode_set = set()
    for g in granularities:
        if g in failure_modes:
            mode_set.update(failure_modes[g].keys())
    mode_order = ["success", "wrong_object", "motion_planning_failed",
                    "grasp_slipped", "object_fell", "no_lift"]
    extra_modes = [m for m in mode_set if m not in mode_order]
    mode_order = [m for m in mode_order if m in mode_set] + extra_modes

    # color palette
    colors = {
        "success":                "#4CAF50",
        "wrong_object":           "#FF9800",
        "motion_planning_failed": "#F44336",
        "grasp_slipped":          "#9C27B0",
        "object_fell":            "#795548",
        "no_lift":                "#607D8B",
        "implausible_grasp":      "#FFB300",
        "wrong_target":           "#FF6F00",
        "runtime_error":          "#212121",
        "inference_error":        "#424242",
        "no_data":                "#9E9E9E",
        "unknown":                "#BDBDBD",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    bottoms = np.zeros(len(granularities))
    x = np.arange(len(granularities))
    width = 0.6

    for mode in mode_order:
        values = []
        for g in granularities:
            fm = failure_modes.get(g, {})
            total = sum(fm.values()) if fm else 1
            pct = (fm.get(mode, 0) / max(total, 1)) * 100
            values.append(pct)
        ax.bar(x, values, width, bottom=bottoms,
                label=mode.replace("_", " "),
                color=colors.get(mode, "#999"))
        bottoms += np.array(values)

    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_level", "") for g in granularities],
                        rotation=15, ha="right")
    ax.set_ylabel("Percentage of Trials (%)")
    ax.set_title("Per-Granularity Outcome Distribution")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                ncol=3, fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {save_path}")


def generate_latex_table(summary: Dict, save_path: Path):
    """生成论文 LaTeX 表格"""
    granularities = ["object_level", "attribute_level", "spatial_level",
                       "part_level", "functional_level", "mixed"]
    gran_data = summary.get("per_granularity", {})

    lines = []
    lines.append("\\begin{table}[pos=tb]")
    lines.append("\\centering")
    lines.append("\\caption{Closed-loop grasping results per instruction granularity. "
                  "All metrics are percentages. Reach: pre-grasp reachable. "
                  "OSR: correct object selected. GSR: object lifted ≥ 10cm. "
                  "Combined: end-to-end success.}")
    lines.append("\\label{tab:closed_loop_results}")
    lines.append("\\small")
    lines.append("\\resizebox{\\columnwidth}{!}{%")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("Granularity & Reach $\\uparrow$ & OSR $\\uparrow$ & GSR $\\uparrow$ & Combined $\\uparrow$ \\\\")
    lines.append("\\midrule")
    for g in granularities:
        if g not in gran_data:
            continue
        d = gran_data[g]
        name = g.replace("_level", "").capitalize()
        lines.append(
            f"{name} & {d['reach_rate']*100:.1f}\\% & "
            f"{d['osr']*100:.1f}\\% & {d['gsr']*100:.1f}\\% & "
            f"{d['combined_success']*100:.1f}\\% \\\\"
        )
    lines.append("\\midrule")
    o = summary.get("overall", {})
    if o:
        lines.append(
            f"\\textbf{{Overall}} & {o['reach_rate']*100:.1f}\\% & "
            f"{o['osr']*100:.1f}\\% & {o['gsr']*100:.1f}\\% & "
            f"\\textbf{{{o['combined_success']*100:.1f}\\%}} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table}")

    text = "\n".join(lines)
    with open(str(save_path), "w") as f:
        f.write(text)
    print(f"  LaTeX table saved: {save_path}")
    return text


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True,
                        help="path to closed_loop_grasp.py output JSON")
    parser.add_argument("--output_dir", type=str,
                        default="outputs_v2/failure_analysis")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.results) as f:
        data = json.load(f)

    summary = data.get("summary", {})
    all_results = data.get("all_results", [])

    # 1. 失败模式分布图
    plot_failure_modes(summary, out_dir / "failure_modes_per_granularity.png")

    # 2. LaTeX 表
    generate_latex_table(summary, out_dir / "closed_loop_table.tex")

    # 3. 文字汇总
    text_path = out_dir / "summary.txt"
    with open(str(text_path), "w") as f:
        f.write("=" * 60 + "\n")
        f.write(f"  Failure Analysis Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Source: {args.results}\n")
        f.write(f"Model:  {data.get('config', {}).get('model', '?')}\n")
        f.write(f"Mode:   {data.get('mode', '?')}\n")
        f.write(f"Total trials: {len(all_results)}\n\n")

        f.write("Overall:\n")
        for k, v in summary.get("overall", {}).items():
            if k == "n_trials":
                continue
            f.write(f"  {k:<25} {v:.1%}\n")
        f.write("\n")

        f.write("Per-Granularity:\n")
        for g, d in summary.get("per_granularity", {}).items():
            f.write(f"  {g}:\n")
            for k, v in d.items():
                if k == "n_trials":
                    continue
                f.write(f"    {k:<22} {v:.1%}\n")
        f.write("\n")

        f.write("Failure modes (overall):\n")
        all_fail = defaultdict(int)
        for g, fm in summary.get("failure_modes", {}).items():
            for mode, cnt in fm.items():
                all_fail[mode] += cnt
        for mode, cnt in sorted(all_fail.items(), key=lambda x: -x[1]):
            f.write(f"  {mode:<25} {cnt:>5} ({cnt/len(all_results):.1%})\n")
    print(f"  Text summary saved: {text_path}")

    print(f"\nDone. All outputs in: {out_dir}")


if __name__ == "__main__":
    main()
