#!/usr/bin/env python3
"""
GraspMind - Step 4b: Aggregate Multi-Seed Results

读取多个 seed 的训练 log / eval 结果, 计算 mean ± std, 生成 LaTeX 表格.

用法:
    cd ~/GraspMind && python3 scripts/aggregate_seeds.py
    cd ~/GraspMind && python3 scripts/aggregate_seeds.py --run_eval
"""

import sys
import json
import argparse
import subprocess
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def parse_best_from_log(log_path):
    """Extract best metrics from training log."""
    best = {"corr": 0, "auc": 0, "top10": 0}
    if not Path(log_path).exists():
        return best
    with open(log_path) as f:
        for line in f:
            if "★ New best" in line or "corr=" in line:
                for metric in ["corr", "auc", "top10"]:
                    token = f"{metric}="
                    if token in line:
                        idx = line.index(token) + len(token)
                        try:
                            val = float(line[idx:idx+8].split()[0].rstrip(",|"))
                            if val > best[metric]:
                                best[metric] = val
                        except ValueError:
                            pass
    return best


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 10,
        "font.size": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--base_dir", default=str(H / "outputs_baselines"))
    parser.add_argument("--output_dir", default=str(H / "outputs" / "paper_figures_v6"))
    parser.add_argument("--eval_data_dir", default=str(H / "data" / "scenes_multiobj"))
    parser.add_argument("--run_eval", action="store_true",
                        help="Run unified eval on each seed's checkpoint first")
    args = parser.parse_args()

    seeds = args.seeds
    base = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GraspMind - Multi-Seed Aggregation")
    print(f"  Seeds: {seeds}")
    print("=" * 60)

    # Optionally run unified eval for each seed
    if args.run_eval:
        eval_script = project_root / "scripts" / "evaluate_all.py"
        for seed in seeds:
            ckpt = base / f"clip_crossattn_seed{seed}" / "checkpoints" / "best.pt"
            if not ckpt.exists():
                print(f"  SKIP seed={seed}: checkpoint not found")
                continue
            eval_out = base / f"clip_crossattn_seed{seed}" / "eval_results.json"
            print(f"  Evaluating seed={seed}...")
            # Run evaluate_all.py with just this model
            cmd = (f"cd {project_root} && python3 scripts/evaluate_seed.py "
                   f"--ckpt {ckpt} --eval_data_dir {args.eval_data_dir} "
                   f"--output {eval_out}")
            subprocess.run(cmd, shell=True)

    # Collect results from training logs
    all_results = []
    for seed in seeds:
        log_path = base / f"clip_crossattn_seed{seed}_train.log"
        ckpt_dir = base / f"clip_crossattn_seed{seed}"
        eval_json = ckpt_dir / "eval_results.json"

        if eval_json.exists():
            with open(str(eval_json)) as f:
                ev = json.load(f)
            r = ev
        else:
            r = parse_best_from_log(str(log_path))

        if r.get("corr", 0) > 0:
            all_results.append({"seed": seed, **r})
            print(f"  seed={seed} | corr={r['corr']:.4f} auc={r.get('auc', 0):.4f} top10={r.get('top10', 0):.4f}")
        else:
            print(f"  seed={seed} | NO RESULTS FOUND")

    if len(all_results) < 2:
        print("  Not enough seeds with results. Exiting.")
        return

    # Compute mean ± std
    metrics = ["corr", "auc", "top10"]
    summary = {}
    for m in metrics:
        vals = [r[m] for r in all_results if m in r]
        summary[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print(f"\n  Aggregated ({len(all_results)} seeds):")
    for m in metrics:
        print(f"    {m:8s} = {summary[m]['mean']:.4f} ± {summary[m]['std']:.4f}")

    # Save JSON
    with open(str(out_dir / "multiseed_results.json"), "w") as f:
        json.dump({"seeds": all_results, "summary": summary}, f, indent=2)

    # LaTeX snippet (for inline use in paper)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Robustness over multiple random seeds (Ours, CLIP+CA). Mean $\pm$ std over 3 seeds.}",
        r"\label{tab:seeds}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Seed & Corr $\uparrow$ & AUC $\uparrow$ & Top-10\% Prec $\uparrow$ \\",
        r"\midrule",
    ]
    for r in all_results:
        tex_lines.append(f"{r['seed']} & {r['corr']:.4f} & {r.get('auc', 0):.4f} & {r.get('top10', 0):.4f} \\\\")
    tex_lines.append(r"\midrule")
    m_str = " & ".join(
        f"${summary[m]['mean']:.4f} \\pm {summary[m]['std']:.4f}$"
        for m in metrics
    )
    tex_lines.append(f"\\textbf{{Mean $\\pm$ Std}} & {m_str} \\\\")
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex_path = out_dir / "table5_multiseed.tex"
    with open(str(tex_path), "w") as f:
        f.write("\n".join(tex_lines))

    # Bar chart
    setup_style()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    x = np.arange(len(metrics))
    means = [summary[m]["mean"] for m in metrics]
    stds = [summary[m]["std"] for m in metrics]
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#0072B2", "#E69F00", "#009E73"],
                  edgecolor='white', linewidth=0.8, alpha=0.88, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(["Correlation", "AUC", "Top-10% Prec"])
    ax.set_ylabel("Score")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(0, 1.0)

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.02,
                f'{m:.3f}\n±{s:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    fig.savefig(str(out_dir / "fig10_multiseed.png"), dpi=300, bbox_inches='tight')
    fig.savefig(str(out_dir / "fig10_multiseed.pdf"), bbox_inches='tight')
    plt.close(fig)

    print(f"\n  -> {tex_path}")
    print(f"  -> {out_dir / 'fig10_multiseed.png'}")
    print(f"  -> {out_dir / 'multiseed_results.json'}")


if __name__ == "__main__":
    main()
