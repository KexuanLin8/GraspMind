#!/usr/bin/env python3
"""
GraspMind - Step 1: Model Efficiency Benchmark

统计所有模型的参数量、推理速度 (ms/scene)、GPU 显存峰值.
输出 LaTeX 表格 + JSON 数据.

用法:
    cd ~/GraspMind && python3 scripts/benchmark_efficiency.py
"""

import sys
import time
import json
import argparse
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


def load_model(ckpt_path, device="cpu"):
    p = Path(ckpt_path)
    if not p.exists():
        return None, None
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
    return model, model_name


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def benchmark_inference(model, device, num_points=1024, num_warmup=10, num_runs=100):
    """Benchmark inference speed and peak GPU memory."""
    dummy_pc = torch.randn(1, num_points, 3, device=device)
    dummy_inst = ["Pick up the red box on the left."]
    tokens = model.lang_encoder.tokenize_batch(dummy_inst).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            model(dummy_pc, tokens)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy_pc, tokens)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    peak_mem_mb = 0
    if device == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "median_ms": float(np.median(times)),
        "peak_gpu_mb": float(peak_mem_mb),
    }


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--output_dir", default=str(H / "outputs" / "paper_figures_v6"))
    parser.add_argument("--num_runs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = H / "outputs_baselines"

    models_to_bench = {
        "Ours (CLIP+CA)":  str(B / "clip_crossattn" / "checkpoints" / "best.pt"),
        "CLIP+Concat":     str(B / "clip_concat" / "checkpoints" / "best.pt"),
        "FiLM":            str(B / "film" / "checkpoints" / "best.pt"),
        "Where2Act":       str(B / "where2act" / "checkpoints" / "best.pt"),
        "LCAF (learned)":  str(H / "outputs_multi" / "checkpoints" / "best.pt"),
        "LCAF+PTv2":       str(B / "lcaf_ptv2" / "checkpoints" / "best.pt"),
    }

    print("=" * 70)
    print("  GraspMind - Efficiency Benchmark")
    print(f"  Device: {device}, Runs: {args.num_runs}")
    print("=" * 70)

    results = {}

    for name, ckpt_path in models_to_bench.items():
        model, model_type = load_model(ckpt_path, device)
        if model is None:
            print(f"  {name:25s} -> SKIP (not found)")
            continue

        total_p, train_p = count_params(model)
        timing = benchmark_inference(model, device, num_runs=args.num_runs)

        results[name] = {
            "total_params": total_p,
            "trainable_params": train_p,
            "params_M": total_p / 1e6,
            **timing,
        }

        print(f"  {name:25s} | {total_p/1e6:.1f}M params | "
              f"{timing['mean_ms']:.1f}±{timing['std_ms']:.1f} ms | "
              f"{timing['peak_gpu_mb']:.0f} MB GPU")

        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    # Save JSON
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(str(out_dir / "efficiency_benchmark.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Generate LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Model efficiency comparison. Inference time measured on a single scene (1024 points) with batch size 1.}",
        r"\label{tab:efficiency}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Params (M) & Latency (ms) & GPU Mem (MB) \\",
        r"\midrule",
    ]

    for name, r in results.items():
        p_str = f"{r['params_M']:.1f}"
        t_str = f"{r['mean_ms']:.1f}"
        m_str = f"{r['peak_gpu_mb']:.0f}"
        if "Ours" in name:
            lines.append(f"\\textbf{{{name}}} & \\textbf{{{p_str}}} & \\textbf{{{t_str}}} & \\textbf{{{m_str}}} \\\\")
        else:
            lines.append(f"{name} & {p_str} & {t_str} & {m_str} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)

    tex_path = out_dir / "table3_efficiency.tex"
    with open(str(tex_path), "w") as f:
        f.write(tex)
    print(f"\n  LaTeX -> {tex_path}")
    print(f"  JSON  -> {out_dir / 'efficiency_benchmark.json'}")


if __name__ == "__main__":
    main()
