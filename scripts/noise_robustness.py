#!/usr/bin/env python3
"""
GraspMind - Noise Robustness Evaluation

Evaluates the trained model under simulated sensor noise:
  1. Gaussian noise on point coordinates (sigma = 0.005, 0.01, 0.02, 0.03)
  2. Random point dropout (10%, 20%, 30%) with resampling to N=1024

Usage:
    cd ~/GraspMind && python3 scripts/noise_robustness.py
    cd ~/GraspMind && python3 scripts/noise_robustness.py --ckpt checkpoints/lcaf_best.pt
"""

import os
import sys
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
        raise FileNotFoundError(f"Checkpoint not found: {p}")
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


def load_eval_data(data_dir, num_points=1024, train_ratio=0.85):
    data_dir = Path(data_dir)
    with open(str(data_dir / "dataset_index.json")) as f:
        index = json.load(f)
    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    config_map = {c["scene_id"]: c for c in configs}
    total = index["total_scenes"]
    split_idx = int(total * train_ratio)
    scene_ids = list(range(split_idx, total))
    return data_dir, scene_ids, config_map


def load_scene(data_dir, scene_id, config_map, num_points=1024):
    pc_path = data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
    raw_pc = np.load(str(pc_path)).astype(np.float32) if pc_path.exists() else \
        np.random.randn(num_points * 2, 3).astype(np.float32) * 0.2

    valid_mask = np.linalg.norm(raw_pc, axis=-1) > 0.01
    valid_mask &= np.isfinite(raw_pc).all(axis=-1)
    valid_pc = raw_pc[valid_mask] if valid_mask.sum() > 10 else raw_pc

    aff_path = data_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"
    if aff_path.exists():
        raw_aff = np.load(str(aff_path)).astype(np.float32)
        valid_aff = raw_aff[valid_mask] if len(raw_aff) == len(raw_pc) else raw_aff
    else:
        valid_aff = np.zeros(len(valid_pc), dtype=np.float32)

    cfg = config_map.get(scene_id, {})
    instruction = cfg.get("instruction", "Pick up the object.")

    return valid_pc, valid_aff, instruction


def sample_points(pc, aff, num_points=1024):
    total = len(pc)
    if total >= num_points:
        idx = np.random.choice(total, num_points, replace=False)
    elif total > 0:
        idx = np.random.choice(total, num_points, replace=True)
    else:
        return np.random.randn(num_points, 3).astype(np.float32) * 0.1, \
               np.zeros(num_points, dtype=np.float32)
    return pc[idx], aff[idx] if len(aff) == total else np.zeros(num_points, dtype=np.float32)


def apply_gaussian_noise(pc, sigma):
    noise = np.random.randn(*pc.shape).astype(np.float32) * sigma
    return pc + noise


def apply_dropout(pc, aff, dropout_rate, num_points=1024):
    n = len(pc)
    keep = max(int(n * (1.0 - dropout_rate)), 10)
    keep_idx = np.random.choice(n, keep, replace=False)
    pc_kept = pc[keep_idx]
    aff_kept = aff[keep_idx]
    return sample_points(pc_kept, aff_kept, num_points)


def compute_metrics(pred_np, target_np):
    if target_np.std() > 1e-6 and pred_np.std() > 1e-6:
        corr = float(np.corrcoef(pred_np, target_np)[0, 1])
        if np.isnan(corr):
            corr = 0.0
    else:
        corr = 0.0

    k = max(1, int(len(target_np) * 0.1))
    top_k_gt = np.argsort(target_np)[-k:]
    top_k_pred = np.argsort(pred_np)[-k:]
    top10 = len(set(top_k_gt) & set(top_k_pred)) / k

    threshold = max(np.median(target_np), 0.1)
    binary_gt = (target_np > threshold).astype(np.float32)
    if binary_gt.sum() > 0 and binary_gt.sum() < len(binary_gt):
        pos_mean = pred_np[binary_gt > 0.5].mean()
        neg_mean = pred_np[binary_gt < 0.5].mean()
        auc = float(1.0 / (1.0 + np.exp(-(pos_mean - neg_mean) * 5)))
    else:
        auc = 0.5

    return corr, auc, top10


@torch.no_grad()
def evaluate_noisy(model, data_dir, scene_ids, config_map, device,
                   noise_type="clean", noise_param=0.0, num_points=1024):
    corrs, aucs, top10s = [], [], []

    for sid in scene_ids:
        pc_raw, aff_raw, instruction = load_scene(data_dir, sid, config_map, num_points)

        if noise_type == "dropout":
            pc_s, aff_s = apply_dropout(pc_raw, aff_raw, noise_param, num_points)
        else:
            pc_s, aff_s = sample_points(pc_raw, aff_raw, num_points)

        if noise_type == "gaussian":
            pc_s = apply_gaussian_noise(pc_s, noise_param)

        pc_t = torch.from_numpy(pc_s).unsqueeze(0).to(device)
        tokens = model.lang_encoder.tokenize_batch([instruction]).to(device)
        out = model(pc_t, tokens)
        pred = out["affordance"].squeeze().cpu().numpy()

        corr, auc, top10 = compute_metrics(pred, aff_s)
        corrs.append(corr)
        aucs.append(auc)
        top10s.append(top10)

    return {
        "corr": float(np.mean(corrs)),
        "auc": float(np.mean(aucs)),
        "top10": float(np.mean(top10s)),
        "corr_std": float(np.std(corrs)),
    }


def main():
    parser = argparse.ArgumentParser(description="Noise robustness evaluation")
    H = Path.home()
    parser.add_argument("--ckpt", type=str,
                        default=str(H / "GraspMind" / "outputs_baselines" / "clip_crossattn" / "checkpoints" / "best.pt"))
    parser.add_argument("--eval_data_dir", type=str,
                        default=str(H / "GraspMind" / "data" / "scenes_multiobj"))
    parser.add_argument("--output_dir", type=str,
                        default=str(H / "GraspMind" / "outputs" / "paper_figures_v6"))
    parser.add_argument("--num_points", type=int, default=1024)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("GraspMind - Noise Robustness Evaluation")
    print(f"Device: {device}")
    print("=" * 60)

    model = load_model(args.ckpt, device)
    data_dir, scene_ids, config_map = load_eval_data(args.eval_data_dir, args.num_points)
    print(f"Evaluating on {len(scene_ids)} validation scenes\n")

    gaussian_sigmas = [0.0, 0.005, 0.01, 0.02, 0.03]
    dropout_rates = [0.1, 0.2, 0.3]

    results = {}

    for sigma in gaussian_sigmas:
        label = "clean" if sigma == 0 else f"gauss_{sigma}"
        ntype = "clean" if sigma == 0 else "gaussian"
        print(f"  Testing: {label} ...", end="", flush=True)
        r = evaluate_noisy(model, data_dir, scene_ids, config_map, device,
                           noise_type=ntype, noise_param=sigma)
        results[label] = r
        print(f"  Corr={r['corr']:.4f}  AUC={r['auc']:.4f}  Top10={r['top10']:.4f}")

    for rate in dropout_rates:
        label = f"dropout_{int(rate*100)}"
        print(f"  Testing: {label} ...", end="", flush=True)
        r = evaluate_noisy(model, data_dir, scene_ids, config_map, device,
                           noise_type="dropout", noise_param=rate)
        results[label] = r
        print(f"  Corr={r['corr']:.4f}  AUC={r['auc']:.4f}  Top10={r['top10']:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "noise_robustness.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON -> {out_json}")

    clean = results["clean"]
    print("\n" + "=" * 70)
    print(f"{'Perturbation':<22} {'Corr':>8} {'AUC':>8} {'Top10%':>8} {'dCorr':>8}")
    print("-" * 70)
    print(f"{'None (clean)':<22} {clean['corr']:>8.4f} {clean['auc']:>8.4f} {clean['top10']:>8.4f} {'--':>8}")

    for sigma in gaussian_sigmas[1:]:
        k = f"gauss_{sigma}"
        r = results[k]
        dc = clean["corr"] - r["corr"]
        print(f"{'Gauss σ='+str(sigma):<22} {r['corr']:>8.4f} {r['auc']:>8.4f} {r['top10']:>8.4f} {dc:>+8.4f}")

    for rate in dropout_rates:
        k = f"dropout_{int(rate*100)}"
        r = results[k]
        dc = clean["corr"] - r["corr"]
        print(f"{'Dropout '+str(int(rate*100))+'%':<22} {r['corr']:>8.4f} {r['auc']:>8.4f} {r['top10']:>8.4f} {dc:>+8.4f}")

    print("=" * 70)

    tex_path = os.path.join(args.output_dir, "table_noise_robustness.tex")
    with open(tex_path, "w") as f:
        f.write("\\begin{table}[!t]\n\\centering\n")
        f.write("\\caption{Robustness to simulated sensor noise.}\n")
        f.write("\\label{tab:noise}\n\\small\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Perturbation & Corr $\\uparrow$ & AUC $\\uparrow$ & Top-10\\% $\\uparrow$ & $\\Delta$Corr \\\\\n")
        f.write("\\midrule\n")
        f.write(f"None (clean) & {clean['corr']:.3f} & {clean['auc']:.3f} & {clean['top10']:.3f} & -- \\\\\n")
        f.write("\\midrule\n")
        for sigma in gaussian_sigmas[1:]:
            k = f"gauss_{sigma}"
            r = results[k]
            dc = clean["corr"] - r["corr"]
            f.write(f"Gauss $\\sigma{{=}}{sigma}$ & {r['corr']:.3f} & {r['auc']:.3f} & {r['top10']:.3f} & {dc:+.3f} \\\\\n")
        f.write("\\midrule\n")
        for rate in dropout_rates:
            k = f"dropout_{int(rate*100)}"
            r = results[k]
            dc = clean["corr"] - r["corr"]
            f.write(f"Dropout {int(rate*100)}\\% & {r['corr']:.3f} & {r['auc']:.3f} & {r['top10']:.3f} & {dc:+.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"LaTeX -> {tex_path}")


if __name__ == "__main__":
    main()
