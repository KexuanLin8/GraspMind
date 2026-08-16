#!/usr/bin/env python3
"""
Revision experiments for GraspMind v2.

This script produces reviewer-facing evidence without overwriting training runs:
  1. Runtime / response-time benchmark.
  2. Contextual robustness under sensor, clutter, and language shifts.
  3. Textual limitation probes (negation, coreference, compositional spatial text).

Outputs are saved under:
  outputs_v2_revision/revision_experiments/
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.evaluate_v2 import load_one
from scripts.train_v2 import compute_metrics


def load_index(data_dir: Path):
    with open(data_dir / "dataset_index.json") as f:
        index = json.load(f)
    with open(data_dir / "iasc_configs.json") as f:
        configs = json.load(f)
    config_map = {c["scene_id"]: c for c in configs}
    total = index["total_scenes"]
    val_start = int(total * 0.85)
    return index, configs, config_map, list(range(val_start, total))


def deterministic_choice(n: int, k: int, seed: int, replace: bool = None):
    rng = np.random.default_rng(seed)
    if replace is None:
        replace = n < k
    return rng.choice(n, k, replace=replace)


def load_scene(data_dir: Path, scene_id: int, num_points: int, seed: int):
    pc_path = data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
    aff_path = data_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"
    lbl_path = data_dir / "annotations" / f"{scene_id:06d}_object_labels.npy"
    if not pc_path.exists() or not aff_path.exists():
        raise FileNotFoundError(f"Missing scene files for scene {scene_id}")

    pc = np.load(pc_path).astype(np.float32)
    aff = np.load(aff_path).astype(np.float32)
    labels = np.load(lbl_path).astype(np.int32) if lbl_path.exists() else np.zeros(len(pc), dtype=np.int32)

    if pc.shape[1] >= 6:
        xyz, rgb = pc[:, :3], pc[:, 3:6]
    else:
        xyz = pc[:, :3]
        rgb = np.full((len(xyz), 3), 0.5, dtype=np.float32)

    valid = np.isfinite(xyz).all(axis=-1)
    valid &= np.linalg.norm(xyz, axis=-1) > 0.001
    if valid.sum() < 10:
        valid = np.ones(len(xyz), dtype=bool)

    xyz, rgb = xyz[valid], rgb[valid]
    aff = aff[valid] if len(aff) == len(valid) else np.zeros(len(xyz), dtype=np.float32)
    labels = labels[valid] if len(labels) == len(valid) else np.zeros(len(xyz), dtype=np.int32)

    idx = deterministic_choice(len(xyz), num_points, seed)
    return xyz[idx], rgb[idx], aff[idx], labels[idx]


def apply_condition(xyz, rgb, aff, labels, cfg, condition: str, seed: int):
    rng = np.random.default_rng(seed)
    xyz = xyz.copy()
    rgb = rgb.copy()
    aff = aff.copy()
    labels = labels.copy()

    if condition == "clean":
        return xyz, rgb, aff
    if condition == "gaussian_005":
        xyz += rng.normal(0, 0.005, xyz.shape).astype(np.float32)
    elif condition == "gaussian_010":
        xyz += rng.normal(0, 0.010, xyz.shape).astype(np.float32)
    elif condition == "dropout_20":
        keep = rng.random(len(xyz)) > 0.20
        if keep.sum() < 10:
            keep[:] = True
        ids = np.where(keep)[0]
        resample = rng.choice(ids, len(xyz), replace=len(ids) < len(xyz))
        xyz, rgb, aff = xyz[resample], rgb[resample], aff[resample]
    elif condition == "rgb_jitter":
        rgb = np.clip(rgb + rng.normal(0, 0.08, rgb.shape).astype(np.float32), 0.0, 1.0)
    elif condition == "partial_occlusion":
        target_idx = int(cfg.get("target_idx", 0)) + 1
        target_mask = labels == target_idx
        if target_mask.sum() > 20:
            target_ids = np.where(target_mask)[0]
            drop = rng.choice(target_ids, max(1, int(0.35 * len(target_ids))), replace=False)
            keep = np.ones(len(xyz), dtype=bool)
            keep[drop] = False
            ids = np.where(keep)[0]
            resample = rng.choice(ids, len(xyz), replace=len(ids) < len(xyz))
            xyz, rgb, aff = xyz[resample], rgb[resample], aff[resample]
    elif condition.startswith("clutter_"):
        max_objects = int(condition.split("_")[1])
        keep_labels = np.arange(1, max_objects + 1)
        keep = np.isin(labels, keep_labels)
        if keep.sum() > 20:
            ids = np.where(keep)[0]
            resample = rng.choice(ids, len(xyz), replace=len(ids) < len(xyz))
            xyz, rgb, aff = xyz[resample], rgb[resample], aff[resample]
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return xyz, rgb, aff


def rewrite_instruction(instruction: str, cfg: Dict, mode: str):
    inst = instruction
    obj = cfg.get("target_object", "object").replace("_", " ")
    if mode == "original":
        return inst
    if mode == "paraphrase":
        return inst.replace("Pick up", "Grab").replace("pick up", "grab").replace("Carefully", "Gently")
    if mode == "negation_probe":
        return f"Do not pick the {obj}; pick the correct target instead."
    if mode == "coreference_probe":
        return "Pick it up from the table."
    if mode == "long_spatial_probe":
        return f"Pick the {obj} that is not near the distractor and is closer to the center of the scene."
    raise ValueError(mode)


@torch.no_grad()
def predict_affordance(model, xyz, rgb, instruction, device, use_rgb=True):
    xyz_t = torch.from_numpy(xyz).float().unsqueeze(0).to(device)
    rgb_t = torch.from_numpy(rgb).float().unsqueeze(0).to(device) if use_rgb else None
    tokens = model.lang_encoder.tokenize_batch([instruction]).to(device)
    out = model(xyz_t, tokens, rgb_t)
    return out["affordance"].detach().cpu()[0]


def evaluate_conditions(model, saved, data_dir, val_ids, config_map, device, args):
    use_rgb = not saved.get("no_rgb", False)
    scene_ids = val_ids[: args.max_scenes]
    conditions = [
        "clean", "gaussian_005", "gaussian_010", "dropout_20",
        "rgb_jitter", "partial_occlusion", "clutter_3", "clutter_6",
    ]
    results = {}
    for cond in conditions:
        agg = defaultdict(list)
        per_type = defaultdict(lambda: defaultdict(list))
        for sid in scene_ids:
            cfg = config_map[sid]
            xyz, rgb, aff, labels = load_scene(data_dir, sid, args.num_points, args.seed + sid)
            xyz, rgb, aff = apply_condition(xyz, rgb, aff, labels, cfg, cond, args.seed + sid * 17)
            pred = predict_affordance(model, xyz, rgb, cfg.get("instruction", "Pick up the object."), device, use_rgb)
            m = compute_metrics(pred.unsqueeze(0), torch.from_numpy(aff).float().unsqueeze(0))
            for k, v in m.items():
                agg[k].append(v)
                per_type[cfg.get("instruction_type", "object_level")][k].append(v)
        results[cond] = {k: float(np.mean(v)) for k, v in agg.items()}
        results[cond]["per_granularity"] = {
            t: {k: float(np.mean(v)) for k, v in vals.items()}
            for t, vals in per_type.items()
        }
        print(f"  condition={cond:<18} corr={results[cond]['corr']:.4f} top10={results[cond]['top10_prec']:.4f}")
    return results


def evaluate_text_probes(model, saved, data_dir, val_ids, config_map, device, args):
    use_rgb = not saved.get("no_rgb", False)
    scene_ids = val_ids[: args.max_scenes]
    modes = ["original", "paraphrase", "negation_probe", "coreference_probe", "long_spatial_probe"]
    results = {}
    examples = []
    for mode in modes:
        agg = defaultdict(list)
        for sid in scene_ids:
            cfg = config_map[sid]
            xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed + sid)
            inst = rewrite_instruction(cfg.get("instruction", "Pick up the object."), cfg, mode)
            pred = predict_affordance(model, xyz, rgb, inst, device, use_rgb)
            m = compute_metrics(pred.unsqueeze(0), torch.from_numpy(aff).float().unsqueeze(0))
            for k, v in m.items():
                agg[k].append(v)
            if len(examples) < 12:
                examples.append({
                    "scene_id": sid,
                    "mode": mode,
                    "original": cfg.get("instruction", ""),
                    "rewritten": inst,
                    "instruction_type": cfg.get("instruction_type", ""),
                })
        results[mode] = {k: float(np.mean(v)) for k, v in agg.items()}
        print(f"  text={mode:<20} corr={results[mode]['corr']:.4f} top10={results[mode]['top10_prec']:.4f}")
    return results, examples


def benchmark_runtime(model, saved, data_dir, val_ids, config_map, device, args):
    use_rgb = not saved.get("no_rgb", False)
    scene_ids = val_ids[: min(args.max_scenes, 100)]
    warmup = min(10, len(scene_ids))
    times = []
    token_times = []
    forward_times = []
    select_times = []

    for i, sid in enumerate(scene_ids):
        cfg = config_map[sid]
        xyz, rgb, _, _ = load_scene(data_dir, sid, args.num_points, args.seed + sid)
        xyz_t = torch.from_numpy(xyz).float().unsqueeze(0).to(device)
        rgb_t = torch.from_numpy(rgb).float().unsqueeze(0).to(device) if use_rgb else None
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        tokens = model.lang_encoder.tokenize_batch([cfg.get("instruction", "Pick up the object.")]).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(xyz_t, tokens, rgb_t)
        if device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        score = out["affordance"][0] * out.get("grasp_score", out["affordance"])[0]
        _ = torch.topk(score, k=min(10, score.numel()))
        if device == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        if i >= warmup:
            token_times.append((t1 - t0) * 1000)
            forward_times.append((t2 - t1) * 1000)
            select_times.append((t3 - t2) * 1000)
            times.append((t3 - t0) * 1000)

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params_m": n_params / 1e6,
        "tokenize_ms": float(np.mean(token_times)),
        "forward_ms": float(np.mean(forward_times)),
        "candidate_ms": float(np.mean(select_times)),
        "total_decision_ms": float(np.mean(times)),
        "total_std_ms": float(np.std(times)),
        "fps": float(1000.0 / max(np.mean(times), 1e-6)),
    }


def write_tables(out_dir: Path, runtime: Dict, conditions: Dict, text_results: Dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "revision_results.json", "w") as f:
        json.dump({
            "runtime": runtime,
            "contextual_robustness": conditions,
            "textual_limitations": text_results,
        }, f, indent=2)

    with open(out_dir / "table_runtime.tex", "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Response time of GraspMind v2 decision making.}\n")
        f.write("\\label{tab:runtime_v2}\n")
        f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        f.write("Model & Params (M) & Tokenize (ms) & Forward (ms) & Select (ms) & Total (ms) \\\\\n\\midrule\n")
        f.write(
            f"LCAFv2 & {runtime['params_m']:.1f} & {runtime['tokenize_ms']:.1f} & "
            f"{runtime['forward_ms']:.1f} & {runtime['candidate_ms']:.1f} & "
            f"{runtime['total_decision_ms']:.1f}$\\pm${runtime['total_std_ms']:.1f} \\\\\n"
        )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    clean = conditions.get("clean", {})
    with open(out_dir / "table_contextual_robustness.tex", "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Robustness under contextual shifts.}\n")
        f.write("\\label{tab:context_v2}\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Condition & Corr & AUC & Top-10\\% & $\\Delta$Corr \\\\\n\\midrule\n")
        for name, r in conditions.items():
            dc = r.get("corr", 0.0) - clean.get("corr", 0.0)
            label = name.replace("_", " ")
            f.write(f"{label} & {r.get('corr', 0):.3f} & {r.get('auc', 0):.3f} & "
                    f"{r.get('top10_prec', 0):.3f} & {dc:+.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(out_dir / "table_textual_limitations.tex", "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Textual robustness and limitation probes.}\n")
        f.write("\\label{tab:text_limits_v2}\n")
        f.write("\\begin{tabular}{lccc}\n\\toprule\n")
        f.write("Text condition & Corr & AUC & Top-10\\% \\\\\n\\midrule\n")
        for name, r in text_results.items():
            f.write(f"{name.replace('_', ' ')} & {r.get('corr', 0):.3f} & "
                    f"{r.get('auc', 0):.3f} & {r.get('top10_prec', 0):.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default=str(project_root / "data" / "scenes_v2"))
    parser.add_argument("--output_dir", default=str(project_root / "outputs" / "revision_experiments"))
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--max_scenes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_runtime", action="store_true")
    parser.add_argument("--skip_context", action="store_true")
    parser.add_argument("--skip_text", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    _, _, config_map, val_ids = load_index(data_dir)

    print("=" * 70)
    print("  GraspMind v2 Revision Experiments")
    print(f"  Device: {device}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Val scenes: {min(args.max_scenes, len(val_ids))}")
    print("=" * 70)

    model, saved = load_one(args.checkpoint, device)

    runtime = {} if args.skip_runtime else benchmark_runtime(model, saved, data_dir, val_ids, config_map, device, args)
    if runtime:
        print(f"  runtime total={runtime['total_decision_ms']:.1f} ms")

    conditions = {} if args.skip_context else evaluate_conditions(model, saved, data_dir, val_ids, config_map, device, args)
    text_results, examples = ({}, []) if args.skip_text else evaluate_text_probes(model, saved, data_dir, val_ids, config_map, device, args)

    out_dir = Path(args.output_dir)
    write_tables(out_dir, runtime, conditions, text_results)
    with open(out_dir / "text_probe_examples.json", "w") as f:
        json.dump(examples, f, indent=2)
    print(f"\nSaved revision experiment outputs to: {out_dir}")


if __name__ == "__main__":
    main()
