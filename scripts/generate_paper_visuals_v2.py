#!/usr/bin/env python3
"""
Generate paper-ready qualitative and diagnostic visuals for GraspMind v2.

The script uses the final v2 checkpoints and held-out validation scenes. It does
not invent results: missing checkpoints are skipped with a warning.

Outputs:
  fig_qualitative_main_v2.{pdf,png}
  fig_qualitative_ablation_v2.{pdf,png}
  fig_cross_attention_v2.{pdf,png}
  fig_failure_cases_v2.{pdf,png}
  fig_iasc_ablation_per_granularity_v2.{pdf,png}       (if w/o IASC exists)
  table_iasc_ablation_v2.tex                           (if w/o IASC exists)
  paper_visuals_summary.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.evaluate_v2 import load_one
from scripts.train_v2 import compute_metrics


GRANULARITIES = [
    "object_level", "attribute_level", "spatial_level",
    "part_level", "functional_level", "mixed",
]

ATTENTION_STOPWORDS = {
    "pick", "up", "get", "grasp", "take", "carefully",
    "the", "a", "an", "something", "you", "can", "with",
    "by", "its", "on", "to", "of", "in", "from",
    ".", ",", ";", ":", "!", "?",
}


def is_excluded_instruction(text: str) -> bool:
    text = text.lower().strip()
    return "pick up something you can eat" in text


def load_index(data_dir: Path):
    with open(data_dir / "dataset_index.json") as f:
        index = json.load(f)
    with open(data_dir / "iasc_configs.json") as f:
        configs = json.load(f)
    total = index["total_scenes"]
    val_start = int(total * 0.85)
    val_ids = list(range(val_start, total))
    return index, configs, {c["scene_id"]: c for c in configs}, val_ids


def load_scene(data_dir: Path, scene_id: int, num_points: int, seed: int):
    pc = np.load(data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy").astype(np.float32)
    aff = np.load(data_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy").astype(np.float32)
    lbl_path = data_dir / "annotations" / f"{scene_id:06d}_object_labels.npy"
    labels = np.load(lbl_path).astype(np.int32) if lbl_path.exists() else np.zeros(len(pc), dtype=np.int32)

    xyz = pc[:, :3]
    rgb = pc[:, 3:6] if pc.shape[1] >= 6 else np.full((len(xyz), 3), 0.5, dtype=np.float32)
    valid = np.isfinite(xyz).all(axis=-1)
    valid &= np.linalg.norm(xyz, axis=-1) > 0.001
    if valid.sum() < 10:
        valid = np.ones(len(xyz), dtype=bool)
    xyz, rgb = xyz[valid], rgb[valid]
    aff = aff[valid] if len(aff) == len(valid) else np.zeros(len(xyz), dtype=np.float32)
    labels = labels[valid] if len(labels) == len(valid) else np.zeros(len(xyz), dtype=np.int32)

    rng = np.random.default_rng(seed + scene_id)
    idx = rng.choice(len(xyz), num_points, replace=len(xyz) < num_points)
    return xyz[idx], rgb[idx], aff[idx], labels[idx]


def ckpt_path(output_dir: Path, run_name: str) -> Path:
    return output_dir / "checkpoints_v2" / run_name / "best.pt"


def maybe_load(run_name: str, output_dir: Path, device: str):
    path = ckpt_path(output_dir, run_name)
    if not path.exists():
        print(f"  [WARN] missing checkpoint for {run_name}: {path}")
        return None, None
    model, saved = load_one(str(path), device)
    model.eval()
    return model, saved


@torch.no_grad()
def predict(model, saved: Dict, xyz, rgb, instruction: str, device: str, return_attn: bool = False):
    use_rgb = not saved.get("no_rgb", False)
    xyz_t = torch.from_numpy(xyz).float().unsqueeze(0).to(device)
    rgb_t = torch.from_numpy(rgb).float().unsqueeze(0).to(device) if use_rgb else None
    tokens = model.lang_encoder.tokenize_batch([instruction]).to(device)
    try:
        out = model(xyz_t, tokens, rgb_t, return_attn=return_attn)
    except TypeError:
        out = model(xyz_t, tokens, rgb_t)
    return out


def clean_tokens(model, token_ids: torch.Tensor) -> List[str]:
    enc = model.lang_encoder
    ids = token_ids.detach().cpu().tolist()
    if hasattr(enc, "clip_tokenizer") and getattr(enc, "_clip_available", False):
        toks = enc.clip_tokenizer.convert_ids_to_tokens(ids)
        out = []
        for t in toks:
            if t in ["<|startoftext|>", "<|endoftext|>", "<pad>"]:
                continue
            if t == enc.clip_tokenizer.pad_token:
                continue
            t = t.replace("</w>", "").replace("Ġ", "").strip()
            if t:
                out.append(t)
        return out
    return [str(i) for i in ids if i != 0]


def semantic_attention_words(words: List[str], weights: np.ndarray, top_k: int = 6):
    merged = defaultdict(float)
    for w, val in zip(words, weights):
        ww = w.lower().strip()
        if not ww or ww in ATTENTION_STOPWORDS:
            continue
        if all(ch in ".,;:!?" for ch in ww):
            continue
        merged[ww] += float(val)
    if not merged:
        merged = defaultdict(float)
        for w, val in zip(words, weights):
            ww = w.lower().strip()
            if ww:
                merged[ww] += float(val)
    items = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    total = sum(v for _, v in items)
    if total > 1e-8:
        items = [(k, v / total) for k, v in items]
    return items


def object_summary(cfg: Dict, max_items: int = 5) -> str:
    objs = cfg.get("objects", [])
    target_idx = int(cfg.get("target_idx", 0))
    chunks = []
    for i, obj in enumerate(objs[:max_items]):
        info = cfg.get("target_info", {}) if i == target_idx else {}
        if not info:
            # The full object metadata is not always stored for distractors.
            label = obj.replace("_", " ")
        else:
            color = info.get("color", "")
            cat = info.get("category", obj).replace("_", " ")
            label = f"{color} {cat}".strip()
        prefix = "T:" if i == target_idx else "D:"
        chunks.append(prefix + label)
    return "; ".join(chunks)


def plot_point_aff(ax, xyz, values, title: str, cmap="viridis", vmin=0.0, vmax=1.0):
    sc = ax.scatter(
        xyz[:, 0], xyz[:, 1], c=values, s=5, cmap=cmap,
        vmin=vmin, vmax=vmax, linewidths=0, alpha=0.95,
    )
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    return sc


def select_representative_scenes(
    config_map: Dict,
    val_ids: List[int],
    max_rows: int,
    seed: int,
    exclude_eat: bool = True,
    preferred: Optional[List[str]] = None,
):
    by_g = defaultdict(list)
    for sid in val_ids:
        cfg = config_map.get(sid)
        if cfg:
            if exclude_eat and is_excluded_instruction(cfg.get("instruction", "")):
                continue
            by_g[cfg.get("instruction_type", "object_level")].append(sid)
    rng = np.random.default_rng(seed)
    if preferred is None:
        preferred = ["attribute_level", "spatial_level", "functional_level", "part_level", "mixed"]
    chosen = []
    for g in preferred:
        ids = by_g.get(g, [])
        if ids:
            chosen.append(int(rng.choice(ids)))
        if len(chosen) >= max_rows:
            break
    if len(chosen) < max_rows:
        rest = []
        for sid in val_ids:
            cfg = config_map.get(sid)
            if sid in chosen or not cfg:
                continue
            if exclude_eat and is_excluded_instruction(cfg.get("instruction", "")):
                continue
            rest.append(sid)
        chosen.extend([int(x) for x in rng.choice(rest, max_rows - len(chosen), replace=False)])
    return chosen[:max_rows]


def savefig(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {stem}.pdf/.png")


def qualitative_main(args, out_dir, models, data_dir, config_map, val_ids, device):
    rows = select_representative_scenes(config_map, val_ids, args.qual_rows, args.seed)
    columns = [
        ("GT", None),
        ("GraspMind", "graspmind_final"),
        ("AnyGrasp+Lang", "anygrasp_lang"),
        ("CLIP-Fusion", "clip_fusion"),
    ]
    columns = [(n, r) for n, r in columns if r is None or r in models]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.35 * len(columns), 2.15 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    if len(columns) == 1:
        axes = np.expand_dims(axes, 1)
    for i, sid in enumerate(rows):
        cfg = config_map[sid]
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        for j, (name, run) in enumerate(columns):
            ax = axes[i, j]
            if run is None:
                vals = aff
            else:
                model, saved = models[run]
                vals = predict(model, saved, xyz, rgb, cfg["instruction"], device)["affordance"][0].detach().cpu().numpy()
            title = name if i == 0 else ""
            plot_point_aff(ax, xyz, vals, title)
            if j == 0:
                ax.set_ylabel(cfg.get("instruction_type", "").replace("_level", "").replace("_", " ") + "\n" +
                              cfg.get("instruction", "")[:42], fontsize=7)
    fig.suptitle("Qualitative Affordance Grounding Across Instruction Types", fontsize=11)
    savefig(fig, out_dir, "fig_qualitative_main_v2")
    return rows


def qualitative_ablation(args, out_dir, models, data_dir, config_map, val_ids, device):
    rows = select_representative_scenes(config_map, val_ids, args.qual_rows, args.seed + 9)
    columns = [
        ("GT", None),
        ("GraspMind", "graspmind_final"),
        ("+ refinement", "graspmind_with_refinement"),
        ("w/o RGB", "graspmind_no_rgb"),
        ("w/o InfoNCE", "graspmind_no_infonce"),
        ("w/o grasp", "graspmind_no_grasp"),
        ("w/o IASC", "graspmind_no_iasc"),
    ]
    columns = [(n, r) for n, r in columns if r is None or r in models]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.15 * len(columns), 2.1 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    if len(columns) == 1:
        axes = np.expand_dims(axes, 1)
    for i, sid in enumerate(rows):
        cfg = config_map[sid]
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        for j, (name, run) in enumerate(columns):
            ax = axes[i, j]
            if run is None:
                vals = aff
            else:
                model, saved = models[run]
                vals = predict(model, saved, xyz, rgb, cfg["instruction"], device)["affordance"][0].detach().cpu().numpy()
            plot_point_aff(ax, xyz, vals, name if i == 0 else "")
            if j == 0:
                ax.set_ylabel(cfg.get("instruction_type", "").replace("_level", "").replace("_", " ") + "\n" +
                              cfg.get("instruction", "")[:42], fontsize=7)
    fig.suptitle("Qualitative Component Analysis", fontsize=11)
    savefig(fig, out_dir, "fig_qualitative_ablation_v2")
    return rows


def attention_visual(args, out_dir, models, data_dir, config_map, val_ids, device):
    if "graspmind_final" not in models:
        print("  [SKIP] attention: missing graspmind_final")
        return []
    model, saved = models["graspmind_final"]
    rows = select_representative_scenes(
        config_map, val_ids, 4, args.seed + 21,
        preferred=["attribute_level", "spatial_level", "functional_level", "part_level"],
    )
    fig, axes = plt.subplots(1, len(rows), figsize=(3.0 * len(rows), 2.45))
    if len(rows) == 1:
        axes = np.array([axes])
    for i, sid in enumerate(rows):
        cfg = config_map[sid]
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        out = predict(model, saved, xyz, rgb, cfg["instruction"], device, return_attn=True)
        pred = out["affordance"][0].detach().cpu().numpy()
        attn = out.get("attn_weights")
        tokens = model.lang_encoder.tokenize_batch([cfg["instruction"]]).to(device)
        words = clean_tokens(model, tokens[0])
        if attn is None or not words:
            axes[i].text(0.5, 0.5, "attention unavailable", ha="center", va="center")
            axes[i].axis("off")
            continue
        attn_np = attn[0].detach().cpu().numpy()
        L = min(attn_np.shape[1], len(words))
        top_mask = pred >= np.percentile(pred, 90)
        raw_weights = attn_np[top_mask, :L].mean(axis=0) if top_mask.any() else attn_np[:, :L].mean(axis=0)
        items = semantic_attention_words(words[:L], raw_weights, top_k=5)
        labels = [k for k, _ in items]
        weights = np.array([v for _, v in items], dtype=np.float32)
        colors = plt.cm.magma(weights / max(float(weights.max()), 1e-8))
        axes[i].bar(np.arange(len(items)), weights, color=colors)
        axes[i].set_xticks(np.arange(len(items)))
        axes[i].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes[i].set_ylim(0, max(1.0, float(weights.max()) + 0.08))
        if i == 0:
            axes[i].set_ylabel("Normalized semantic attention", fontsize=9)
        axes[i].set_title(cfg["instruction"][:42], fontsize=9)
        axes[i].grid(axis="y", alpha=0.25)
    fig.suptitle("Semantic Token Attention over High-Affordance Points", fontsize=11)
    savefig(fig, out_dir, "fig_cross_attention_v2")
    return rows


def failure_cases(args, out_dir, models, data_dir, config_map, val_ids, device):
    if "graspmind_final" not in models:
        return []
    model, saved = models["graspmind_final"]
    scored_by_type = defaultdict(list)
    for sid in val_ids[: args.failure_scan_scenes]:
        cfg = config_map[sid]
        if is_excluded_instruction(cfg.get("instruction", "")):
            continue
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        pred = predict(model, saved, xyz, rgb, cfg["instruction"], device)["affordance"][0].detach().cpu()
        m = compute_metrics(pred.unsqueeze(0), torch.from_numpy(aff).float().unsqueeze(0))
        scored_by_type[cfg.get("instruction_type", "object_level")].append((m["corr"], sid, m))
    rows = []
    for gran in ["part_level", "mixed", "spatial_level", "functional_level", "attribute_level", "object_level"]:
        candidates = scored_by_type.get(gran, [])
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0])
        rows.append(candidates[0])
        if len(rows) >= args.failure_rows:
            break
    if not rows:
        print("  [SKIP] failure cases: no eligible scenes found")
        return []
    fig, axes = plt.subplots(len(rows), 2, figsize=(5.6, 2.2 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    summary = []
    for i, (corr, sid, m) in enumerate(rows):
        cfg = config_map[sid]
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        pred = predict(model, saved, xyz, rgb, cfg["instruction"], device)["affordance"][0].detach().cpu().numpy()
        plot_point_aff(axes[i, 0], xyz, aff, "GT" if i == 0 else "")
        plot_point_aff(axes[i, 1], xyz, pred, "Prediction" if i == 0 else "")
        axes[i, 0].set_ylabel(
            f"{cfg.get('instruction_type','').replace('_level','')}\nCorr={corr:.2f}\n{cfg.get('instruction','')[:38]}",
            fontsize=7,
        )
        axes[i, 1].set_xlabel(object_summary(cfg), fontsize=6)
        summary.append({"scene_id": sid, "corr": corr, "metrics": m, "instruction": cfg.get("instruction", ""),
                        "instruction_type": cfg.get("instruction_type", ""),
                        "objects": cfg.get("objects", []),
                        "target_idx": cfg.get("target_idx", None)})
    fig.suptitle("Failure Case Diagnostics", fontsize=11)
    savefig(fig, out_dir, "fig_failure_cases_v2")
    return summary


@torch.no_grad()
def evaluate_per_gran_for_runs(args, models, data_dir, config_map, val_ids, device):
    runs = [r for r in ["graspmind_final", "graspmind_no_iasc"] if r in models]
    if len(runs) < 2:
        return None
    results = {r: defaultdict(list) for r in runs}
    for sid in val_ids[: args.iasc_eval_scenes]:
        cfg = config_map[sid]
        gran = cfg.get("instruction_type", "object_level")
        xyz, rgb, aff, _ = load_scene(data_dir, sid, args.num_points, args.seed)
        gt = torch.from_numpy(aff).float().unsqueeze(0)
        for run in runs:
            model, saved = models[run]
            pred = predict(model, saved, xyz, rgb, cfg["instruction"], device)["affordance"][0].detach().cpu()
            m = compute_metrics(pred.unsqueeze(0), gt)
            results[run][gran].append(m)
    agg = {}
    for run, per_g in results.items():
        agg[run] = {}
        for gran, rows in per_g.items():
            agg[run][gran] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return agg


def iasc_ablation_visual(args, out_dir, per_gran):
    if not per_gran:
        print("  [SKIP] IASC ablation visual: missing full or no-IASC model")
        return
    labels = [g.replace("_level", "").replace("_", " ") for g in GRANULARITIES]
    x = np.arange(len(GRANULARITIES))
    width = 0.36
    if "graspmind_final" not in per_gran or "graspmind_no_iasc" not in per_gran:
        print("  [SKIP] IASC ablation visual: missing GraspMind default or no-IASC model")
        return
    full = [per_gran["graspmind_final"].get(g, {}).get("corr", 0.0) for g in GRANULARITIES]
    noiasc = [per_gran["graspmind_no_iasc"].get(g, {}).get("corr", 0.0) for g in GRANULARITIES]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.bar(x - width / 2, full, width, label="GraspMind", color="#0072B2")
    ax.bar(x + width / 2, noiasc, width, label="w/o IASC", color="#D55E00")
    ax.set_ylabel("Corr")
    ax.set_ylim(0, max(1.0, max(full + noiasc) + 0.08))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend(frameon=False)
    ax.set_title("Effect of Instruction-Aware Scene Curriculum")
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, out_dir, "fig_iasc_ablation_per_granularity_v2")

    full_avg = float(np.mean(full))
    noiasc_avg = float(np.mean(noiasc))
    with open(out_dir / "table_iasc_ablation_v2.tex", "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{IASC ablation evaluated on the held-out test protocol.}\n")
        f.write("\\label{tab:iasc_ablation_v2}\n")
        f.write("\\begin{tabular}{lccc}\n\\toprule\n")
        f.write("Method & Avg Corr & Attribute Corr & Mixed Corr \\\\\n\\midrule\n")
        f.write(f"GraspMind & {full_avg:.3f} & {full[1]:.3f} & {full[5]:.3f} \\\\\n")
        f.write(f"w/o IASC & {noiasc_avg:.3f} & {noiasc[1]:.3f} & {noiasc[5]:.3f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def load_eval_rows(output_dir: Path) -> List[Dict]:
    paths = [
        output_dir / "evaluation" / "evaluation_results.json",
        output_dir / "evaluation_with_iasc_ablation_nonconf" / "evaluation_results.json",
        output_dir / "evaluation_with_iasc_ablation_current" / "evaluation_results.json",
    ]
    rows = []
    seen = set()
    for path in paths:
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        for row in data:
            name = row.get("name", "")
            if name in seen:
                continue
            rows.append(row)
            seen.add(name)
    return rows


def main_metric_bars(args, out_dir: Path, output_dir: Path):
    rows = load_eval_rows(output_dir)
    if not rows:
        print("  [SKIP] main metric bars: missing evaluation_results.json")
        return []
    name_map = {
        "LCAFv2 w/o Refinement": "GraspMind",
        "LCAFv2 (Ours)": "+ refine",
        "LCAFv2 w/o RGB": "w/o RGB",
        "LCAFv2 w/o Grasp Loss": "w/o grasp",
        "LCAFv2 w/o InfoNCE": "w/o InfoNCE",
        "LCAFv2 w/o Consistency": "w/o consist.",
        "LCAFv2 w/o IASC": "w/o IASC",
    }
    preferred = [
        "LCAFv2 w/o Refinement", "LCAFv2 (Ours)", "LCAFv2 w/o RGB",
        "LCAFv2 w/o Grasp Loss", "LCAFv2 w/o InfoNCE", "LCAFv2 w/o Consistency",
        "LCAFv2 w/o IASC", "AnyGrasp+Lang", "CLIP-Fusion",
    ]
    row_map = {r.get("name", ""): r for r in rows}
    ordered = [row_map[n] for n in preferred if n in row_map]
    if not ordered:
        return []
    metrics = [
        ("corr", "Corr", True),
        ("auc", "AUC", True),
        ("top10_prec", "Top-10%", True),
        ("miou", "mIoU", True),
        ("grasp_trans_err", "Trans. err. (cm)", False),
    ]
    labels = [name_map.get(r.get("name", ""), r.get("name", "")) for r in ordered]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 3.2))
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    for ax, (key, title, higher) in zip(axes, metrics):
        vals = []
        for r in ordered:
            val = float(r.get("overall", {}).get(key, 0.0))
            if key == "grasp_trans_err":
                val *= 100.0
            vals.append(val)
        ax.bar(np.arange(len(vals)), vals, color=colors)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
        if key != "grasp_trans_err":
            ax.set_ylim(0, max(1.0, max(vals) + 0.08))
    fig.suptitle("Main Evaluation Metrics", fontsize=12)
    savefig(fig, out_dir, "fig_main_metric_bars_v2")
    return [r.get("name", "") for r in ordered]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(project_root / "data" / "scenes_v2"))
    p.add_argument("--output_dir", default=str(project_root / "outputs"))
    p.add_argument("--visual_dir", default=None)
    p.add_argument("--run_names", nargs="*", default=None,
                   help="Subset of checkpoint run names to load. Default loads all supported runs.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="Device used for model inference. Use cpu for low-memory/headless servers.")
    p.add_argument("--num_points", type=int, default=1024)
    p.add_argument("--qual_rows", type=int, default=5)
    p.add_argument("--failure_rows", type=int, default=4)
    p.add_argument("--failure_scan_scenes", type=int, default=600)
    p.add_argument("--iasc_eval_scenes", type=int, default=1200)
    p.add_argument("--skip_qualitative_main", action="store_true")
    p.add_argument("--skip_qualitative_ablation", action="store_true")
    p.add_argument("--skip_attention", action="store_true")
    p.add_argument("--skip_failure", action="store_true")
    p.add_argument("--skip_iasc_ablation", action="store_true")
    p.add_argument("--skip_metric_bars", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("  [WARN] CUDA requested but unavailable; falling back to CPU")
        device = "cpu"
    else:
        device = args.device
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    visual_dir = Path(args.visual_dir) if args.visual_dir else output_dir / "paper_visuals"
    _, _, config_map, val_ids = load_index(data_dir)

    default_run_names = [
        "graspmind_final", "graspmind_with_refinement", "graspmind_no_rgb",
        "graspmind_no_grasp", "graspmind_no_infonce", "graspmind_no_iasc",
        "anygrasp_lang", "clip_fusion",
    ]
    run_names = args.run_names if args.run_names else default_run_names
    print(f"  Device: {device}")
    print(f"  Loading runs: {run_names}")
    models = {}
    for run in run_names:
        model, saved = maybe_load(run, output_dir, device)
        if model is not None:
            models[run] = (model, saved)

    summary = {}
    if not args.skip_qualitative_main:
        summary["qualitative_main_scenes"] = qualitative_main(args, visual_dir, models, data_dir, config_map, val_ids, device)
    if not args.skip_qualitative_ablation:
        summary["qualitative_ablation_scenes"] = qualitative_ablation(args, visual_dir, models, data_dir, config_map, val_ids, device)
    if not args.skip_attention:
        summary["attention_scenes"] = attention_visual(args, visual_dir, models, data_dir, config_map, val_ids, device)
    if not args.skip_failure:
        summary["failure_cases"] = failure_cases(args, visual_dir, models, data_dir, config_map, val_ids, device)
    if not args.skip_iasc_ablation:
        per_gran = evaluate_per_gran_for_runs(args, models, data_dir, config_map, val_ids, device)
        summary["iasc_per_granularity"] = per_gran
        iasc_ablation_visual(args, visual_dir, per_gran)
    if not args.skip_metric_bars:
        summary["main_metric_bars"] = main_metric_bars(args, visual_dir, output_dir)

    visual_dir.mkdir(parents=True, exist_ok=True)
    with open(visual_dir / "paper_visuals_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll visuals saved to: {visual_dir}")


if __name__ == "__main__":
    main()
