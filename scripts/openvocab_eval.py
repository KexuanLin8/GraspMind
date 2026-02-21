#!/usr/bin/env python3
"""
GraspMind - Step 3: Open-Vocabulary Generalization Test

用同义词替换 / 复杂改写 / 未见表达方式的指令, 在不重新训练的前提下评估模型泛化能力.
对比: 原始指令 vs 改写指令 的 corr/auc/top10.

用法:
    cd ~/GraspMind && python3 scripts/openvocab_eval.py
"""

import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


# ============================================================
# Instruction Rewrite Rules
# ============================================================

REWRITE_RULES = {
    "object_level": {
        "synonyms": {
            "can": "tin container", "box": "rectangular package", "bottle": "plastic vessel",
            "fruit": "edible item", "pitcher": "pouring jug", "mug": "drinking cup",
            "bowl": "circular dish",
        },
        "templates": [
            lambda cat: f"Grab the {cat} from the table.",
            lambda cat: f"Could you pick up the {cat}, please?",
            lambda cat: f"Retrieve the {cat}.",
        ],
    },
    "attribute_level": {
        "color_map": {
            "red": "crimson", "blue": "navy", "yellow": "golden",
            "brown": "dark", "white": "pale", "orange": "amber",
        },
        "templates": [
            lambda color, cat: f"Grab the {color}-colored {cat}.",
            lambda color, cat: f"Pick up that {color} {cat} over there.",
            lambda color, cat: f"Get the {color} one — the {cat}.",
        ],
    },
    "spatial_level": {
        "spatial_map": {
            "left": "on the left-hand side",
            "right": "on the right-hand side",
        },
        "templates": [
            lambda cat, sp: f"Pick up the {cat} positioned {sp}.",
            lambda cat, sp: f"Grab the {cat} that is {sp} of the scene.",
            lambda cat, sp: f"Get the {cat} sitting {sp}.",
        ],
    },
    "functional_level": {
        "func_map": {
            "drink with": "that you can drink from",
            "eat": "that is edible",
            "store things in": "for storing items",
            "clean with": "used for cleaning",
            "pour with": "you can pour liquid with",
        },
        "templates": [
            lambda fn: f"Grab something {fn}.",
            lambda fn: f"Pick up an object {fn}.",
            lambda fn: f"Could you get something {fn}?",
        ],
    },
    "part_level": {
        "part_map": {
            "handle": "grip", "top": "upper part", "body": "main surface",
            "lid": "cover", "rim": "edge", "stem": "lower section",
        },
        "templates": [
            lambda cat, part: f"Grab the {cat} from its {part}.",
            lambda cat, part: f"Pick up the {cat}, gripping at the {part}.",
            lambda cat, part: f"Get the {cat}, holding onto the {part} area.",
        ],
    },
    "mixed": {
        "templates": [
            lambda inst: inst.replace("Carefully pick up", "Gently grab").replace("by its", "from its"),
            lambda inst: inst.replace("Carefully", "Slowly and carefully").replace("pick up", "retrieve"),
        ],
    },
}


def rewrite_instruction(original_inst, inst_type, cfg):
    """Generate rewritten variants of an instruction."""
    rewrites = []
    from data.scene_generator import YCB_OBJECT_INFO

    target_obj = cfg.get("target_object", "")
    info = YCB_OBJECT_INFO.get(target_obj, {})
    cat = info.get("category", "object")
    color = info.get("color", "")

    rules = REWRITE_RULES.get(inst_type, {})

    if inst_type == "object_level":
        syn_cat = rules.get("synonyms", {}).get(cat, cat)
        for tpl in rules.get("templates", []):
            rewrites.append(tpl(syn_cat))

    elif inst_type == "attribute_level":
        syn_color = rules.get("color_map", {}).get(color, color)
        for tpl in rules.get("templates", []):
            rewrites.append(tpl(syn_color, cat))

    elif inst_type == "spatial_level":
        sp = "left" if "left" in original_inst.lower() else "right"
        syn_sp = rules.get("spatial_map", {}).get(sp, sp)
        for tpl in rules.get("templates", []):
            rewrites.append(tpl(cat, syn_sp))

    elif inst_type == "functional_level":
        for orig_fn, syn_fn in rules.get("func_map", {}).items():
            if orig_fn in original_inst.lower() or True:
                for tpl in rules.get("templates", []):
                    rewrites.append(tpl(syn_fn))
                break

    elif inst_type == "part_level":
        for orig_part, syn_part in rules.get("part_map", {}).items():
            if orig_part in original_inst.lower():
                for tpl in rules.get("templates", []):
                    rewrites.append(tpl(cat, syn_part))
                break

    elif inst_type == "mixed":
        for tpl in rules.get("templates", []):
            rewrites.append(tpl(original_inst))

    if not rewrites:
        rewrites = [original_inst.replace("Pick up", "Grab").replace("pick up", "grab")]

    return rewrites


def compute_metrics(pred, gt):
    pred = np.clip(pred, 0, 1)
    gt = np.clip(gt, 0, 1)
    corr = float(np.corrcoef(pred, gt)[0, 1]) if pred.std() > 1e-6 and gt.std() > 1e-6 else 0.0
    if np.isnan(corr):
        corr = 0.0
    k = max(1, int(len(gt) * 0.1))
    top_idx = np.argsort(pred)[-k:]
    top10 = float(gt[top_idx].mean())
    try:
        gt_b = (gt > 0.1).astype(float)
        if gt_b.sum() > 0 and gt_b.sum() < len(gt_b):
            auc = float(roc_auc_score(gt_b, pred))
        else:
            auc = 0.5
    except Exception:
        auc = 0.5
    return {"corr": corr, "auc": auc, "top10": top10}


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


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--ckpt", default=str(H / "outputs_baselines" / "clip_crossattn" / "checkpoints" / "best.pt"))
    parser.add_argument("--data_dir", default=str(H / "data" / "scenes_multiobj"))
    parser.add_argument("--output_dir", default=str(H / "outputs" / "paper_figures_v6"))
    parser.add_argument("--max_scenes", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_style()

    print("=" * 65)
    print("  GraspMind - Open-Vocabulary Generalization Test")
    print("=" * 65)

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
    val_ids = list(range(val_start, min(total, val_start + args.max_scenes)))

    results_orig = defaultdict(list)
    results_rewrite = defaultdict(list)
    example_pairs = []

    print(f"  Evaluating {len(val_ids)} validation scenes...\n")

    for sid in val_ids:
        pc_path = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        aff_path = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"

        if not pc_path.exists() or not aff_path.exists():
            continue

        pc = np.load(str(pc_path)).astype(np.float32)
        aff_gt = np.load(str(aff_path)).astype(np.float32)

        n = 1024
        if len(pc) >= n:
            idx = np.random.choice(len(pc), n, replace=False)
        elif len(pc) > 0:
            idx = np.random.choice(len(pc), n, replace=True)
        else:
            continue
        pc_s, aff_s = pc[idx], aff_gt[idx]

        cfg = config_map.get(sid, {})
        inst = cfg.get("instruction", "")
        itype = cfg.get("instruction_type", "object_level")
        if not inst:
            continue

        xyz_t = torch.from_numpy(pc_s).unsqueeze(0).to(device)

        # Original instruction
        tokens_orig = model.lang_encoder.tokenize_batch([inst]).to(device)
        with torch.no_grad():
            pred_orig = model(xyz_t, tokens_orig)["affordance"].squeeze(0).cpu().numpy()
        m_orig = compute_metrics(pred_orig, aff_s)
        results_orig[itype].append(m_orig)

        # Rewritten instructions
        rewrites = rewrite_instruction(inst, itype, cfg)
        rewrite_metrics = []
        for rw in rewrites[:3]:
            tokens_rw = model.lang_encoder.tokenize_batch([rw]).to(device)
            with torch.no_grad():
                pred_rw = model(xyz_t, tokens_rw)["affordance"].squeeze(0).cpu().numpy()
            m_rw = compute_metrics(pred_rw, aff_s)
            rewrite_metrics.append(m_rw)

        avg_rw = {k: float(np.mean([m[k] for m in rewrite_metrics])) for k in ["corr", "auc", "top10"]}
        results_rewrite[itype].append(avg_rw)

        if len(example_pairs) < 8:
            example_pairs.append({
                "scene_id": sid, "original": inst, "rewrites": rewrites[:3],
                "type": itype, "orig_corr": m_orig["corr"], "rw_corr": avg_rw["corr"],
            })

    # Aggregate
    print("  Per-granularity results:")
    print(f"  {'Type':25s} | {'Orig Corr':>9s} | {'Rewrite Corr':>12s} | {'Drop':>6s}")
    print("  " + "-" * 60)

    all_types = sorted(set(list(results_orig.keys()) + list(results_rewrite.keys())))
    summary = {}
    for itype in all_types:
        if not results_orig[itype]:
            continue
        orig_corr = np.mean([m["corr"] for m in results_orig[itype]])
        orig_auc = np.mean([m["auc"] for m in results_orig[itype]])
        orig_top10 = np.mean([m["top10"] for m in results_orig[itype]])
        rw_corr = np.mean([m["corr"] for m in results_rewrite[itype]])
        rw_auc = np.mean([m["auc"] for m in results_rewrite[itype]])
        rw_top10 = np.mean([m["top10"] for m in results_rewrite[itype]])
        drop = orig_corr - rw_corr
        clean = itype.replace("_level", "")
        print(f"  {clean:25s} | {orig_corr:9.4f} | {rw_corr:12.4f} | {drop:+6.3f}")
        summary[clean] = {
            "orig": {"corr": float(orig_corr), "auc": float(orig_auc), "top10": float(orig_top10)},
            "rewrite": {"corr": float(rw_corr), "auc": float(rw_auc), "top10": float(rw_top10)},
            "n": len(results_orig[itype]),
        }

    # Overall
    all_orig = [m for v in results_orig.values() for m in v]
    all_rw = [m for v in results_rewrite.values() for m in v]
    if all_orig:
        overall_orig = np.mean([m["corr"] for m in all_orig])
        overall_rw = np.mean([m["corr"] for m in all_rw])
        print(f"  {'Overall':25s} | {overall_orig:9.4f} | {overall_rw:12.4f} | {overall_orig - overall_rw:+6.3f}")
        summary["Overall"] = {
            "orig": {"corr": float(overall_orig)},
            "rewrite": {"corr": float(overall_rw)},
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    with open(str(out_dir / "openvocab_results.json"), "w") as f:
        json.dump({"summary": summary, "examples": example_pairs}, f, indent=2)

    # Generate grouped bar chart
    types = [t for t in all_types if results_orig.get(t)]
    labels = [t.replace("_level", "") for t in types]
    orig_vals = [np.mean([m["corr"] for m in results_orig[t]]) for t in types]
    rw_vals = [np.mean([m["corr"] for m in results_rewrite[t]]) for t in types]

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    x = np.arange(len(labels))
    w = 0.32
    c1, c2 = "#0072B2", "#D55E00"

    bars1 = ax.bar(x - w/2, orig_vals, w, label="Original Instructions", color=c1, alpha=0.88)
    bars2 = ax.bar(x + w/2, rw_vals, w, label="Rewritten Instructions", color=c2, alpha=0.88)

    ax.set_ylabel("Pearson Correlation")
    ax.set_xticks(x)
    ax.set_xticklabels([l.capitalize() for l in labels], rotation=15, ha='right')
    ax.legend(frameon=True, framealpha=0.9, edgecolor='#CCCCCC')
    ax.set_ylim(0, 1.0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    fig.savefig(str(out_dir / "fig9_openvocab.png"), dpi=300, bbox_inches='tight')
    fig.savefig(str(out_dir / "fig9_openvocab.pdf"), bbox_inches='tight')
    plt.close(fig)

    # LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Open-vocabulary generalization. Original training instructions vs.\ semantically equivalent rewrites (synonym substitution, paraphrasing). Corr = Pearson correlation.}",
        r"\label{tab:openvocab}",
        r"\small",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Corr $\uparrow$} & \multicolumn{2}{c}{AUC $\uparrow$} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Granularity & Original & Rewrite & Original & Rewrite \\",
        r"\midrule",
    ]
    for t in types:
        clean = t.replace("_level", "").capitalize()
        s = summary.get(clean.lower(), summary.get(t.replace("_level", ""), {}))
        if not s:
            continue
        o, r = s.get("orig", {}), s.get("rewrite", {})
        lines.append(f"{clean} & {o.get('corr', 0):.3f} & {r.get('corr', 0):.3f} & {o.get('auc', 0):.3f} & {r.get('auc', 0):.3f} \\\\")

    if "Overall" in summary:
        o, r = summary["Overall"]["orig"], summary["Overall"]["rewrite"]
        lines.append(r"\midrule")
        lines.append(f"\\textbf{{Overall}} & \\textbf{{{o['corr']:.3f}}} & {r['corr']:.3f} & -- & -- \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex_path = out_dir / "table4_openvocab.tex"
    with open(str(tex_path), "w") as f:
        f.write("\n".join(lines))

    print(f"\n  -> {out_dir / 'fig9_openvocab.png'}")
    print(f"  -> {out_dir / 'fig9_openvocab.pdf'}")
    print(f"  -> {tex_path}")
    print(f"  -> {out_dir / 'openvocab_results.json'}")


if __name__ == "__main__":
    main()
