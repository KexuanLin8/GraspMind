"""
GraspMind v2 - 主表评估脚本

对训练好的 checkpoint 计算所有 affordance metrics + grasp metrics,
按 granularity 拆分, 生成论文 LaTeX 表格.

用法:
    python3 scripts/evaluate_v2.py \
        --checkpoints <OUTPUT_DIR>/checkpoints_v2/graspmind_final/best.pt \
                      <OUTPUT_DIR>/checkpoints_v2/lgd/best.pt \
                      <OUTPUT_DIR>/checkpoints_v2/anygrasp_lang/best.pt \
        --model_names "LCAFv2 (Ours)" "LGD" "AnyGrasp+Lang" \
        --data_dir <DATA_DIR> \
        --output_dir <OUTPUT_DIR>/evaluation
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models import LCAFv2Network, build_v2
from scripts.train_v2 import (
    GraspMindV2Dataset, collate_v2,
    compute_metrics, compute_grasp_metrics,
)


def build_model_from_checkpoint(model_name: str, saved: Dict, state: Dict, device: str):
    """Build a model with the same CLIP/fallback language encoder layout as a checkpoint."""
    trained_with_fallback = any(k.startswith("lang_encoder._fallback.") for k in state)

    if not trained_with_fallback:
        if model_name == "lcaf_v2":
            return LCAFv2Network(
                feat_dim=saved.get("feat_dim", 256),
                num_points=saved.get("num_points", 1024),
                lang_encoder_type=saved.get("lang_encoder", "clip"),
                use_rgb=not saved.get("no_rgb", False),
                use_refinement=not saved.get("no_refine", False),
            ).to(device)
        return build_v2(
            model_name, feat_dim=saved.get("feat_dim", 256),
            num_points=saved.get("num_points", 1024),
            use_rgb=not saved.get("no_rgb", False),
        ).to(device)

    import models.baselines as baselines_mod
    import models.baselines_v2 as baselines_v2_mod
    import models.lcaf_v2 as lcaf_v2_mod

    class _ForceFallbackCLIPTextEncoder(baselines_mod.CLIPTextEncoder):
        def __init__(self, feat_dim: int = 256, freeze: bool = True):
            torch.nn.Module.__init__(self)
            self.feat_dim = feat_dim
            self.freeze = freeze
            self._clip_available = False
            self._fallback = baselines_mod.LanguageEncoder(feat_dim=feat_dim)
            self.proj = torch.nn.Identity()

    old_base = baselines_mod.CLIPTextEncoder
    old_v2 = baselines_v2_mod.CLIPTextEncoder
    old_lcaf = lcaf_v2_mod.CLIPTextEncoder
    baselines_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
    baselines_v2_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
    lcaf_v2_mod.CLIPTextEncoder = _ForceFallbackCLIPTextEncoder
    try:
        if model_name == "lcaf_v2":
            model = LCAFv2Network(
                feat_dim=saved.get("feat_dim", 256),
                num_points=saved.get("num_points", 1024),
                lang_encoder_type=saved.get("lang_encoder", "clip"),
                use_rgb=not saved.get("no_rgb", False),
                use_refinement=not saved.get("no_refine", False),
            ).to(device)
        else:
            model = build_v2(
                model_name, feat_dim=saved.get("feat_dim", 256),
                num_points=saved.get("num_points", 1024),
                use_rgb=not saved.get("no_rgb", False),
            ).to(device)
    finally:
        baselines_mod.CLIPTextEncoder = old_base
        baselines_v2_mod.CLIPTextEncoder = old_v2
        lcaf_v2_mod.CLIPTextEncoder = old_lcaf
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--model_names", nargs="+", required=True)
    parser.add_argument("--data_dir", type=str,
                        default=str(project_root / "data" / "scenes_v2"))
    parser.add_argument("--output_dir", type=str,
                        default=str(project_root / "outputs" / "evaluation"))
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_one(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model_name = saved.get("model", "lcaf_v2")
    state = ckpt["model_state_dict"]
    model = build_model_from_checkpoint(model_name, saved, state, device)
    model.load_state_dict(state)
    model.eval()
    return model, saved


@torch.no_grad()
def evaluate_model(model, val_loader, device, use_rgb=True):
    """返回 (overall_metrics, per_granularity_metrics)"""
    agg = defaultdict(list)
    grasp_agg = defaultdict(list)
    per_type = defaultdict(lambda: defaultdict(list))

    for batch in val_loader:
        xyz = batch["xyz"].to(device)
        rgb = batch["rgb"].to(device) if use_rgb else None
        aff_gt = batch["affordance_gt"].to(device)
        targets = {
            "affordance_gt":    aff_gt,
            "grasp_valid":      batch["grasp_valid"].to(device),
            "grasp_approach":   batch["grasp_approach"].to(device),
            "grasp_binormal":   batch["grasp_binormal"].to(device),
            "grasp_width":      batch["grasp_width"].to(device),
            "grasp_score":      batch["grasp_score"].to(device),
            "grasp_pos_offset": batch["grasp_pos_offset"].to(device),
        }
        tokens = model.lang_encoder.tokenize_batch(batch["instruction"]).to(device)
        preds = model(xyz, tokens, rgb)

        # Sample-wise metrics
        for i in range(len(batch["instruction"])):
            sm = compute_metrics(preds["affordance"][i:i+1], aff_gt[i:i+1])
            t = batch["instruction_type"][i]
            for k, v in sm.items():
                agg[k].append(v)
                per_type[t][k].append(v)

        # Grasp metrics (batch-level)
        gm = compute_grasp_metrics(preds, targets)
        if gm["grasp_n_valid"] > 0:
            for k, v in gm.items():
                if k != "grasp_n_valid":
                    grasp_agg[k].append(v)

    overall = {k: float(np.mean(v)) for k, v in agg.items()}
    for k, v in grasp_agg.items():
        overall[k] = float(np.mean(v))

    per_gran = {}
    for t, d in per_type.items():
        per_gran[t] = {k: float(np.mean(v)) for k, v in d.items()}

    return overall, per_gran


def make_main_table(all_results: List[Dict], save_path: Path):
    """Main table for the metrics reported in the final manuscript."""
    lines = []
    lines.append("\\begin{table*}[pos=tb]")
    lines.append("\\centering")
    lines.append("\\caption{Comparison with baselines on multi-object language-"
                  "conditioned grasping. Affordance metrics evaluated on the held-out "
                  "test set (3,750 scenes). Translation error is reported only for "
                  "points with valid antipodal ground-truth labels. Best in \\textbf{bold}.}")
    lines.append("\\label{tab:main_v2}")
    lines.append("\\small")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Method & Corr $\\uparrow$ & AUC $\\uparrow$ & "
                  "Top-10\\% Prec $\\uparrow$ & mIoU@0.5 $\\uparrow$ & "
                  "Trans Err $\\downarrow$ (cm) \\\\")
    lines.append("\\midrule")

    # Find best per column
    bests = {}
    for col in ["corr", "auc", "top10_prec", "miou"]:
        vals = [r["overall"].get(col, 0) for r in all_results]
        if vals:
            bests[col] = max(vals)
    for col in ["grasp_trans_err"]:
        vals = [r["overall"].get(col, 1e9) for r in all_results if r["overall"].get(col, 0) > 0]
        if vals:
            bests[col] = min(vals)

    for r in all_results:
        name = r["name"]
        o = r["overall"]
        def fmt(k, ascending=True, is_pct=False):
            v = o.get(k, 0)
            if is_pct:
                s = f"{v:.3f}"
            else:
                s = f"{v:.3f}" if ascending else (f"{v*100:.1f}" if k == "grasp_trans_err" else f"{v:.1f}")
            if k in bests:
                best = bests[k]
                if (ascending and abs(v - best) < 1e-4) or (not ascending and abs(v - best) < 1e-4):
                    s = f"\\textbf{{{s}}}"
            return s

        line = (f"{name} & "
                f"{fmt('corr')} & {fmt('auc')} & {fmt('top10_prec')} & "
                f"{fmt('miou')} & {fmt('grasp_trans_err', ascending=False)} \\\\")
        lines.append(line)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table*}")

    text = "\n".join(lines)
    with open(str(save_path), "w") as f:
        f.write(text)
    print(f"  Main table saved: {save_path}")


def make_per_granularity_table(all_results: List[Dict], save_path: Path):
    """Per-granularity Corr (按粒度展开)"""
    granularities = ["object_level", "attribute_level", "spatial_level",
                       "part_level", "functional_level", "mixed"]
    lines = []
    lines.append("\\begin{table*}[pos=tb]")
    lines.append("\\centering")
    lines.append("\\caption{Per-granularity Pearson correlation (Corr$\\uparrow$). "
                  "Best in \\textbf{bold}.}")
    lines.append("\\label{tab:per_gran_v2}")
    lines.append("\\small")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{l" + "c" * (len(granularities) + 1) + "}")
    lines.append("\\toprule")
    lines.append("Method & " + " & ".join(g.replace("_level", "").capitalize() for g in granularities) + " & Avg \\\\")
    lines.append("\\midrule")

    # Best per column
    cols = {g: max((r["per_gran"].get(g, {}).get("corr", 0) for r in all_results), default=0)
              for g in granularities}
    avg_col = max((np.mean([r["per_gran"].get(g, {}).get("corr", 0)
                              for g in granularities]) for r in all_results),
                    default=0)

    for r in all_results:
        name = r["name"]
        vals = []
        for g in granularities:
            v = r["per_gran"].get(g, {}).get("corr", 0)
            s = f"{v:.3f}"
            if abs(v - cols[g]) < 1e-4:
                s = f"\\textbf{{{s}}}"
            vals.append(s)
        avg = float(np.mean([r["per_gran"].get(g, {}).get("corr", 0)
                              for g in granularities]))
        avg_s = f"{avg:.3f}"
        if abs(avg - avg_col) < 1e-4:
            avg_s = f"\\textbf{{{avg_s}}}"
        lines.append(f"{name} & " + " & ".join(vals) + f" & {avg_s} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table*}")

    text = "\n".join(lines)
    with open(str(save_path), "w") as f:
        f.write(text)
    print(f"  Per-gran table saved: {save_path}")


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    assert len(args.checkpoints) == len(args.model_names)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GraspMind v2 Evaluation")
    print("=" * 60)
    print(f"  Models: {args.model_names}")
    print(f"  Data:   {args.data_dir}")

    all_results = []
    for ckpt, name in zip(args.checkpoints, args.model_names):
        print(f"\n  Evaluating {name} ({ckpt})...")
        try:
            model, saved = load_one(ckpt, device)
        except Exception as e:
            print(f"    FAILED to load: {e}")
            continue

        use_rgb = not saved.get("no_rgb", False)
        val_ds = GraspMindV2Dataset(
            data_dir=args.data_dir, split="val",
            num_points=args.num_points, use_rgb=use_rgb,
            augment=False, deterministic=True, seed=args.seed,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_v2,
            pin_memory=True,
        )

        overall, per_gran = evaluate_model(model, val_loader, device, use_rgb=use_rgb)
        all_results.append({"name": name, "ckpt": ckpt,
                             "overall": overall, "per_gran": per_gran})

        print(f"    Corr:    {overall.get('corr', 0):.4f}")
        print(f"    AUC:     {overall.get('auc', 0):.4f}")
        print(f"    Top-10%: {overall.get('top10_prec', 0):.4f}")
        print(f"    mIoU:    {overall.get('miou', 0):.4f}")
        print(f"    Trans:   {overall.get('grasp_trans_err', 0)*100:.2f} cm")

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 保存 JSON
    with open(str(out_dir / "evaluation_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # 生成 LaTeX 表
    make_main_table(all_results, out_dir / "table1_main_v2.tex")
    make_per_granularity_table(all_results, out_dir / "table2_per_granularity_v2.tex")

    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
