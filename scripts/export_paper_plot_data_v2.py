#!/usr/bin/env python3
"""
Export compact plot data for local paper-figure rendering.

This script runs model inference on the compute server and saves only sampled
point clouds, predictions, raw attention summaries, scene metadata, and existing
evaluation JSON/TEX files. It does not export model checkpoints.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.evaluate_v2 import load_one
from scripts.train_v2 import compute_metrics


GRANULARITIES = [
    "object_level", "attribute_level", "spatial_level",
    "part_level", "functional_level", "mixed",
]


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
    labels = np.load(data_dir / "annotations" / f"{scene_id:06d}_object_labels.npy").astype(np.int32)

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


def select_scenes(config_map: Dict, val_ids: List[int], max_rows: int, seed: int, preferred: Optional[List[str]] = None):
    by_g = defaultdict(list)
    for sid in val_ids:
        cfg = config_map.get(sid)
        if cfg:
            by_g[cfg.get("instruction_type", "object_level")].append(sid)
    rng = np.random.default_rng(seed)
    preferred = preferred or ["attribute_level", "spatial_level", "functional_level", "part_level", "mixed"]
    chosen = []
    for g in preferred:
        ids = by_g.get(g, [])
        if ids:
            chosen.append(int(rng.choice(ids)))
        if len(chosen) >= max_rows:
            break
    if len(chosen) < max_rows:
        rest = [sid for sid in val_ids if sid not in chosen]
        chosen.extend([int(x) for x in rng.choice(rest, max_rows - len(chosen), replace=False)])
    return chosen[:max_rows]


def ckpt_path(output_dir: Path, run_name: str) -> Path:
    return output_dir / "checkpoints_v2" / run_name / "best.pt"


def maybe_load(run_name: str, output_dir: Path, device: str):
    path = ckpt_path(output_dir, run_name)
    if not path.exists():
        print(f"[WARN] missing checkpoint: {run_name} -> {path}")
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
    return out, tokens


def clean_tokens(model, token_ids: torch.Tensor) -> List[str]:
    enc = model.lang_encoder
    ids = token_ids.detach().cpu().tolist()
    if hasattr(enc, "clip_tokenizer") and getattr(enc, "_clip_available", False):
        toks = enc.clip_tokenizer.convert_ids_to_tokens(ids)
        out = []
        for t in toks:
            if t in ["<|startoftext|>", "<|endoftext|>", "<pad>"] or t == enc.clip_tokenizer.pad_token:
                continue
            t = t.replace("</w>", "").replace("臓", "").strip()
            if t:
                out.append(t)
        return out
    return [str(i) for i in ids if i != 0]


def export_scene_bundle(name: str, scene_ids: List[int], runs: List[str], models: Dict, data_dir: Path,
                        config_map: Dict, out_dir: Path, num_points: int, seed: int, device: str):
    xyzs, rgbs, gts, labels = [], [], [], []
    meta = []
    preds = {run: [] for run in runs if run in models}
    for sid in scene_ids:
        cfg = config_map[sid]
        xyz, rgb, aff, lbl = load_scene(data_dir, sid, num_points, seed)
        xyzs.append(xyz.astype(np.float32))
        rgbs.append(rgb.astype(np.float32))
        gts.append(aff.astype(np.float32))
        labels.append(lbl.astype(np.int32))
        meta.append({
            "scene_id": sid,
            "instruction": cfg.get("instruction", ""),
            "instruction_type": cfg.get("instruction_type", ""),
            "objects": cfg.get("objects", []),
            "target_idx": cfg.get("target_idx", None),
            "target_object": cfg.get("target_object", ""),
            "target_info": cfg.get("target_info", {}),
        })
        for run in preds:
            model, saved = models[run]
            out, _ = predict(model, saved, xyz, rgb, cfg["instruction"], device)
            preds[run].append(out["affordance"][0].detach().cpu().numpy().astype(np.float32))

    arrays = {
        "xyz": np.stack(xyzs),
        "rgb": np.stack(rgbs),
        "gt_affordance": np.stack(gts),
        "object_labels": np.stack(labels),
    }
    for run, rows in preds.items():
        arrays[f"pred__{run}"] = np.stack(rows)
    np.savez_compressed(out_dir / f"{name}.npz", **arrays)
    with open(out_dir / f"{name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def export_attention(scene_ids: List[int], models: Dict, data_dir: Path, config_map: Dict, out_dir: Path,
                     num_points: int, seed: int, device: str):
    if "graspmind_final" not in models:
        print("[WARN] skip attention export: missing graspmind_final")
        return
    model, saved = models["graspmind_final"]
    records = []
    for sid in scene_ids:
        cfg = config_map[sid]
        xyz, rgb, aff, lbl = load_scene(data_dir, sid, num_points, seed)
        out, tokens = predict(model, saved, xyz, rgb, cfg["instruction"], device, return_attn=True)
        pred = out["affordance"][0].detach().cpu().numpy().astype(np.float32)
        attn = out.get("attn_weights")
        if attn is None:
            token_weights = []
        else:
            attn_np = attn[0].detach().cpu().numpy()
            words = clean_tokens(model, tokens[0])
            L = min(attn_np.shape[1], len(words))
            top_mask = pred >= np.percentile(pred, 90)
            raw_weights = attn_np[top_mask, :L].mean(axis=0) if top_mask.any() else attn_np[:, :L].mean(axis=0)
            token_weights = [{"token": words[i], "raw_attention": float(raw_weights[i])} for i in range(L)]
        records.append({
            "scene_id": sid,
            "instruction": cfg.get("instruction", ""),
            "instruction_type": cfg.get("instruction_type", ""),
            "token_weights": token_weights,
        })
    with open(out_dir / "attention_raw.json", "w") as f:
        json.dump(records, f, indent=2)


def export_failure_candidates(models: Dict, data_dir: Path, config_map: Dict, val_ids: List[int], out_dir: Path,
                              num_points: int, seed: int, device: str, scan_scenes: int):
    if "graspmind_final" not in models:
        return
    model, saved = models["graspmind_final"]
    rows = []
    for sid in val_ids[:scan_scenes]:
        cfg = config_map[sid]
        xyz, rgb, aff, _ = load_scene(data_dir, sid, num_points, seed)
        out, _ = predict(model, saved, xyz, rgb, cfg["instruction"], device)
        pred = out["affordance"][0].detach().cpu()
        m = compute_metrics(pred.unsqueeze(0), torch.from_numpy(aff).float().unsqueeze(0))
        rows.append({
            "scene_id": sid,
            "instruction": cfg.get("instruction", ""),
            "instruction_type": cfg.get("instruction_type", ""),
            "corr": float(m["corr"]),
            "auc": float(m["auc"]),
            "top10_prec": float(m["top10_prec"]),
            "miou": float(m["miou"]),
            "objects": cfg.get("objects", []),
            "target_idx": cfg.get("target_idx", None),
            "target_object": cfg.get("target_object", ""),
            "target_info": cfg.get("target_info", {}),
        })
    rows.sort(key=lambda r: r["corr"])
    with open(out_dir / "failure_candidates.json", "w") as f:
        json.dump(rows, f, indent=2)


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=str(project_root / "data" / "scenes_v2"))
    p.add_argument("--output_dir", default=str(project_root / "outputs"))
    p.add_argument("--export_dir", default=str(project_root / "paper_plot_data_export"))
    p.add_argument("--run_names", nargs="*", default=[
        "graspmind_final", "graspmind_with_refinement", "graspmind_no_rgb",
        "graspmind_no_grasp", "graspmind_no_infonce", "graspmind_no_iasc",
        "anygrasp_lang", "clip_fusion",
    ])
    p.add_argument("--num_points", type=int, default=1024)
    p.add_argument("--qual_rows", type=int, default=5)
    p.add_argument("--failure_scan_scenes", type=int, default=600)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--preferred_main_types", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; falling back to CPU")
        device = "cpu"
    else:
        device = args.device

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    _, _, config_map, val_ids = load_index(data_dir)

    models = {}
    for run in args.run_names:
        model, saved = maybe_load(run, output_dir, device)
        if model is not None:
            models[run] = (model, saved)

    main_ids = select_scenes(config_map, val_ids, args.qual_rows, args.seed, preferred=args.preferred_main_types)
    ablation_ids = select_scenes(config_map, val_ids, args.qual_rows, args.seed + 9)
    attention_ids = select_scenes(
        config_map, val_ids, 4, args.seed + 21,
        preferred=["attribute_level", "spatial_level", "functional_level", "part_level"],
    )

    export_scene_bundle("qualitative_main", main_ids,
                        ["graspmind_final", "anygrasp_lang", "clip_fusion"],
                        models, data_dir, config_map, export_dir, args.num_points, args.seed, device)
    export_scene_bundle("qualitative_ablation", ablation_ids,
                        ["graspmind_final", "graspmind_with_refinement", "graspmind_no_rgb",
                         "graspmind_no_infonce", "graspmind_no_grasp", "graspmind_no_iasc"],
                        models, data_dir, config_map, export_dir, args.num_points, args.seed, device)
    export_attention(attention_ids, models, data_dir, config_map, export_dir, args.num_points, args.seed, device)
    export_failure_candidates(models, data_dir, config_map, val_ids, export_dir,
                              args.num_points, args.seed, device, args.failure_scan_scenes)

    copy_if_exists(output_dir / "evaluation", export_dir / "evaluation")
    copy_if_exists(output_dir / "evaluation_with_iasc_ablation_nonconf", export_dir / "evaluation_with_iasc_ablation_nonconf")
    copy_if_exists(output_dir / "closed_loop", export_dir / "closed_loop")

    summary = {
        "num_points": args.num_points,
        "device": device,
        "loaded_runs": sorted(models.keys()),
        "qualitative_main_scene_ids": main_ids,
        "qualitative_ablation_scene_ids": ablation_ids,
        "attention_scene_ids": attention_ids,
    }
    with open(export_dir / "export_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Exported plot data to: {export_dir}")


if __name__ == "__main__":
    main()
