#!/usr/bin/env python3
"""
GraspMind - Unified Evaluation on IASC Test Set

所有模型 (baselines + ablations) 在同一个 IASC 多物体验证集上评估,
确保指标可比. 结果输出为 JSON 文件, 供绘图脚本直接读取.

用法:
    cd ~/GraspMind && python3 scripts/evaluate_all.py
    cd ~/GraspMind && python3 scripts/evaluate_all.py --eval_data_dir ~/GraspMind/data/scenes_multiobj
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


GRANULARITIES = ["object", "attribute", "spatial", "functional", "part", "mixed"]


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


class EvalDataset(torch.utils.data.Dataset):
    """评估数据集: 加载指定 data_dir 的验证集 (后 15% 场景)"""

    def __init__(self, data_dir, num_points=1024, train_ratio=0.85):
        self.data_dir = Path(data_dir)
        self.num_points = num_points

        with open(str(self.data_dir / "dataset_index.json")) as f:
            self.index = json.load(f)
        with open(str(self.data_dir / "iasc_configs.json")) as f:
            self.configs = json.load(f)

        self.config_map = {c["scene_id"]: c for c in self.configs}

        total = self.index["total_scenes"]
        split_idx = int(total * train_ratio)
        self.scene_ids = list(range(split_idx, total))

        self.instructions = {}
        self.instruction_types = {}
        for c in self.configs:
            sid = c["scene_id"]
            self.instructions[sid] = c.get("instruction", "Pick up the object.")
            self.instruction_types[sid] = c.get("instruction_type", "object_level")

        print(f"  Eval dataset: {len(self.scene_ids)} scenes from {data_dir}")

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, idx):
        scene_id = self.scene_ids[idx]

        pc_path = self.data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
        raw_pc = np.load(str(pc_path)).astype(np.float32) if pc_path.exists() else \
            np.random.randn(self.num_points * 2, 3).astype(np.float32) * 0.2

        valid_mask = np.linalg.norm(raw_pc, axis=-1) > 0.01
        valid_mask &= np.isfinite(raw_pc).all(axis=-1)
        valid_pc = raw_pc[valid_mask] if valid_mask.sum() > 10 else raw_pc

        aff_path = self.data_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"
        if aff_path.exists():
            raw_aff = np.load(str(aff_path)).astype(np.float32)
            valid_aff = raw_aff[valid_mask] if len(raw_aff) == len(raw_pc) else raw_aff
        else:
            valid_aff = np.zeros(len(valid_pc), dtype=np.float32)

        # 采样到固定点数
        total = len(valid_pc)
        n = self.num_points
        if total >= n:
            idx_s = np.random.choice(total, n, replace=False)
        elif total > 0:
            idx_s = np.random.choice(total, n, replace=True)
        else:
            return {
                "pointcloud": torch.randn(n, 3) * 0.1,
                "affordance_gt": torch.zeros(n),
                "instruction": "Pick up the object.",
                "instruction_type": "object_level",
                "scene_id": scene_id,
            }

        pc = valid_pc[idx_s]
        aff = valid_aff[idx_s] if len(valid_aff) == total else np.zeros(n, dtype=np.float32)

        instruction = self.instructions.get(scene_id, "Pick up the object.")
        inst_type = self.instruction_types.get(scene_id, "object_level")

        return {
            "pointcloud": torch.from_numpy(pc),
            "affordance_gt": torch.from_numpy(aff),
            "instruction": instruction,
            "instruction_type": inst_type,
            "scene_id": scene_id,
        }


def collate_fn(batch):
    return {
        "pointcloud": torch.stack([b["pointcloud"] for b in batch]),
        "instruction": [b["instruction"] for b in batch],
        "instruction_type": [b["instruction_type"] for b in batch],
        "affordance_gt": torch.stack([b["affordance_gt"] for b in batch]),
        "scene_ids": [b["scene_id"] for b in batch],
    }


def compute_metrics(pred, target):
    pred_np = pred.detach().cpu().numpy().flatten()
    target_np = target.detach().cpu().numpy().flatten()

    mse = float(np.mean((pred_np - target_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - target_np)))

    if target_np.std() > 1e-6 and pred_np.std() > 1e-6:
        corr = float(np.corrcoef(pred_np, target_np)[0, 1])
        if np.isnan(corr):
            corr = 0.0
    else:
        corr = 0.0

    k = max(1, int(len(target_np) * 0.1))
    top_k_idx = np.argsort(target_np)[-k:]
    top_k_pred_idx = np.argsort(pred_np)[-k:]
    overlap = len(set(top_k_idx) & set(top_k_pred_idx))
    top10_precision = overlap / k

    threshold = max(np.median(target_np), 0.1)
    binary_gt = (target_np > threshold).astype(np.float32)
    if binary_gt.sum() > 0 and binary_gt.sum() < len(binary_gt):
        pos_mean = pred_np[binary_gt > 0.5].mean()
        neg_mean = pred_np[binary_gt < 0.5].mean()
        auc_approx = float(1.0 / (1.0 + np.exp(-(pos_mean - neg_mean) * 5)))
    else:
        auc_approx = 0.5

    return {"corr": corr, "auc": auc_approx, "top10": top10_precision}


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    """在给定数据集上评估模型, 返回 overall 和 per-granularity 指标"""
    model.eval()

    all_metrics = {"corr": 0, "auc": 0, "top10": 0}
    per_gran = {g: {"corr": 0, "count": 0} for g in GRANULARITIES}
    num_batches = 0

    for batch in dataloader:
        xyz = batch["pointcloud"].to(device)
        aff_gt = batch["affordance_gt"].to(device)

        tokens = model.lang_encoder.tokenize_batch(batch["instruction"]).to(device)
        predictions = model(xyz, tokens)
        aff_pred = predictions["affordance"]

        batch_m = compute_metrics(aff_pred, aff_gt)
        for k in all_metrics:
            all_metrics[k] += batch_m[k]

        for i, inst_type in enumerate(batch["instruction_type"]):
            gran = inst_type.replace("_level", "").replace("_", "")
            if gran not in per_gran:
                gran = "object"
            single_m = compute_metrics(aff_pred[i:i+1], aff_gt[i:i+1])
            per_gran[gran]["corr"] += single_m["corr"]
            per_gran[gran]["count"] += 1

        num_batches += 1

    n = max(num_batches, 1)
    overall = {k: v / n for k, v in all_metrics.items()}
    per_gran_avg = {}
    for g in GRANULARITIES:
        c = per_gran[g]["count"]
        per_gran_avg[g] = per_gran[g]["corr"] / c if c > 0 else 0.0

    return overall, per_gran_avg


def main():
    parser = argparse.ArgumentParser(description="GraspMind Unified Evaluation")
    H = Path.home() / "GraspMind"
    parser.add_argument("--eval_data_dir", default=str(H / "data" / "scenes_multiobj"),
                        help="所有模型统一使用的评估数据集 (IASC 多物体场景)")
    parser.add_argument("--output", default=str(H / "outputs" / "eval_results.json"),
                        help="评估结果输出 JSON 路径")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_points", type=int, default=1024)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = H / "outputs_baselines"

    print("=" * 60)
    print("  GraspMind Unified Evaluation")
    print("=" * 60)
    print(f"  Eval data: {args.eval_data_dir}")
    print(f"  Device:    {device}")

    # 统一评估数据集: IASC 多物体场景的验证集
    eval_dataset = EvalDataset(args.eval_data_dir, num_points=args.num_points)
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )

    # 所有需要评估的模型: (显示名称, checkpoint 路径, 类别)
    models_to_eval = {
        "baselines": {
            "Ours (CLIP+CA)":  str(B / "clip_crossattn" / "checkpoints" / "best.pt"),
            "CLIP+Concat":     str(B / "clip_concat" / "checkpoints" / "best.pt"),
            "FiLM":            str(B / "film" / "checkpoints" / "best.pt"),
            "Where2Act":       str(B / "where2act" / "checkpoints" / "best.pt"),
            "LCAF (learned)":  str(H / "outputs_multi" / "checkpoints" / "best.pt"),
            "LCAF+PTv2":       str(B / "lcaf_ptv2" / "checkpoints" / "best.pt"),
        },
        "ablations": {
            "Full Model":     str(B / "clip_crossattn" / "checkpoints" / "best.pt"),
            "w/o Language":   str(B / "where2act" / "checkpoints" / "best.pt"),
            "w/o Cross-Attn": str(B / "clip_concat" / "checkpoints" / "best.pt"),
            "w/o IASC":       str(B / "clip_crossattn_no_iasc" / "checkpoints" / "best.pt"),
        },
    }

    results = {"baselines": {}, "ablations": {}}

    for category, model_dict in models_to_eval.items():
        print(f"\n  --- {category.upper()} ---")
        for name, ckpt_path in model_dict.items():
            model = load_model(ckpt_path, device)
            if model is None:
                print(f"    {name:25s} -> [SKIP] checkpoint not found: {ckpt_path}")
                results[category][name] = {
                    "overall": {"corr": 0, "auc": 0, "top10": 0},
                    "per_gran": {g: 0 for g in GRANULARITIES},
                }
                continue

            overall, per_gran = evaluate_model(model, eval_loader, device)

            pg_str = "  ".join(f"{g}={per_gran[g]:.3f}" for g in GRANULARITIES)
            print(f"    {name:25s} -> corr={overall['corr']:.4f}  "
                  f"auc={overall['auc']:.4f}  top10={overall['top10']:.4f}")
            print(f"    {'':25s}    per-gran: {pg_str}")

            results[category][name] = {
                "overall": overall,
                "per_gran": per_gran,
            }

            del model
            torch.cuda.empty_cache()

    # 保存结果
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out_path), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {out_path}")


if __name__ == "__main__":
    main()
