#!/usr/bin/env python3
"""
GraspMind - Evaluate a single seed's checkpoint on IASC test set.

用法:
    python3 scripts/evaluate_seed.py --ckpt path/to/best.pt --output path/to/eval.json
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model


class EvalDataset(Dataset):
    def __init__(self, data_dir, num_points=1024, split="val"):
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        with open(str(self.data_dir / "dataset_index.json")) as f:
            idx = json.load(f)
        total = idx["total_scenes"]
        val_start = int(total * 0.85)
        if split == "val":
            self.scene_ids = list(range(val_start, total))
        else:
            self.scene_ids = list(range(val_start))

        with open(str(self.data_dir / "iasc_configs.json")) as f:
            configs = json.load(f)
        self.config_map = {c["scene_id"]: c for c in configs}

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, i):
        sid = self.scene_ids[i]
        pc = np.load(str(self.data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy")).astype(np.float32)
        aff = np.load(str(self.data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy")).astype(np.float32)
        n = self.num_points
        if len(pc) >= n:
            idx = np.random.choice(len(pc), n, replace=False)
        else:
            idx = np.random.choice(len(pc), n, replace=True)
        pc, aff = pc[idx], aff[idx]
        cfg = self.config_map.get(sid, {})
        inst = cfg.get("instruction", "Pick up the object.")
        gran = cfg.get("instruction_type", "object_level")
        return torch.from_numpy(pc), torch.from_numpy(aff), inst, gran


def collate_fn(batch):
    pcs, affs, insts, grans = zip(*batch)
    return torch.stack(pcs), torch.stack(affs), list(insts), list(grans)


def compute_metrics(pred, gt):
    pred, gt = np.array(pred), np.array(gt)
    corr = float(np.corrcoef(pred.ravel(), gt.ravel())[0, 1])
    if np.isnan(corr):
        corr = 0.0
    k = max(1, int(len(gt.ravel()) * 0.1))
    top_idx = np.argsort(pred.ravel())[-k:]
    top10 = float(gt.ravel()[top_idx].mean())
    try:
        gt_b = (gt.ravel() > 0.1).astype(float)
        if gt_b.sum() > 0 and gt_b.sum() < len(gt_b):
            auc = float(roc_auc_score(gt_b, pred.ravel()))
        else:
            auc = 0.5
    except Exception:
        auc = 0.5
    return {"corr": corr, "auc": auc, "top10": top10}


def main():
    parser = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--eval_data_dir", default=str(H / "data" / "scenes_multiobj"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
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

    ds = EvalDataset(args.eval_data_dir, num_points=num_points, split="val")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    all_pred, all_gt = [], []
    per_gran = {}

    for pcs, affs, insts, grans in dl:
        pcs = pcs.to(device)
        tokens = model.lang_encoder.tokenize_batch(insts).to(device)
        with torch.no_grad():
            pred = model(pcs, tokens)["affordance"].cpu().numpy()
        gt = affs.numpy()
        all_pred.append(pred)
        all_gt.append(gt)
        for i, g in enumerate(grans):
            if g not in per_gran:
                per_gran[g] = {"pred": [], "gt": []}
            per_gran[g]["pred"].append(pred[i])
            per_gran[g]["gt"].append(gt[i])

    all_pred = np.concatenate(all_pred)
    all_gt = np.concatenate(all_gt)
    overall = compute_metrics(all_pred, all_gt)

    pg = {}
    for g, d in per_gran.items():
        p = np.concatenate(d["pred"])
        t = np.concatenate(d["gt"])
        pg[g] = compute_metrics(p, t)

    result = {**overall, "per_granularity": pg}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Eval done: corr={overall['corr']:.4f} auc={overall['auc']:.4f} top10={overall['top10']:.4f}")
    print(f"  Saved to: {args.output}")


if __name__ == "__main__":
    main()
