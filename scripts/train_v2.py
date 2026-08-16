"""
GraspMind v2 - Multi-Task Training Script

训练: LCAFv2Network 或 v2 baselines
损失: GraspMindLoss = focal_aff + grasp_pose + consistency + infonce
数据: scenes_v2 (含 RGB + 真实 grasp pose GT)

用法:
    # 训练 LCAFv2 主模型
    python3 scripts/train_v2.py --model lcaf_v2 --data_dir <DATA_DIR> \
        --epochs 80 --batch_size 12

    # 训练 baseline
    python3 scripts/train_v2.py --model lgd --data_dir <DATA_DIR>

    # 快速测试
    python3 scripts/train_v2.py --data_dir <SMOKE_DATA_DIR> --quick_test

    # 消融
    python3 scripts/train_v2.py --data_dir <DATA_DIR> --no_rgb
    python3 scripts/train_v2.py --data_dir <DATA_DIR> --with_refinement
    python3 scripts/train_v2.py --data_dir <DATA_DIR> --no_infonce
    python3 scripts/train_v2.py --data_dir <DATA_DIR> --no_grasp
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models import (
    LCAFv2Network, GraspMindLoss,
    build_v2,
)


# ============================================================
# Dataset v2
# ============================================================

class GraspMindV2Dataset(Dataset):
    """
    GraspMind v2 dataset (含 RGB + 6-DoF grasp pose GT).

    点云文件: (N, 6) = xyz (3) + rgb (3, [0, 1])
    标注:
        affordance.npy:    (N,) ∈ [0, 1]
        object_labels.npy: (N,) int32
        grasp.npz:         per-point grasp labels + object-level grasps
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        num_points: int = 1024,
        train_ratio: float = 0.85,
        augment: bool = True,
        use_rgb: bool = True,
        data_fraction: float = 1.0,
        deterministic: bool = False,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        self.split = split
        self.augment = augment and split == "train"
        self.use_rgb = use_rgb
        self.deterministic = deterministic
        self.seed = seed

        with open(self.data_dir / "dataset_index.json") as f:
            self.index = json.load(f)
        with open(self.data_dir / "iasc_configs.json") as f:
            self.configs = json.load(f)

        self.config_map = {c["scene_id"]: c for c in self.configs}

        total = self.index["total_scenes"]
        split_idx = int(total * train_ratio)
        if split == "train":
            self.scene_ids = list(range(split_idx))
            if data_fraction < 1.0:
                if not (0.0 < data_fraction <= 1.0):
                    raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}")
                rng = np.random.default_rng(seed)
                n_keep = max(1, int(round(len(self.scene_ids) * data_fraction)))
                self.scene_ids = sorted(rng.choice(self.scene_ids, n_keep, replace=False).tolist())
        else:
            self.scene_ids = list(range(split_idx, total))

        print(f"  Dataset [{split}]: {len(self.scene_ids):,} scenes, "
              f"N={num_points} pts, RGB={use_rgb}, aug={self.augment}, "
              f"frac={data_fraction if split == 'train' else 1.0}, det={deterministic}")

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, idx: int) -> Dict:
        sid = self.scene_ids[idx]

        # ---- Point cloud + RGB ----
        pc_path = self.data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        if pc_path.exists():
            pc_data = np.load(str(pc_path)).astype(np.float32)  # (N, 6) or (N, 3)
        else:
            raise FileNotFoundError(f"Missing point cloud: {pc_path}")

        if pc_data.shape[1] >= 6:
            raw_xyz = pc_data[:, :3]
            raw_rgb = pc_data[:, 3:6]
        else:
            raw_xyz = pc_data[:, :3]
            raw_rgb = np.full((len(raw_xyz), 3), 0.5, dtype=np.float32)

        # 有效点过滤
        valid_mask = np.isfinite(raw_xyz).all(axis=-1)
        valid_mask &= (np.linalg.norm(raw_xyz, axis=-1) > 0.001)
        if valid_mask.sum() < 10:
            valid_mask = np.ones(len(raw_xyz), dtype=bool)

        # ---- Affordance ----
        aff_path = self.data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
        if aff_path.exists():
            raw_aff = np.load(str(aff_path)).astype(np.float32)
        else:
            raise FileNotFoundError(f"Missing affordance annotation: {aff_path}")

        # ---- Object labels ----
        lbl_path = self.data_dir / "annotations" / f"{sid:06d}_object_labels.npy"
        if lbl_path.exists():
            raw_lbl = np.load(str(lbl_path)).astype(np.int32)
        else:
            raise FileNotFoundError(f"Missing object labels: {lbl_path}")

        # ---- Grasp labels (per-point) ----
        grasp_path = self.data_dir / "annotations" / f"{sid:06d}_grasp.npz"
        if grasp_path.exists():
            gd = np.load(str(grasp_path))
            raw_g_valid    = gd["grasp_valid"]
            raw_g_approach = gd["grasp_approach"].astype(np.float32)
            raw_g_binormal = gd["grasp_binormal"].astype(np.float32)
            raw_g_width    = gd["grasp_width"].astype(np.float32)
            raw_g_score    = gd["grasp_score"].astype(np.float32)
            raw_g_offset   = gd["grasp_pos_offset"].astype(np.float32)
        else:
            raise FileNotFoundError(f"Missing grasp annotation: {grasp_path}")

        # 应用 valid mask
        xyz_v = raw_xyz[valid_mask]
        rgb_v = raw_rgb[valid_mask]
        aff_v = raw_aff[valid_mask] if len(raw_aff) == len(raw_xyz) else np.zeros(len(xyz_v))
        lbl_v = raw_lbl[valid_mask] if len(raw_lbl) == len(raw_xyz) else np.zeros(len(xyz_v), dtype=np.int32)
        g_valid_v   = raw_g_valid[valid_mask]   if len(raw_g_valid) == len(raw_xyz) else np.zeros(len(xyz_v), dtype=bool)
        g_app_v     = raw_g_approach[valid_mask] if len(raw_g_approach) == len(raw_xyz) else np.zeros((len(xyz_v), 3), dtype=np.float32)
        g_bin_v     = raw_g_binormal[valid_mask] if len(raw_g_binormal) == len(raw_xyz) else np.zeros((len(xyz_v), 3), dtype=np.float32)
        g_wid_v     = raw_g_width[valid_mask]    if len(raw_g_width) == len(raw_xyz) else np.zeros(len(xyz_v), dtype=np.float32)
        g_sc_v      = raw_g_score[valid_mask]    if len(raw_g_score) == len(raw_xyz) else np.zeros(len(xyz_v), dtype=np.float32)
        g_off_v     = raw_g_offset[valid_mask]   if len(raw_g_offset) == len(raw_xyz) else np.zeros((len(xyz_v), 3), dtype=np.float32)

        rng = np.random.default_rng(self.seed + sid) if self.deterministic else np.random

        # ---- Sample to num_points ----
        N = len(xyz_v)
        if N >= self.num_points:
            idx_sel = rng.choice(N, self.num_points, replace=False)
        else:
            idx_sel = rng.choice(N, self.num_points, replace=True)

        xyz = xyz_v[idx_sel]
        rgb = rgb_v[idx_sel]
        aff = aff_v[idx_sel]
        lbl = lbl_v[idx_sel]
        gv  = g_valid_v[idx_sel]
        ga  = g_app_v[idx_sel]
        gb  = g_bin_v[idx_sel]
        gw  = g_wid_v[idx_sel]
        gs  = g_sc_v[idx_sel]
        go  = g_off_v[idx_sel]

        # ---- Augmentation (no rotation, to preserve spatial language) ----
        if self.augment:
            # Jitter
            xyz = xyz + np.random.normal(0, 0.003, xyz.shape).astype(np.float32)
            go = go + np.random.normal(0, 0.001, go.shape).astype(np.float32)
            # Scale
            s = np.random.uniform(0.97, 1.03)
            xyz *= s
            gw *= s  # 宽度也随之缩放
            go *= s
            # RGB jitter
            rgb = np.clip(rgb + np.random.uniform(-0.05, 0.05, rgb.shape).astype(np.float32),
                          0.0, 1.0)

        # ---- Instruction ----
        cfg = self.config_map.get(sid, {})
        instruction = cfg.get("instruction", "Pick up the object.")
        inst_type = cfg.get("instruction_type", "object_level")

        # ---- Negative sample mining (10%) ----
        if self.augment and np.random.random() < 0.10:
            # 用其他场景的指令替换 (不匹配)
            other_sid = self.scene_ids[np.random.randint(len(self.scene_ids))]
            if other_sid != sid:
                other_cfg = self.config_map.get(other_sid, {})
                if other_cfg.get("target_object") != cfg.get("target_object"):
                    instruction = other_cfg.get("instruction", instruction)
                    inst_type = "negative"
                    aff = np.zeros_like(aff)
                    gv = np.zeros_like(gv)

        return {
            "xyz":            torch.from_numpy(xyz.astype(np.float32)),
            "rgb":            torch.from_numpy(rgb.astype(np.float32)),
            "affordance_gt":  torch.from_numpy(aff.astype(np.float32)),
            "object_labels":  torch.from_numpy(lbl.astype(np.int64)),
            "grasp_valid":    torch.from_numpy(gv),
            "grasp_approach": torch.from_numpy(ga.astype(np.float32)),
            "grasp_binormal": torch.from_numpy(gb.astype(np.float32)),
            "grasp_width":    torch.from_numpy(gw.astype(np.float32)),
            "grasp_score":    torch.from_numpy(gs.astype(np.float32)),
            "grasp_pos_offset": torch.from_numpy(go.astype(np.float32)),
            "instruction":    instruction,
            "instruction_type": inst_type,
            "scene_id":       sid,
        }


def collate_v2(batch: List[Dict]) -> Dict:
    return {
        "xyz":            torch.stack([b["xyz"] for b in batch]),
        "rgb":            torch.stack([b["rgb"] for b in batch]),
        "affordance_gt":  torch.stack([b["affordance_gt"] for b in batch]),
        "object_labels":  torch.stack([b["object_labels"] for b in batch]),
        "grasp_valid":    torch.stack([b["grasp_valid"] for b in batch]),
        "grasp_approach": torch.stack([b["grasp_approach"] for b in batch]),
        "grasp_binormal": torch.stack([b["grasp_binormal"] for b in batch]),
        "grasp_width":    torch.stack([b["grasp_width"] for b in batch]),
        "grasp_score":    torch.stack([b["grasp_score"] for b in batch]),
        "grasp_pos_offset": torch.stack([b["grasp_pos_offset"] for b in batch]),
        "instruction":    [b["instruction"] for b in batch],
        "instruction_type": [b["instruction_type"] for b in batch],
        "scene_ids":      [b["scene_id"] for b in batch],
    }


# ============================================================
# Metrics
# ============================================================

def compute_metrics(pred_aff: torch.Tensor, gt_aff: torch.Tensor) -> Dict[str, float]:
    p = pred_aff.detach().cpu().numpy().flatten()
    g = gt_aff.detach().cpu().numpy().flatten()

    mse = float(((p - g) ** 2).mean())
    mae = float(np.abs(p - g).mean())

    if p.std() > 1e-6 and g.std() > 1e-6:
        corr = float(np.corrcoef(p, g)[0, 1])
    else:
        corr = 0.0

    # Top-10% precision
    k = max(1, len(g) // 10)
    gt_top = set(np.argsort(g)[-k:])
    pr_top = set(np.argsort(p)[-k:])
    top10 = len(gt_top & pr_top) / k

    # AUC approx
    thresh = max(np.median(g), 0.1)
    bin_g = (g > thresh).astype(np.float32)
    if 0 < bin_g.sum() < len(bin_g):
        pos_m = p[bin_g > 0.5].mean()
        neg_m = p[bin_g < 0.5].mean()
        auc = float(1.0 / (1.0 + np.exp(-(pos_m - neg_m) * 5)))
    else:
        auc = 0.5

    # mIoU @ 0.5
    p_bin = (p > 0.5).astype(np.float32)
    g_bin = (g > 0.5).astype(np.float32)
    inter = (p_bin * g_bin).sum()
    union = p_bin.sum() + g_bin.sum() - inter
    miou = float(inter / (union + 1e-8))

    return {
        "mse": mse, "mae": mae, "corr": corr,
        "top10_prec": top10, "auc": auc, "miou": miou,
    }


def compute_grasp_metrics(predictions: Dict, targets: Dict) -> Dict[str, float]:
    """评估 grasp pose 预测精度"""
    mask = targets["grasp_valid"]
    if not mask.any():
        return {"grasp_trans_err": 0.0, "grasp_rot_err_deg": 0.0,
                "grasp_width_err": 0.0, "grasp_score_corr": 0.0,
                "grasp_n_valid": 0}

    # Translation error (cm)
    trans_err = (predictions["grasp_pos_offset"][mask] - targets["grasp_pos_offset"][mask])
    trans_err_m = trans_err.norm(dim=-1).mean().item()

    # Rotation error (degrees) — use approach axis error
    a_pred = predictions["grasp_approach"][mask]
    a_gt = targets["grasp_approach"][mask]
    cos_a = (a_pred * a_gt).sum(dim=-1).abs().clamp(-1, 1)
    rot_err_deg = torch.acos(cos_a).rad2deg().mean().item()

    # Width MAE
    w_err = (predictions["grasp_width"][mask] - targets["grasp_width"][mask]).abs().mean().item()

    # Score correlation
    sp = predictions["grasp_score"][mask].detach().cpu().numpy()
    sg = targets["grasp_score"][mask].detach().cpu().numpy()
    if sp.std() > 1e-6 and sg.std() > 1e-6:
        sc = float(np.corrcoef(sp, sg)[0, 1])
    else:
        sc = 0.0

    return {
        "grasp_trans_err": trans_err_m,
        "grasp_rot_err_deg": rot_err_deg,
        "grasp_width_err": w_err,
        "grasp_score_corr": sc,
        "grasp_n_valid": int(mask.sum().item()),
    }


# ============================================================
# Trainer
# ============================================================

class TrainerV2:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        run_name = args.ckpt_name or args.model
        self.ckpt_dir = Path(args.output_dir) / "checkpoints_v2" / run_name
        self.log_dir = Path(args.output_dir) / "logs_v2" / run_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ---- Build model ----
        if args.model == "lcaf_v2":
            self.model = LCAFv2Network(
                feat_dim=args.feat_dim,
                num_points=args.num_points,
                lang_encoder_type=args.lang_encoder,
                use_rgb=(not args.no_rgb),
                use_refinement=(not args.no_refine),
                topk_refine=args.topk_refine,
            ).to(self.device)
        else:
            self.model = build_v2(
                args.model, feat_dim=args.feat_dim, num_points=args.num_points,
                use_rgb=(not args.no_rgb),
            ).to(self.device)

        # Ablation handling. By default, modern baselines are trained with the
        # shared supervised affordance/grasp losses only; LCAF-only auxiliary
        # losses are enabled for LCAFv2 and its ablations unless explicitly
        # disabled. This keeps the baseline comparison cleaner.
        is_lcaf = args.model == "lcaf_v2"
        use_aux_for_baseline = args.baseline_aux_losses
        lambda_grasp = 0.0 if args.no_grasp else args.lambda_grasp
        lambda_infonce = 0.0 if (args.no_infonce or (not is_lcaf and not use_aux_for_baseline)) else args.lambda_infonce
        lambda_consistency = 0.0 if (args.no_consistency or (not is_lcaf and not use_aux_for_baseline)) else args.lambda_consistency
        lambda_stage1 = args.lambda_stage1 if (is_lcaf or use_aux_for_baseline) else 0.0

        self.criterion = GraspMindLoss(
            lambda_grasp=lambda_grasp,
            lambda_consistency=lambda_consistency,
            lambda_infonce=lambda_infonce,
            lambda_stage1=lambda_stage1,
        )

        # Optimizer
        train_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            train_params, lr=args.lr, weight_decay=args.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=args.lr * 0.01,
        )

        # Datasets
        self.train_dataset = GraspMindV2Dataset(
            data_dir=args.data_dir, split="train",
            num_points=args.num_points, use_rgb=(not args.no_rgb),
            data_fraction=args.train_fraction, seed=args.seed,
        )
        self.val_dataset = GraspMindV2Dataset(
            data_dir=args.data_dir, split="val",
            num_points=args.num_points, use_rgb=(not args.no_rgb),
            augment=False, deterministic=True, seed=args.seed,
        )
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=collate_v2,
            pin_memory=True, drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_v2,
            pin_memory=True,
        )

        # State
        self.epoch = 0
        self.global_step = 0
        self.best_corr = -1.0

        if args.resume:
            self._load(args.resume)

        n_params = sum(p.numel() for p in self.model.parameters())
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n  Model:        {args.model}")
        print(f"  Params:       {n_params:,} (trainable: {n_trainable:,})")
        print(f"  Train:        {len(self.train_dataset):,}")
        print(f"  Val:          {len(self.val_dataset):,}")
        print(f"  λ_grasp={lambda_grasp}, λ_consist={lambda_consistency}, "
              f"λ_info={lambda_infonce}, λ_stage1={lambda_stage1}")
        print(f"  Device:       {self.device}")

    # --------------------------------------------------------
    def train(self):
        print(f"\n{'=' * 60}")
        print(f"  Training v2 ({self.args.model})")
        print(f"{'=' * 60}\n")

        log_file = self.log_dir / "train_log.jsonl"
        patience = 0

        for epoch in range(self.epoch, self.args.epochs):
            self.epoch = epoch

            t0 = time.time()
            train_metrics = self._train_epoch()
            val_metrics = self._validate()

            self.scheduler.step()
            lr = self.optimizer.param_groups[0]["lr"]

            elapsed = time.time() - t0
            log = {
                "epoch": epoch, "lr": lr, "elapsed_sec": elapsed,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            with open(str(log_file), "a") as f:
                f.write(json.dumps(log) + "\n")

            print(f"  Ep {epoch:>3}/{self.args.epochs} "
                  f"| lr={lr:.1e} "
                  f"| {elapsed:.0f}s "
                  f"| t_loss={train_metrics['loss']:.3f} "
                  f"| v_loss={val_metrics['loss']:.3f} "
                  f"| corr={val_metrics['corr']:.3f} "
                  f"| top10={val_metrics['top10_prec']:.3f} "
                  f"| g_trans={val_metrics.get('grasp_trans_err', 0)*100:.1f}cm "
                  f"| g_rot={val_metrics.get('grasp_rot_err_deg', 0):.1f}°")

            # Checkpoint
            if val_metrics["corr"] > self.best_corr:
                self.best_corr = val_metrics["corr"]
                self._save("best.pt")
                patience = 0
                print(f"    ★ New best corr={self.best_corr:.4f}")
            else:
                patience += 1

            self._save("latest.pt")

            if (epoch + 1) % self.args.save_every == 0:
                self._save(f"epoch_{epoch:04d}.pt")

            if patience >= self.args.patience:
                print(f"\n  Early stop at epoch {epoch}")
                break

        print(f"\n{'=' * 60}")
        print(f"  Done. Best val corr: {self.best_corr:.4f}")
        print(f"{'=' * 60}")

    # --------------------------------------------------------
    def _train_epoch(self):
        self.model.train()
        agg = defaultdict(float)
        n_batches = 0
        loss_components = defaultdict(float)

        for batch in self.train_loader:
            xyz = batch["xyz"].to(self.device)
            rgb = batch["rgb"].to(self.device) if not self.args.no_rgb else None
            aff_gt = batch["affordance_gt"].to(self.device)

            targets = {
                "affordance_gt":    aff_gt,
                "grasp_valid":      batch["grasp_valid"].to(self.device),
                "grasp_approach":   batch["grasp_approach"].to(self.device),
                "grasp_binormal":   batch["grasp_binormal"].to(self.device),
                "grasp_width":      batch["grasp_width"].to(self.device),
                "grasp_score":      batch["grasp_score"].to(self.device),
                "grasp_pos_offset": batch["grasp_pos_offset"].to(self.device),
            }

            tokens = self.model.lang_encoder.tokenize_batch(
                batch["instruction"]
            ).to(self.device)

            predictions = self.model(xyz, tokens, rgb)
            losses = self.criterion(predictions, targets)
            total = losses["total"]

            self.optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            metrics = compute_metrics(predictions["affordance"], aff_gt)
            agg["loss"] += total.item()
            for k, v in metrics.items():
                agg[k] += v
            for k, v in losses.items():
                if k != "total":
                    loss_components[f"loss_{k}"] += v.item()

            n_batches += 1
            self.global_step += 1

        n = max(n_batches, 1)
        out = {k: v / n for k, v in agg.items()}
        out.update({k: v / n for k, v in loss_components.items()})
        return out

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        agg = defaultdict(float)
        per_type = defaultdict(lambda: {"corr_sum": 0, "count": 0,
                                          "top10_sum": 0, "auc_sum": 0})
        grasp_agg = defaultdict(float)
        n_batches = 0
        grasp_batches = 0

        for batch in self.val_loader:
            xyz = batch["xyz"].to(self.device)
            rgb = batch["rgb"].to(self.device) if not self.args.no_rgb else None
            aff_gt = batch["affordance_gt"].to(self.device)
            targets = {
                "affordance_gt":    aff_gt,
                "grasp_valid":      batch["grasp_valid"].to(self.device),
                "grasp_approach":   batch["grasp_approach"].to(self.device),
                "grasp_binormal":   batch["grasp_binormal"].to(self.device),
                "grasp_width":      batch["grasp_width"].to(self.device),
                "grasp_score":      batch["grasp_score"].to(self.device),
                "grasp_pos_offset": batch["grasp_pos_offset"].to(self.device),
            }

            tokens = self.model.lang_encoder.tokenize_batch(batch["instruction"]).to(self.device)
            predictions = self.model(xyz, tokens, rgb)
            losses = self.criterion(predictions, targets)

            agg["loss"] += losses["total"].item()
            metrics = compute_metrics(predictions["affordance"], aff_gt)
            for k, v in metrics.items():
                agg[k] += v

            # Grasp metrics
            gm = compute_grasp_metrics(predictions, targets)
            if gm["grasp_n_valid"] > 0:
                for k, v in gm.items():
                    if k != "grasp_n_valid":
                        grasp_agg[k] += v
                grasp_batches += 1

            # Per-type
            for i, t in enumerate(batch["instruction_type"]):
                sm = compute_metrics(predictions["affordance"][i:i+1], aff_gt[i:i+1])
                per_type[t]["corr_sum"] += sm["corr"]
                per_type[t]["top10_sum"] += sm["top10_prec"]
                per_type[t]["auc_sum"] += sm["auc"]
                per_type[t]["count"] += 1

            n_batches += 1

        n = max(n_batches, 1)
        out = {k: v / n for k, v in agg.items()}
        gn = max(grasp_batches, 1)
        for k, v in grasp_agg.items():
            out[k] = v / gn

        for t, d in per_type.items():
            c = max(d["count"], 1)
            out[f"corr_{t}"] = d["corr_sum"] / c
            out[f"top10_{t}"] = d["top10_sum"] / c

        return out

    # --------------------------------------------------------
    def _save(self, fname: str):
        path = self.ckpt_dir / fname
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_corr": self.best_corr,
            "args": vars(self.args),
        }, str(tmp_path))
        os.replace(tmp_path, path)

    def _load(self, path: str):
        print(f"  Resume from {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.epoch = ckpt["epoch"] + 1
        self.global_step = ckpt["global_step"]
        self.best_corr = ckpt.get("best_corr", -1.0)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind v2 Training")

    # Data
    parser.add_argument("--data_dir", type=str,
                        default=str(project_root / "data" / "scenes_v2"))
    parser.add_argument("--output_dir", type=str,
                        default=str(project_root / "outputs"))

    # Model
    parser.add_argument("--model", type=str, default="lcaf_v2",
                        choices=["lcaf_v2", "anygrasp_lang", "lgd", "clip_fusion"])
    parser.add_argument("--lang_encoder", type=str, default="clip",
                        choices=["clip", "learnable"])
    parser.add_argument("--feat_dim", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--topk_refine", type=int, default=128)
    parser.add_argument("--ckpt_name", type=str, default=None,
                        help="Checkpoint/log directory name. Defaults to --model.")

    # Training
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--train_fraction", type=float, default=1.0,
                        help="Fraction of training scenes to use for data scaling experiments.")

    # Loss weights
    parser.add_argument("--lambda_grasp", type=float, default=1.0)
    parser.add_argument("--lambda_consistency", type=float, default=0.2)
    parser.add_argument("--lambda_infonce", type=float, default=0.1)
    parser.add_argument("--lambda_stage1", type=float, default=0.5)

    # Ablations
    parser.add_argument("--no_rgb", action="store_true")
    refinement = parser.add_mutually_exclusive_group()
    refinement.add_argument(
        "--no_refine", dest="no_refine", action="store_true",
        help="Use the final single-stage GraspMind model (default).",
    )
    refinement.add_argument(
        "--with_refinement", dest="no_refine", action="store_false",
        help="Enable the optional local-refinement ablation.",
    )
    parser.set_defaults(no_refine=True)
    parser.add_argument("--no_grasp", action="store_true")
    parser.add_argument("--no_infonce", action="store_true")
    parser.add_argument("--no_consistency", action="store_true")
    parser.add_argument("--baseline_aux_losses", action="store_true",
                        help="Also train baselines with LCAF auxiliary losses "
                             "(stage1, consistency, InfoNCE). Default off.")

    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.quick_test:
        args.epochs = 3
        args.batch_size = 4
        args.num_workers = 0
        args.num_points = 512

    print("=" * 60)
    print(f"  GraspMind v2 Training")
    print("=" * 60)
    for k, v in vars(args).items():
        print(f"  {k:<20}: {v}")
    print("=" * 60)

    trainer = TrainerV2(args)
    trainer.train()


if __name__ == "__main__":
    main()
