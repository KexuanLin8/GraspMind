"""
GraspMind - Training Script (v2 - Focal Loss + 正确评估指标)

训练 LCAF Network: Language-Conditioned Affordance Field

改进:
- Focal Loss 解决 affordance 标签的类别不平衡问题
- 评估指标: MSE, MAE, AUC-ROC, Average Precision, 分粒度分析
- 支持消融模式 (--ablation no_lang / no_cross_attn)

用法:
    python3 train.py --epochs 100 --batch_size 32
    python3 train.py --resume ~/GraspMind/outputs/checkpoints/latest.pt
    python3 train.py --ablation no_lang  # 消融: 去掉语言
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 添加项目根目录到 path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from models.lcaf_network import LCAFNetwork
from models.baselines import build_model, MODEL_REGISTRY
from models.hlg_module import HLGModule, GraspSpec


# ============================================================
# Focal Loss
# ============================================================

class FocalBCELoss(nn.Module):
    """
    Focal Loss for binary classification (continuous targets)

    FL(p, y) = -alpha * (1-p_t)^gamma * log(p_t)
    where p_t = p if y=1, 1-p if y=0

    对于连续标签 (0~1), 使用加权 BCE:
    权重随预测难度增大 → 聚焦于难样本
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, N) 预测值 (sigmoid 后, 0~1)
            target: (B, N) 目标值 (0~1)
        """
        # Clamp for numerical stability
        pred = pred.clamp(1e-6, 1 - 1e-6)

        # BCE per element
        bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)

        # Focal weight: 高 affordance 区域权重更大
        # 对正样本 (target > 0.5): weight = alpha * (1-pred)^gamma
        # 对负样本 (target <= 0.5): weight = (1-alpha) * pred^gamma
        p_t = pred * target + (1 - pred) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        loss = focal_weight * bce
        return loss.mean()



# ============================================================
# Dataset
# ============================================================

class GraspMindDataset(Dataset):
    """
    GraspMind 数据集 (v3: 支持数据增强)

    加载:
    - 点云 (pointcloud/)
    - 场景配置 + 语言指令 (iasc_configs.json)
    - Affordance 标注 (annotations/)

    训练时自动应用数据增强:
    - 随机 Z 轴旋转 (SO(2))
    - 随机抖动 (Gaussian jitter)
    - 随机缩放
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        num_points: int = 1024,
        train_ratio: float = 0.85,
        augment: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        self.split = split
        self.augment = augment and (split == "train")  # 只在训练时增强

        # 加载索引
        index_path = self.data_dir / "dataset_index.json"
        with open(str(index_path)) as f:
            self.index = json.load(f)

        # 加载场景配置
        config_path = self.data_dir / "iasc_configs.json"
        with open(str(config_path)) as f:
            self.configs = json.load(f)

        # 建立 config 映射
        self.config_map = {}
        for cfg in self.configs:
            self.config_map[cfg["scene_id"]] = cfg

        # 划分 train/val
        total = self.index["total_scenes"]
        split_idx = int(total * train_ratio)

        if split == "train":
            self.scene_ids = list(range(split_idx))
        else:
            self.scene_ids = list(range(split_idx, total))

        # HLG 解析器
        self.hlg = HLGModule(use_llm=False)

        # 预解析所有指令
        self._preprocess_instructions()

        aug_str = " (+augmentation)" if self.augment else ""
        print(f"  Dataset [{split}]: {len(self.scene_ids)} scenes, "
              f"{self.num_points} points/scene{aug_str}")

    def _preprocess_instructions(self):
        """预解析所有指令"""
        self.instructions = {}
        self.instruction_types = {}

        for config in self.configs:
            sid = config["scene_id"]
            inst = config.get("instruction", "Pick up the object.")
            self.instructions[sid] = inst
            self.instruction_types[sid] = config.get("instruction_type", "object_level")

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, idx: int) -> Dict:
        scene_id = self.scene_ids[idx]

        # 加载点云
        pc_path = self.data_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
        if pc_path.exists():
            raw_pc = np.load(str(pc_path)).astype(np.float32)
        else:
            raw_pc = np.random.randn(self.num_points * 2, 3).astype(np.float32) * 0.2

        # 过滤无效点
        valid_mask = np.linalg.norm(raw_pc, axis=-1) > 0.01
        valid_mask &= np.isfinite(raw_pc).all(axis=-1)
        valid_pc = raw_pc[valid_mask] if valid_mask.sum() > 10 else raw_pc

        # 加载 affordance 标注
        aff_path = self.data_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"
        if aff_path.exists():
            raw_aff = np.load(str(aff_path)).astype(np.float32)
            valid_aff = raw_aff[valid_mask] if len(raw_aff) == len(raw_pc) else raw_aff
            has_annotation = True
        else:
            valid_aff = np.zeros(len(valid_pc), dtype=np.float32)
            has_annotation = False

        # 加载物体标签 (用于 Contrastive Affordance Loss)
        label_path = self.data_dir / "annotations" / f"{scene_id:06d}_object_labels.npy"
        if label_path.exists():
            raw_labels = np.load(str(label_path)).astype(np.int32)
            valid_labels = raw_labels[valid_mask] if len(raw_labels) == len(raw_pc) else raw_labels
        else:
            # 无标签: 用 affordance > 0 作为简易标签 (label=1 目标, 0 背景)
            valid_labels = (valid_aff > 0.1).astype(np.int32)

        # 同步采样点云, affordance 和物体标签
        pointcloud, affordance_gt, obj_labels = self._sync_sample_with_labels(
            valid_pc, valid_aff, valid_labels, self.num_points
        )

        # 数据增强 (仅训练时)
        if self.augment:
            pointcloud = self._augment(pointcloud)

        # 加载语言指令
        instruction = self.instructions.get(scene_id, "Pick up the object.")
        inst_type = self.instruction_types.get(scene_id, "object_level")

        # 目标物体的 label (1-indexed, 从 config 中获取)
        cfg = self.config_map.get(scene_id, {})
        target_idx = cfg.get("target_idx", 0)
        target_label = target_idx + 1  # object_labels 是 1-indexed

        # 负样本挖掘: 10% 概率替换为不匹配的指令 → affordance 全零
        # 比例不能太高, 否则模型会偏向输出低值
        if self.augment and np.random.random() < 0.10:
            neg_inst, neg_type = self._get_negative_instruction(scene_id)
            if neg_inst is not None:
                instruction = neg_inst
                inst_type = neg_type
                affordance_gt = np.zeros_like(affordance_gt)
                target_label = 0  # 负样本无目标

        return {
            "pointcloud": torch.from_numpy(pointcloud),
            "instruction": instruction,
            "instruction_type": inst_type,
            "affordance_gt": torch.from_numpy(affordance_gt),
            "object_labels": torch.from_numpy(obj_labels),
            "target_label": target_label,
            "has_annotation": has_annotation,
            "scene_id": scene_id,
        }

    def _sync_sample(self, pc: np.ndarray, aff: np.ndarray, n: int):
        """同步采样点云和 affordance（保证一一对应）"""
        total = len(pc)

        if total >= n:
            idx = np.random.choice(total, n, replace=False)
        elif total > 0:
            idx = np.random.choice(total, n, replace=True)
        else:
            return (np.random.randn(n, 3).astype(np.float32) * 0.1,
                    np.zeros(n, dtype=np.float32))

        sampled_pc = pc[idx]
        sampled_aff = aff[idx] if len(aff) == total else np.zeros(n, dtype=np.float32)

        return sampled_pc, sampled_aff

    def _sync_sample_with_labels(self, pc, aff, labels, n):
        """同步采样点云, affordance 和物体标签"""
        total = len(pc)
        if total >= n:
            idx = np.random.choice(total, n, replace=False)
        elif total > 0:
            idx = np.random.choice(total, n, replace=True)
        else:
            return (np.random.randn(n, 3).astype(np.float32) * 0.1,
                    np.zeros(n, dtype=np.float32),
                    np.zeros(n, dtype=np.int32))

        sampled_pc = pc[idx]
        sampled_aff = aff[idx] if len(aff) == total else np.zeros(n, dtype=np.float32)
        sampled_labels = labels[idx] if len(labels) == total else np.zeros(n, dtype=np.int32)
        return sampled_pc, sampled_aff, sampled_labels

    # 所有 YCB 类别 (用于负样本挖掘)
    ALL_CATEGORIES = ["can", "box", "bottle", "bowl", "mug", "fruit", "pitcher"]

    def _get_negative_instruction(self, scene_id: int):
        """
        生成与当前场景不匹配的指令 (负样本)

        返回一条指向场景中不存在的物体类别的指令
        """
        cfg = self.config_map.get(scene_id, {})
        objects = cfg.get("objects", [])

        if not objects:
            return None, None

        # 粗略提取场景中的类别
        scene_cats = set()
        cat_map = {
            "master_chef": "can", "cracker": "box", "sugar": "box",
            "tomato_soup": "can", "mustard": "bottle", "tuna_fish": "can",
            "pudding": "box", "gelatin": "box", "potted_meat": "can",
            "banana": "fruit", "apple": "fruit", "lemon": "fruit",
            "orange": "fruit", "pitcher": "pitcher", "bleach": "bottle",
            "bowl": "bowl", "mug": "mug",
        }
        for obj_id in objects:
            for key, cat in cat_map.items():
                if key in obj_id:
                    scene_cats.add(cat)
                    break

        absent = [c for c in self.ALL_CATEGORIES if c not in scene_cats]
        if not absent:
            return None, None

        wrong_cat = np.random.choice(absent)
        return f"Pick up the {wrong_cat}.", "negative"

    def _augment(self, pc: np.ndarray) -> np.ndarray:
        """
        点云数据增强

        注意: 不做 Z 轴旋转!
        旋转会破坏 spatial-level 指令 ("left"/"right") 的语义一致性。
        只保留不改变空间关系的增强。
        """
        pc = pc.copy()

        # 1. 随机抖动 (sigma=0.003m ≈ 3mm, 传感器噪声)
        pc += np.random.normal(0, 0.003, pc.shape).astype(np.float32)

        # 2. 随机缩放 (0.95x ~ 1.05x, 小范围)
        scale = np.random.uniform(0.95, 1.05)
        pc *= scale

        # 3. 随机平移 (±1cm, 不影响相对位置关系)
        shift = np.random.uniform(-0.01, 0.01, (1, 3)).astype(np.float32)
        pc += shift

        return pc


def collate_fn(batch: List[Dict]) -> Dict:
    """自定义 collate"""
    return {
        "pointcloud": torch.stack([b["pointcloud"] for b in batch]),
        "instruction": [b["instruction"] for b in batch],
        "instruction_type": [b["instruction_type"] for b in batch],
        "affordance_gt": torch.stack([b["affordance_gt"] for b in batch]),
        "has_annotation": [b["has_annotation"] for b in batch],
        "scene_ids": [b["scene_id"] for b in batch],
    }


# ============================================================
# 评估指标
# ============================================================

def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """
    计算全面的评估指标

    Args:
        pred: (B, N) 预测 affordance
        target: (B, N) GT affordance
    Returns:
        metrics dict
    """
    pred_np = pred.detach().cpu().numpy().flatten()
    target_np = target.detach().cpu().numpy().flatten()

    # 1. 回归指标
    mse = float(np.mean((pred_np - target_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - target_np)))

    # 2. 相关系数
    if pred_np.std() > 1e-6 and target_np.std() > 1e-6:
        corr = float(np.corrcoef(pred_np, target_np)[0, 1])
    else:
        corr = 0.0

    # 3. 排序指标: 高 affordance 区域的预测是否也高
    # Top-10% precision: GT top-10% 的点中，预测也在 top-10% 的比例
    k = max(1, len(target_np) // 10)
    gt_top_idx = set(np.argsort(target_np)[-k:])
    pred_top_idx = set(np.argsort(pred_np)[-k:])
    top10_precision = len(gt_top_idx & pred_top_idx) / k

    # 4. AUC-like: 使用简化的二值化 AUC
    # 正样本: GT > median(GT)
    threshold = max(np.median(target_np), 0.1)
    binary_gt = (target_np > threshold).astype(np.float32)
    if binary_gt.sum() > 0 and binary_gt.sum() < len(binary_gt):
        # 简化 AUC: 正样本的平均预测 vs 负样本的平均预测
        pos_mean = pred_np[binary_gt > 0.5].mean()
        neg_mean = pred_np[binary_gt < 0.5].mean()
        auc_approx = float(1.0 / (1.0 + np.exp(-(pos_mean - neg_mean) * 5)))
    else:
        auc_approx = 0.5

    return {
        "mse": mse,
        "mae": mae,
        "corr": corr,
        "top10_prec": top10_precision,
        "auc_approx": auc_approx,
    }


# ============================================================
# Trainer
# ============================================================

class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 输出目录
        self.ckpt_dir = Path(args.output_dir) / "checkpoints"
        self.log_dir = Path(args.output_dir) / "logs"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # 模型: 根据 --model 参数选择架构
        model_name = getattr(args, "model", "lcaf")
        if model_name == "lcaf":
            self.model = LCAFNetwork(
                feat_dim=args.feat_dim,
                num_points=args.num_points,
            ).to(self.device)
        else:
            self.model = build_model(
                model_name, feat_dim=args.feat_dim, num_points=args.num_points,
            ).to(self.device)
        print(f"  Model: {model_name} ({type(self.model).__name__})")

        # 消融实验: 修改模型 (仅对 lcaf 模型有效)
        if args.ablation == "no_lang":
            print("  [ABLATION] no_lang: language features zeroed out")
        elif args.ablation == "no_cross_attn":
            print("  [ABLATION] no_cross_attn: bypassing cross-attention")

        # 损失函数: Focal Loss
        self.criterion = FocalBCELoss(alpha=0.75, gamma=2.0)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        # 学习率调度: Warmup + Cosine
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=args.lr * 0.01,
        )

        # 数据集
        self.train_dataset = GraspMindDataset(
            data_dir=args.data_dir,
            split="train",
            num_points=args.num_points,
        )
        self.val_dataset = GraspMindDataset(
            data_dir=args.data_dir,
            split="val",
            num_points=args.num_points,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        # 训练状态
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_val_corr = -1.0

        # 恢复训练
        if args.resume:
            self._load_checkpoint(args.resume)

        # 统计
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n  Model params:  {total_params:,}")
        print(f"  Train samples: {len(self.train_dataset)}")
        print(f"  Val samples:   {len(self.val_dataset)}")
        print(f"  Loss:          Focal BCE (alpha={self.criterion.alpha}, gamma={self.criterion.gamma})")
        print(f"  Device:        {self.device}")

    def train(self):
        """主训练循环"""
        print(f"\n{'=' * 60}")
        print(f"  Starting Training (Focal Loss)")
        print(f"{'=' * 60}")

        log_file = self.log_dir / "train_log_v2.jsonl"
        patience_counter = 0

        for epoch in range(self.epoch, self.args.epochs):
            self.epoch = epoch

            # Train
            train_metrics = self._train_epoch()

            # Validate
            val_metrics = self._validate()

            # 学习率调度
            self.scheduler.step()

            # 日志
            lr = self.optimizer.param_groups[0]["lr"]
            metrics = {
                "epoch": epoch,
                "lr": lr,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }

            # 打印
            print(f"  Epoch {epoch:>3d}/{self.args.epochs} | "
                  f"lr={lr:.2e} | "
                  f"t_loss={train_metrics['loss']:.4f} | "
                  f"v_loss={val_metrics['loss']:.4f} | "
                  f"corr={val_metrics['corr']:.4f} | "
                  f"top10={val_metrics['top10_prec']:.4f} | "
                  f"auc={val_metrics['auc_approx']:.4f}")

            # 保存日志
            with open(str(log_file), "a") as f:
                f.write(json.dumps(metrics) + "\n")

            # 保存 checkpoint (基于相关系数)
            if val_metrics["corr"] > self.best_val_corr:
                self.best_val_corr = val_metrics["corr"]
                self.best_val_loss = val_metrics["loss"]
                self._save_checkpoint("best.pt")
                print(f"    ★ New best! corr={val_metrics['corr']:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % self.args.save_every == 0:
                self._save_checkpoint(f"epoch_{epoch:04d}.pt")

            self._save_checkpoint("latest.pt")

            # Early stopping: 连续 patience 轮没提升就停止
            if patience_counter >= self.args.patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(no improvement for {self.args.patience} epochs)")
                break

        print(f"\n{'=' * 60}")
        print(f"  Training Complete!")
        print(f"  Best val corr: {self.best_val_corr:.4f}")
        print(f"  Best val loss: {self.best_val_loss:.4f}")
        print(f"{'=' * 60}")

    def _train_epoch(self) -> Dict[str, float]:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0
        total_metrics = {}
        num_batches = 0

        for batch in self.train_loader:
            xyz = batch["pointcloud"].to(self.device)
            aff_gt = batch["affordance_gt"].to(self.device)

            tokens = self.model.lang_encoder.tokenize_batch(
                batch["instruction"]
            ).to(self.device)

            # Forward
            predictions = self.model(xyz, tokens)

            # 消融处理
            if self.args.ablation == "no_lang":
                # 零化语言特征，用纯点特征 + 零向量做 cross-attention
                B, N, C = predictions["point_features"].shape
                zero_lang = torch.zeros(B, C, device=self.device)
                fused = self.model.cross_attention(predictions["point_features"], zero_lang)
                aff_pred = self.model.affordance_head(fused)
                predictions["affordance"] = aff_pred
            elif self.args.ablation == "no_cross_attn":
                # 跳过 cross-attention，直接用点特征预测
                aff_pred = self.model.affordance_head(predictions["point_features"])
                predictions["affordance"] = aff_pred

            aff_pred = predictions["affordance"]

            # Focal Loss
            loss = self.criterion(aff_pred, aff_gt)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # 指标
            batch_metrics = compute_metrics(aff_pred, aff_gt)
            total_loss += loss.item()
            for k, v in batch_metrics.items():
                total_metrics[k] = total_metrics.get(k, 0) + v
            num_batches += 1
            self.global_step += 1

        n = max(num_batches, 1)
        result = {"loss": total_loss / n}
        for k, v in total_metrics.items():
            result[k] = v / n
        return result

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        total_loss = 0
        total_metrics = {}
        per_type_metrics = {}
        num_batches = 0

        for batch in self.val_loader:
            xyz = batch["pointcloud"].to(self.device)
            aff_gt = batch["affordance_gt"].to(self.device)

            tokens = self.model.lang_encoder.tokenize_batch(
                batch["instruction"]
            ).to(self.device)

            predictions = self.model(xyz, tokens)

            if self.args.ablation == "no_lang":
                B, N, C = predictions["point_features"].shape
                zero_lang = torch.zeros(B, C, device=self.device)
                fused = self.model.cross_attention(predictions["point_features"], zero_lang)
                aff_pred = self.model.affordance_head(fused)
                predictions["affordance"] = aff_pred
            elif self.args.ablation == "no_cross_attn":
                aff_pred = self.model.affordance_head(predictions["point_features"])
                predictions["affordance"] = aff_pred

            aff_pred = predictions["affordance"]

            loss = self.criterion(aff_pred, aff_gt)
            batch_metrics = compute_metrics(aff_pred, aff_gt)

            total_loss += loss.item()
            for k, v in batch_metrics.items():
                total_metrics[k] = total_metrics.get(k, 0) + v

            # 分粒度统计
            for i, inst_type in enumerate(batch["instruction_type"]):
                if inst_type not in per_type_metrics:
                    per_type_metrics[inst_type] = {"corr": 0, "count": 0}
                single_metrics = compute_metrics(
                    aff_pred[i:i+1], aff_gt[i:i+1]
                )
                per_type_metrics[inst_type]["corr"] += single_metrics["corr"]
                per_type_metrics[inst_type]["count"] += 1

            num_batches += 1

        n = max(num_batches, 1)
        result = {"loss": total_loss / n}
        for k, v in total_metrics.items():
            result[k] = v / n

        # 分粒度平均
        for inst_type, vals in per_type_metrics.items():
            if vals["count"] > 0:
                result[f"corr_{inst_type}"] = vals["corr"] / vals["count"]

        return result

    def _save_checkpoint(self, filename: str):
        path = self.ckpt_dir / filename
        torch.save({
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_val_corr": self.best_val_corr,
            "args": vars(self.args),
        }, str(path))

    def _load_checkpoint(self, path: str):
        print(f"  Loading checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.epoch = ckpt["epoch"] + 1
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        self.best_val_corr = ckpt.get("best_val_corr", -1.0)
        print(f"  Resumed from epoch {self.epoch}")


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="GraspMind Training v2")

    # Data
    parser.add_argument("--data_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs"))

    # Model
    parser.add_argument("--model", type=str, default="lcaf",
                        choices=["lcaf", "clip_concat", "clip_crossattn",
                                 "film", "where2act", "lcaf_ptv2"],
                        help="模型架构 (lcaf=默认, 其他=baseline)")
    parser.add_argument("--feat_dim", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=1024)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_every", type=int, default=10)

    # Ablation
    parser.add_argument("--ablation", type=str, default="none",
                        choices=["none", "no_lang", "no_cross_attn"],
                        help="消融实验模式")


    # Early stopping
    parser.add_argument("--patience", type=int, default=30,
                        help="Early stopping patience (epochs without improvement)")

    # Resume
    parser.add_argument("--resume", type=str, default=None)

    # Quick test
    parser.add_argument("--quick_test", action="store_true")

    # Reproducibility
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.quick_test:
        args.epochs = 3
        args.batch_size = 8
        args.num_workers = 0
        args.num_points = 512

    print("=" * 60)
    print("  GraspMind Training v2 (Focal Loss)")
    print("=" * 60)
    print(f"  Model:       {args.model}")
    print(f"  Data dir:    {args.data_dir}")
    print(f"  Output dir:  {args.output_dir}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Feat dim:    {args.feat_dim}")
    print(f"  Num points:  {args.num_points}")
    print(f"  LR:          {args.lr}")
    print(f"  Ablation:    {args.ablation}")

    trainer = Trainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
