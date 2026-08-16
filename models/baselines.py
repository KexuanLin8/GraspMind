"""
GraspMind - Baseline Models for Ablation & Comparison

Baseline 1: CLIPConcatNetwork
    CLIP text encoder + PointNet++ + simple concatenation (no cross-attention)
    → 测试我们的 cross-attention 融合是否优于 naive concat

Baseline 2: CLIPCrossAttnNetwork
    CLIP text encoder + PointNet++ + cross-attention (same fusion as ours)
    → 测试我们的轻量语言编码器 vs 预训练 CLIP 的差异

Baseline 3: FiLMNetwork
    Our language encoder + PointNet++ + FiLM conditioning (no cross-attention)
    → 测试 cross-attention vs FiLM 融合策略

Baseline 4: Where2ActNetwork
    PointNet++ only, no language input → predict general graspability
    → 经典无语言 affordance baseline

所有模型保持相同接口:
    forward(xyz, lang_tokens) → {"affordance": (B,N), ...}
    与 LCAFNetwork 兼容，可直接复用训练脚本
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

from .lcaf_network import (
    PointNetPPBackbone,
    LanguageEncoder,
    AffordanceHead,
    GraspPoseHead,
    CrossAttentionFusion,
)


# ============================================================
# CLIP Text Encoder Wrapper
# ============================================================

class CLIPTextEncoder(nn.Module):
    """
    CLIP text encoder wrapper.

    优先使用 HuggingFace transformers 的 CLIP;
    如果不可用，回退到和 LanguageEncoder 相同维度的随机初始化 Transformer
    (仅用于代码测试，实验必须装好 transformers).
    """

    def __init__(self, feat_dim: int = 256, freeze: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.freeze = freeze
        self._clip_available = False

        clip_source = os.environ.get(
            "GRASPMIND_CLIP_MODEL", "openai/clip-vit-base-patch32"
        )
        try:
            from transformers import CLIPModel, CLIPTokenizer
            self.clip_model = CLIPModel.from_pretrained(clip_source)
            self.clip_tokenizer = CLIPTokenizer.from_pretrained(clip_source)
            self.clip_dim = self.clip_model.config.text_config.hidden_size  # 512
            self.proj = nn.Linear(self.clip_dim, feat_dim)

            if freeze:
                for p in self.clip_model.parameters():
                    p.requires_grad = False

            self._clip_available = True
            print(f"  [CLIPTextEncoder] Loaded CLIP (dim={self.clip_dim} → {feat_dim})")

        except (ImportError, OSError, ValueError) as e:
            if os.environ.get("GRASPMIND_ALLOW_CLIP_FALLBACK", "0") != "1":
                raise RuntimeError(
                    f"Failed to load CLIP from '{clip_source}'. Install the pinned "
                    "dependencies, allow Hugging Face downloads, or set "
                    "GRASPMIND_CLIP_MODEL to a local CLIP directory."
                ) from e
            print(f"  [CLIPTextEncoder] CLIP unavailable ({e}); using test-only fallback")
            # Fallback: 和 LanguageEncoder 相同结构
            self._fallback = LanguageEncoder(feat_dim=feat_dim)
            self.proj = nn.Identity()

    @property
    def clip_available(self):
        return self._clip_available

    def tokenize(self, text: str, max_len: int = 64) -> torch.Tensor:
        """兼容 LanguageEncoder.tokenize() 接口"""
        if self._clip_available:
            tokens = self.clip_tokenizer(
                text, return_tensors="pt", padding="max_length",
                max_length=max_len, truncation=True,
            )
            return tokens["input_ids"].squeeze(0)  # (L,)
        else:
            return self._fallback.tokenize(text, max_len)

    def tokenize_batch(self, texts: List[str], max_len: int = 64) -> torch.Tensor:
        """批量 tokenize"""
        if self._clip_available:
            tokens = self.clip_tokenizer(
                texts, return_tensors="pt", padding="max_length",
                max_length=max_len, truncation=True,
            )
            return tokens["input_ids"]  # (B, L)
        else:
            return self._fallback.tokenize_batch(texts, max_len)

    def _get_attention_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """获取 attention mask (CLIP pad_token_id 可能不是 0)"""
        if self._clip_available:
            pad_id = self.clip_tokenizer.pad_token_id or 0
            return (token_ids != pad_id).long()
        return (token_ids != 0).long()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            cls_feat: (B, feat_dim)
        """
        if self._clip_available:
            attention_mask = self._get_attention_mask(token_ids)
            with torch.set_grad_enabled(not self.freeze):
                outputs = self.clip_model.text_model(
                    input_ids=token_ids,
                    attention_mask=attention_mask,
                )
                # pooler_output: (B, clip_dim) — CLS token 经过池化
                cls_feat = outputs.pooler_output  # (B, clip_dim)
            return self.proj(cls_feat)  # (B, feat_dim)
        else:
            return self._fallback(token_ids)

    def encode_with_sequence(self, token_ids: torch.Tensor):
        """
        返回 CLS + 完整序列 (兼容 CrossAttentionFusion 接口).

        Returns:
            cls_feat: (B, feat_dim)
            full_seq: (B, L, feat_dim)
            pad_mask: (B, L)
        """
        if self._clip_available:
            attention_mask = self._get_attention_mask(token_ids)
            with torch.set_grad_enabled(not self.freeze):
                outputs = self.clip_model.text_model(
                    input_ids=token_ids,
                    attention_mask=attention_mask,
                )
                # outputs.last_hidden_state: (B, L, clip_dim)
                # outputs.pooler_output: (B, clip_dim)
                full_seq = self.proj(outputs.last_hidden_state)  # (B, L, feat_dim)
                cls_feat = self.proj(outputs.pooler_output)      # (B, feat_dim)
            pad_mask = (attention_mask == 0)  # True = pad
            return cls_feat, full_seq, pad_mask
        else:
            return self._fallback.encode_with_sequence(token_ids)


# ============================================================
# Baseline 1: CLIP + Concatenation
# ============================================================

class CLIPConcatNetwork(nn.Module):
    """
    Baseline: CLIP text encoder + PointNet++ + simple concatenation.

    融合策略: 将 CLIP CLS 向量广播到每个点, 和点特征拼接,
    通过 MLP 降维 → affordance head.

    对比意义: 测试 naive concat vs our cross-attention.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024,
                 freeze_clip: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)
        self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=freeze_clip)

        # 拼接后降维: 2*feat_dim → feat_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
        )

        self.affordance_head = AffordanceHead(feat_dim=feat_dim)
        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        B, N, _ = xyz.shape

        # 1. Point features
        point_feat = self.point_backbone(xyz)  # (B, N, C)

        # 2. Language features (CLS vector only)
        lang_feat = self.lang_encoder(lang_tokens)  # (B, C)

        # 3. Concat fusion: broadcast lang to each point
        lang_broadcast = lang_feat.unsqueeze(1).expand(-1, N, -1)  # (B, N, C)
        concat = torch.cat([point_feat, lang_broadcast], dim=-1)   # (B, N, 2C)
        fused_feat = self.fusion_mlp(concat)  # (B, N, C)

        # 4. Prediction heads
        affordance = self.affordance_head(fused_feat)
        grasp_poses = self.grasp_head(fused_feat, xyz)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": fused_feat,
        }


# ============================================================
# Baseline 2: CLIP + Cross-Attention (same fusion as ours)
# ============================================================

class CLIPCrossAttnNetwork(nn.Module):
    """
    Baseline: CLIP text encoder + PointNet++ + cross-attention.

    和我们的 LCAFNetwork 只有语言编码器不同 (CLIP vs 自训练).
    对比意义: 测试预训练 CLIP 语言特征 vs 轻量端到端编码器.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024,
                 freeze_clip: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)
        self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=freeze_clip)
        self.cross_attention = CrossAttentionFusion(feat_dim=feat_dim)
        self.affordance_head = AffordanceHead(feat_dim=feat_dim)
        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        point_feat = self.point_backbone(xyz)
        lang_feat, lang_seq, lang_pad_mask = self.lang_encoder.encode_with_sequence(
            lang_tokens
        )
        fused_feat = self.cross_attention(
            point_feat, lang_seq, key_padding_mask=lang_pad_mask
        )
        affordance = self.affordance_head(fused_feat)
        grasp_poses = self.grasp_head(fused_feat, xyz)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": fused_feat,
        }


# ============================================================
# Baseline 3: FiLM Conditioning
# ============================================================

class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM).

    给定语言特征, 预测仿射变换参数 γ, β, 对每个点特征做:
        h = γ * point_feat + β

    Ref: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", AAAI 2018
    """

    def __init__(self, feat_dim: int):
        super().__init__()
        # 从语言特征预测 γ 和 β
        self.gamma_net = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
        )
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, point_feat: torch.Tensor, lang_feat: torch.Tensor
                ) -> torch.Tensor:
        """
        Args:
            point_feat: (B, N, C)
            lang_feat: (B, C) CLS feature
        Returns:
            modulated: (B, N, C)
        """
        gamma = self.gamma_net(lang_feat).unsqueeze(1) + 1.0  # (B, 1, C), init ≈ 1
        beta = self.beta_net(lang_feat).unsqueeze(1)           # (B, 1, C), init ≈ 0
        return self.norm(gamma * point_feat + beta)


class FiLMFusion(nn.Module):
    """多层 FiLM conditioning"""

    def __init__(self, feat_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([FiLMLayer(feat_dim) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feat_dim, feat_dim * 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(feat_dim * 2, feat_dim),
                nn.Dropout(0.1),
            )
            for _ in range(num_layers)
        ])

    def forward(self, point_feat: torch.Tensor, lang_feat: torch.Tensor
                ) -> torch.Tensor:
        x = point_feat
        for film, ffn in zip(self.layers, self.ffns):
            x = film(x, lang_feat) + x  # residual
            x = ffn(x) + x
        return x


class FiLMNetwork(nn.Module):
    """
    Baseline: Our language encoder + PointNet++ + FiLM conditioning.

    和 LCAFNetwork 只有融合策略不同 (FiLM vs cross-attention).
    对比意义: 测试 feature modulation vs attention-based fusion.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)
        self.lang_encoder = LanguageEncoder(feat_dim=feat_dim)
        self.film_fusion = FiLMFusion(feat_dim=feat_dim, num_layers=2)
        self.affordance_head = AffordanceHead(feat_dim=feat_dim)
        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        point_feat = self.point_backbone(xyz)
        lang_feat = self.lang_encoder(lang_tokens)  # (B, C) CLS only
        fused_feat = self.film_fusion(point_feat, lang_feat)
        affordance = self.affordance_head(fused_feat)
        grasp_poses = self.grasp_head(fused_feat, xyz)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": fused_feat,
        }


# ============================================================
# Baseline 4: Where2Act-style (No Language)
# ============================================================

class Where2ActNetwork(nn.Module):
    """
    Baseline: geometry-only affordance prediction, no language.

    类似 Where2Act (Mo et al., ICCV 2021):
    仅从点云几何结构预测通用 graspability, 不接受语言输入.

    对比意义: 语言条件化 vs 纯几何 affordance 的差异.

    注: forward 仍接受 lang_tokens 参数 (为了接口兼容), 但忽略它.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)

        # Where2Act 用更深的 MLP head
        self.affordance_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

        # 虚拟语言编码器 (仅用于兼容 tokenize 接口)
        self.lang_encoder = LanguageEncoder(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        point_feat = self.point_backbone(xyz)  # (B, N, C)

        # 不使用语言特征
        affordance = torch.sigmoid(self.affordance_head(point_feat).squeeze(-1))
        grasp_poses = self.grasp_head(point_feat, xyz)

        # 返回零语言特征 (兼容训练脚本)
        B = xyz.shape[0]
        lang_feat = torch.zeros(B, self.feat_dim, device=xyz.device)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": point_feat,  # no fusion
        }


# ============================================================
# Backbone Alternative: Point Transformer V2
# ============================================================

def _gather_knn(feat: torch.Tensor, knn_idx: torch.Tensor) -> torch.Tensor:
    """
    显存高效的 KNN 特征采集.

    避免创建 (B, N, N, C) 的中间张量, 改用 (B, N*k, C) 的 flat gather.

    Args:
        feat: (B, N, C)
        knn_idx: (B, N, k) 邻居索引
    Returns:
        neighbor_feat: (B, N, k, C)
    """
    B, N, C = feat.shape
    k = knn_idx.shape[-1]
    # Flatten: (B, N, k) → (B, N*k)
    flat_idx = knn_idx.reshape(B, N * k)
    # Gather: (B, N*k, C)
    gathered = torch.gather(
        feat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, C)
    )
    return gathered.reshape(B, N, k, C)


class PointTransformerBlock(nn.Module):
    """
    Point Transformer V2 核心模块: 带位置编码的局部自注意力.

    Ref: Wu et al., "Point Transformer V2", NeurIPS 2022

    显存优化:
    - KNN gather 使用 flat index, 避免 (B, N, N, C) 中间张量
    - 先投影 Q/K/V, 再 gather 邻居 (减少 gather 次数)
    - 总显存: O(B*N*k*C) 而非 O(B*N*N*C)
    """

    def __init__(self, feat_dim: int, num_heads: int = 4, k_neighbors: int = 16):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.k = k_neighbors
        self.head_dim = feat_dim // num_heads

        # Q, K, V 投影
        self.q_proj = nn.Linear(feat_dim, feat_dim)
        self.k_proj = nn.Linear(feat_dim, feat_dim)
        self.v_proj = nn.Linear(feat_dim, feat_dim)
        self.out_proj = nn.Linear(feat_dim, feat_dim)

        # Relative Position Encoding: 3D offset → attention bias
        self.rpe_mlp = nn.Sequential(
            nn.Linear(3, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 2, num_heads),
        )

        # FFN
        self.norm1 = nn.LayerNorm(feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.Dropout(0.1),
        )

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: (B, N, 3) point positions
            feat: (B, N, C) point features
        Returns:
            out: (B, N, C) updated features
        """
        B, N, C = feat.shape
        k = min(self.k, N)

        # KNN: 使用 cdist + topk (显存 = B*N*N*4 bytes, N=1024 → ~4MB/sample, 可接受)
        dists = torch.cdist(xyz, xyz)  # (B, N, N)
        _, knn_idx = dists.topk(k, dim=-1, largest=False)  # (B, N, k)
        del dists  # 释放 N*N 矩阵

        # 邻居坐标 (显存高效 gather)
        neighbor_xyz = _gather_knn(xyz, knn_idx)  # (B, N, k, 3)
        rel_pos = neighbor_xyz - xyz.unsqueeze(2)  # (B, N, k, 3)

        # Self-Attention: 先投影全部点, 再 gather 邻居 (只 gather 2 次而非 3 次)
        x = self.norm1(feat)
        q_all = self.q_proj(x)   # (B, N, C)
        k_all = self.k_proj(x)   # (B, N, C)
        v_all = self.v_proj(x)   # (B, N, C)

        k_feat = _gather_knn(k_all, knn_idx)  # (B, N, k, C)
        v_feat = _gather_knn(v_all, knn_idx)  # (B, N, k, C)

        # Multi-head reshape
        q = q_all.view(B, N, 1, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # (B, N, num_heads, 1, head_dim)
        k_feat = k_feat.view(B, N, k, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # (B, N, num_heads, k, head_dim)
        v_feat = v_feat.view(B, N, k, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # (B, N, num_heads, k, head_dim)

        # Attention scores
        attn = (q @ k_feat.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # (B, N, num_heads, 1, k)

        # RPE bias
        rpe_bias = self.rpe_mlp(rel_pos)  # (B, N, k, num_heads)
        rpe_bias = rpe_bias.permute(0, 1, 3, 2).unsqueeze(3)  # (B, N, num_heads, 1, k)
        attn = attn + rpe_bias

        attn = F.softmax(attn, dim=-1)

        # Weighted sum
        out = (attn @ v_feat).squeeze(3)  # (B, N, num_heads, head_dim)
        out = out.reshape(B, N, C)
        out = self.out_proj(out)

        # Residual + FFN
        feat = feat + out
        feat = feat + self.ffn(self.norm2(feat))

        return feat


class PointTransformerV2Backbone(nn.Module):
    """
    Point Transformer V2 Backbone (simplified).

    结构:
    1. 初始嵌入: 3D coords → feat_dim
    2. 多层 PointTransformerBlock (local self-attention with RPE)
    3. 逐层下采样 + 上采样 (U-Net 结构, 和 PointNet++ 类似)

    Output: (B, N, feat_dim) per-point features

    简化点:
    - 使用 random sampling 代替 Grid Pooling (PTv2 原版用 grid pooling)
    - 3 层 encoder + 3 层 decoder (原版更深)
    """

    def __init__(self, feat_dim: int = 256, num_blocks: int = 3,
                 num_heads: int = 4, k_neighbors: int = 16):
        super().__init__()
        self.feat_dim = feat_dim

        # 初始嵌入
        self.input_embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, feat_dim),
            nn.LayerNorm(feat_dim),
        )

        # Encoder: 3 stages, 逐步下采样
        dims = [feat_dim, feat_dim, feat_dim * 2]
        self.enc_blocks = nn.ModuleList()
        self.enc_downs = nn.ModuleList()

        for i in range(num_blocks):
            self.enc_blocks.append(
                PointTransformerBlock(dims[i], num_heads, k_neighbors)
            )
            if i < num_blocks - 1:
                self.enc_downs.append(
                    nn.Linear(dims[i], dims[i + 1])
                )

        # Decoder: 逐步上采样 (简化: 3NN interpolation + MLP)
        self.dec_mlps = nn.ModuleList()
        for i in range(num_blocks - 1, 0, -1):
            self.dec_mlps.append(nn.Sequential(
                nn.Linear(dims[i] + dims[i - 1], dims[i - 1]),
                nn.LayerNorm(dims[i - 1]),
                nn.GELU(),
                nn.Linear(dims[i - 1], dims[i - 1]),
            ))

        # 最终投影
        self.output_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
        )

        # 下采样比例
        self.downsample_ratios = [0.5, 0.25]  # N → N/2 → N/4

    def _downsample(self, xyz, feat, ratio):
        """Random downsampling (简化版 grid pooling)"""
        B, N, _ = xyz.shape
        n_new = max(int(N * ratio), 1)
        idx = torch.randint(0, N, (B, n_new), device=xyz.device)
        new_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        new_feat = torch.gather(feat, 1, idx.unsqueeze(-1).expand(-1, -1, feat.shape[-1]))
        return new_xyz, new_feat, idx

    def _upsample(self, xyz_fine, xyz_coarse, feat_fine, feat_coarse):
        """3-NN interpolation upsampling"""
        dists = torch.cdist(xyz_fine, xyz_coarse)  # (B, N_fine, N_coarse)
        dists, idx = dists.topk(3, dim=-1, largest=False)
        dists = torch.clamp(dists, min=1e-8)
        weights = 1.0 / dists
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Weighted sum
        B, N_fine, _ = xyz_fine.shape
        interp = torch.zeros(B, N_fine, feat_coarse.shape[-1], device=xyz_fine.device)
        for i in range(3):
            gathered = torch.gather(
                feat_coarse, 1,
                idx[:, :, i:i + 1].expand(-1, -1, feat_coarse.shape[-1])
            )
            interp += weights[:, :, i:i + 1] * gathered

        # Concat with fine features + MLP
        return torch.cat([interp, feat_fine], dim=-1)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: (B, N, 3)
        Returns:
            features: (B, N, feat_dim)
        """
        # Initial embedding
        feat = self.input_embed(xyz)  # (B, N, feat_dim)

        # Encoder
        enc_xyz = [xyz]
        enc_feat = [feat]

        for i, block in enumerate(self.enc_blocks):
            feat = block(enc_xyz[-1], feat)
            enc_feat[-1] = feat  # update after attention

            if i < len(self.enc_downs):
                # Downsample
                new_xyz, new_feat, _ = self._downsample(
                    enc_xyz[-1], feat, self.downsample_ratios[i]
                )
                new_feat = self.enc_downs[i](new_feat)
                enc_xyz.append(new_xyz)
                enc_feat.append(new_feat)
                feat = new_feat

        # Decoder
        dec_idx = 0
        for i in range(len(enc_xyz) - 1, 0, -1):
            upsampled = self._upsample(
                enc_xyz[i - 1], enc_xyz[i],
                enc_feat[i - 1], enc_feat[i]
            )
            feat = self.dec_mlps[dec_idx](upsampled)
            enc_feat[i - 1] = feat
            dec_idx += 1

        return self.output_proj(feat)  # (B, N, feat_dim)


# ============================================================
# LCAFNetwork with Point Transformer V2 backbone
# ============================================================

class LCAFNetworkPTv2(nn.Module):
    """
    LCAFNetwork 变体: 用 Point Transformer V2 替换 PointNet++.
    其余所有组件 (语言编码器, Cross-Attention, 预测头) 保持不变.

    对比意义: 3D backbone 的选择对性能的影响; 框架 backbone-agnostic 特性.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = PointTransformerV2Backbone(feat_dim=feat_dim)
        self.lang_encoder = LanguageEncoder(feat_dim=feat_dim)
        self.cross_attention = CrossAttentionFusion(feat_dim=feat_dim)
        self.affordance_head = AffordanceHead(feat_dim=feat_dim)
        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        point_feat = self.point_backbone(xyz)
        lang_feat, lang_seq, lang_pad_mask = self.lang_encoder.encode_with_sequence(
            lang_tokens
        )
        fused_feat = self.cross_attention(
            point_feat, lang_seq, key_padding_mask=lang_pad_mask
        )
        affordance = self.affordance_head(fused_feat)
        grasp_poses = self.grasp_head(fused_feat, xyz)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": fused_feat,
        }


# ============================================================
# Model Registry
# ============================================================

MODEL_REGISTRY = {
    "lcaf":            None,  # 默认, 在 train 中直接用 LCAFNetwork
    "clip_concat":     CLIPConcatNetwork,
    "clip_crossattn":  CLIPCrossAttnNetwork,
    "film":            FiLMNetwork,
    "where2act":       Where2ActNetwork,
    "lcaf_ptv2":       LCAFNetworkPTv2,
}


def build_model(model_name: str, feat_dim: int = 256, num_points: int = 1024,
                **kwargs) -> nn.Module:
    """
    工厂函数: 根据模型名构建模型.

    Args:
        model_name: MODEL_REGISTRY 中的名字
        feat_dim: 特征维度
        num_points: 点云点数
    """
    from .lcaf_network import LCAFNetwork

    if model_name == "lcaf":
        return LCAFNetwork(feat_dim=feat_dim, num_points=num_points)
    elif model_name in MODEL_REGISTRY and MODEL_REGISTRY[model_name] is not None:
        cls = MODEL_REGISTRY[model_name]
        return cls(feat_dim=feat_dim, num_points=num_points, **kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Available: {list(MODEL_REGISTRY.keys())}")


# ============================================================
# Test
# ============================================================

def test_baselines():
    """测试所有 baseline 模型"""
    print("=" * 60)
    print("  Baseline Models Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, N = 2, 512  # small for testing

    for name in ["clip_concat", "film", "where2act", "lcaf_ptv2"]:
        print(f"\n  Testing {name}...")
        model = build_model(name, feat_dim=128, num_points=N).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    Params: {params:,} (trainable: {trainable:,})")

        xyz = torch.randn(B, N, 3, device=device)
        tokens = model.lang_encoder.tokenize_batch(
            ["Pick up the red mug.", "Grasp the bowl."]
        ).to(device)

        with torch.no_grad():
            out = model(xyz, tokens)

        print(f"    Affordance: {out['affordance'].shape}")
        print(f"    Range: [{out['affordance'].min():.3f}, {out['affordance'].max():.3f}]")
        print(f"    OK!")

    print(f"\n{'=' * 60}")
    print(f"  All baselines passed!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    test_baselines()
