"""
GraspMind v2 - Strong Modern Baselines

为了在主表中和近期 (2023-2025) SOTA 方法做公平对比, 实现:

1. **AnyGraspLangFilter** (2023): 几何 SOTA + 简单语言筛选
       - 几何分支: 纯 PointNet++ → graspability score (类似 AnyGrasp/Where2Act)
       - 语言分支: 冻结 CLIP 算 text-image 相似度, 选最匹配物体
       - 融合: graspability × language_match_mask

2. **LGDNet** (Vuong et al. CVPR 2024 / Nguyen et al. 2024 风格):
       - 类似 Language-Driven Grasp Detection
       - 把指令 CLIP 特征通过 hyper-network 生成动态卷积权重
       - 用动态权重对点特征做调制
       - 直接输出 grasp pose, 不需要 affordance 中间步骤

3. **CLIPFusionGraspNet**: CLIP-Fields / F3RM 启发的特征场风格
       - 把 CLIP 特征通过 cross-attention 蒸馏到 3D 点
       - 用蒸馏后的"3D-CLIP 特征"做 grasp prediction

所有 baseline 保持和 LCAFv2 相同的 forward 接口:
    forward(xyz, lang_tokens, rgb=None) → Dict 包含 affordance + grasp_* 字段
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .lcaf_network import PointNetPPBackbone, LanguageEncoder, CrossAttentionFusion
from .baselines import CLIPTextEncoder
from .lcaf_v2 import GraspPoseHeadV2, RGBAwarePointBackbone


# ============================================================
# Baseline 1: AnyGrasp-style + Language Filter
# ============================================================

class AnyGraspLangFilter(nn.Module):
    """
    几何强基线 + 语言筛选.

    设计逻辑 (对应 AnyGrasp + GraspGPT 风格的轻量实现):
    - Step 1: 纯几何 graspability head 给每个点打分
              (模拟 GraspNet/AnyGrasp 的几何抓取检测)
    - Step 2: 用 CLIP 计算 (target_text vs object_text) 的相似度
              这里我们用一个简化版: cross-attention 给每个点一个 lang_relevance 分
              (近似 LERF-TOGO 的 task-oriented selection)
    - Step 3: final_affordance = sigmoid(graspability) * sigmoid(lang_relevance)
    - Grasp head: 同 LCAFv2 的 GraspPoseHeadV2 (基于几何特征)
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024,
                 freeze_clip: bool = True, use_rgb: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points
        self.use_rgb = use_rgb

        # Geometric backbone (RGB-aware)
        self.point_backbone = RGBAwarePointBackbone(feat_dim=feat_dim, use_rgb=use_rgb)

        # CLIP text encoder
        self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=freeze_clip)

        # Geometric graspability head (no lang input — 模拟 AnyGrasp)
        self.graspability_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Language relevance head (单层 cross-attn, 比 LCAF 浅)
        self.lang_relevance_attn = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=4, batch_first=True, dropout=0.1,
        )
        self.lang_relevance_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Grasp pose head (geometry-based, 不依赖语言)
        self.grasp_head = GraspPoseHeadV2(feat_dim=feat_dim)

    def forward(self, xyz: torch.Tensor, lang_tokens: torch.Tensor,
                rgb: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # Geometric features
        point_feat = self.point_backbone(xyz, rgb)  # (B, N, C)

        # Graspability (no lang)
        graspability = torch.sigmoid(self.graspability_head(point_feat).squeeze(-1))  # (B, N)

        # Language features
        lang_cls, lang_seq, lang_mask = self.lang_encoder.encode_with_sequence(lang_tokens)

        # Language relevance (1 layer cross-attn)
        attn_out, _ = self.lang_relevance_attn(
            point_feat, lang_seq, lang_seq,
            key_padding_mask=lang_mask, need_weights=False,
        )
        lang_relevance = torch.sigmoid(self.lang_relevance_head(attn_out).squeeze(-1))  # (B, N)

        # Final affordance = geometry × language
        affordance = graspability * lang_relevance  # (B, N)

        # Grasp head (geometry-only features)
        grasp_out = self.grasp_head(point_feat)

        return {
            "affordance":          affordance,
            "affordance_stage1":   affordance,
            "affordance_stage2":   affordance,
            "graspability":        graspability,
            "lang_relevance":      lang_relevance,
            "point_features":      point_feat,
            "lang_features":       lang_cls,
            "lang_seq":            lang_seq,
            "lang_mask":           lang_mask,
            "fused_features":      attn_out,
            "fused_features_stage1": attn_out,
            "grasp_pos_offset":    grasp_out["pos_offset"],
            "grasp_approach":      grasp_out["approach"],
            "grasp_binormal":      grasp_out["binormal"],
            "grasp_width":         grasp_out["width"],
            "grasp_score":         grasp_out["score"],
            "grasp_rotation":      grasp_out["rotation"],
        }

    @torch.no_grad()
    def predict_grasps(self, xyz, instruction, rgb=None, top_k=10):
        self.eval()
        if xyz.dim() == 2:
            xyz = xyz.unsqueeze(0)
        if rgb is not None and rgb.dim() == 2:
            rgb = rgb.unsqueeze(0)
        tokens = self.lang_encoder.tokenize(instruction).unsqueeze(0).to(xyz.device)
        out = self.forward(xyz, tokens, rgb)
        combined = out["affordance"][0] * out["grasp_score"][0]
        top_vals, top_idx = combined.topk(top_k)
        positions = (xyz[0] + out["grasp_pos_offset"][0])[top_idx]
        return {
            "topk_indices":   top_idx,
            "topk_positions": positions,
            "topk_rotations": out["grasp_rotation"][0, top_idx],
            "topk_widths":    out["grasp_width"][0, top_idx],
            "topk_scores":    top_vals,
            "affordance":     out["affordance"][0],
            "grasp_self_score": out["grasp_score"][0],
        }


# ============================================================
# Baseline 2: LGDNet (Language-Driven Grasp Detection)
# ============================================================

class HyperConv1d(nn.Module):
    """
    HyperNetwork-style 动态 1D 卷积:
    根据语言特征 lang_emb (B, C_lang) 生成 1×1 conv 权重, 对点特征做调制.

    Ref: Vuong et al. 2024, 'Language-Driven Grasp Detection'
    """

    def __init__(self, in_dim: int, out_dim: int, lang_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # 生成权重的 hyper-net
        self.weight_net = nn.Sequential(
            nn.Linear(lang_dim, lang_dim),
            nn.GELU(),
            nn.Linear(lang_dim, in_dim * out_dim),
        )
        self.bias_net = nn.Sequential(
            nn.Linear(lang_dim, lang_dim),
            nn.GELU(),
            nn.Linear(lang_dim, out_dim),
        )

    def forward(self, point_feat: torch.Tensor, lang_emb: torch.Tensor
                ) -> torch.Tensor:
        """
        Args:
            point_feat: (B, N, in_dim)
            lang_emb:   (B, lang_dim) CLS token
        Returns:
            out: (B, N, out_dim)
        """
        B = lang_emb.shape[0]
        W = self.weight_net(lang_emb).view(B, self.in_dim, self.out_dim)  # (B, In, Out)
        b = self.bias_net(lang_emb).unsqueeze(1)  # (B, 1, Out)
        # batched matmul: (B,N,In) @ (B,In,Out) = (B,N,Out)
        return torch.bmm(point_feat, W) + b


class LGDNet(nn.Module):
    """
    Language-Driven Grasp Detection (LGD-style baseline).

    架构:
        PointNet++  ───→  geometric features  (B, N, C)
        CLIP text   ───→  lang_cls (B, C_lang)
                            │
                            ↓ HyperConv (lang-conditioned)
        coarse stage:  (B, N, C') → graspability + lang-relevance
                            │
                            ↓ another HyperConv refinement
        fine stage:   final affordance + 6-DoF grasp pose

    这是 Vuong et al. (CVPR 2024) 'Language-driven Grasp Detection' 和
    Nguyen et al. 2024 思路的精简实现.
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024,
                 freeze_clip: bool = True, use_rgb: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points
        self.use_rgb = use_rgb

        # Backbone
        self.point_backbone = RGBAwarePointBackbone(feat_dim=feat_dim, use_rgb=use_rgb)

        # CLIP encoder (CLS only)
        self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=freeze_clip)

        # Stage 1: coarse hyperconv
        self.hyper_1 = HyperConv1d(feat_dim, feat_dim, lang_dim=feat_dim)
        self.norm_1 = nn.LayerNorm(feat_dim)
        self.ffn_1 = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2), nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim),
        )
        self.norm_1b = nn.LayerNorm(feat_dim)

        # Stage 2: fine hyperconv
        self.hyper_2 = HyperConv1d(feat_dim, feat_dim, lang_dim=feat_dim)
        self.norm_2 = nn.LayerNorm(feat_dim)
        self.ffn_2 = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2), nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim),
        )
        self.norm_2b = nn.LayerNorm(feat_dim)

        # Heads
        self.affordance_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        self.grasp_head = GraspPoseHeadV2(feat_dim=feat_dim)

    def forward(self, xyz, lang_tokens, rgb=None):
        # Geometric features
        point_feat = self.point_backbone(xyz, rgb)  # (B, N, C)

        # Language (CLS)
        lang_cls, lang_seq, lang_mask = self.lang_encoder.encode_with_sequence(lang_tokens)

        # Stage 1
        h1 = self.hyper_1(point_feat, lang_cls)
        f1 = self.norm_1(point_feat + h1)
        f1 = self.norm_1b(f1 + self.ffn_1(f1))

        # Stage 2
        h2 = self.hyper_2(f1, lang_cls)
        f2 = self.norm_2(f1 + h2)
        f2 = self.norm_2b(f2 + self.ffn_2(f2))

        # Heads
        affordance = torch.sigmoid(self.affordance_head(f2).squeeze(-1))
        grasp_out = self.grasp_head(f2)

        return {
            "affordance":          affordance,
            "affordance_stage1":   affordance,
            "affordance_stage2":   affordance,
            "point_features":      point_feat,
            "lang_features":       lang_cls,
            "lang_seq":            lang_seq,
            "lang_mask":           lang_mask,
            "fused_features":      f2,
            "fused_features_stage1": f1,
            "grasp_pos_offset":    grasp_out["pos_offset"],
            "grasp_approach":      grasp_out["approach"],
            "grasp_binormal":      grasp_out["binormal"],
            "grasp_width":         grasp_out["width"],
            "grasp_score":         grasp_out["score"],
            "grasp_rotation":      grasp_out["rotation"],
        }

    @torch.no_grad()
    def predict_grasps(self, xyz, instruction, rgb=None, top_k=10):
        self.eval()
        if xyz.dim() == 2:
            xyz = xyz.unsqueeze(0)
        if rgb is not None and rgb.dim() == 2:
            rgb = rgb.unsqueeze(0)
        tokens = self.lang_encoder.tokenize(instruction).unsqueeze(0).to(xyz.device)
        out = self.forward(xyz, tokens, rgb)
        combined = out["affordance"][0] * out["grasp_score"][0]
        top_vals, top_idx = combined.topk(top_k)
        positions = (xyz[0] + out["grasp_pos_offset"][0])[top_idx]
        return {
            "topk_indices":   top_idx,
            "topk_positions": positions,
            "topk_rotations": out["grasp_rotation"][0, top_idx],
            "topk_widths":    out["grasp_width"][0, top_idx],
            "topk_scores":    top_vals,
            "affordance":     out["affordance"][0],
            "grasp_self_score": out["grasp_score"][0],
        }


# ============================================================
# Baseline 3: CLIPFusionGrasp (CLIP-Fields / F3RM style)
# ============================================================

class CLIPFusionGrasp(nn.Module):
    """
    CLIP-Fields / F3RM (CoRL 2023) 启发的特征场基线.

    - 用 CLIP 全句特征 distill 到点云: 每个点学习一个 "3D-CLIP" embedding
    - 推理时: 用 instruction CLIP 特征和每个点的 embedding 算 cosine 相似度
    - Grasp head 用 distilled embedding
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024,
                 freeze_clip: bool = True, use_rgb: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        self.point_backbone = RGBAwarePointBackbone(feat_dim=feat_dim, use_rgb=use_rgb)
        self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=freeze_clip)

        # 把 point feature 投影到 CLIP 空间
        self.point_to_clip = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )

        self.grasp_head = GraspPoseHeadV2(feat_dim=feat_dim)

    def forward(self, xyz, lang_tokens, rgb=None):
        point_feat = self.point_backbone(xyz, rgb)
        lang_cls, lang_seq, lang_mask = self.lang_encoder.encode_with_sequence(lang_tokens)

        # 投影到 CLIP space
        point_clip = self.point_to_clip(point_feat)  # (B, N, C)
        # L2 norm 后算 cosine
        pc_norm = F.normalize(point_clip, dim=-1)
        lc_norm = F.normalize(lang_cls, dim=-1)
        affordance = (pc_norm * lc_norm.unsqueeze(1)).sum(dim=-1)
        affordance = torch.sigmoid(affordance * 10)  # scale + sigmoid

        grasp_out = self.grasp_head(point_clip)

        return {
            "affordance":          affordance,
            "affordance_stage1":   affordance,
            "affordance_stage2":   affordance,
            "point_features":      point_feat,
            "lang_features":       lang_cls,
            "lang_seq":            lang_seq,
            "lang_mask":           lang_mask,
            "fused_features":      point_clip,
            "fused_features_stage1": point_clip,
            "grasp_pos_offset":    grasp_out["pos_offset"],
            "grasp_approach":      grasp_out["approach"],
            "grasp_binormal":      grasp_out["binormal"],
            "grasp_width":         grasp_out["width"],
            "grasp_score":         grasp_out["score"],
            "grasp_rotation":      grasp_out["rotation"],
        }

    @torch.no_grad()
    def predict_grasps(self, xyz, instruction, rgb=None, top_k=10):
        self.eval()
        if xyz.dim() == 2:
            xyz = xyz.unsqueeze(0)
        if rgb is not None and rgb.dim() == 2:
            rgb = rgb.unsqueeze(0)
        tokens = self.lang_encoder.tokenize(instruction).unsqueeze(0).to(xyz.device)
        out = self.forward(xyz, tokens, rgb)
        combined = out["affordance"][0] * out["grasp_score"][0]
        top_vals, top_idx = combined.topk(top_k)
        positions = (xyz[0] + out["grasp_pos_offset"][0])[top_idx]
        return {
            "topk_indices":   top_idx,
            "topk_positions": positions,
            "topk_rotations": out["grasp_rotation"][0, top_idx],
            "topk_widths":    out["grasp_width"][0, top_idx],
            "topk_scores":    top_vals,
            "affordance":     out["affordance"][0],
            "grasp_self_score": out["grasp_score"][0],
        }


# ============================================================
# Registry
# ============================================================

MODEL_V2_REGISTRY = {
    "anygrasp_lang": AnyGraspLangFilter,
    "lgd":           LGDNet,
    "clip_fusion":   CLIPFusionGrasp,
}


def build_baseline_v2(name: str, feat_dim: int = 256, num_points: int = 1024,
                       **kwargs) -> nn.Module:
    if name not in MODEL_V2_REGISTRY:
        raise ValueError(f"Unknown v2 baseline: {name}. "
                         f"Available: {list(MODEL_V2_REGISTRY.keys())}")
    return MODEL_V2_REGISTRY[name](feat_dim=feat_dim, num_points=num_points, **kwargs)


if __name__ == "__main__":
    print("=" * 60)
    print("  Baselines v2 Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, N = 2, 512

    for name in MODEL_V2_REGISTRY:
        print(f"\n  Testing {name}...")
        try:
            model = build_baseline_v2(name, feat_dim=128, num_points=N).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"    Trainable params: {n_params:,}")

            xyz = torch.randn(B, N, 3, device=device)
            rgb = torch.rand(B, N, 3, device=device)
            tokens = model.lang_encoder.tokenize_batch(
                ["Pick up the red mug.", "Get the banana."]
            ).to(device)

            with torch.no_grad():
                out = model(xyz, tokens, rgb)
            print(f"    affordance: {tuple(out['affordance'].shape)}, "
                  f"range=[{out['affordance'].min():.3f}, {out['affordance'].max():.3f}]")
            print(f"    OK!")
        except Exception as e:
            print(f"    FAILED: {e}")
