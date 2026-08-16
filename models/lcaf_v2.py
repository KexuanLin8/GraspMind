"""
GraspMind v2 - LCAF Network (Enhanced)

相比 v1 的改进:
1. **6-DoF GraspPoseHead**:
       per-point output = (Δpos[3], approach[3], binormal[3], width[1], grasp_score[1]) = 11d
       Rotation 通过 (approach, binormal) 正交化构造 SO(3)
2. **RGB-aware backbone**:
       输入支持 (B, N, 6) = xyz + rgb (rgb 可选), 通过 conditional path 注入
3. **Iterative Refinement (two-stage head)**:
       Stage-1 粗 affordance → 选 top-K 点 → Stage-2 局部 cross-attention 精修
4. **Token-Point InfoNCE Auxiliary Loss**:
       对齐高 affordance 点的 fused feature 与指令中关键词的 CLIP token
5. **Joint Multi-Task Loss**:
       L = L_aff + λ₁·L_grasp + λ₂·L_consistency + λ₃·L_infonce

模型设计原则: 保持 LCAFNetwork (v1) 的接口兼容, 通过 model_variant 切换功能
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .lcaf_network import (
    PointNetPPBackbone,
    LanguageEncoder,
    CrossAttentionFusion,
    AffordanceHead,
)
from .baselines import CLIPTextEncoder, PointTransformerV2Backbone


# ============================================================
# 1. 改进版 RGB-Aware Backbone
# ============================================================

class RGBAwarePointBackbone(nn.Module):
    """
    PointNet++ backbone 的扩展, 支持 (xyz, rgb) 6D 输入.

    RGB 通过一个轻量 MLP 编码到 feat_dim/4 后, 和 xyz-only 特征 concat
    再投影回 feat_dim. 这样保持和 PointNet++ 兼容, 同时引入颜色信息.
    """

    def __init__(self, feat_dim: int = 256, use_rgb: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.use_rgb = use_rgb

        # 主 backbone (xyz-only)
        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)

        if use_rgb:
            self.rgb_encoder = nn.Sequential(
                nn.Linear(3, 64),
                nn.GELU(),
                nn.Linear(64, feat_dim // 4),
                nn.GELU(),
            )
            self.fuse = nn.Sequential(
                nn.Linear(feat_dim + feat_dim // 4, feat_dim),
                nn.LayerNorm(feat_dim),
                nn.GELU(),
            )

    def forward(self, xyz: torch.Tensor, rgb: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """
        Args:
            xyz: (B, N, 3)
            rgb: (B, N, 3) in [0, 1], optional
        Returns:
            features: (B, N, feat_dim)
        """
        feat = self.point_backbone(xyz)  # (B, N, C)
        if self.use_rgb and rgb is not None:
            rgb_feat = self.rgb_encoder(rgb)  # (B, N, C/4)
            feat = self.fuse(torch.cat([feat, rgb_feat], dim=-1))
        return feat


# ============================================================
# 2. 6-DoF Grasp Pose Head
# ============================================================

class GraspPoseHeadV2(nn.Module):
    """
    Per-point 6-DoF grasp pose 预测.

    输出 (per point):
        Δpos      ∈ ℝ³   (位置偏移, 限制 ±3cm)
        approach  ∈ ℝ³   (单位向量, sigmoid * 2 - 1 后 normalize)
        binormal  ∈ ℝ³   (单位向量, 再正交化于 approach)
        width     ∈ [0.005, gripper_width]
        score     ∈ [0, 1]  (sigmoid)

    共 3+3+3+1+1 = 11 维 raw, 通过 normalize/orthogonalize 转为 SO(3) 旋转.
    """

    def __init__(
        self,
        feat_dim: int = 256,
        max_offset: float = 0.03,
        max_width: float = 0.08,
        min_width: float = 0.005,
    ):
        super().__init__()
        self.max_offset = max_offset
        self.max_width = max_width
        self.min_width = min_width

        self.net = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 11),
        )

    def forward(self, fused_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            fused_feat: (B, N, C)
        Returns:
            {
                "pos_offset": (B, N, 3)
                "approach":   (B, N, 3) unit
                "binormal":   (B, N, 3) unit, ⊥ approach
                "width":      (B, N) in [min, max]
                "score":      (B, N) in [0, 1]
                "rotation":   (B, N, 3, 3) SO(3)
            }
        """
        raw = self.net(fused_feat)  # (B, N, 11)
        pos_offset = torch.tanh(raw[..., :3]) * self.max_offset

        # approach 单位向量
        approach_raw = raw[..., 3:6]
        approach = F.normalize(approach_raw, dim=-1, eps=1e-6)

        # binormal: 先用 raw[6:9], 然后 Gram-Schmidt 正交化
        binormal_raw = raw[..., 6:9]
        # 减掉在 approach 方向的投影
        proj = (binormal_raw * approach).sum(dim=-1, keepdim=True) * approach
        binormal = F.normalize(binormal_raw - proj, dim=-1, eps=1e-6)

        # axis = approach × binormal (gripper x 轴, 推导出来无需学习)
        axis = torch.cross(approach, binormal, dim=-1)
        axis = F.normalize(axis, dim=-1, eps=1e-6)

        # SO(3) rotation 列向量 = (axis, binormal, approach)
        # 这样 z 轴 = approach (并指夹爪伸出方向)
        rotation = torch.stack([axis, binormal, approach], dim=-1)  # (B, N, 3, 3)

        # width: sigmoid → [min_width, max_width]
        width_raw = torch.sigmoid(raw[..., 9])
        width = self.min_width + (self.max_width - self.min_width) * width_raw

        # grasp self-score
        score = torch.sigmoid(raw[..., 10])

        return {
            "pos_offset": pos_offset,
            "approach":   approach,
            "binormal":   binormal,
            "width":      width,
            "score":      score,
            "rotation":   rotation,
        }


# ============================================================
# 3. Stage-2 Local Refinement Module
# ============================================================

class LocalRefinementModule(nn.Module):
    """
    Stage-2 局部精修.

    给定 stage-1 的 fused features 和 top-K affordance 点的索引,
    对这 K 个点做更深层的 cross-attention (with language) 和
    local self-attention (with KNN neighbors), 输出更精细的特征.
    """

    def __init__(self, feat_dim: int = 256, num_heads: int = 4, k_neighbors: int = 16):
        super().__init__()
        self.feat_dim = feat_dim
        self.k = k_neighbors

        # Local self-attention
        self.local_self_attn = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=num_heads,
            batch_first=True, dropout=0.1,
        )
        self.norm_self = nn.LayerNorm(feat_dim)

        # Cross-attention with language
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=num_heads,
            batch_first=True, dropout=0.1,
        )
        self.norm_cross = nn.LayerNorm(feat_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feat_dim * 2, feat_dim),
        )
        self.norm_ffn = nn.LayerNorm(feat_dim)

    def forward(
        self,
        xyz: torch.Tensor,         # (B, N, 3)
        all_feat: torch.Tensor,    # (B, N, C)
        topk_idx: torch.Tensor,    # (B, K) long
        lang_seq: torch.Tensor,    # (B, L, C)
        lang_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns:
            refined_feat: (B, N, C)  (只有 topk 点被更新, 其它保持 all_feat)
        """
        B, N, C = all_feat.shape
        K = topk_idx.shape[1]

        # 取 top-K 点的坐标 + 特征
        idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, 3)
        topk_xyz = torch.gather(xyz, 1, idx_expand)  # (B, K, 3)
        idx_expand_c = topk_idx.unsqueeze(-1).expand(-1, -1, C)
        topk_feat = torch.gather(all_feat, 1, idx_expand_c)  # (B, K, C)

        # KNN: 每个 topk 点找在所有 N 个点中的 k 邻居
        dists = torch.cdist(topk_xyz, xyz)  # (B, K, N)
        k_use = min(self.k, N)
        _, knn_idx = dists.topk(k_use, dim=-1, largest=False)  # (B, K, k)

        # gather neighbor features
        kn_idx_flat = knn_idx.reshape(B, K * k_use, 1).expand(-1, -1, C)
        neighbor_feat = torch.gather(all_feat, 1, kn_idx_flat).reshape(B, K, k_use, C)

        # Local self-attention (per topk point, Q=topk, K=V=neighbors)
        # reshape to (B*K, 1, C) for Q and (B*K, k, C) for KV
        Q = topk_feat.reshape(B * K, 1, C)
        KV = neighbor_feat.reshape(B * K, k_use, C)
        self_out, _ = self.local_self_attn(Q, KV, KV, need_weights=False)
        self_out = self_out.reshape(B, K, C)
        topk_feat = self.norm_self(topk_feat + self_out)

        # Cross-attention with language (Q=topk, KV=lang)
        cross_out, _ = self.cross_attn(
            topk_feat, lang_seq, lang_seq,
            key_padding_mask=lang_mask, need_weights=False,
        )
        topk_feat = self.norm_cross(topk_feat + cross_out)

        # FFN
        topk_feat = self.norm_ffn(topk_feat + self.ffn(topk_feat))

        # Scatter back
        refined = all_feat.clone()
        refined.scatter_(1, idx_expand_c, topk_feat)
        return refined


# ============================================================
# 4. Token-Point InfoNCE Loss
# ============================================================

class TokenPointInfoNCE(nn.Module):
    """
    InfoNCE loss 对齐 fused point feature 和 lang token feature.

    正对: 高 affordance 点 ↔ 指令中"内容词" (非停用词)
    负对: 低 affordance 点 ↔ 同样的内容词; 或同 batch 内不同指令的词

    简化版: per batch sample 选 P 个高 aff 点 + P 个低 aff 点,
            并选 L_eff 个非 pad 词作为 token 集合.
            正对: high_pts × content_tokens (同句)
            负对: low_pts × content_tokens (同句)
    """

    def __init__(self, temperature: float = 0.07, num_pos: int = 32, num_neg: int = 32):
        super().__init__()
        self.temp = temperature
        self.n_pos = num_pos
        self.n_neg = num_neg

    def forward(
        self,
        point_feat: torch.Tensor,   # (B, N, C) fused features
        lang_seq: torch.Tensor,     # (B, L, C) token features
        lang_mask: torch.Tensor,    # (B, L) True=pad
        affordance_gt: torch.Tensor # (B, N) GT in [0, 1]
    ) -> torch.Tensor:
        B, N, C = point_feat.shape
        device = point_feat.device

        # 正/负点选择 (基于 GT affordance)
        # 用 GT > 0.5 作为正点候选, < 0.1 作为负点候选
        loss_total = []

        # 全局 L2 normalize 投影 (使用余弦相似度)
        pf = F.normalize(point_feat, dim=-1)
        lf = F.normalize(lang_seq, dim=-1)

        for b in range(B):
            pos_mask = affordance_gt[b] > 0.5
            neg_mask = affordance_gt[b] < 0.1
            valid_tok = ~lang_mask[b] if lang_mask is not None else torch.ones(lang_seq.shape[1], dtype=torch.bool, device=device)

            n_pos_avail = int(pos_mask.sum().item())
            n_neg_avail = int(neg_mask.sum().item())
            n_tok_avail = int(valid_tok.sum().item())

            if n_pos_avail < 2 or n_neg_avail < 2 or n_tok_avail < 1:
                continue

            # 采样正点
            pos_idx = torch.where(pos_mask)[0]
            if n_pos_avail > self.n_pos:
                sub = torch.randperm(n_pos_avail, device=device)[:self.n_pos]
                pos_idx = pos_idx[sub]
            neg_idx = torch.where(neg_mask)[0]
            if n_neg_avail > self.n_neg:
                sub = torch.randperm(n_neg_avail, device=device)[:self.n_neg]
                neg_idx = neg_idx[sub]
            tok_idx = torch.where(valid_tok)[0]

            pos_pf = pf[b, pos_idx]  # (P, C)
            neg_pf = pf[b, neg_idx]  # (Q, C)
            tok_lf = lf[b, tok_idx]  # (T, C)

            # 用 token 平均作为锚点 (这样不需要 token-level label)
            anchor = tok_lf.mean(dim=0, keepdim=True)  # (1, C)
            anchor = F.normalize(anchor, dim=-1)

            # 每个正点 vs 平均 token: 越高越好
            # 每个负点 vs 平均 token: 越低越好
            pos_sim = (pos_pf @ anchor.T).squeeze(-1) / self.temp  # (P,)
            neg_sim = (neg_pf @ anchor.T).squeeze(-1) / self.temp  # (Q,)

            # InfoNCE: -log exp(pos) / (exp(pos) + sum_j exp(neg_j)).
            # 分母必须包含正样本本身, 否则 loss 可能变为负数并失去下界.
            logits = torch.cat([
                pos_sim.unsqueeze(1),
                neg_sim.unsqueeze(0).expand(pos_sim.shape[0], -1),
            ], dim=1)  # (P, 1+Q)
            labels = torch.zeros(pos_sim.shape[0], dtype=torch.long, device=device)
            loss_per_pos = F.cross_entropy(logits, labels, reduction="none")
            loss_total.append(loss_per_pos.mean())

        if not loss_total:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return torch.stack(loss_total).mean()


# ============================================================
# 5. 完整的 LCAF v2 网络
# ============================================================

class LCAFv2Network(nn.Module):
    """
    Language-Conditioned Affordance Field Network v2

    完整 pipeline:
        (xyz, rgb, lang_tokens) ─┐
                                  │
        ┌─── PointBackbone (RGB-aware) ──→ point_feat (B,N,C)
        │
        └─── CLIPTextEncoder (or learnable) ──→ lang_seq (B,L,C)
                                                            │
                Cross-Attention Fusion (Stage 1) ←──────────┘
                            │
                            ↓
                    fused_feat_1 (B,N,C)
                            │
                ┌───────────┼─────────────┐
                ↓           ↓             ↓
            Affordance-1   InfoNCE      Top-K idx selection
                                            │
                                            ↓
                            Local Refinement (Stage 2)
                                            │
                                            ↓
                                    fused_feat_2 (B,N,C)
                                            │
                                ┌───────────┴───────────┐
                                ↓                       ↓
                            Affordance-2            GraspPoseHead v2
                                                    (Δpos, approach,
                                                     binormal, width, score)

    Total loss:
        L = L_aff_stage1 + L_aff_stage2 + λ_g·L_grasp
            + λ_c·L_consistency + λ_n·L_infonce
    """

    def __init__(
        self,
        feat_dim: int = 256,
        num_points: int = 1024,
        lang_encoder_type: str = "clip",   # "clip" / "learnable"
        use_rgb: bool = True,
        use_refinement: bool = False,
        topk_refine: int = 128,
        max_offset: float = 0.03,
        max_width: float = 0.08,
        backbone: str = "pointnet++",  # "pointnet++" / "ptv2"
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points
        self.use_rgb = use_rgb
        self.use_refinement = use_refinement
        self.topk_refine = topk_refine
        self.lang_encoder_type = lang_encoder_type
        self.backbone_name = backbone

        # Point backbone
        if backbone == "ptv2":
            base_bb = PointTransformerV2Backbone(feat_dim=feat_dim)
            self.point_backbone = _RGBWrapper(base_bb, feat_dim, use_rgb=use_rgb)
        else:
            self.point_backbone = RGBAwarePointBackbone(feat_dim=feat_dim, use_rgb=use_rgb)

        # Language encoder
        if lang_encoder_type == "clip":
            self.lang_encoder = CLIPTextEncoder(feat_dim=feat_dim, freeze=True)
        else:
            self.lang_encoder = LanguageEncoder(feat_dim=feat_dim)

        # Cross-attention fusion (stage 1)
        self.cross_attention = CrossAttentionFusion(feat_dim=feat_dim, num_layers=2)

        # Stage-1 affordance head
        self.affordance_head_1 = AffordanceHead(feat_dim=feat_dim)

        # Stage-2 local refinement + heads
        if use_refinement:
            self.refinement = LocalRefinementModule(
                feat_dim=feat_dim, num_heads=4, k_neighbors=16,
            )
            self.affordance_head_2 = AffordanceHead(feat_dim=feat_dim)
        else:
            self.refinement = None
            self.affordance_head_2 = None

        # 6-DoF grasp head
        self.grasp_head = GraspPoseHeadV2(
            feat_dim=feat_dim, max_offset=max_offset, max_width=max_width,
        )

    # --------------------------------------------------------
    def forward(
        self,
        xyz: torch.Tensor,
        lang_tokens: torch.Tensor,
        rgb: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3)
            lang_tokens: (B, L) token ids
            rgb: (B, N, 3) in [0, 1], optional
            return_attn: if True, return cross-attention weights
        """
        B, N, _ = xyz.shape

        # 1. Point backbone
        point_feat = self.point_backbone(xyz, rgb)  # (B, N, C)

        # 2. Language encoder
        lang_cls, lang_seq, lang_mask = self.lang_encoder.encode_with_sequence(lang_tokens)
        # lang_cls: (B, C), lang_seq: (B, L, C), lang_mask: (B, L) True=pad

        # 3. Stage-1 fusion
        if return_attn:
            fused_1, attn_w = self.cross_attention(
                point_feat, lang_seq, key_padding_mask=lang_mask,
                return_attn_weights=True,
            )
        else:
            fused_1 = self.cross_attention(
                point_feat, lang_seq, key_padding_mask=lang_mask,
            )
        aff_1 = self.affordance_head_1(fused_1)  # (B, N)

        out: Dict[str, torch.Tensor] = {
            "affordance_stage1": aff_1,
            "fused_features_stage1": fused_1,
            "point_features": point_feat,
            "lang_features": lang_cls,
            "lang_seq": lang_seq,
            "lang_mask": lang_mask,
        }
        if return_attn:
            out["attn_weights"] = attn_w

        # 4. Stage-2 refinement (optional)
        if self.refinement is not None:
            k_use = min(self.topk_refine, N)
            _, topk_idx = aff_1.topk(k_use, dim=-1)  # (B, K)
            fused_2 = self.refinement(xyz, fused_1, topk_idx, lang_seq, lang_mask)
            aff_2 = self.affordance_head_2(fused_2)
            out["affordance"] = aff_2
            out["affordance_stage2"] = aff_2
            out["fused_features"] = fused_2
            out["topk_idx"] = topk_idx
        else:
            out["affordance"] = aff_1
            out["fused_features"] = fused_1

        # 5. Grasp head (operates on stage-2 features if available, else stage-1)
        grasp_in = out["fused_features"]
        grasp_out = self.grasp_head(grasp_in)
        out["grasp_pos_offset"] = grasp_out["pos_offset"]
        out["grasp_approach"]   = grasp_out["approach"]
        out["grasp_binormal"]   = grasp_out["binormal"]
        out["grasp_width"]      = grasp_out["width"]
        out["grasp_score"]      = grasp_out["score"]
        out["grasp_rotation"]   = grasp_out["rotation"]

        return out

    # --------------------------------------------------------
    def predict_grasps(
        self,
        xyz: torch.Tensor,
        instruction: str,
        rgb: Optional[torch.Tensor] = None,
        top_k: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        推理: 输入点云 + 文本 → 返回 top-K 抓取候选 (按 affordance × grasp_score 排序).

        Returns:
            {
                "topk_indices":   (top_k,)
                "topk_positions": (top_k, 3)  抓取中心世界坐标 (point + pos_offset)
                "topk_rotations": (top_k, 3, 3)
                "topk_widths":    (top_k,)
                "topk_scores":    (top_k,)  combined score
                "affordance":     (N,)
            }
        """
        self.eval()
        with torch.no_grad():
            if xyz.dim() == 2:
                xyz = xyz.unsqueeze(0)
            if rgb is not None and rgb.dim() == 2:
                rgb = rgb.unsqueeze(0)

            tokens = self.lang_encoder.tokenize(instruction).unsqueeze(0).to(xyz.device)
            out = self.forward(xyz, tokens, rgb)
            aff = out["affordance"][0]                # (N,)
            g_score = out["grasp_score"][0]           # (N,)
            combined = aff * g_score                  # (N,)

            top_vals, top_idx = combined.topk(top_k)
            positions = (xyz[0] + out["grasp_pos_offset"][0])[top_idx]
            rotations = out["grasp_rotation"][0, top_idx]
            widths = out["grasp_width"][0, top_idx]

            return {
                "topk_indices":   top_idx,
                "topk_positions": positions,
                "topk_rotations": rotations,
                "topk_widths":    widths,
                "topk_scores":    top_vals,
                "affordance":     aff,
                "grasp_self_score": g_score,
            }


# ============================================================
# 6. RGB Wrapper for backbones without RGB support
# ============================================================

class _RGBWrapper(nn.Module):
    """适配器: 把 backbone(xyz) 包装成支持 rgb 的版本"""

    def __init__(self, backbone: nn.Module, feat_dim: int, use_rgb: bool = True):
        super().__init__()
        self.backbone = backbone
        self.use_rgb = use_rgb
        if use_rgb:
            self.rgb_encoder = nn.Sequential(
                nn.Linear(3, 64), nn.GELU(),
                nn.Linear(64, feat_dim // 4), nn.GELU(),
            )
            self.fuse = nn.Sequential(
                nn.Linear(feat_dim + feat_dim // 4, feat_dim),
                nn.LayerNorm(feat_dim),
                nn.GELU(),
            )

    def forward(self, xyz: torch.Tensor, rgb: Optional[torch.Tensor] = None):
        f = self.backbone(xyz)
        if self.use_rgb and rgb is not None:
            f = self.fuse(torch.cat([f, self.rgb_encoder(rgb)], dim=-1))
        return f


# ============================================================
# 7. 多任务损失计算
# ============================================================

class GraspMindLoss(nn.Module):
    """
    多任务联合损失:
        L = L_aff_1 + L_aff_2 + λ_g·L_grasp + λ_c·L_consistency + λ_n·L_infonce

    其中:
        L_aff_*       : Focal BCE 用 affordance_gt
        L_grasp       : per-point grasp loss (仅在 grasp_valid 点)
                        = L_trans + L_rot + L_ortho + L_width + L_score
        L_consistency : 高 affordance 点应有高 grasp_score
        L_infonce     : token-point 对比对齐
    """

    def __init__(
        self,
        lambda_grasp:       float = 1.0,
        lambda_consistency: float = 0.2,
        lambda_infonce:     float = 0.1,
        lambda_stage1:      float = 0.5,
        focal_alpha:        float = 0.75,
        focal_gamma:        float = 2.0,
    ):
        super().__init__()
        self.lambda_grasp = lambda_grasp
        self.lambda_consistency = lambda_consistency
        self.lambda_infonce = lambda_infonce
        self.lambda_stage1 = lambda_stage1
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.infonce = TokenPointInfoNCE(temperature=0.07, num_pos=32, num_neg=32)

    def focal_bce(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(1e-6, 1 - 1e-6)
        bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)
        p_t = pred * target + (1 - pred) * (1 - target)
        alpha_t = self.focal_alpha * target + (1 - self.focal_alpha) * (1 - target)
        w = alpha_t * (1 - p_t) ** self.focal_gamma
        return (w * bce).mean()

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        predictions: LCAFv2Network 输出
        targets: {
            "affordance_gt":    (B, N) ∈ [0, 1]
            "grasp_valid":      (B, N) bool
            "grasp_approach":   (B, N, 3) unit vectors
            "grasp_binormal":   (B, N, 3) unit vectors
            "grasp_width":      (B, N) (m)
            "grasp_score":      (B, N) ∈ [0, 1]
            "grasp_pos_offset": (B, N, 3) (offset from each point to grasp center)
        }
        """
        aff_gt = targets["affordance_gt"]

        # ---- Affordance losses ----
        loss_aff_2 = self.focal_bce(predictions["affordance"], aff_gt)
        if "affordance_stage1" in predictions:
            loss_aff_1 = self.focal_bce(predictions["affordance_stage1"], aff_gt)
        else:
            loss_aff_1 = torch.tensor(0.0, device=aff_gt.device)

        # ---- Grasp losses ----
        loss_grasp = torch.tensor(0.0, device=aff_gt.device)
        if "grasp_valid" in targets:
            mask = targets["grasp_valid"]
            if mask.any():
                # Translation
                trans_pred = predictions["grasp_pos_offset"][mask]
                trans_gt   = targets["grasp_pos_offset"][mask]
                loss_trans = F.smooth_l1_loss(trans_pred, trans_gt)

                # Rotation: cosine loss on approach & binormal.
                # The sign ambiguity is intentional for antipodal parallel-jaw grasps.
                a_pred = predictions["grasp_approach"][mask]
                a_gt   = targets["grasp_approach"][mask]
                b_pred = predictions["grasp_binormal"][mask]
                b_gt   = targets["grasp_binormal"][mask]

                cos_a = (a_pred * a_gt).sum(dim=-1).abs()
                cos_b = (b_pred * b_gt).sum(dim=-1).abs()
                loss_rot = (2 - cos_a - cos_b).mean()
                loss_ortho = ((a_pred * b_pred).sum(dim=-1) ** 2).mean()

                # Width
                w_pred = predictions["grasp_width"][mask]
                w_gt   = targets["grasp_width"][mask]
                loss_width = F.smooth_l1_loss(w_pred, w_gt) * 5.0  # rescale 0.0-0.08m

                # Grasp self-score regression
                s_pred = predictions["grasp_score"][mask]
                s_gt   = targets["grasp_score"][mask]
                loss_score = F.mse_loss(s_pred, s_gt)

                loss_grasp = loss_trans + loss_rot + 0.1 * loss_ortho + loss_width + loss_score

        # ---- Consistency: high aff → high grasp_score ----
        loss_consistency = torch.tensor(0.0, device=aff_gt.device)
        if self.lambda_consistency > 0:
            # 鼓励 grasp_score ≈ affordance (在置信的点上)
            confidence = (aff_gt > 0.3).float() + (aff_gt < 0.1).float()  # high or low region
            if confidence.sum() > 0:
                diff = (predictions["grasp_score"] - aff_gt) ** 2
                loss_consistency = (diff * confidence).sum() / (confidence.sum() + 1e-8)

        # ---- InfoNCE ----
        loss_infonce = torch.tensor(0.0, device=aff_gt.device)
        if self.lambda_infonce > 0 and "lang_seq" in predictions:
            loss_infonce = self.infonce(
                predictions.get("fused_features", predictions["fused_features_stage1"]),
                predictions["lang_seq"],
                predictions["lang_mask"],
                aff_gt,
            )

        # ---- Total ----
        total = (
            loss_aff_2
            + self.lambda_stage1 * loss_aff_1
            + self.lambda_grasp * loss_grasp
            + self.lambda_consistency * loss_consistency
            + self.lambda_infonce * loss_infonce
        )

        return {
            "total":       total,
            "aff_stage2":  loss_aff_2,
            "aff_stage1":  loss_aff_1,
            "grasp":       loss_grasp,
            "consistency": loss_consistency,
            "infonce":     loss_infonce,
        }


# ============================================================
# 测试
# ============================================================

def test_v2():
    print("=" * 60)
    print("  LCAFv2 Network Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LCAFv2Network(
        feat_dim=256, num_points=1024,
        lang_encoder_type="learnable",  # CLIP 需要下载, 用 learnable 测试
        use_rgb=True, use_refinement=True, topk_refine=128,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")

    B, N = 2, 1024
    xyz = torch.randn(B, N, 3, device=device) * 0.1
    rgb = torch.rand(B, N, 3, device=device)
    tokens = model.lang_encoder.tokenize_batch([
        "Pick up the red mug.",
        "Grasp the bottle by its cap.",
    ]).to(device)

    out = model(xyz, tokens, rgb)
    print(f"\n  Outputs:")
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k}: {tuple(v.shape)}")

    # Loss
    criterion = GraspMindLoss()
    targets = {
        "affordance_gt": torch.rand(B, N, device=device),
        "grasp_valid": torch.rand(B, N, device=device) > 0.7,
        "grasp_approach": F.normalize(torch.randn(B, N, 3, device=device), dim=-1),
        "grasp_binormal": F.normalize(torch.randn(B, N, 3, device=device), dim=-1),
        "grasp_width": torch.rand(B, N, device=device) * 0.07 + 0.01,
        "grasp_score": torch.rand(B, N, device=device),
        "grasp_pos_offset": torch.randn(B, N, 3, device=device) * 0.01,
    }
    losses = criterion(out, targets)
    print(f"\n  Losses:")
    for k, v in losses.items():
        print(f"    {k}: {v.item():.4f}")

    # Predict
    res = model.predict_grasps(xyz[:1], "Pick up the red mug.", rgb[:1], top_k=5)
    print(f"\n  Predict top-5 grasps:")
    print(f"    positions: {res['topk_positions'].shape}")
    print(f"    rotations: {res['topk_rotations'].shape}")
    print(f"    widths:    {res['topk_widths'].tolist()}")
    print(f"    scores:    {res['topk_scores'].tolist()}")

    print(f"\n  OK!")


if __name__ == "__main__":
    test_v2()
