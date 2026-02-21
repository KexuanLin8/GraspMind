"""
GraspMind - Language-Conditioned Affordance Field (LCAF) Network
创新点 2: 预测以语言条件化的 per-point affordance 分数和抓取位姿

网络架构:
    ┌──────────────┐     ┌──────────────────┐
    │  Point Cloud  │     │ Language Inst.    │
    │  (B, N, 3)   │     │ (text)           │
    └──────┬───────┘     └────────┬─────────┘
           │                      │
     PointNet++ /             SigLIP Text
     Point Transformer         Encoder
           │                      │
     (B, N, C_pt)           (B, C_lang)
           │                      │
           └──────────┬───────────┘
                      │
                Cross-Attention
              Language → Points
                      │
                (B, N, C_fused)
                      │
              ┌───────┴───────┐
              │               │
         Affordance       Grasp Pose
         Head (B,N,1)    Head (B,N,7)
                         (pos3+rot4)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List


# ============================================================
# 1. Point Cloud Backbone: Simplified PointNet++
# ============================================================

class PointNetSetAbstraction(nn.Module):
    """PointNet++ Set Abstraction Layer (simplified)"""

    def __init__(self, npoint: int, radius: float, nsample: int,
                 in_channel: int, mlp: List[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample

        layers = []
        last_channel = in_channel + 3  # +3 for relative xyz
        for out_channel in mlp:
            layers.append(nn.Conv1d(last_channel, out_channel, 1))
            layers.append(nn.BatchNorm1d(out_channel))
            layers.append(nn.ReLU(inplace=True))
            last_channel = out_channel
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, features: torch.Tensor = None):
        """
        Args:
            xyz: (B, N, 3) point positions
            features: (B, N, C) point features
        Returns:
            new_xyz: (B, npoint, 3) sampled positions
            new_features: (B, npoint, C') abstracted features
        """
        B, N, _ = xyz.shape

        # Farthest Point Sampling (FPS) - simplified as random sampling
        if self.npoint < N:
            idx = torch.randint(0, N, (B, self.npoint), device=xyz.device)
        else:
            idx = torch.arange(N, device=xyz.device).unsqueeze(0).expand(B, -1)

        new_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

        # Ball query + grouping (simplified: KNN)
        # Compute pairwise distances
        dists = torch.cdist(new_xyz, xyz)  # (B, npoint, N)
        _, knn_idx = dists.topk(self.nsample, dim=-1, largest=False)  # (B, npoint, nsample)

        # Gather neighbors
        grouped_xyz = torch.gather(
            xyz.unsqueeze(1).expand(-1, self.npoint, -1, -1),
            2,
            knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        )  # (B, npoint, nsample, 3)

        # Relative coordinates
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)  # (B, npoint, nsample, 3)

        if features is not None:
            grouped_features = torch.gather(
                features.unsqueeze(1).expand(-1, self.npoint, -1, -1),
                2,
                knn_idx.unsqueeze(-1).expand(-1, -1, -1, features.shape[-1])
            )  # (B, npoint, nsample, C)
            grouped = torch.cat([grouped_xyz, grouped_features], dim=-1)
        else:
            grouped = grouped_xyz

        # MLP: reshape to (B*npoint, C, nsample) for Conv1d
        grouped = grouped.view(B * self.npoint, self.nsample, -1).permute(0, 2, 1)
        grouped = self.mlp(grouped)  # (B*npoint, C', nsample)

        # Max pooling
        new_features = grouped.max(dim=-1)[0]  # (B*npoint, C')
        new_features = new_features.view(B, self.npoint, -1)  # (B, npoint, C')

        return new_xyz, new_features


class PointNetPPBackbone(nn.Module):
    """
    Simplified PointNet++ encoder

    Input:  (B, N, 3) point cloud
    Output: (B, N, feat_dim) per-point features
    """

    def __init__(self, feat_dim: int = 256, input_dim: int = 3):
        super().__init__()
        self.feat_dim = feat_dim

        # 3 levels of set abstraction (下采样)
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.05, nsample=32,
            in_channel=input_dim - 3,  # 0 if only xyz
            mlp=[64, 64, 128]
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.1, nsample=64,
            in_channel=128,
            mlp=[128, 128, 256]
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=32, radius=0.2, nsample=128,
            in_channel=256,
            mlp=[256, 256, 512]
        )

        # Feature propagation (上采样回 N 点)
        self.fp3 = FeaturePropagation(512 + 256, [256, 256])
        self.fp2 = FeaturePropagation(256 + 128, [256, 128])
        self.fp1 = FeaturePropagation(128 + input_dim, [128, 128, feat_dim])

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: (B, N, 3) point positions
        Returns:
            features: (B, N, feat_dim) per-point features
        """
        B, N, _ = xyz.shape

        # Set abstraction (下采样)
        l0_xyz = xyz
        l0_features = None

        l1_xyz, l1_features = self.sa1(l0_xyz, l0_features)
        l2_xyz, l2_features = self.sa2(l1_xyz, l1_features)
        l3_xyz, l3_features = self.sa3(l2_xyz, l2_features)

        # Feature propagation (上采样)
        l2_features = self.fp3(l2_xyz, l3_xyz, l2_features, l3_features)
        l1_features = self.fp2(l1_xyz, l2_xyz, l1_features, l2_features)
        l0_features = self.fp1(l0_xyz, l1_xyz, xyz, l1_features)

        return l0_features  # (B, N, feat_dim)


class FeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation (upsampling)"""

    def __init__(self, in_channel: int, mlp: List[int]):
        super().__init__()
        layers = []
        last_channel = in_channel
        for out_channel in mlp:
            layers.append(nn.Conv1d(last_channel, out_channel, 1))
            layers.append(nn.BatchNorm1d(out_channel))
            layers.append(nn.ReLU(inplace=True))
            last_channel = out_channel
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1: torch.Tensor, xyz2: torch.Tensor,
                features1: torch.Tensor, features2: torch.Tensor) -> torch.Tensor:
        """
        Interpolate features from xyz2 to xyz1

        Args:
            xyz1: (B, N1, 3) target positions
            xyz2: (B, N2, 3) source positions (N2 < N1)
            features1: (B, N1, C1) target features (skip connection)
            features2: (B, N2, C2) source features
        Returns:
            new_features: (B, N1, C_out)
        """
        B, N1, _ = xyz1.shape

        # Distance-based interpolation (3-nearest neighbors)
        dists = torch.cdist(xyz1, xyz2)  # (B, N1, N2)
        dists, idx = dists.topk(3, dim=-1, largest=False)  # (B, N1, 3)

        # Inverse distance weights
        dists = torch.clamp(dists, min=1e-8)
        weights = 1.0 / dists
        weights = weights / weights.sum(dim=-1, keepdim=True)  # (B, N1, 3)

        # Weighted interpolation
        interpolated = torch.zeros(B, N1, features2.shape[-1], device=xyz1.device)
        for i in range(3):
            gathered = torch.gather(
                features2, 1,
                idx[:, :, i:i+1].expand(-1, -1, features2.shape[-1])
            )
            interpolated += weights[:, :, i:i+1] * gathered

        # Concatenate with skip connection
        if features1 is not None:
            cat_features = torch.cat([interpolated, features1], dim=-1)
        else:
            cat_features = interpolated

        # MLP
        cat_features = cat_features.permute(0, 2, 1)  # (B, C, N1)
        new_features = self.mlp(cat_features)
        new_features = new_features.permute(0, 2, 1)  # (B, N1, C_out)

        return new_features


# ============================================================
# 2. Language Encoder
# ============================================================

class LanguageEncoder(nn.Module):
    """
    语言编码器: 将结构化文本编码为特征向量

    支持两种模式:
    1. 学习式 embedding (轻量、端到端可训练)
    2. 预训练模型 (SigLIP text encoder, 更强但更慢)

    训练阶段用模式 1，推理可切换模式 2
    """

    def __init__(self, feat_dim: int = 256, vocab_size: int = 5000,
                 max_len: int = 64, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.feat_dim = feat_dim

        # 简单 tokenizer: character-level + word embedding
        self.token_embedding = nn.Embedding(vocab_size, feat_dim)
        self.pos_embedding = nn.Embedding(max_len, feat_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim, nhead=num_heads,
            dim_feedforward=feat_dim * 4, dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 投影
        self.proj = nn.Linear(feat_dim, feat_dim)

        # 简单 word 词表
        self._build_vocab()

    def _build_vocab(self):
        """构建简单词表"""
        special = ["<pad>", "<unk>", "<cls>"]
        objects = ["mug", "cup", "bowl", "bottle", "can", "box", "pitcher",
                   "apple", "banana", "lemon", "orange", "fruit", "cleanser",
                   "soup", "cracker", "sugar", "pudding", "gelatin", "tuna", "meat"]
        colors = ["red", "blue", "green", "yellow", "white", "brown", "black"]
        spatial = ["left", "right", "front", "back", "near", "far", "center", "middle"]
        parts = ["handle", "rim", "body", "cap", "neck", "spout", "top", "bottom", "side"]
        actions = ["pick", "up", "grab", "grasp", "get", "take", "lift"]
        misc = ["the", "a", "an", "by", "its", "on", "of", "to", "from", "with",
                "something", "you", "can", "carefully", "that", "is", "and",
                "drink", "pour", "eat", "clean", "store"]

        words = special + objects + colors + spatial + parts + actions + misc
        self.word2idx = {w: i for i, w in enumerate(words)}
        self.pad_idx = 0

    def tokenize(self, text: str, max_len: int = 64) -> torch.Tensor:
        """简单 tokenizer"""
        words = text.lower().strip().split()
        # 加 CLS
        indices = [self.word2idx.get("<cls>", 2)]
        for w in words:
            # 去标点
            w = w.strip(".,!?'\"()[]")
            idx = self.word2idx.get(w, 1)  # 1 = <unk>
            indices.append(idx)

        # padding
        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices = indices + [0] * (max_len - len(indices))

        return torch.tensor(indices, dtype=torch.long)

    def tokenize_batch(self, texts: List[str], max_len: int = 64) -> torch.Tensor:
        """批量 tokenize"""
        tokens = [self.tokenize(t, max_len) for t in texts]
        return torch.stack(tokens)  # (B, max_len)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (B, L) token indices
        Returns:
            lang_feat: (B, feat_dim) CLS 特征向量 (向后兼容)
        """
        cls_feat, _, _ = self.encode_with_sequence(token_ids)
        return cls_feat

    def encode_with_sequence(self, token_ids: torch.Tensor):
        """
        编码并返回完整 token 序列 (用于 Cross-Attention)

        Returns:
            cls_feat: (B, feat_dim) CLS token 特征
            full_seq: (B, L, feat_dim) 完整 token 序列特征
            pad_mask: (B, L) padding mask (True = pad)
        """
        B, L = token_ids.shape

        # Embedding
        tok_emb = self.token_embedding(token_ids)  # (B, L, C)
        pos_ids = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, -1)
        pos_emb = self.pos_embedding(pos_ids)
        x = tok_emb + pos_emb

        # Transformer
        pad_mask = (token_ids == self.pad_idx)  # (B, L)
        x = self.transformer(x, src_key_padding_mask=pad_mask)

        # CLS token
        cls_feat = self.proj(x[:, 0, :])  # (B, C)

        return cls_feat, x, pad_mask


# ============================================================
# 3. Cross-Attention Fusion
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    Language-to-Point Cross-Attention

    将语言特征注入到每个点的特征中
    Query: point features
    Key/Value: language features (replicated or multi-token)
    """

    def __init__(self, feat_dim: int = 256, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(CrossAttentionLayer(feat_dim, num_heads))

    def forward(self, point_feat: torch.Tensor, lang_feat: torch.Tensor,
                key_padding_mask: torch.Tensor = None,
                return_attn_weights: bool = False):
        """
        Args:
            point_feat: (B, N, C) per-point features
            lang_feat: (B, C) 单向量 或 (B, L, C) 完整 token 序列
            key_padding_mask: (B, L) padding mask (True=pad)
            return_attn_weights: if True, return last layer's attention weights
        Returns:
            fused: (B, N, C) language-conditioned point features
            attn_weights: (B, N, L) if return_attn_weights (last layer only)
        """
        if lang_feat.dim() == 2:
            lang_seq = lang_feat.unsqueeze(1)
            key_padding_mask = None
        else:
            lang_seq = lang_feat

        x = point_feat
        all_attn = []
        for layer in self.layers:
            if return_attn_weights:
                x, attn_w = layer(x, lang_seq, key_padding_mask=key_padding_mask,
                                  return_attn_weights=True)
                all_attn.append(attn_w)
            else:
                x = layer(x, lang_seq, key_padding_mask=key_padding_mask)

        if return_attn_weights:
            avg_attn = torch.stack(all_attn).mean(dim=0)  # (B, N, L)
            return x, avg_attn
        return x


class CrossAttentionLayer(nn.Module):
    def __init__(self, feat_dim: int, num_heads: int):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=num_heads,
            batch_first=True, dropout=0.1,
        )
        self.norm1 = nn.LayerNorm(feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feat_dim * 4, feat_dim),
            nn.Dropout(0.1),
        )

    def forward(self, point_feat: torch.Tensor, lang_seq: torch.Tensor,
                key_padding_mask: torch.Tensor = None,
                return_attn_weights: bool = False):
        x = self.norm1(point_feat)
        attn_out, attn_weights = self.cross_attn(
            query=x, key=lang_seq, value=lang_seq,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn_weights,
            average_attn_weights=True,
        )
        x = point_feat + attn_out
        x = x + self.ffn(self.norm2(x))

        if return_attn_weights:
            return x, attn_weights  # attn_weights: (B, N, L)
        return x


# ============================================================
# 4. Prediction Heads
# ============================================================

class AffordanceHead(nn.Module):
    """预测 per-point affordance score [0, 1]"""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, fused_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fused_feat: (B, N, C)
        Returns:
            affordance: (B, N) scores in [0, 1]
        """
        score = self.net(fused_feat).squeeze(-1)  # (B, N)
        return torch.sigmoid(score)


class GraspPoseHead(nn.Module):
    """
    预测 per-point 抓取位姿参数

    输出: (position_offset[3] + rotation_quaternion[4]) = 7
    """

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 7),
        )

    def forward(self, fused_feat: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fused_feat: (B, N, C)
            xyz: (B, N, 3) point positions
        Returns:
            grasp_poses: (B, N, 7) [pos_offset(3) + quat(4)]
        """
        raw = self.net(fused_feat)  # (B, N, 7)

        pos_offset = raw[:, :, :3] * 0.05  # 限制偏移范围 ±5cm
        quat = F.normalize(raw[:, :, 3:], dim=-1)  # 归一化四元数

        return torch.cat([pos_offset, quat], dim=-1)  # (B, N, 7)


# ============================================================
# 5. Complete LCAF Network
# ============================================================

class LCAFNetwork(nn.Module):
    """
    Language-Conditioned Affordance Field Network

    完整 pipeline:
    1. PointNet++ 提取 per-point 3D 特征
    2. Language Encoder 编码语言指令
    3. Cross-Attention 融合
    4. Affordance Head 预测 per-point 分数
    5. Grasp Pose Head 预测 per-point 抓取位姿
    """

    def __init__(self, feat_dim: int = 256, num_points: int = 1024):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_points = num_points

        # 模块
        self.point_backbone = PointNetPPBackbone(feat_dim=feat_dim)
        self.lang_encoder = LanguageEncoder(feat_dim=feat_dim)
        self.cross_attention = CrossAttentionFusion(feat_dim=feat_dim)
        self.affordance_head = AffordanceHead(feat_dim=feat_dim)
        self.grasp_head = GraspPoseHead(feat_dim=feat_dim)

    def forward(
        self,
        xyz: torch.Tensor,
        lang_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3) point cloud
            lang_tokens: (B, L) tokenized language instruction
        Returns:
            {
                "affordance": (B, N) per-point affordance scores
                "grasp_poses": (B, N, 7) per-point grasp poses
                "point_features": (B, N, C) point features
                "lang_features": (B, C) language features
            }
        """
        # 1. Point cloud encoding
        point_feat = self.point_backbone(xyz)  # (B, N, C)

        # 2. Language encoding (完整 token 序列 + CLS)
        lang_feat, lang_seq, lang_pad_mask = self.lang_encoder.encode_with_sequence(lang_tokens)
        # lang_feat: (B, C) CLS token
        # lang_seq:  (B, L, C) 完整 token 序列 (每个词一个向量)
        # lang_pad_mask: (B, L) padding mask

        # 3. Cross-attention: 每个点 attend 到所有语言 token
        #    关键: 不同词 ("mug", "red", "left") 激活不同的点
        fused_feat = self.cross_attention(
            point_feat, lang_seq, key_padding_mask=lang_pad_mask
        )  # (B, N, C)

        # 4. Prediction heads
        affordance = self.affordance_head(fused_feat)  # (B, N)
        grasp_poses = self.grasp_head(fused_feat, xyz)  # (B, N, 7)

        return {
            "affordance": affordance,
            "grasp_poses": grasp_poses,
            "point_features": point_feat,
            "lang_features": lang_feat,
            "fused_features": fused_feat,
        }

    def predict(
        self,
        xyz: torch.Tensor,
        instruction: str,
        top_k: int = 5,
    ) -> Dict[str, torch.Tensor]:
        """
        推理接口: 给定点云和文本，返回 top-k 抓取位姿

        Returns:
            {
                "top_affordance": (top_k,) 分数
                "top_positions": (top_k, 3) 点位置
                "top_grasp_poses": (top_k, 7) 抓取位姿
            }
        """
        self.eval()
        with torch.no_grad():
            # 确保 xyz 是 3D: (B, N, 3)
            if xyz.dim() == 2:
                xyz = xyz.unsqueeze(0)

            # Tokenize
            tokens = self.lang_encoder.tokenize(instruction).unsqueeze(0).to(xyz.device)

            # Forward
            out = self.forward(xyz, tokens)
            aff = out["affordance"][0]  # (N,)
            poses = out["grasp_poses"][0]  # (N, 7)

            # Top-k
            top_values, top_indices = aff.topk(top_k)

            return {
                "top_affordance": top_values,
                "top_positions": xyz[0, top_indices],
                "top_grasp_poses": poses[top_indices],
                "full_affordance": aff,
            }

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        计算训练损失

        Args:
            predictions: forward 输出
            targets: {
                "affordance_gt": (B, N) ground truth affordance
                "grasp_pose_gt": (B, N, 7) ground truth poses (optional)
                "grasp_mask": (B, N) which points have pose labels
            }
        Returns:
            losses: {"total", "affordance", "grasp_pose"}
        """
        # Affordance loss (BCE)
        aff_pred = predictions["affordance"]
        aff_gt = targets["affordance_gt"]
        loss_aff = F.binary_cross_entropy(aff_pred, aff_gt, reduction="mean")

        # Grasp pose loss (only on positive points)
        loss_pose = torch.tensor(0.0, device=aff_pred.device)
        if "grasp_pose_gt" in targets:
            mask = targets.get("grasp_mask", aff_gt > 0.5)
            if mask.any():
                pose_pred = predictions["grasp_poses"][mask]  # (M, 7)
                pose_gt = targets["grasp_pose_gt"][mask]      # (M, 7)

                # Position offset loss
                loss_pos = F.smooth_l1_loss(pose_pred[:, :3], pose_gt[:, :3])

                # Quaternion loss (cosine similarity)
                cos_sim = (pose_pred[:, 3:] * pose_gt[:, 3:]).sum(dim=-1).abs()
                loss_rot = (1 - cos_sim).mean()

                loss_pose = loss_pos + loss_rot

        # Total
        total_loss = loss_aff + 0.5 * loss_pose

        return {
            "total": total_loss,
            "affordance": loss_aff,
            "grasp_pose": loss_pose,
        }


# ============================================================
# 测试
# ============================================================

def test_lcaf():
    """测试 LCAF 网络"""
    print("=" * 60)
    print("  LCAF Network Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # 创建网络
    model = LCAFNetwork(feat_dim=256, num_points=1024).to(device)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable:,}")

    # 模拟输入
    B, N = 4, 1024
    xyz = torch.randn(B, N, 3, device=device)
    instructions = [
        "Pick up the red mug",
        "Grasp the bottle on the left",
        "Grab the bowl by its rim",
        "Get the apple",
    ]
    tokens = model.lang_encoder.tokenize_batch(instructions).to(device)

    print(f"\n  Input point cloud: ({B}, {N}, 3)")
    print(f"  Input tokens:      ({tokens.shape})")

    # Forward
    with torch.no_grad():
        out = model(xyz, tokens)

    print(f"\n  Output:")
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"    {k}: {v.shape}")

    # 测试 loss
    targets = {
        "affordance_gt": torch.rand(B, N, device=device),
        "grasp_pose_gt": torch.randn(B, N, 7, device=device),
        "grasp_mask": torch.rand(B, N, device=device) > 0.8,
    }
    targets["grasp_pose_gt"][:, :, 3:] = F.normalize(
        targets["grasp_pose_gt"][:, :, 3:], dim=-1
    )

    out = model(xyz, tokens)
    losses = model.compute_loss(out, targets)

    print(f"\n  Losses:")
    for k, v in losses.items():
        print(f"    {k}: {v.item():.4f}")

    # 测试推理接口
    spec_xyz = torch.randn(1, 1024, 3, device=device)
    result = model.predict(spec_xyz, "Pick up the red mug", top_k=5)
    print(f"\n  Predict top-5:")
    print(f"    Affordance scores: {result['top_affordance']}")
    print(f"    Positions shape:   {result['top_positions'].shape}")
    print(f"    Poses shape:       {result['top_grasp_poses'].shape}")

    print(f"\n{'=' * 60}")
    print(f"  LCAF test complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    test_lcaf()
