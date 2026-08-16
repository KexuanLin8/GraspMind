"""
GraspMind v2 - Antipodal Grasp Sampler

为 YCB 物体点云生成解析的对极并指抓取候选 (6-DoF):
    g = (p, R, w, q)
        p ∈ ℝ³   - 抓取中心
        R ∈ SO(3) - 由 approach (a) + binormal (b) + axis (a×b) 正交化构造
        w ∈ ℝ    - 夹爪宽度 (m)
        q ∈ [0,1] - 解析抓取质量 (摩擦锥裕度)

核心算法 (基于 Ferrari & Canny + GraspIt-style):
1. 在点云中均匀采样接触点 p1
2. 对每个 p1, 找到沿 -normal(p1) 方向距离 ≤ w_max 的对应接触点 p2
3. 检查对极约束: ⟨n1, p2-p1⟩ ≈ ‖p2-p1‖ 且 ⟨n2, p1-p2⟩ ≈ ‖p2-p1‖
4. 检查摩擦锥: ∠(n1, p2-p1) ≤ atan(μ)  ∧  ∠(n2, p1-p2) ≤ atan(μ)
5. 构造 gripper frame:
    binormal b = (p2 - p1) / ‖p2 - p1‖
    approach a = 任意单位向量正交于 b, 优先朝上方 (-z is_approach=False)
    axis    c = b × a
6. 评分: q = 1 - max(α1, α2)/atan(μ), 越大越好

输出: GraspNet/Contact-GraspNet 兼容的格式
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


# ============================================================
# 几何工具
# ============================================================

def estimate_normals_knn(points: np.ndarray, k: int = 16) -> np.ndarray:
    """
    估计点云法向量 (PCA on KNN neighborhood).

    Args:
        points: (N, 3) 点云
        k: 邻居数
    Returns:
        normals: (N, 3) 单位法向量, 朝向点云外部 (相对于 centroid)
    """
    from scipy.spatial import cKDTree

    N = points.shape[0]
    if N < k + 1:
        return np.tile(np.array([0, 0, 1], dtype=np.float32), (N, 1))

    tree = cKDTree(points)
    _, idx = tree.query(points, k=k + 1)  # +1 因为最近邻是自己
    neighbors = points[idx[:, 1:]]  # (N, k, 3)

    # 协方差矩阵
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / k  # (N, 3, 3)

    # 最小特征值对应特征向量 = 法向
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]  # 最小特征值方向

    # 朝向外部: 法向应该背离整体 centroid
    centroid = points.mean(axis=0)
    outward = points - centroid  # (N, 3)
    flip = np.einsum("ni,ni->n", normals, outward) < 0
    normals[flip] *= -1

    return normals.astype(np.float32)


def safe_orthogonal_unit(v: np.ndarray, ref: np.ndarray = None) -> np.ndarray:
    """
    返回与 v 正交的单位向量.

    Args:
        v: (3,) 已归一化向量
        ref: (3,) 参考方向 (优先选与 ref 接近的)
    """
    if ref is None:
        ref = np.array([0, 0, 1.0], dtype=np.float32)

    # 投影 ref 到 v 的正交平面
    ortho = ref - v * float(np.dot(ref, v))
    norm = np.linalg.norm(ortho)
    if norm < 1e-6:
        # ref 和 v 平行, 用 x 轴
        ortho = np.array([1, 0, 0], dtype=np.float32) - v * float(v[0])
        norm = np.linalg.norm(ortho)
    return (ortho / max(norm, 1e-8)).astype(np.float32)


def rotation_from_axes(approach: np.ndarray, binormal: np.ndarray) -> np.ndarray:
    """
    用 (approach, binormal) 构造 SO(3) 旋转矩阵.

    并指夹爪坐标系约定 (GraspNet 风格):
        - approach (a): 夹爪伸出方向 (Z 轴)
        - binormal (b): 两指开合方向 (Y 轴)
        - axis    (c): a × b (X 轴)
    """
    a = approach / max(np.linalg.norm(approach), 1e-8)
    b = binormal - a * float(np.dot(a, binormal))
    b = b / max(np.linalg.norm(b), 1e-8)
    c = np.cross(a, b)
    R = np.stack([c, b, a], axis=1).astype(np.float32)  # 列向量
    return R


# ============================================================
# 主采样器
# ============================================================

class AntipodalGraspSampler:
    """
    解析对极抓取采样器.

    参数:
        gripper_width: 最大夹爪开度 (Franka Panda 默认 0.08m)
        friction_coef: 摩擦系数 μ (默认 0.4, 对应约 22° 摩擦锥)
        min_grasp_width: 最小夹爪开度 (太小的物体抓不稳)
        approach_priority: 抓取接近方向偏好 ("top" / "side" / "any")
    """

    def __init__(
        self,
        gripper_width: float = 0.08,
        friction_coef: float = 0.4,
        min_grasp_width: float = 0.005,
        approach_priority: str = "any",
        num_approach_samples: int = 4,
    ):
        self.w_max = gripper_width
        self.mu = friction_coef
        self.w_min = min_grasp_width
        self.fric_angle = float(np.arctan(friction_coef))
        self.approach_priority = approach_priority
        self.num_approach = num_approach_samples

    # --------------------------------------------------------
    def sample(
        self,
        points: np.ndarray,
        normals: Optional[np.ndarray] = None,
        num_candidates: int = 100,
        contact_search_radius: float = 0.10,
    ) -> Dict[str, np.ndarray]:
        """
        对单个物体点云采样抓取候选.

        Args:
            points: (N, 3) 物体点云
            normals: (N, 3) 法向量 (若 None 则自动估计)
            num_candidates: 期望候选数 (实际可能少于此数, 因为约束筛选)
            contact_search_radius: 对极搜索半径

        Returns:
            {
                "positions":   (M, 3) 抓取中心 (两接触点中点)
                "rotations":   (M, 3, 3) 旋转矩阵
                "widths":      (M,) 夹爪宽度
                "scores":      (M,) 解析质量分
                "contact1":    (M, 3) 接触点1
                "contact2":    (M, 3) 接触点2
                "approaches":  (M, 3) approach 单位向量
                "binormals":   (M, 3) binormal 单位向量
            }
        """
        N = points.shape[0]
        if N < 20:
            return self._empty_result()

        if normals is None:
            normals = estimate_normals_knn(points, k=min(16, N - 1))

        # 随机选种子点
        n_seed = min(num_candidates * 3, N)
        seed_indices = np.random.choice(N, n_seed, replace=False)

        from scipy.spatial import cKDTree
        tree = cKDTree(points)

        out_pos, out_rot, out_w, out_q = [], [], [], []
        out_c1, out_c2, out_apr, out_bin = [], [], [], []

        for seed_idx in seed_indices:
            if len(out_pos) >= num_candidates:
                break

            p1 = points[seed_idx]
            n1 = normals[seed_idx]

            # 沿 -n1 方向找对极候选
            # 搜索一个圆柱体范围内的点
            neighbor_idx = tree.query_ball_point(p1, contact_search_radius)
            if len(neighbor_idx) < 5:
                continue

            neighbor_idx = np.array(neighbor_idx)
            neighbors = points[neighbor_idx]  # (M, 3)
            nb_normals = normals[neighbor_idx]

            # p2 候选: 在 -n1 半空间且与 -n1 夹角小
            rel = neighbors - p1  # (M, 3)
            dists = np.linalg.norm(rel, axis=-1)
            valid = (dists > self.w_min) & (dists < self.w_max)
            if not valid.any():
                continue

            # 方向对齐: rel 应该与 -n1 同向
            dirs = rel / np.maximum(dists[:, None], 1e-8)
            align = -np.einsum("i,mi->m", n1, dirs)  # (M,) ; 接近 1 = 良好对极
            antipodal_mask = valid & (align > np.cos(self.fric_angle))

            if not antipodal_mask.any():
                continue

            # 摩擦锥约束 #2: p2 的法向 n2 也应该与 (p1-p2) 对齐
            align2 = np.einsum("mi,mi->m", nb_normals, dirs)
            antipodal_mask &= (align2 > np.cos(self.fric_angle))

            candidate_pos = np.where(antipodal_mask)[0]
            if len(candidate_pos) == 0:
                continue

            # 选择对极最好的 (align 最高)
            best_c = candidate_pos[np.argmax(align[candidate_pos])]
            p2 = neighbors[best_c]
            n2 = nb_normals[best_c]
            width = float(dists[best_c])
            score = float(0.5 * (align[best_c] + align2[best_c]))

            # 构造 gripper frame
            binormal = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-8)

            # 多个 approach 朝向 (绕 binormal 旋转)
            ref_up = np.array([0, 0, -1.0], dtype=np.float32)  # 倾向于从上往下抓
            base_approach = safe_orthogonal_unit(binormal, ref=ref_up)

            for k in range(self.num_approach):
                if len(out_pos) >= num_candidates:
                    break

                # 绕 binormal 旋转 base_approach
                theta = 2 * np.pi * k / max(self.num_approach, 1)
                cos_t, sin_t = np.cos(theta), np.sin(theta)
                # Rodrigues
                axis = binormal
                v = base_approach
                approach = (
                    v * cos_t
                    + np.cross(axis, v) * sin_t
                    + axis * float(np.dot(axis, v)) * (1 - cos_t)
                )
                approach = approach / max(np.linalg.norm(approach), 1e-8)

                # approach 偏好: top → z 分量 < 0 (从上往下)
                approach_bonus = 1.0
                if self.approach_priority == "top":
                    if approach[2] > 0:
                        approach_bonus = 0.5  # 不推荐从下往上
                    else:
                        approach_bonus = 1.0 + 0.5 * abs(approach[2])
                elif self.approach_priority == "side":
                    approach_bonus = 1.0 + 0.5 * (1 - abs(approach[2]))

                R = rotation_from_axes(approach, binormal)
                center = 0.5 * (p1 + p2)

                out_pos.append(center.astype(np.float32))
                out_rot.append(R)
                out_w.append(width)
                out_q.append(score * approach_bonus)
                out_c1.append(p1.astype(np.float32))
                out_c2.append(p2.astype(np.float32))
                out_apr.append(approach.astype(np.float32))
                out_bin.append(binormal.astype(np.float32))

        if not out_pos:
            return self._empty_result()

        result = {
            "positions": np.stack(out_pos),
            "rotations": np.stack(out_rot),
            "widths": np.array(out_w, dtype=np.float32),
            "scores": np.array(out_q, dtype=np.float32),
            "contact1": np.stack(out_c1),
            "contact2": np.stack(out_c2),
            "approaches": np.stack(out_apr),
            "binormals": np.stack(out_bin),
        }
        # 归一化分数到 [0, 1]
        if result["scores"].max() > 0:
            result["scores"] = result["scores"] / result["scores"].max()
        return result

    @staticmethod
    def _empty_result() -> Dict[str, np.ndarray]:
        return {
            "positions": np.zeros((0, 3), dtype=np.float32),
            "rotations": np.zeros((0, 3, 3), dtype=np.float32),
            "widths": np.zeros((0,), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "contact1": np.zeros((0, 3), dtype=np.float32),
            "contact2": np.zeros((0, 3), dtype=np.float32),
            "approaches": np.zeros((0, 3), dtype=np.float32),
            "binormals": np.zeros((0, 3), dtype=np.float32),
        }


# ============================================================
# Per-Point Grasp Label 分配
# ============================================================

def assign_per_point_grasp_labels(
    scene_points: np.ndarray,
    object_mask: np.ndarray,
    grasps: Dict[str, np.ndarray],
    assignment_radius: float = 0.02,
) -> Dict[str, np.ndarray]:
    """
    把抓取候选分配到场景中最近的点 (per-point grasp label).

    Args:
        scene_points: (N, 3) 完整场景点云
        object_mask: (N,) bool, 哪些点属于目标物体
        grasps: AntipodalGraspSampler.sample() 返回值
        assignment_radius: 抓取中心到点的最大距离 (超过则该点无 grasp label)

    Returns:
        {
            "grasp_valid":    (N,) bool, 该点是否有 grasp label
            "grasp_approach": (N, 3) approach 单位向量 (zero if invalid)
            "grasp_binormal": (N, 3) binormal 单位向量
            "grasp_width":    (N,) 宽度
            "grasp_score":    (N,) 质量分
            "grasp_pos_offset": (N, 3) 从该点到抓取中心的偏移 (≤ radius)
        }
    """
    N = scene_points.shape[0]
    result = {
        "grasp_valid": np.zeros(N, dtype=bool),
        "grasp_approach": np.zeros((N, 3), dtype=np.float32),
        "grasp_binormal": np.zeros((N, 3), dtype=np.float32),
        "grasp_width": np.zeros(N, dtype=np.float32),
        "grasp_score": np.zeros(N, dtype=np.float32),
        "grasp_pos_offset": np.zeros((N, 3), dtype=np.float32),
    }

    if len(grasps["positions"]) == 0 or object_mask.sum() == 0:
        return result

    obj_idx = np.where(object_mask)[0]
    obj_points = scene_points[obj_idx]

    # 对每个物体点, 找最近的 grasp center
    from scipy.spatial import cKDTree
    g_tree = cKDTree(grasps["positions"])
    dists, gidx = g_tree.query(obj_points, k=1)  # (M,)

    within = dists < assignment_radius  # (M,)
    chosen_pts = obj_idx[within]
    chosen_grasps = gidx[within]

    if len(chosen_pts) == 0:
        return result

    g_pos = grasps["positions"][chosen_grasps]
    p_pos = scene_points[chosen_pts]
    offsets = g_pos - p_pos  # (K, 3)

    result["grasp_valid"][chosen_pts] = True
    result["grasp_approach"][chosen_pts] = grasps["approaches"][chosen_grasps]
    result["grasp_binormal"][chosen_pts] = grasps["binormals"][chosen_grasps]
    result["grasp_width"][chosen_pts] = grasps["widths"][chosen_grasps]
    result["grasp_score"][chosen_pts] = grasps["scores"][chosen_grasps]
    result["grasp_pos_offset"][chosen_pts] = offsets.astype(np.float32)

    return result


# ============================================================
# 测试
# ============================================================

def test_sampler():
    """对一个虚拟杯子点云做采样测试"""
    print("=" * 60)
    print("  AntipodalGraspSampler Test")
    print("=" * 60)

    np.random.seed(0)
    # 构造一个圆柱体杯子
    n_side = 500
    theta = np.random.uniform(0, 2 * np.pi, n_side)
    z = np.random.uniform(-0.05, 0.05, n_side)
    r = 0.035
    side_pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)

    n_top = 100
    rt = np.sqrt(np.random.uniform(0, 1, n_top)) * r
    tt = np.random.uniform(0, 2 * np.pi, n_top)
    top_pts = np.stack([
        rt * np.cos(tt), rt * np.sin(tt),
        np.full(n_top, 0.05)
    ], axis=-1)
    points = np.concatenate([side_pts, top_pts], axis=0).astype(np.float32)

    sampler = AntipodalGraspSampler(
        gripper_width=0.08, friction_coef=0.5,
        approach_priority="any", num_approach_samples=2,
    )
    grasps = sampler.sample(points, num_candidates=50)

    print(f"  Input points: {points.shape}")
    print(f"  Grasps found: {len(grasps['positions'])}")
    if len(grasps['positions']) > 0:
        print(f"  Width range:  [{grasps['widths'].min():.3f}, "
              f"{grasps['widths'].max():.3f}]")
        print(f"  Score range:  [{grasps['scores'].min():.3f}, "
              f"{grasps['scores'].max():.3f}]")

    # Per-point label
    obj_mask = np.ones(len(points), dtype=bool)
    per_pt = assign_per_point_grasp_labels(points, obj_mask, grasps,
                                            assignment_radius=0.03)
    print(f"  Per-point valid labels: {per_pt['grasp_valid'].sum()}/{len(points)}")
    print(f"\n  OK!")


if __name__ == "__main__":
    test_sampler()
