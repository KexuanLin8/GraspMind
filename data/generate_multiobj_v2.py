"""
GraspMind v2 - 增强版多物体场景生成器

相比 v1 的改进:
1. **真实 6-DoF grasp pose GT**: 用 AntipodalGraspSampler 对每个物体生成解析抓取
2. **RGB 颜色信息**: 每个物体点云带 RGB (来自 YCB 颜色信息或纹理采样)
3. **更大规模**: 默认 25,000 个场景 (原版 8,000)
4. **闭环兼容**: 保存目标物体的精确 3D 中心 + 包围盒, 供闭环评估使用
5. **可控随机性**: 难度分级 (easy / medium / hard)

输出目录结构:
    scenes_v2/
    ├── pointcloud/        {sid:06d}_base_camera.npy      (N, 6) xyz+rgb
    ├── annotations/
    │   ├── {sid}_affordance.npy   (N,) per-point affordance ∈ [0,1]
    │   ├── {sid}_object_labels.npy (N,) int32, 物体 ID
    │   ├── {sid}_grasp.npz         per-point + per-object grasp labels
    │   └── {sid}_meta.json         scene meta (target center, bbox, etc.)
    ├── configs.json       全部 scene 配置
    └── index.json         数据集元信息
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_catalog import (
    YCB_OBJECT_INFO, ALL_YCB_OBJECTS, CATEGORY_GROUPS, COLOR_GROUPS,
)
from iasc_curriculum import INSTRUCTION_TEMPLATES, OBJECT_PARTS, FUNCTION_MAP
from antipodal_sampler import (
    AntipodalGraspSampler,
    assign_per_point_grasp_labels,
    estimate_normals_knn,
)


# ============================================================
# YCB 物体合成模型库 (procedural geometry)
# ============================================================
#
# 由于很多机器在 generate 阶段没有完整 YCB mesh, 我们用程序化几何
# 近似各物体类别的形状 + 颜色, 让 affordance / grasp GT 物理合理.
#
# 真实场景中 (有 ManiSkill3 mesh) 应该用真实 mesh 采样.

# 颜色 RGB 映射 (0-255)
COLOR_RGB = {
    "red":    [200, 30, 30],
    "blue":   [40, 80, 200],
    "green":  [40, 180, 50],
    "yellow": [240, 220, 30],
    "white":  [240, 240, 240],
    "brown":  [120, 70, 30],
    "black":  [40, 40, 40],
    "orange": [240, 130, 30],
}

# 形状先验: (sample_fn_name, params)
SHAPE_TEMPLATES = {
    "cylinder": {"radius": 0.035, "height": 0.10},
    "box":      {"hx": 0.05, "hy": 0.04, "hz": 0.07},
    "bottle":   {"r_body": 0.035, "r_neck": 0.015, "h_body": 0.10, "h_neck": 0.04},
    "sphere":   {"radius": 0.04},
    "bowl":     {"r_outer": 0.07, "r_inner": 0.06, "h": 0.05},
    "mug":      {"r": 0.04, "h": 0.08, "handle_r": 0.025},
    "complex":  {"radius": 0.05, "height": 0.12},  # pitcher 等
    "curved":   {"radius": 0.025, "length": 0.15},  # banana
}


def sample_object_pointcloud(
    category_info: Dict,
    num_points: int = 400,
    add_noise: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    按物体类别程序化采样 (中心化) 点云 + RGB + 内部"是否可抓取"标记.

    Returns:
        points: (N, 3) 中心化点云
        colors: (N, 3) uint8 RGB
        graspable_mask: (N,) bool, 表面点为 True
    """
    shape = category_info.get("shape", "cylinder")
    color = category_info.get("color", "white")
    rgb = np.array(COLOR_RGB.get(color, [200, 200, 200]), dtype=np.uint8)
    rng = np.random

    if shape == "cylinder":
        p = SHAPE_TEMPLATES["cylinder"]
        theta = rng.uniform(0, 2 * np.pi, num_points)
        z = rng.uniform(-p["height"] / 2, p["height"] / 2, num_points)
        # 侧面 80%, 顶/底 20%
        side_n = int(num_points * 0.8)
        cap_n = num_points - side_n
        side_pts = np.stack([
            p["radius"] * np.cos(theta[:side_n]),
            p["radius"] * np.sin(theta[:side_n]),
            z[:side_n],
        ], axis=-1)
        # cap
        r_cap = np.sqrt(rng.uniform(0, 1, cap_n)) * p["radius"]
        th_cap = rng.uniform(0, 2 * np.pi, cap_n)
        z_cap = np.where(rng.random(cap_n) > 0.5, p["height"] / 2, -p["height"] / 2)
        cap_pts = np.stack([r_cap * np.cos(th_cap), r_cap * np.sin(th_cap), z_cap], axis=-1)
        pts = np.concatenate([side_pts, cap_pts], axis=0)

    elif shape == "box":
        p = SHAPE_TEMPLATES["box"]
        # 6 个面, 每面 num_points/6 个点
        per_face = num_points // 6
        pts_list = []
        for axis in range(3):
            for sign in [-1, 1]:
                u = rng.uniform(-1, 1, per_face)
                v = rng.uniform(-1, 1, per_face)
                hx, hy, hz = p["hx"], p["hy"], p["hz"]
                face_pts = np.zeros((per_face, 3))
                if axis == 0:
                    face_pts[:, 0] = sign * hx
                    face_pts[:, 1] = u * hy
                    face_pts[:, 2] = v * hz
                elif axis == 1:
                    face_pts[:, 0] = u * hx
                    face_pts[:, 1] = sign * hy
                    face_pts[:, 2] = v * hz
                else:
                    face_pts[:, 0] = u * hx
                    face_pts[:, 1] = v * hy
                    face_pts[:, 2] = sign * hz
                pts_list.append(face_pts)
        pts = np.concatenate(pts_list, axis=0)[:num_points]

    elif shape == "bottle":
        p = SHAPE_TEMPLATES["bottle"]
        # 主体 70%, 颈部 20%, 盖 10%
        body_n = int(num_points * 0.7)
        neck_n = int(num_points * 0.2)
        cap_n = num_points - body_n - neck_n
        th = rng.uniform(0, 2 * np.pi, body_n)
        z = rng.uniform(-p["h_body"] / 2, p["h_body"] / 2, body_n)
        body = np.stack([p["r_body"] * np.cos(th), p["r_body"] * np.sin(th), z], axis=-1)
        th2 = rng.uniform(0, 2 * np.pi, neck_n)
        zn = rng.uniform(p["h_body"] / 2, p["h_body"] / 2 + p["h_neck"], neck_n)
        neck = np.stack([p["r_neck"] * np.cos(th2), p["r_neck"] * np.sin(th2), zn], axis=-1)
        th3 = rng.uniform(0, 2 * np.pi, cap_n)
        rc = np.sqrt(rng.uniform(0, 1, cap_n)) * p["r_neck"]
        cap = np.stack([rc * np.cos(th3), rc * np.sin(th3),
                        np.full(cap_n, p["h_body"] / 2 + p["h_neck"])], axis=-1)
        pts = np.concatenate([body, neck, cap], axis=0)

    elif shape == "sphere":
        p = SHAPE_TEMPLATES["sphere"]
        # 球面均匀采样 (Marsaglia)
        u = rng.uniform(-1, 1, num_points)
        th = rng.uniform(0, 2 * np.pi, num_points)
        s = np.sqrt(1 - u * u)
        pts = p["radius"] * np.stack([s * np.cos(th), s * np.sin(th), u], axis=-1)

    elif shape == "bowl":
        p = SHAPE_TEMPLATES["bowl"]
        # 内壁 50%, 外壁 50%
        ext_n = num_points // 2
        int_n = num_points - ext_n
        for which, n in [("ext", ext_n), ("int", int_n)]:
            pass
        th1 = rng.uniform(0, 2 * np.pi, ext_n)
        z1 = rng.uniform(-p["h"] / 2, p["h"] / 2, ext_n)
        # 外壁碗形: r = r_outer * (1 - 0.5 * normalized_z² for bottom)
        r1 = p["r_outer"] * (0.7 + 0.3 * (z1 + p["h"] / 2) / p["h"])
        ext = np.stack([r1 * np.cos(th1), r1 * np.sin(th1), z1], axis=-1)
        th2 = rng.uniform(0, 2 * np.pi, int_n)
        z2 = rng.uniform(0, p["h"] / 2, int_n)
        r2 = p["r_inner"] * (0.5 + 0.5 * (z2 / (p["h"] / 2)))
        inn = np.stack([r2 * np.cos(th2), r2 * np.sin(th2), z2], axis=-1)
        pts = np.concatenate([ext, inn], axis=0)

    elif shape == "mug":
        p = SHAPE_TEMPLATES["mug"]
        # 杯身 70%, 把手 30%
        body_n = int(num_points * 0.70)
        handle_n = num_points - body_n
        th = rng.uniform(0, 2 * np.pi, body_n)
        z = rng.uniform(-p["h"] / 2, p["h"] / 2, body_n)
        body = np.stack([p["r"] * np.cos(th), p["r"] * np.sin(th), z], axis=-1)
        # 把手: 在 x=+r 一侧的圆环
        th_h = rng.uniform(-np.pi / 2, np.pi / 2, handle_n)
        rh = p["handle_r"]
        cx = p["r"] + rh * 0.7
        handle = np.stack([
            cx + rh * np.cos(th_h),
            np.zeros(handle_n),
            rh * np.sin(th_h),
        ], axis=-1)
        # 把手 z 偏移
        handle[:, 2] *= 0.6
        pts = np.concatenate([body, handle], axis=0)

    elif shape == "curved":
        # banana-like
        p = SHAPE_TEMPLATES["curved"]
        t = rng.uniform(-1, 1, num_points)
        bend = 0.5 * t ** 2
        th = rng.uniform(0, 2 * np.pi, num_points)
        pts = np.stack([
            t * p["length"] / 2,
            bend * 0.04 + p["radius"] * np.cos(th) * 0.3,
            p["radius"] * np.sin(th) * 0.5,
        ], axis=-1)

    else:  # complex
        p = SHAPE_TEMPLATES["complex"]
        # 用圆柱体加随机扰动近似复杂形状 (pitcher)
        th = rng.uniform(0, 2 * np.pi, num_points)
        z = rng.uniform(-p["height"] / 2, p["height"] / 2, num_points)
        # 上窄下宽 (pitcher 风格)
        r_z = p["radius"] * (1.0 - 0.3 * (z + p["height"] / 2) / p["height"])
        pts = np.stack([r_z * np.cos(th), r_z * np.sin(th), z], axis=-1)

    pts = pts.astype(np.float32)

    # 噪声
    if add_noise > 0:
        pts += rng.normal(0, add_noise, pts.shape).astype(np.float32)

    # 颜色 (统一 + 微小扰动)
    colors = np.tile(rgb[None, :], (len(pts), 1)).astype(np.int32)
    colors += rng.randint(-15, 16, colors.shape)
    colors = np.clip(colors, 0, 255).astype(np.uint8)

    # 表面点都可抓取
    graspable = np.ones(len(pts), dtype=bool)

    return pts, colors, graspable


# ============================================================
# 场景合成
# ============================================================

def place_objects_v2(
    object_pcs: List[np.ndarray],
    object_colors: List[np.ndarray],
    num_points_per_obj: int,
    table_size: float = 0.5,
    table_z: float = 0.0,
    table_color: Tuple[int, int, int] = (170, 145, 110),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    将多个物体放置到桌面上.

    Returns:
        combined_pc:  (N, 3) 完整场景点云
        combined_rgb: (N, 3) uint8
        object_labels:(N,) int32, 1-indexed; 0=table
        obj_centers:  (K, 3) 每个物体放置后的世界坐标中心
        obj_rotations: list of (3,3) 每个物体的旋转矩阵 (绕 Z 轴)
    """
    n = len(object_pcs)
    # 在桌面上分配位置
    positions = []
    margin = 0.12
    max_attempts = 200
    rng = np.random

    for i in range(n):
        for _ in range(max_attempts):
            x = rng.uniform(-table_size / 2 + margin / 2, table_size / 2 - margin / 2)
            y = rng.uniform(-table_size / 2 + margin / 2, table_size / 2 - margin / 2)
            ok = all(np.hypot(x - px, y - py) >= margin for px, py in positions)
            if ok:
                positions.append((x, y))
                break
        else:
            # 无法找到不重叠位置, 退而求其次
            positions.append((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)))

    all_pts, all_rgb, all_labels = [], [], []
    obj_centers, obj_rotations = [], []

    for i, (pc, rgb, (px, py)) in enumerate(zip(object_pcs, object_colors, positions)):
        # 采样到 num_points_per_obj
        if len(pc) >= num_points_per_obj:
            idx = rng.choice(len(pc), num_points_per_obj, replace=False)
        else:
            idx = rng.choice(len(pc), num_points_per_obj, replace=True)
        sampled = pc[idx].copy()
        sampled_rgb = rgb[idx].copy()

        # 随机绕 Z 旋转
        theta = rng.uniform(0, 2 * np.pi)
        R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ], dtype=np.float32)
        sampled = sampled @ R.T

        # 放到桌面上 (z_min = table_z)
        z_min = sampled[:, 2].min()
        z_offset = table_z - z_min + 0.001

        sampled[:, 0] += px
        sampled[:, 1] += py
        sampled[:, 2] += z_offset

        center = np.array([px, py, table_z - z_min + 0.001 + (pc[:, 2].max() + pc[:, 2].min()) / 2],
                          dtype=np.float32)
        # 精确中心
        center = sampled.mean(axis=0).astype(np.float32)

        all_pts.append(sampled)
        all_rgb.append(sampled_rgb)
        all_labels.append(np.full(num_points_per_obj, i + 1, dtype=np.int32))
        obj_centers.append(center)
        obj_rotations.append(R)

    # 桌面背景点
    n_table = 300
    table_pts = np.column_stack([
        rng.uniform(-table_size / 2, table_size / 2, n_table),
        rng.uniform(-table_size / 2, table_size / 2, n_table),
        rng.uniform(table_z - 0.005, table_z, n_table),
    ]).astype(np.float32)
    table_rgb = np.tile(np.array(table_color, dtype=np.int32), (n_table, 1))
    table_rgb += rng.randint(-10, 11, table_rgb.shape).astype(np.int32)
    table_rgb = np.clip(table_rgb, 0, 255).astype(np.uint8)
    table_labels = np.zeros(n_table, dtype=np.int32)

    all_pts.append(table_pts)
    all_rgb.append(table_rgb)
    all_labels.append(table_labels)

    combined_pc = np.concatenate(all_pts, axis=0).astype(np.float32)
    combined_rgb = np.concatenate(all_rgb, axis=0).astype(np.uint8)
    combined_labels = np.concatenate(all_labels, axis=0).astype(np.int32)

    return combined_pc, combined_rgb, combined_labels, np.array(obj_centers), obj_rotations


# ============================================================
# Affordance Label (改进版: 二值 + 中心梯度)
# ============================================================

def build_affordance_label_v2(
    scene_pc: np.ndarray,
    object_labels: np.ndarray,
    target_label: int,
    target_part_mask: np.ndarray = None,
) -> np.ndarray:
    """
    生成 per-point affordance:
        - 目标物体非 part 点: 0.7
        - 目标物体 part 点 (if part_mask given): 1.0
        - 其他: 0
    """
    aff = np.zeros(len(scene_pc), dtype=np.float32)
    target_mask = object_labels == target_label
    if not target_mask.any():
        return aff

    if target_part_mask is not None and target_part_mask.any():
        # 部件级
        non_part = target_mask & (~target_part_mask)
        part = target_mask & target_part_mask
        aff[non_part] = 0.4
        aff[part] = 1.0
    else:
        # 整体级: 中心高, 边缘低
        tgt_pts = scene_pc[target_mask]
        center = tgt_pts.mean(axis=0)
        d = np.linalg.norm(tgt_pts - center, axis=-1)
        d_max = d.max() + 1e-6
        aff_local = 1.0 - 0.3 * (d / d_max)  # 1.0 → 0.7
        aff[target_mask] = aff_local

    return aff


def get_part_mask(
    scene_pc: np.ndarray,
    object_labels: np.ndarray,
    target_label: int,
    part_name: str,
    obj_center: np.ndarray,
) -> np.ndarray:
    """
    根据物体局部坐标启发式划分部件区域.
    (注: 真实数据应用 PartNet 标注; 这里用程序化几何近似)
    """
    target_mask = object_labels == target_label
    if not target_mask.any():
        return np.zeros(len(scene_pc), dtype=bool)

    part_mask = np.zeros(len(scene_pc), dtype=bool)
    tgt_idx = np.where(target_mask)[0]
    tgt_pts = scene_pc[tgt_idx]
    rel = tgt_pts - obj_center

    if part_name == "top":
        # z 最大 30% 的点
        thresh = np.percentile(rel[:, 2], 70)
        part_mask[tgt_idx[rel[:, 2] > thresh]] = True
    elif part_name == "bottom" or part_name == "base":
        thresh = np.percentile(rel[:, 2], 30)
        part_mask[tgt_idx[rel[:, 2] < thresh]] = True
    elif part_name in ("body", "side"):
        # z 中间 + 距离中心轴远
        z_lo = np.percentile(rel[:, 2], 25)
        z_hi = np.percentile(rel[:, 2], 75)
        lat = np.linalg.norm(rel[:, :2], axis=-1)
        thresh = np.percentile(lat, 60)
        part_mask[tgt_idx[(rel[:, 2] > z_lo) & (rel[:, 2] < z_hi) & (lat > thresh)]] = True
    elif part_name == "rim":
        # 顶部边缘 (z 高 + 距离轴远)
        z_thresh = np.percentile(rel[:, 2], 75)
        lat = np.linalg.norm(rel[:, :2], axis=-1)
        lat_thresh = np.percentile(lat, 70)
        part_mask[tgt_idx[(rel[:, 2] > z_thresh) & (lat > lat_thresh)]] = True
    elif part_name == "handle":
        # 突出于主体 (lat 距离 > 主体半径)
        lat = np.linalg.norm(rel[:, :2], axis=-1)
        thresh = np.percentile(lat, 85)
        part_mask[tgt_idx[lat > thresh]] = True
    elif part_name in ("cap", "neck"):
        # 顶部小区域
        z_thresh = np.percentile(rel[:, 2], 80)
        part_mask[tgt_idx[rel[:, 2] > z_thresh]] = True
    elif part_name == "spout":
        # 顶部偏侧
        z_thresh = np.percentile(rel[:, 2], 65)
        x_thresh = np.percentile(np.abs(rel[:, 0]), 70)
        part_mask[tgt_idx[(rel[:, 2] > z_thresh) & (np.abs(rel[:, 0]) > x_thresh)]] = True
    elif part_name == "edge":
        # 边缘点 (距离中心远)
        lat = np.linalg.norm(rel[:, :2], axis=-1)
        thresh = np.percentile(lat, 75)
        part_mask[tgt_idx[lat > thresh]] = True
    else:
        # 默认整体
        part_mask[target_mask] = True

    return part_mask


# ============================================================
# 指令生成 (空间级支持真实位置)
# ============================================================

def determine_spatial_position(obj_center: np.ndarray, all_centers: np.ndarray) -> str:
    """根据物体相对其他物体的位置确定方位词"""
    rel = obj_center[:2] - all_centers[:, :2].mean(axis=0)
    angle = np.arctan2(rel[1], rel[0])  # -pi to pi
    # 4 个方向 + center
    if np.linalg.norm(rel) < 0.05:
        return "center"
    if -np.pi / 4 <= angle <= np.pi / 4:
        return "front"
    elif np.pi / 4 < angle <= 3 * np.pi / 4:
        return "right"
    elif -3 * np.pi / 4 <= angle < -np.pi / 4:
        return "left"
    else:
        return "back"


def generate_instruction_v2(
    target_obj: str, target_info: Dict, target_idx: int,
    all_objs: List[str], obj_centers: np.ndarray,
    inst_type: str,
) -> Tuple[str, str]:
    """生成指令, 返回 (instruction, part_name)"""
    category = target_info["category"]
    color = target_info["color"]
    function_ = target_info["function"]

    if inst_type == "object_level":
        templates = INSTRUCTION_TEMPLATES["object_level"]
        return np.random.choice(templates).format(category=category), ""

    elif inst_type == "attribute_level":
        templates = INSTRUCTION_TEMPLATES["attribute_level"]
        # 注意 attribute template 可能没有 category, fallback
        tmpl = np.random.choice(templates)
        try:
            return tmpl.format(color=color, category=category), ""
        except KeyError:
            return f"Pick up the {color} {category}.", ""

    elif inst_type == "spatial_level":
        position = determine_spatial_position(obj_centers[target_idx], obj_centers)
        return f"Pick up the {category} on the {position}.", ""

    elif inst_type == "part_level":
        parts = OBJECT_PARTS.get(category, ["body"])
        part = np.random.choice(parts)
        return f"Grasp the {category} by its {part}.", part

    elif inst_type == "functional_level":
        func_map = {
            "drink": "drink with", "pour": "pour with", "food": "eat",
            "container": "store things in", "cleaning": "clean with",
        }
        func_text = func_map.get(function_, "use")
        return f"Pick up something you can {func_text}.", ""

    elif inst_type == "mixed":
        parts = OBJECT_PARTS.get(category, ["body"])
        part = np.random.choice(parts)
        position = determine_spatial_position(obj_centers[target_idx], obj_centers)
        return (f"Carefully pick up the {color} {category} on the {position} "
                f"by its {part}."), part

    return f"Pick up the {category}.", ""


# ============================================================
# 对抗性物体选择 (基于 IASC 原则, 但更严格)
# ============================================================

def select_objects_iasc(inst_type: str, num_objects: int) -> Tuple[List[str], int]:
    """
    根据 inst_type 选物体集合, 保证含混淆性 distractor.

    Returns:
        selected: List[str] 物体 ID
        target_idx: int 在 selected 中的索引
    """
    rng = np.random

    if inst_type == "object_level":
        # 选若干同类别物体, 强迫识别 category
        cat = rng.choice(list(CATEGORY_GROUPS.keys()))
        cat_objs = CATEGORY_GROUPS[cat]
        if len(cat_objs) >= 2:
            same = rng.choice(cat_objs, 2, replace=False).tolist()
            target = same[0]
            others = [o for o in ALL_YCB_OBJECTS if o not in same]
            n_fill = num_objects - 2
            fill = rng.choice(others, min(n_fill, len(others)), replace=False).tolist()
            selected = same + fill
            return selected[:num_objects], 0
        # fallback
        selected = rng.choice(ALL_YCB_OBJECTS, num_objects, replace=False).tolist()
        return selected, rng.randint(num_objects)

    elif inst_type == "attribute_level":
        # 同类别不同颜色
        multi_cat = {k: v for k, v in CATEGORY_GROUPS.items() if len(v) >= 2}
        if multi_cat:
            cat = rng.choice(list(multi_cat.keys()))
            objs = multi_cat[cat]
            # 取颜色不同的两个
            shuffled = rng.permutation(objs)
            chosen = [shuffled[0]]
            target_color = YCB_OBJECT_INFO[chosen[0]]["color"]
            for o in shuffled[1:]:
                if YCB_OBJECT_INFO[o]["color"] != target_color:
                    chosen.append(o)
                    break
            others = [o for o in ALL_YCB_OBJECTS if o not in chosen]
            n_fill = num_objects - len(chosen)
            fill = rng.choice(others, min(n_fill, len(others)), replace=False).tolist()
            selected = chosen + fill
            return selected[:num_objects], 0
        # fallback
        selected = rng.choice(ALL_YCB_OBJECTS, num_objects, replace=False).tolist()
        return selected, rng.randint(num_objects)

    elif inst_type == "spatial_level":
        # 同类别多实例 (位置区分)
        cat = rng.choice(list(CATEGORY_GROUPS.keys()))
        cat_objs = CATEGORY_GROUPS[cat]
        n_same = min(rng.randint(2, 4), num_objects, len(cat_objs))
        same = rng.choice(cat_objs, n_same, replace=False).tolist()
        others = [o for o in ALL_YCB_OBJECTS if o not in same]
        n_fill = num_objects - n_same
        fill = rng.choice(others, min(n_fill, len(others)), replace=False).tolist()
        selected = same + fill
        return selected[:num_objects], 0

    elif inst_type == "part_level":
        # 选有明显部件的物体 (mug/bowl/bottle/pitcher)
        part_cats = ["mug", "bowl", "bottle", "pitcher", "can", "box"]
        cat = rng.choice(part_cats)
        if cat not in CATEGORY_GROUPS or not CATEGORY_GROUPS[cat]:
            cat = rng.choice(list(CATEGORY_GROUPS.keys()))
        target = rng.choice(CATEGORY_GROUPS[cat])
        others = [o for o in ALL_YCB_OBJECTS if o != target]
        fill = rng.choice(others, num_objects - 1, replace=False).tolist()
        selected = [target] + fill
        return selected, 0

    elif inst_type == "functional_level":
        # 功能相似干扰
        func_map = {
            "drink": ["mug", "bowl"],
            "pour": ["pitcher", "bottle"],
            "food": ["fruit", "box"],
            "container": ["can", "box", "bowl"],
        }
        func = rng.choice(list(func_map.keys()))
        candidate_cats = func_map[func]
        candidates = []
        for c in candidate_cats:
            candidates.extend(CATEGORY_GROUPS.get(c, []))
        if not candidates:
            return select_objects_iasc("object_level", num_objects)
        target = rng.choice(candidates)
        # 干扰: 另一个同功能类别的物体
        same_func = [o for o in candidates if o != target]
        chosen = [target]
        if same_func:
            chosen.append(rng.choice(same_func))
        others = [o for o in ALL_YCB_OBJECTS if o not in chosen]
        n_fill = num_objects - len(chosen)
        fill = rng.choice(others, min(n_fill, len(others)), replace=False).tolist()
        selected = chosen + fill
        return selected[:num_objects], 0

    elif inst_type == "mixed":
        # 综合 attribute + spatial
        cfg, tidx = select_objects_iasc("attribute_level", num_objects)
        return cfg, tidx

    # fallback
    selected = rng.choice(ALL_YCB_OBJECTS, num_objects, replace=False).tolist()
    return selected, rng.randint(num_objects)


def select_objects_random(inst_type: str, num_objects: int) -> Tuple[List[str], int]:
    """
    Random scene composition for the w/o IASC ablation.

    The instruction type is intentionally ignored when selecting objects. The
    rest of the v2 pipeline remains unchanged, including RGB generation,
    instruction generation, affordance labels, and antipodal grasp annotation.
    """
    del inst_type
    n = min(num_objects, len(ALL_YCB_OBJECTS))
    selected = np.random.choice(ALL_YCB_OBJECTS, n, replace=False).tolist()
    target_idx = int(np.random.randint(0, n))
    return selected, target_idx


def _sample_distractors_avoiding(
    target: str,
    num_distractors: int,
    is_confusable,
) -> List[str]:
    """Sample distractors while avoiding instruction-axis confounders when possible."""
    rng = np.random
    safe = [o for o in ALL_YCB_OBJECTS if o != target and not is_confusable(o)]
    fallback = [o for o in ALL_YCB_OBJECTS if o != target and o not in safe]

    chosen: List[str] = []
    if safe:
        n_safe = min(num_distractors, len(safe))
        chosen.extend(rng.choice(safe, n_safe, replace=False).tolist())

    remaining = num_distractors - len(chosen)
    if remaining > 0 and fallback:
        n_fb = min(remaining, len(fallback))
        chosen.extend(rng.choice(fallback, n_fb, replace=False).tolist())

    return chosen[:num_distractors]


def select_objects_nonconfusable(inst_type: str, num_objects: int) -> Tuple[List[str], int]:
    """
    Non-confusable scene composition for the w/o IASC ablation.

    This policy keeps the same instruction templates and label-generation
    pipeline as IASC, but removes hard semantic distractors along the queried
    instruction axis. It isolates the effect of instruction-aware hard-negative
    scene construction from the rest of the data pipeline.
    """
    rng = np.random
    n = min(num_objects, len(ALL_YCB_OBJECTS))

    if inst_type == "part_level":
        part_candidates = [
            o for o in ALL_YCB_OBJECTS
            if YCB_OBJECT_INFO[o]["category"] in OBJECT_PARTS
        ]
        target = rng.choice(part_candidates if part_candidates else ALL_YCB_OBJECTS)
    else:
        target = rng.choice(ALL_YCB_OBJECTS)

    tinfo = YCB_OBJECT_INFO[target]
    tcat = tinfo.get("category")
    tcolor = tinfo.get("color")
    tfunc = tinfo.get("function")
    tshape = tinfo.get("shape")

    if inst_type == "object_level":
        def is_confusable(o):
            return YCB_OBJECT_INFO[o].get("category") == tcat
    elif inst_type == "attribute_level":
        def is_confusable(o):
            info = YCB_OBJECT_INFO[o]
            return info.get("category") == tcat or info.get("color") == tcolor
    elif inst_type == "spatial_level":
        def is_confusable(o):
            return YCB_OBJECT_INFO[o].get("category") == tcat
    elif inst_type == "functional_level":
        def is_confusable(o):
            return YCB_OBJECT_INFO[o].get("function") == tfunc
    elif inst_type == "part_level":
        def is_confusable(o):
            info = YCB_OBJECT_INFO[o]
            return info.get("category") == tcat or info.get("shape") == tshape
    elif inst_type == "mixed":
        def is_confusable(o):
            info = YCB_OBJECT_INFO[o]
            return (
                info.get("category") == tcat
                or info.get("color") == tcolor
                or info.get("function") == tfunc
            )
    else:
        def is_confusable(o):
            return False

    distractors = _sample_distractors_avoiding(target, n - 1, is_confusable)
    selected = [target] + distractors
    return selected[:n], 0


# ============================================================
# 主入口
# ============================================================

def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="GraspMind v2 Multi-Object Generator")
    parser.add_argument("--out_dir", type=str,
                        default=str(project_root / "data" / "scenes_v2"))
    parser.add_argument("--num_scenes", type=int, default=25000)
    parser.add_argument("--objs_per_scene_min", type=int, default=4)
    parser.add_argument("--objs_per_scene_max", type=int, default=6)
    parser.add_argument("--points_per_obj", type=int, default=400)
    parser.add_argument("--num_grasps_per_obj", type=int, default=60)
    parser.add_argument("--gripper_width", type=float, default=0.08)
    parser.add_argument("--friction", type=float, default=0.5)
    parser.add_argument("--scene_policy", type=str, default="iasc",
                        choices=["iasc", "random", "nonconfusable"],
                        help="Object selection policy for scene composition.")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.quick_test:
        args.num_scenes = 100
        print("  [Quick test mode]")

    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    for sub in ["pointcloud", "annotations"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  GraspMind v2 Scene Generator (with Antipodal Grasps)")
    print("=" * 60)
    print(f"  Output:           {out_dir}")
    print(f"  Scenes:           {args.num_scenes:,}")
    print(f"  Objs/scene:       {args.objs_per_scene_min}-{args.objs_per_scene_max}")
    print(f"  Points/obj:       {args.points_per_obj}")
    print(f"  Grasps/obj:       {args.num_grasps_per_obj}")
    print(f"  Gripper width:    {args.gripper_width}m")
    print(f"  Scene policy:     {args.scene_policy}")
    print("=" * 60)

    # 准备物体模板点云 (每个物体生成 5 个变体以增加多样性)
    print("\n  Preparing object templates...")
    obj_template_lib: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for obj_id in ALL_YCB_OBJECTS:
        info = YCB_OBJECT_INFO[obj_id]
        for _ in range(5):
            pts, rgb, _ = sample_object_pointcloud(
                info, num_points=args.points_per_obj * 3,
            )
            obj_template_lib[obj_id].append((pts, rgb))

    # 抓取采样器
    sampler = AntipodalGraspSampler(
        gripper_width=args.gripper_width,
        friction_coef=args.friction,
        approach_priority="any",
        num_approach_samples=3,
    )

    # 指令类型分布
    type_distribution = {
        "object_level":     0.20,
        "attribute_level":  0.20,
        "spatial_level":    0.15,
        "part_level":       0.20,
        "functional_level": 0.15,
        "mixed":            0.10,
    }
    types = list(type_distribution.keys())
    probs = list(type_distribution.values())

    all_configs = []
    start = time.time()
    type_counts = defaultdict(int)

    for sid in range(args.num_scenes):
        # 指令类型
        inst_type = np.random.choice(types, p=probs)

        # 物体数量
        n_obj = np.random.randint(args.objs_per_scene_min, args.objs_per_scene_max + 1)

        # 选物体
        if args.scene_policy == "iasc":
            selected_objs, target_idx = select_objects_iasc(inst_type, n_obj)
        elif args.scene_policy == "random":
            selected_objs, target_idx = select_objects_random(inst_type, n_obj)
        else:
            selected_objs, target_idx = select_objects_nonconfusable(inst_type, n_obj)
        target_obj = selected_objs[target_idx]
        target_info = YCB_OBJECT_INFO[target_obj]

        # 从模板库取点云
        obj_pcs = []
        obj_rgbs = []
        for obj_id in selected_objs:
            templates = obj_template_lib[obj_id]
            pts, rgb = templates[np.random.randint(len(templates))]
            obj_pcs.append(pts)
            obj_rgbs.append(rgb)

        # 合成场景
        scene_pc, scene_rgb, scene_labels, obj_centers, obj_rotations = place_objects_v2(
            obj_pcs, obj_rgbs, num_points_per_obj=args.points_per_obj,
        )

        # 指令
        instruction, part_name = generate_instruction_v2(
            target_obj, target_info, target_idx, selected_objs,
            obj_centers, inst_type,
        )

        # 部件 mask
        target_label = target_idx + 1
        if part_name:
            part_mask = get_part_mask(
                scene_pc, scene_labels, target_label,
                part_name, obj_centers[target_idx],
            )
        else:
            part_mask = None

        # Affordance
        affordance = build_affordance_label_v2(
            scene_pc, scene_labels, target_label, part_mask,
        )

        # 抓取采样: 仅对目标物体生成 GT
        target_mask = scene_labels == target_label
        target_pts = scene_pc[target_mask]
        grasps = sampler.sample(
            target_pts, num_candidates=args.num_grasps_per_obj,
            contact_search_radius=args.gripper_width * 1.2,
        )

        # Per-point grasp labels
        per_pt = assign_per_point_grasp_labels(
            scene_pc, target_mask, grasps,
            assignment_radius=0.025,
        )

        # 保存
        # 点云: (N, 6) = xyz + rgb (uint8 -> float32 / 255)
        rgb_f = scene_rgb.astype(np.float32) / 255.0
        pc_with_rgb = np.concatenate([scene_pc, rgb_f], axis=1).astype(np.float32)
        np.save(str(out_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"), pc_with_rgb)

        # Annotations
        np.save(str(out_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"),
                affordance.astype(np.float32))
        np.save(str(out_dir / "annotations" / f"{sid:06d}_object_labels.npy"),
                scene_labels.astype(np.int32))

        # Per-point grasps + per-object grasps
        np.savez_compressed(
            str(out_dir / "annotations" / f"{sid:06d}_grasp.npz"),
            grasp_valid=per_pt["grasp_valid"],
            grasp_approach=per_pt["grasp_approach"],
            grasp_binormal=per_pt["grasp_binormal"],
            grasp_width=per_pt["grasp_width"],
            grasp_score=per_pt["grasp_score"],
            grasp_pos_offset=per_pt["grasp_pos_offset"],
            object_grasp_positions=grasps["positions"],
            object_grasp_rotations=grasps["rotations"],
            object_grasp_widths=grasps["widths"],
            object_grasp_scores=grasps["scores"],
        )

        # Meta JSON
        meta = {
            "scene_id": sid,
            "scene_policy": args.scene_policy,
            "objects": selected_objs,
            "target_idx": target_idx,
            "target_object": target_obj,
            "target_info": target_info,
            "target_center": obj_centers[target_idx].tolist(),
            "all_object_centers": obj_centers.tolist(),
            "instruction": instruction,
            "instruction_type": inst_type,
            "target_part": part_name,
            "num_objects": len(selected_objs),
            "num_points": int(len(scene_pc)),
            "num_grasps": int(len(grasps["positions"])),
            "num_valid_grasp_points": int(per_pt["grasp_valid"].sum()),
        }
        all_configs.append(meta)
        type_counts[inst_type] += 1

        # 进度
        if (sid + 1) % 500 == 0 or sid == args.num_scenes - 1:
            elapsed = time.time() - start
            speed = (sid + 1) / elapsed
            eta = (args.num_scenes - sid - 1) / max(speed, 1e-6)
            print(f"  [{sid+1:>6}/{args.num_scenes}] {speed:.1f}/s | "
                  f"elapsed={elapsed/60:.1f}min, eta={eta/60:.1f}min | "
                  f"valid_grasp_pts={per_pt['grasp_valid'].sum()}")

    # 索引文件
    index = {
        "version": "v2",
        "total_scenes": args.num_scenes,
        "objs_per_scene_min": args.objs_per_scene_min,
        "objs_per_scene_max": args.objs_per_scene_max,
        "points_per_obj": args.points_per_obj,
        "num_grasps_per_obj": args.num_grasps_per_obj,
        "gripper_width": args.gripper_width,
        "scene_policy": args.scene_policy,
        "iasc": args.scene_policy == "iasc",
        "instruction_type_distribution": dict(type_counts),
    }
    with open(str(out_dir / "dataset_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    with open(str(out_dir / "iasc_configs.json"), "w") as f:
        json.dump(all_configs, f, indent=2)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  Generation Complete!")
    print(f"{'=' * 60}")
    print(f"  Total scenes: {args.num_scenes:,}")
    print(f"  Time:         {elapsed/60:.1f} min")
    print(f"  Saved to:     {out_dir}")
    print(f"\n  Instruction distribution:")
    for t in types:
        c = type_counts[t]
        print(f"    {t:<20} {c:>5} ({c/args.num_scenes:.1%})")


if __name__ == "__main__":
    main()
