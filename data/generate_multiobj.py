"""
GraspMind - 多物体场景合成器

从已有的单物体仿真数据中合成多物体桌面场景:
1. 加载多个单物体场景的点云
2. 分离物体点云 vs 桌面/背景点云
3. 将多个物体点云放置到同一桌面上（不同位置）
4. 只给目标物体标注高 affordance
5. 根据 IASC 生成对应粒度的语言指令

这样模型必须根据语言指令区分目标 vs 干扰物体。

用法:
    python3 generate_multiobj.py --num_scenes 3000 --objs_per_scene 5
    python3 generate_multiobj.py --quick_test
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_generator import YCB_OBJECT_INFO, ALL_YCB_OBJECTS, CATEGORY_GROUPS, COLOR_GROUPS
from iasc_curriculum import INSTRUCTION_TEMPLATES, OBJECT_PARTS, FUNCTION_MAP


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Object Scene Generator")
    parser.add_argument("--src_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes"))
    parser.add_argument("--out_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "data" / "scenes_multiobj"))
    parser.add_argument("--num_scenes", type=int, default=8000)
    parser.add_argument("--objs_per_scene", type=int, default=5)
    parser.add_argument("--num_points_per_obj", type=int, default=400,
                        help="每个物体采样的点数")
    parser.add_argument("--table_points", type=int, default=200,
                        help="桌面背景点数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick_test", action="store_true")
    return parser.parse_args()


# ============================================================
# 从单物体场景提取物体点云
# ============================================================

def extract_object_pointcloud(
    full_pc: np.ndarray,
    full_aff: np.ndarray,
    aff_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    分离物体点云和背景点云

    利用 affordance > threshold 的点为物体区域（因为 affordance 以物体为中心分布）

    Returns:
        object_pc: (M, 3) 物体点
        bg_pc: (K, 3) 背景/桌面点
    """
    valid = np.linalg.norm(full_pc, axis=-1) > 0.01
    valid &= np.isfinite(full_pc).all(axis=-1)

    if len(full_aff) != len(full_pc):
        # 只取有效部分
        return full_pc[valid], np.zeros((0, 3))

    obj_mask = valid & (full_aff > aff_threshold)
    bg_mask = valid & (full_aff <= aff_threshold)

    return full_pc[obj_mask], full_pc[bg_mask]


def load_object_library(src_dir: Path, configs: List[dict]) -> Dict[str, List[np.ndarray]]:
    """
    建立物体点云库: {ycb_object_id: [pointcloud1, pointcloud2, ...]}

    从所有单物体场景中提取物体点云，按物体ID分类存储
    """
    library = defaultdict(list)

    for cfg in configs:
        sid = cfg["scene_id"]
        target = cfg.get("target_object", "")

        if not target or target not in YCB_OBJECT_INFO:
            continue

        pc_path = src_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        aff_path = src_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"

        if not pc_path.exists() or not aff_path.exists():
            continue

        pc = np.load(str(pc_path)).astype(np.float32)
        aff = np.load(str(aff_path)).astype(np.float32)

        obj_pc, _ = extract_object_pointcloud(pc, aff, aff_threshold=0.15)

        if len(obj_pc) >= 50:  # 至少 50 个点
            # 中心化（平移到原点）
            center = obj_pc.mean(axis=0)
            obj_pc_centered = obj_pc - center
            library[target].append(obj_pc_centered)

    return library


# ============================================================
# 多物体场景合成
# ============================================================

def place_objects_on_table(
    object_pcs: List[np.ndarray],
    num_points_per_obj: int = 300,
    table_size: float = 0.5,
    table_z: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """
    将多个物体放在虚拟桌面上

    Args:
        object_pcs: 物体点云列表 (centered)
        num_points_per_obj: 每个物体采样点数
        table_size: 桌面范围 (m)
        table_z: 桌面高度

    Returns:
        combined_pc: (N, 3) 合成点云
        object_labels: (N,) 每点的物体ID (0=bg, 1..K=物体)
        object_ranges: [(start, end), ...] 每个物体在点云中的范围
    """
    # 在桌面上均匀分配位置 (环形/网格)
    n = len(object_pcs)
    positions = []

    if n <= 4:
        # 2x2 网格
        grid = [(-0.12, -0.12), (0.12, -0.12), (-0.12, 0.12), (0.12, 0.12)]
        positions = grid[:n]
    elif n <= 6:
        # 圆形分布
        for i in range(n):
            angle = 2 * np.pi * i / n + np.random.uniform(-0.2, 0.2)
            r = 0.15 + np.random.uniform(-0.03, 0.03)
            positions.append((r * np.cos(angle), r * np.sin(angle)))
    else:
        # 随机但保持间距
        for i in range(n):
            for _ in range(100):
                x = np.random.uniform(-table_size / 2, table_size / 2)
                y = np.random.uniform(-table_size / 2, table_size / 2)
                # 检查和已有位置的距离
                ok = True
                for px, py in positions:
                    if np.sqrt((x - px) ** 2 + (y - py) ** 2) < 0.08:
                        ok = False
                        break
                if ok:
                    positions.append((x, y))
                    break
            else:
                positions.append((np.random.uniform(-0.2, 0.2),
                                  np.random.uniform(-0.2, 0.2)))

    # 合成点云
    all_points = []
    all_labels = []
    object_ranges = []

    for i, (obj_pc, (px, py)) in enumerate(zip(object_pcs, positions)):
        # 采样
        if len(obj_pc) >= num_points_per_obj:
            idx = np.random.choice(len(obj_pc), num_points_per_obj, replace=False)
        else:
            idx = np.random.choice(len(obj_pc), num_points_per_obj, replace=True)
        sampled = obj_pc[idx].copy()

        # 随机旋转 (绕 Z 轴)
        theta = np.random.uniform(0, 2 * np.pi)
        R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ])
        sampled = sampled @ R.T

        # 平移到桌面位置
        sampled[:, 0] += px
        sampled[:, 1] += py
        sampled[:, 2] += table_z

        start = len(all_points)
        all_points.append(sampled)
        all_labels.extend([i + 1] * num_points_per_obj)  # 1-indexed
        object_ranges.append((start, start + num_points_per_obj))

    # 加入桌面背景点
    table_pts = np.random.uniform(
        [-table_size / 2, -table_size / 2, table_z - 0.01],
        [table_size / 2, table_size / 2, table_z - 0.005],
        size=(200, 3),
    ).astype(np.float32)
    all_points.append(table_pts)
    all_labels.extend([0] * 200)

    combined = np.concatenate(all_points, axis=0).astype(np.float32)
    labels = np.array(all_labels, dtype=np.int32)

    return combined, labels, object_ranges


def generate_instruction(
    target_obj: str,
    all_objs: List[str],
    target_idx: int,
    instruction_type: str,
) -> str:
    """根据物体和指令类型生成自然语言指令"""
    info = YCB_OBJECT_INFO.get(target_obj, {})
    category = info.get("category", "object")
    color = info.get("color", "")
    function_ = info.get("function", "")

    # 收集其他物体信息
    other_categories = [YCB_OBJECT_INFO.get(o, {}).get("category", "") for o in all_objs if o != target_obj]

    if instruction_type == "object_level":
        return f"Pick up the {category}."

    elif instruction_type == "attribute_level":
        return f"Pick up the {color} {category}."

    elif instruction_type == "spatial_level":
        # 确保同类别有歧义时才有意义
        # 用位置索引推断方位 (基于放置网格)
        n = len(all_objs)
        if n <= 4:
            # 2x2 grid: idx 0,2 → left, idx 1,3 → right
            spatial = "left" if target_idx % 2 == 0 else "right"
        else:
            # 圆形分布: 用角度
            angle = 2 * np.pi * target_idx / n
            if np.cos(angle) < 0:
                spatial = "left"
            else:
                spatial = "right"
        return f"Pick up the {category} on the {spatial}."

    elif instruction_type == "part_level":
        parts = OBJECT_PARTS.get(category, ["body"])
        part = np.random.choice(parts)
        return f"Grasp the {category} by its {part}."

    elif instruction_type == "functional_level":
        func_map = {
            "drink": "drink with", "pour": "pour with", "food": "eat",
            "container": "store things in", "cleaning": "clean with",
        }
        func_text = func_map.get(function_, "use")
        return f"Pick up something you can {func_text}."

    elif instruction_type == "mixed":
        parts = OBJECT_PARTS.get(category, ["body"])
        part = np.random.choice(parts)
        return f"Carefully pick up the {color} {category} by its {part}."

    else:
        return f"Pick up the {category}."


def generate_multiobj_affordance(
    combined_pc: np.ndarray,
    object_labels: np.ndarray,
    target_obj_label: int,
) -> np.ndarray:
    """
    生成多物体场景的 affordance 标签 (v3: 二值 + 中心梯度)

    策略:
    - 目标物体: 中心区域=1.0, 边缘=0.7 (保留抓取点梯度)
    - 其他物体: 0.0
    - 桌面: 0.0

    设计考量:
    - 目标 vs 非目标完全二值分离 (0.7-1.0 vs 0.0), 信号清晰
    - 目标物体内部保留小梯度, 区分"更好的抓取点"
    - 非目标直接为 0 (不是 0.02), 减少噪声
    """
    N = len(combined_pc)
    affordance = np.zeros(N, dtype=np.float32)

    # 目标物体的点
    target_mask = object_labels == target_obj_label
    target_points = combined_pc[target_mask]

    if len(target_points) == 0:
        return affordance

    # 目标中心和半径
    target_center = target_points.mean(axis=0)
    target_dists = np.linalg.norm(target_points - target_center, axis=-1)
    max_dist = target_dists.max() + 1e-6

    # 目标物体: [1.0 (中心) → 0.7 (边缘)]
    target_aff = 1.0 - 0.3 * (target_dists / max_dist)
    affordance[target_mask] = target_aff

    # 非目标: 0.0 (干净的二值信号)
    # 桌面 (label=0): 0.0

    return affordance


# ============================================================
# 对抗性物体选择策略
# ============================================================

def select_adversarial_objects(
    inst_type: str,
    available: List[str],
    n: int,
    cat_to_objs: Dict[str, List[str]],
    color_to_objs: Dict[str, List[str]],
) -> Tuple[List[str], int]:
    """
    根据指令类型, 智能选择场景中的物体, 增加对抗难度

    - object_level: 放入同类别不同实例 (e.g., 两个 can)
    - attribute_level: 放入同类别不同颜色 (e.g., red can + blue can)
    - spatial_level: 同一物体出现两次 (e.g., 左右各一个 mug)
    - part_level: 有把手等可抓取部件的物体
    - functional_level: 外形相似但功能不同的物体
    - mixed: 综合

    Returns:
        selected_objs: List[str] 选中的物体 ID
        target_idx: int 目标物体索引
    """
    # 找到有多个实例的类别 (对抗的基础)
    multi_cat = {k: v for k, v in cat_to_objs.items() if len(v) >= 2}

    if inst_type == "attribute_level" and multi_cat:
        # 核心: 同类别不同颜色
        cat = np.random.choice(list(multi_cat.keys()))
        cat_objs = multi_cat[cat]
        # 取两个同类别的 (它们颜色必定不同, 因为 YCB 不同 ID 属性不同)
        if len(cat_objs) >= 2:
            pair = np.random.choice(cat_objs, 2, replace=False).tolist()
            target_idx = 0  # 第一个为目标
            # 填充剩余物体
            rest = [o for o in available if o not in pair]
            fill = np.random.choice(rest, max(0, n - 2), replace=False).tolist() if len(rest) > 0 else []
            selected = pair + fill
            return selected[:n], target_idx
        # fallthrough

    elif inst_type == "object_level" and multi_cat:
        # 同类别多实例 → 模型必须区分哪个被指名
        cat = np.random.choice(list(multi_cat.keys()))
        cat_objs = multi_cat[cat]
        target = np.random.choice(cat_objs)
        target_idx = 0
        # 包含另一个同类别作为干扰
        distractor = np.random.choice([o for o in cat_objs if o != target]) if len(cat_objs) > 1 else target
        rest = [o for o in available if o not in [target, distractor]]
        fill = np.random.choice(rest, max(0, n - 2), replace=False).tolist() if len(rest) > 0 else []
        selected = [target, distractor] + fill
        return selected[:n], target_idx

    elif inst_type == "functional_level":
        # 功能相似物体 (e.g., mug + bowl 都能 drink)
        func_objs = {
            "drink": [o for o in available if YCB_OBJECT_INFO.get(o, {}).get("function") in ("drink", "container")],
            "food": [o for o in available if YCB_OBJECT_INFO.get(o, {}).get("function") == "food"],
        }
        for func, objs in func_objs.items():
            if len(objs) >= 2:
                pair = np.random.choice(objs, min(2, len(objs)), replace=False).tolist()
                target_idx = 0
                rest = [o for o in available if o not in pair]
                fill = np.random.choice(rest, max(0, n - len(pair)), replace=False).tolist() if len(rest) > 0 else []
                selected = pair + fill
                return selected[:n], target_idx

    # 默认: 随机选择
    selected = np.random.choice(available, n, replace=False).tolist()
    target_idx = np.random.randint(0, n)
    return selected, target_idx


# ============================================================
# 主流程
# ============================================================

def main():
    args = parse_args()
    np.random.seed(args.seed)

    if args.quick_test:
        args.num_scenes = 50
        args.objs_per_scene = 4

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)

    print("=" * 60)
    print("  GraspMind Multi-Object Scene Generator")
    print("=" * 60)
    print(f"  Source:     {src_dir}")
    print(f"  Output:     {out_dir}")
    print(f"  Scenes:     {args.num_scenes}")
    print(f"  Objs/scene: {args.objs_per_scene}")

    # 创建输出目录
    for subdir in ["pointcloud", "annotations", "configs"]:
        (out_dir / subdir).mkdir(parents=True, exist_ok=True)

    # 软链接 RGB 和 depth (复用原始数据做参考)
    for subdir in ["rgb", "depth"]:
        dst = out_dir / subdir
        src = src_dir / subdir
        if src.exists() and not dst.exists():
            os.symlink(str(src), str(dst))

    # 加载原始配置
    with open(str(src_dir / "iasc_configs.json")) as f:
        orig_configs = json.load(f)

    # Step 1: 建立物体点云库
    print("\n  [Step 1] Building object point cloud library...")
    library = load_object_library(src_dir, orig_configs)

    print(f"  Objects in library: {len(library)}")
    for obj_id, pcs in sorted(library.items()):
        info = YCB_OBJECT_INFO.get(obj_id, {})
        print(f"    {obj_id:<30} ({info.get('category', '?'):>10}) × {len(pcs)} samples")

    available_objects = [k for k, v in library.items() if len(v) >= 3]
    if len(available_objects) < args.objs_per_scene:
        print(f"  WARNING: Only {len(available_objects)} objects available, "
              f"need {args.objs_per_scene}")
        args.objs_per_scene = min(args.objs_per_scene, len(available_objects))

    # Step 2: 生成多物体场景
    print(f"\n  [Step 2] Generating {args.num_scenes} multi-object scenes...")

    # 指令类型分布
    type_distribution = {
        "object_level": 0.20,
        "attribute_level": 0.20,
        "spatial_level": 0.15,
        "part_level": 0.20,
        "functional_level": 0.15,
        "mixed": 0.10,
    }

    all_configs = []
    start_time = time.time()

    # 按类别索引 available objects
    cat_to_objs = defaultdict(list)
    color_to_objs = defaultdict(list)
    for obj_id in available_objects:
        info = YCB_OBJECT_INFO.get(obj_id, {})
        cat_to_objs[info.get("category", "")].append(obj_id)
        color_to_objs[info.get("color", "")].append(obj_id)

    for scene_id in range(args.num_scenes):
        # 选择指令类型
        types = list(type_distribution.keys())
        probs = list(type_distribution.values())
        inst_type = np.random.choice(types, p=probs)

        # 智能物体选择: 根据指令类型构建对抗性场景
        selected_objs, target_idx = select_adversarial_objects(
            inst_type, available_objects, args.objs_per_scene,
            cat_to_objs, color_to_objs,
        )
        target_obj = selected_objs[target_idx]

        # 选择每个物体的点云样本
        object_pcs = []
        for obj_id in selected_objs:
            samples = library[obj_id]
            pc = samples[np.random.randint(len(samples))]
            object_pcs.append(pc)

        # 合成多物体场景
        combined_pc, obj_labels, obj_ranges = place_objects_on_table(
            object_pcs,
            num_points_per_obj=args.num_points_per_obj,
            table_size=0.5,
        )

        # 生成 affordance (只标注目标物体)
        target_label = target_idx + 1  # 1-indexed
        affordance = generate_multiobj_affordance(combined_pc, obj_labels, target_label)

        # 生成指令
        instruction = generate_instruction(
            target_obj, selected_objs, target_idx, inst_type
        )

        # 保存点云
        pc_path = out_dir / "pointcloud" / f"{scene_id:06d}_base_camera.npy"
        np.save(str(pc_path), combined_pc)

        # 保存 affordance
        aff_path = out_dir / "annotations" / f"{scene_id:06d}_base_camera_affordance.npy"
        np.save(str(aff_path), affordance)

        # 保存物体标签
        label_path = out_dir / "annotations" / f"{scene_id:06d}_object_labels.npy"
        np.save(str(label_path), obj_labels)

        # 配置
        cfg = {
            "scene_id": scene_id,
            "objects": selected_objs,
            "target_idx": target_idx,
            "target_object": target_obj,
            "target_info": YCB_OBJECT_INFO.get(target_obj, {}),
            "instruction": instruction,
            "instruction_type": inst_type,
            "num_objects": args.objs_per_scene,
            "object_ranges": obj_ranges,
        }
        all_configs.append(cfg)

        # 进度
        if (scene_id + 1) % 500 == 0 or scene_id == args.num_scenes - 1:
            elapsed = time.time() - start_time
            speed = (scene_id + 1) / elapsed
            # 统计目标物体 affordance 覆盖
            target_coverage = (affordance > 0.1).mean()
            print(f"  [{scene_id+1:>5}/{args.num_scenes}] "
                  f"speed={speed:.0f}/s | "
                  f"target_aff_coverage={target_coverage:.1%} | "
                  f"inst_type={inst_type}")

    # 保存索引
    index = {
        "total_scenes": args.num_scenes,
        "objs_per_scene": args.objs_per_scene,
        "points_per_obj": args.num_points_per_obj,
        "total_points_per_scene": args.objs_per_scene * args.num_points_per_obj + 200,
        "multi_object": True,
    }
    with open(str(out_dir / "dataset_index.json"), "w") as f:
        json.dump(index, f, indent=2)

    with open(str(out_dir / "iasc_configs.json"), "w") as f:
        json.dump(all_configs, f, indent=2)

    # 统计
    elapsed = time.time() - start_time
    type_counts = defaultdict(int)
    for cfg in all_configs:
        type_counts[cfg["instruction_type"]] += 1

    print(f"\n{'=' * 60}")
    print(f"  Multi-Object Dataset Complete!")
    print(f"{'=' * 60}")
    print(f"  Scenes:    {args.num_scenes}")
    print(f"  Objs/scene: {args.objs_per_scene}")
    print(f"  Time:      {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\n  Instruction distribution:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t:<20} {c:>5} ({c/args.num_scenes:.0%})")
    print(f"\n  Output: {out_dir}")
    print(f"{'=' * 60}")

    # 验证一些样本
    print(f"\n  Sample scenes:")
    for i in [0, 1, 2]:
        cfg = all_configs[i]
        objs = [YCB_OBJECT_INFO.get(o, {}).get("category", "?") for o in cfg["objects"]]
        target = YCB_OBJECT_INFO.get(cfg["target_object"], {}).get("category", "?")
        print(f"    Scene {i}: objects={objs}, target={target}")
        print(f"      instruction: \"{cfg['instruction']}\"")
        print(f"      type: {cfg['instruction_type']}")


if __name__ == "__main__":
    main()
