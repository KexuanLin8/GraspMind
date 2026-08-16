"""
GraspMind - Instruction-Aware Scene Curriculum (IASC)
创新点 3: 根据语言指令类型自动生成对抗性训练场景

6 种指令粒度 × 对应的场景生成策略:
1. Object-level:   放入同类别不同实例
2. Attribute-level: 放入同色异物 + 异色同物
3. Spatial-level:   同物体不同位置
4. Part-level:      物体不同朝向
5. Functional-level: 外形相似功能不同的物体
6. Mixed:           以上组合
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

# 导入场景生成器的物体信息
from object_catalog import (
    YCB_OBJECT_INFO, ALL_YCB_OBJECTS,
    CATEGORY_GROUPS, COLOR_GROUPS,
    SceneConfig,
)


# ============================================================
# 指令模板
# ============================================================

INSTRUCTION_TEMPLATES = {
    "object_level": [
        "Pick up the {category}.",
        "Grasp the {category}.",
        "Get the {category} from the table.",
    ],
    "attribute_level": [
        "Pick up the {color} {category}.",
        "Grasp the {color} one.",
        "Get the {color} {category}.",
    ],
    "spatial_level": [
        "Pick up the {category} on the {position}.",
        "Grasp the {position} {category}.",
        "Get the {category} that is on the {position} side.",
    ],
    "part_level": [
        "Grab the {category} by its {part}.",
        "Pick up the {category} using the {part}.",
        "Grasp the {part} of the {category}.",
    ],
    "functional_level": [
        "Pick up something you can {function} with.",
        "Grasp an object for {function_noun}.",
        "Get something suitable for {function_noun}.",
    ],
    "mixed": [
        "Pick up the {color} {category} on the {position} by its {part}.",
        "Carefully grasp the {color} {category} on the {position}.",
    ],
}

# 物体部件映射（简化版，后续用 PartNet 扩展）
OBJECT_PARTS = {
    "mug":     ["handle", "rim", "body"],
    "bowl":    ["rim", "body", "base"],
    "bottle":  ["cap", "neck", "body"],
    "can":     ["top", "body", "bottom"],
    "box":     ["top", "side", "edge"],
    "pitcher": ["handle", "spout", "body"],
    "fruit":   ["top", "body", "stem"],
}

# 功能映射
FUNCTION_MAP = {
    "drink":    {"categories": ["mug", "bowl"], "verb": "drink", "noun": "drinking"},
    "pour":     {"categories": ["pitcher", "bottle"], "verb": "pour", "noun": "pouring"},
    "eat":      {"categories": ["fruit"], "verb": "eat", "noun": "eating"},
    "store":    {"categories": ["can", "box", "bowl"], "verb": "store", "noun": "storage"},
    "clean":    {"categories": ["bottle"], "verb": "clean", "noun": "cleaning"},  # bleach
}


# ============================================================
# IASC 场景生成策略
# ============================================================

class IASCGenerator:
    """
    Instruction-Aware Scene Curriculum 生成器

    对每种指令类型，自动构建对抗性场景:
    - 对抗性 = 场景中存在"干扰物"，需要模型真正理解指令才能区分
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        scene_id: int,
        instruction_type: str,
        num_objects: int = 5,
        difficulty: str = "medium",
    ) -> SceneConfig:
        """
        生成指定类型的对抗性场景

        Args:
            scene_id: 场景唯一 ID
            instruction_type: 指令类型
            num_objects: 物体数量
            difficulty: easy/medium/hard

        Returns:
            SceneConfig
        """
        generators = {
            "object_level": self._gen_object_level,
            "attribute_level": self._gen_attribute_level,
            "spatial_level": self._gen_spatial_level,
            "part_level": self._gen_part_level,
            "functional_level": self._gen_functional_level,
            "mixed": self._gen_mixed,
        }

        gen_fn = generators.get(instruction_type, self._gen_object_level)
        return gen_fn(scene_id, num_objects, difficulty)

    # ----------------------------------------------------------
    # 物体级: 场景中放入多个不同类别的物体
    # 对抗: 放入同类别的不同实例
    # ----------------------------------------------------------
    def _gen_object_level(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 选择目标类别
        target_category = self.rng.choice(list(CATEGORY_GROUPS.keys()))
        category_objects = CATEGORY_GROUPS[target_category]

        # 选择目标物体
        target_obj = self.rng.choice(category_objects)
        target_idx = 0
        objects = [target_obj]
        distractors = []

        # 对抗: 同类别其他物体
        if difficulty in ["medium", "hard"] and len(category_objects) > 1:
            same_cat = [o for o in category_objects if o != target_obj]
            if same_cat:
                distractor = self.rng.choice(same_cat)
                objects.append(distractor)
                distractors.append(len(objects) - 1)

        # 填充其他类别物体
        other_objects = [o for o in ALL_YCB_OBJECTS if o not in objects]
        fill_count = num_objects - len(objects)
        if fill_count > 0:
            fill = self.rng.choice(other_objects, size=min(fill_count, len(other_objects)), replace=False)
            objects.extend(fill.tolist())

        # 生成指令
        target_info = YCB_OBJECT_INFO[target_obj]
        template = self.rng.choice(INSTRUCTION_TEMPLATES["object_level"])
        instruction = template.format(category=target_info["category"])

        return SceneConfig(
            scene_id=scene_id,
            object_ids=objects[:num_objects],
            target_idx=target_idx,
            instruction=instruction,
            instruction_type="object_level",
            distractor_ids=distractors,
        )

    # ----------------------------------------------------------
    # 属性级: "拿起红色的杯子"
    # 对抗: 红色的非杯子 + 非红色的杯子
    # ----------------------------------------------------------
    def _gen_attribute_level(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 选择目标
        target_obj = self.rng.choice(ALL_YCB_OBJECTS)
        target_info = YCB_OBJECT_INFO[target_obj]
        target_color = target_info["color"]
        target_category = target_info["category"]

        objects = [target_obj]
        distractors = []
        target_idx = 0

        # 对抗 1: 同色异类（颜色干扰）
        same_color = [o for o in COLOR_GROUPS.get(target_color, [])
                      if o != target_obj and YCB_OBJECT_INFO[o]["category"] != target_category]
        if same_color:
            d = self.rng.choice(same_color)
            objects.append(d)
            distractors.append(len(objects) - 1)

        # 对抗 2: 异色同类（形状干扰）
        same_cat = [o for o in CATEGORY_GROUPS.get(target_category, [])
                    if o != target_obj and YCB_OBJECT_INFO[o]["color"] != target_color]
        if same_cat:
            d = self.rng.choice(same_cat)
            objects.append(d)
            distractors.append(len(objects) - 1)

        # 填充
        other = [o for o in ALL_YCB_OBJECTS if o not in objects]
        fill_count = num_objects - len(objects)
        if fill_count > 0 and len(other) > 0:
            fill = self.rng.choice(other, size=min(fill_count, len(other)), replace=False)
            objects.extend(fill.tolist())

        # 指令
        template = self.rng.choice(INSTRUCTION_TEMPLATES["attribute_level"])
        instruction = template.format(color=target_color, category=target_category)

        return SceneConfig(
            scene_id=scene_id,
            object_ids=objects[:num_objects],
            target_idx=target_idx,
            instruction=instruction,
            instruction_type="attribute_level",
            distractor_ids=distractors,
        )

    # ----------------------------------------------------------
    # 空间级: "拿起左边的杯子"
    # 对抗: 多个相同物体在不同位置
    # ----------------------------------------------------------
    def _gen_spatial_level(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 选择目标类别，尽量有多个同类物体
        target_category = self.rng.choice(list(CATEGORY_GROUPS.keys()))
        category_objects = CATEGORY_GROUPS[target_category]

        # 放入 2-3 个同类物体
        num_same = min(3, len(category_objects), num_objects)
        same_objects = list(self.rng.choice(category_objects, size=num_same, replace=True))

        target_idx = 0  # 第一个是目标
        objects = same_objects
        distractors = list(range(1, num_same))

        # 填充
        other = [o for o in ALL_YCB_OBJECTS if YCB_OBJECT_INFO[o]["category"] != target_category]
        fill_count = num_objects - len(objects)
        if fill_count > 0 and len(other) > 0:
            fill = self.rng.choice(other, size=min(fill_count, len(other)), replace=False)
            objects.extend(fill.tolist())

        # 空间位置标签（在实际仿真中根据物体位姿确定）
        positions = ["left", "right", "front", "back", "center"]
        position = self.rng.choice(positions)

        template = self.rng.choice(INSTRUCTION_TEMPLATES["spatial_level"])
        instruction = template.format(
            category=YCB_OBJECT_INFO[same_objects[0]]["category"],
            position=position,
        )

        return SceneConfig(
            scene_id=scene_id,
            object_ids=objects[:num_objects],
            target_idx=target_idx,
            instruction=instruction,
            instruction_type="spatial_level",
            distractor_ids=distractors,
        )

    # ----------------------------------------------------------
    # 部件级: "抓住杯子的把手"
    # 对抗: 物体朝向不同，把手位置变化
    # ----------------------------------------------------------
    def _gen_part_level(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 选择有部件信息的物体类别
        part_categories = list(OBJECT_PARTS.keys())
        target_category = self.rng.choice(part_categories)
        category_objects = CATEGORY_GROUPS.get(target_category, [])

        if not category_objects:
            # fallback
            return self._gen_object_level(scene_id, num_objects, difficulty)

        target_obj = self.rng.choice(category_objects)
        objects = [target_obj]
        target_idx = 0
        distractors = []

        # 填充
        other = [o for o in ALL_YCB_OBJECTS if o != target_obj]
        fill_count = num_objects - 1
        if fill_count > 0:
            fill = self.rng.choice(other, size=min(fill_count, len(other)), replace=False)
            objects.extend(fill.tolist())

        # 选择部件
        parts = OBJECT_PARTS[target_category]
        part = self.rng.choice(parts)

        template = self.rng.choice(INSTRUCTION_TEMPLATES["part_level"])
        instruction = template.format(
            category=target_category,
            part=part,
        )

        config = SceneConfig(
            scene_id=scene_id,
            object_ids=objects[:num_objects],
            target_idx=target_idx,
            instruction=instruction,
            instruction_type="part_level",
            distractor_ids=distractors,
        )
        # 存储目标部件信息
        config.target_part = part
        return config

    # ----------------------------------------------------------
    # 功能级: "拿一个能喝水的东西"
    # 对抗: 外形相似但功能不同的物体
    # ----------------------------------------------------------
    def _gen_functional_level(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 选择功能
        func_name = self.rng.choice(list(FUNCTION_MAP.keys()))
        func_info = FUNCTION_MAP[func_name]
        target_categories = func_info["categories"]

        # 选择目标物体（属于目标功能类别）
        candidates = []
        for cat in target_categories:
            candidates.extend(CATEGORY_GROUPS.get(cat, []))

        if not candidates:
            return self._gen_object_level(scene_id, num_objects, difficulty)

        target_obj = self.rng.choice(candidates)
        objects = [target_obj]
        target_idx = 0
        distractors = []

        # 对抗: 外形相似但功能不同
        target_shape = YCB_OBJECT_INFO[target_obj]["shape"]
        similar_shape = [
            o for o in ALL_YCB_OBJECTS
            if o != target_obj
            and YCB_OBJECT_INFO[o]["shape"] == target_shape
            and YCB_OBJECT_INFO[o]["category"] not in target_categories
        ]
        if similar_shape:
            d = self.rng.choice(similar_shape)
            objects.append(d)
            distractors.append(len(objects) - 1)

        # 填充
        other = [o for o in ALL_YCB_OBJECTS if o not in objects]
        fill_count = num_objects - len(objects)
        if fill_count > 0 and len(other) > 0:
            fill = self.rng.choice(other, size=min(fill_count, len(other)), replace=False)
            objects.extend(fill.tolist())

        # 指令
        template = self.rng.choice(INSTRUCTION_TEMPLATES["functional_level"])
        instruction = template.format(
            function=func_info["verb"],
            function_noun=func_info["noun"],
        )

        return SceneConfig(
            scene_id=scene_id,
            object_ids=objects[:num_objects],
            target_idx=target_idx,
            instruction=instruction,
            instruction_type="functional_level",
            distractor_ids=distractors,
        )

    # ----------------------------------------------------------
    # 混合级: 组合多种粒度
    # ----------------------------------------------------------
    def _gen_mixed(self, scene_id, num_objects, difficulty) -> SceneConfig:
        # 随机组合属性+空间 或 属性+部件
        sub_type = self.rng.choice(["attribute_spatial", "attribute_part"])

        if sub_type == "attribute_spatial":
            config = self._gen_attribute_level(scene_id, num_objects, difficulty)
            # 添加空间信息
            positions = ["left", "right", "front", "back"]
            position = self.rng.choice(positions)
            target_info = YCB_OBJECT_INFO[config.object_ids[config.target_idx]]
            config.instruction = (
                f"Pick up the {target_info['color']} {target_info['category']} "
                f"on the {position}."
            )
            config.instruction_type = "mixed"

        else:  # attribute_part
            config = self._gen_part_level(scene_id, num_objects, difficulty)
            target_info = YCB_OBJECT_INFO[config.object_ids[config.target_idx]]
            target_category = target_info["category"]
            parts = OBJECT_PARTS.get(target_category, ["body"])
            part = self.rng.choice(parts)
            config.instruction = (
                f"Pick up the {target_info['color']} {target_category} "
                f"by its {part}."
            )
            config.instruction_type = "mixed"

        return config


# ============================================================
# 批量场景生成
# ============================================================

def generate_curriculum_dataset(
    num_scenes: int = 3000,
    num_objects: int = 5,
    seed: int = 42,
    difficulty: str = "medium",
) -> List[SceneConfig]:
    """
    生成完整的课程学习数据集

    分配比例:
    - object_level:     20%
    - attribute_level:  20%
    - spatial_level:    15%
    - part_level:       20%
    - functional_level: 15%
    - mixed:            10%
    """
    generator = IASCGenerator(seed=seed)

    type_ratios = {
        "object_level": 0.20,
        "attribute_level": 0.20,
        "spatial_level": 0.15,
        "part_level": 0.20,
        "functional_level": 0.15,
        "mixed": 0.10,
    }

    all_configs = []
    scene_id = 0

    for inst_type, ratio in type_ratios.items():
        count = int(num_scenes * ratio)
        print(f"  Generating {count} {inst_type} scenes...")

        for _ in range(count):
            config = generator.generate(
                scene_id=scene_id,
                instruction_type=inst_type,
                num_objects=num_objects,
                difficulty=difficulty,
            )
            all_configs.append(config)
            scene_id += 1

    # 打乱顺序
    np.random.RandomState(seed).shuffle(all_configs)

    # 更新 scene_id
    for i, config in enumerate(all_configs):
        config.scene_id = i

    return all_configs


def print_dataset_stats(configs: List[SceneConfig]):
    """打印数据集统计"""
    print(f"\n{'=' * 60}")
    print(f"  IASC Dataset Statistics")
    print(f"{'=' * 60}")
    print(f"  Total scenes: {len(configs)}")

    # 按类型统计
    type_counts = {}
    for c in configs:
        t = c.instruction_type
        type_counts[t] = type_counts.get(t, 0) + 1

    for t, count in sorted(type_counts.items()):
        print(f"  {t:25s}: {count:5d} ({100*count/len(configs):.1f}%)")

    # 指令样例
    print(f"\n  Sample instructions:")
    seen_types = set()
    for c in configs:
        if c.instruction_type not in seen_types:
            seen_types.add(c.instruction_type)
            print(f"    [{c.instruction_type}] {c.instruction}")
    print(f"{'=' * 60}")


# ============================================================
# 主函数
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_scenes", type=int, default=3000)
    parser.add_argument("--num_objects", type=int, default=5)
    parser.add_argument("--difficulty", type=str, default="medium")
    parser.add_argument("--seed", type=int, default=42)
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--save_path", type=str,
                        default=str(repo_root / "data" / "iasc_configs.json"))
    args = parser.parse_args()

    print("Generating IASC curriculum dataset...")
    configs = generate_curriculum_dataset(
        num_scenes=args.num_scenes,
        num_objects=args.num_objects,
        seed=args.seed,
        difficulty=args.difficulty,
    )

    print_dataset_stats(configs)

    # 保存
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    data = [c.to_dict() for c in configs]
    with open(str(save_path), "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nSaved to: {save_path}")
