"""Lightweight YCB semantic catalog used by procedural data generation."""

from typing import List


YCB_OBJECT_INFO = {
    "002_master_chef_can": {"category": "can", "color": "brown", "shape": "cylinder", "function": "container"},
    "003_cracker_box": {"category": "box", "color": "red", "shape": "box", "function": "food"},
    "004_sugar_box": {"category": "box", "color": "yellow", "shape": "box", "function": "food"},
    "005_tomato_soup_can": {"category": "can", "color": "red", "shape": "cylinder", "function": "container"},
    "006_mustard_bottle": {"category": "bottle", "color": "yellow", "shape": "bottle", "function": "container"},
    "007_tuna_fish_can": {"category": "can", "color": "blue", "shape": "cylinder", "function": "container"},
    "008_pudding_box": {"category": "box", "color": "brown", "shape": "box", "function": "food"},
    "009_gelatin_box": {"category": "box", "color": "red", "shape": "box", "function": "food"},
    "010_potted_meat_can": {"category": "can", "color": "blue", "shape": "cylinder", "function": "container"},
    "011_banana": {"category": "fruit", "color": "yellow", "shape": "curved", "function": "food"},
    "013_apple": {"category": "fruit", "color": "red", "shape": "sphere", "function": "food"},
    "014_lemon": {"category": "fruit", "color": "yellow", "shape": "sphere", "function": "food"},
    "017_orange": {"category": "fruit", "color": "orange", "shape": "sphere", "function": "food"},
    "019_pitcher_base": {"category": "pitcher", "color": "white", "shape": "complex", "function": "pour"},
    "021_bleach_cleanser": {"category": "bottle", "color": "white", "shape": "bottle", "function": "cleaning"},
    "024_bowl": {"category": "bowl", "color": "brown", "shape": "bowl", "function": "container"},
    "025_mug": {"category": "mug", "color": "brown", "shape": "mug", "function": "drink"},
}

ALL_YCB_OBJECTS = list(YCB_OBJECT_INFO)
CATEGORY_GROUPS = {}
COLOR_GROUPS = {}
for object_id, info in YCB_OBJECT_INFO.items():
    CATEGORY_GROUPS.setdefault(info["category"], []).append(object_id)
    COLOR_GROUPS.setdefault(info["color"], []).append(object_id)


class SceneConfig:
    """Serializable scene specification used by the IASC sampler."""

    def __init__(
        self,
        scene_id: int,
        object_ids: List[str],
        target_idx: int,
        instruction: str,
        instruction_type: str,
        distractor_ids: List[int] = None,
    ):
        self.scene_id = scene_id
        self.object_ids = object_ids
        self.target_idx = target_idx
        self.instruction = instruction
        self.instruction_type = instruction_type
        self.distractor_ids = distractor_ids or []

    def to_dict(self) -> dict:
        target_object = self.object_ids[self.target_idx]
        return {
            "scene_id": self.scene_id,
            "object_ids": self.object_ids,
            "target_idx": self.target_idx,
            "target_object": target_object,
            "target_info": YCB_OBJECT_INFO.get(target_object, {}),
            "instruction": self.instruction,
            "instruction_type": self.instruction_type,
            "num_objects": len(self.object_ids),
            "distractor_ids": self.distractor_ids,
        }
