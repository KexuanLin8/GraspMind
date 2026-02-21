"""
GraspMind - Hierarchical Language Grounding (HLG) Module
创新点 1: 将自然语言指令解析为结构化的 Grasp Specification

支持两种模式:
1. LLM 模式: 调用 Qwen API 进行结构化解析（精度高，用于推理和 demo）
2. 规则模式: 基于模板匹配的快速解析（速度快，用于批量处理训练数据）

输出格式 (Structured Grasp Specification):
{
    "target": "mug",           # 目标物体类别
    "attribute": "red",        # 属性 (颜色/大小/材质)
    "spatial": "left",         # 空间关系
    "part": "handle",          # 目标部件
    "constraint": "careful",   # 抓取约束
    "function": null            # 功能描述
}
"""

import os
import re
import json
from typing import Dict, Optional, List
from dataclasses import dataclass, field, asdict


# ============================================================
# Grasp Specification 数据结构
# ============================================================

@dataclass
class GraspSpec:
    """结构化抓取规格"""
    target: str = ""           # 目标物体类别
    attribute: str = ""        # 属性 (color, size, material)
    spatial: str = ""          # 空间关系 (left, right, front, back, near X)
    part: str = ""             # 目标部件 (handle, rim, body, cap)
    constraint: str = ""       # 约束 (careful, fast, stable)
    function: str = ""         # 功能 (drink, pour, eat, store)
    raw_instruction: str = ""  # 原始指令

    def to_dict(self) -> dict:
        return asdict(self)

    def granularity_level(self) -> str:
        """判断指令的语义粒度级别"""
        if self.part:
            return "part_level"
        if self.function:
            return "functional_level"
        if self.spatial and self.attribute:
            return "mixed"
        if self.spatial:
            return "spatial_level"
        if self.attribute:
            return "attribute_level"
        return "object_level"

    def to_text_features(self) -> List[str]:
        """将结构化 spec 转为可编码的文本片段列表"""
        features = []
        if self.target:
            features.append(f"target object: {self.target}")
        if self.attribute:
            features.append(f"attribute: {self.attribute}")
        if self.spatial:
            features.append(f"spatial relation: {self.spatial}")
        if self.part:
            features.append(f"grasp part: {self.part}")
        if self.constraint:
            features.append(f"constraint: {self.constraint}")
        if self.function:
            features.append(f"function: {self.function}")
        if not features:
            features.append(self.raw_instruction)
        return features


# ============================================================
# 规则解析器 (Rule-based Parser)
# 用于快速批量处理，不需要 API 调用
# ============================================================

class RuleBasedParser:
    """基于正则表达式和关键词匹配的指令解析器"""

    # 物体类别关键词
    OBJECT_KEYWORDS = [
        "mug", "cup", "bowl", "bottle", "can", "box", "pitcher",
        "apple", "banana", "lemon", "orange", "fruit",
        "cleanser", "soup", "cracker", "sugar", "pudding", "gelatin",
        "tuna", "meat",
    ]

    # 颜色关键词
    COLOR_KEYWORDS = ["red", "blue", "green", "yellow", "white", "brown", "orange", "black"]

    # 空间关键词
    SPATIAL_KEYWORDS = {
        "left": ["left", "left side"],
        "right": ["right", "right side"],
        "front": ["front", "near", "closest"],
        "back": ["back", "far", "farthest"],
        "center": ["center", "middle"],
    }

    # 部件关键词
    PART_KEYWORDS = ["handle", "rim", "body", "cap", "neck", "spout", "top",
                     "bottom", "side", "edge", "base", "stem"]

    # 功能关键词
    FUNCTION_KEYWORDS = {
        "drink": ["drink", "drinking", "sip"],
        "pour": ["pour", "pouring"],
        "eat": ["eat", "eating", "edible"],
        "store": ["store", "storage", "contain", "container"],
        "clean": ["clean", "cleaning", "wash"],
    }

    # 约束关键词
    CONSTRAINT_KEYWORDS = {
        "careful": ["careful", "carefully", "gently", "slow"],
        "stable": ["stable", "firmly", "tight"],
        "fast": ["quick", "quickly", "fast"],
    }

    def parse(self, instruction: str) -> GraspSpec:
        """解析单条指令"""
        text = instruction.lower().strip()
        spec = GraspSpec(raw_instruction=instruction)

        # 1. 提取目标物体
        for obj in self.OBJECT_KEYWORDS:
            if obj in text:
                spec.target = obj
                break

        # 2. 提取颜色属性
        for color in self.COLOR_KEYWORDS:
            if color in text:
                spec.attribute = color
                break

        # 3. 提取空间关系
        for spatial, keywords in self.SPATIAL_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                spec.spatial = spatial
                break

        # 4. 提取部件
        for part in self.PART_KEYWORDS:
            # 用 word boundary 匹配
            pattern = r'\b' + re.escape(part) + r'\b'
            if re.search(pattern, text):
                spec.part = part
                break

        # 5. 提取功能
        for func, keywords in self.FUNCTION_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                spec.function = func
                break

        # 6. 提取约束
        for constraint, keywords in self.CONSTRAINT_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                spec.constraint = constraint
                break

        return spec

    def parse_batch(self, instructions: List[str]) -> List[GraspSpec]:
        """批量解析"""
        return [self.parse(inst) for inst in instructions]


# ============================================================
# LLM 解析器 (Qwen API)
# 用于推理和 demo，精度更高
# ============================================================

class QwenParser:
    """通过 Qwen API 进行结构化指令解析"""

    SYSTEM_PROMPT = """You are a robot instruction parser. Given a natural language grasping instruction, extract structured information into a JSON format.

Output ONLY a JSON object with these fields (use empty string "" if not present):
- "target": object category (e.g., "mug", "bottle", "apple")
- "attribute": visual attribute like color/size (e.g., "red", "large")
- "spatial": spatial relation (e.g., "left", "right", "near the keyboard")
- "part": specific part to grasp (e.g., "handle", "rim", "body")
- "constraint": grasping constraint (e.g., "careful", "stable")
- "function": functional description (e.g., "drink", "pour")

Examples:
Input: "Pick up the red mug by its handle"
Output: {"target": "mug", "attribute": "red", "spatial": "", "part": "handle", "constraint": "", "function": ""}

Input: "Carefully grab something you can drink from on the left"
Output: {"target": "", "attribute": "", "spatial": "left", "part": "", "constraint": "careful", "function": "drink"}

Input: "Get the yellow bottle on the right side"
Output: {"target": "bottle", "attribute": "yellow", "spatial": "right", "part": "", "constraint": "", "function": ""}"""

    def __init__(self, api_key: str = None, model: str = "qwen-plus"):
        self.api_key = api_key or os.environ.get("QWEN_API_KEY", "")
        self.model = model
        self._client = None

        if not self.api_key:
            print("WARNING: No Qwen API key found. Set QWEN_API_KEY env variable.")
            print("Falling back to rule-based parser.")
            self._fallback = RuleBasedParser()
        else:
            self._fallback = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
            except ImportError:
                print("WARNING: openai package not installed. pip install openai")
                self._fallback = RuleBasedParser()
        return self._client

    def parse(self, instruction: str) -> GraspSpec:
        """调用 Qwen API 解析单条指令"""
        if self._fallback:
            return self._fallback.parse(instruction)

        client = self._get_client()
        if client is None:
            return RuleBasedParser().parse(instruction)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                ],
                temperature=0.1,
                max_tokens=200,
            )

            content = response.choices[0].message.content.strip()

            # 提取 JSON（处理可能的 markdown 包裹）
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            parsed = json.loads(content)

            spec = GraspSpec(
                target=parsed.get("target", ""),
                attribute=parsed.get("attribute", ""),
                spatial=parsed.get("spatial", ""),
                part=parsed.get("part", ""),
                constraint=parsed.get("constraint", ""),
                function=parsed.get("function", ""),
                raw_instruction=instruction,
            )
            return spec

        except Exception as e:
            print(f"  Qwen API error: {e}. Falling back to rule parser.")
            return RuleBasedParser().parse(instruction)

    def parse_batch(self, instructions: List[str]) -> List[GraspSpec]:
        """批量解析（带缓存）"""
        results = []
        for i, inst in enumerate(instructions):
            spec = self.parse(inst)
            results.append(spec)
            if (i + 1) % 50 == 0:
                print(f"  Parsed {i+1}/{len(instructions)} instructions")
        return results


# ============================================================
# HLG Module (统一接口)
# ============================================================

class HLGModule:
    """
    Hierarchical Language Grounding Module

    统一接口，自动选择解析后端:
    - 有 API key → Qwen LLM
    - 无 API key → 规则解析器

    用法:
        hlg = HLGModule()
        spec = hlg.parse("Pick up the red mug by its handle")
        print(spec.target)     # "mug"
        print(spec.attribute)  # "red"
        print(spec.part)       # "handle"
    """

    def __init__(self, use_llm: bool = True, api_key: str = None, model: str = "qwen-plus"):
        self.use_llm = use_llm

        if use_llm:
            self.parser = QwenParser(api_key=api_key, model=model)
        else:
            self.parser = RuleBasedParser()

        self.rule_parser = RuleBasedParser()  # 始终保留规则版作为 fallback
        self._cache = {}

    def parse(self, instruction: str) -> GraspSpec:
        """解析指令（带缓存）"""
        if instruction in self._cache:
            return self._cache[instruction]

        spec = self.parser.parse(instruction)
        self._cache[instruction] = spec
        return spec

    def parse_batch(self, instructions: List[str], use_cache: bool = True) -> List[GraspSpec]:
        """批量解析"""
        if use_cache:
            results = []
            uncached = []
            uncached_indices = []

            for i, inst in enumerate(instructions):
                if inst in self._cache:
                    results.append(self._cache[inst])
                else:
                    results.append(None)
                    uncached.append(inst)
                    uncached_indices.append(i)

            if uncached:
                # 对未缓存的使用规则解析器（快速）
                # LLM 只在推理时单条调用
                parsed = self.rule_parser.parse_batch(uncached)
                for idx, spec in zip(uncached_indices, parsed):
                    results[idx] = spec
                    self._cache[instructions[idx]] = spec

            return results
        else:
            return self.parser.parse_batch(instructions)

    def get_cache_stats(self) -> dict:
        return {"cache_size": len(self._cache)}


# ============================================================
# 测试
# ============================================================

def test_hlg():
    """测试 HLG 模块"""
    print("=" * 60)
    print("  HLG Module Test")
    print("=" * 60)

    # 测试指令
    test_instructions = [
        "Pick up the mug.",
        "Pick up the red mug.",
        "Grasp the left bottle.",
        "Grab the mug by its handle.",
        "Pick up something you can drink with.",
        "Carefully pick up the yellow bowl on the right by its rim.",
        "Get the apple.",
    ]

    # 规则解析器测试
    print("\n--- Rule-based Parser ---")
    hlg = HLGModule(use_llm=False)

    for inst in test_instructions:
        spec = hlg.parse(inst)
        level = spec.granularity_level()
        features = spec.to_text_features()
        print(f"\n  Input:    {inst}")
        print(f"  Level:    {level}")
        print(f"  Spec:     {spec.to_dict()}")
        print(f"  Features: {features}")

    # LLM 解析器测试（如果有 API key）
    api_key = os.environ.get("QWEN_API_KEY", "")
    if api_key:
        print("\n\n--- Qwen LLM Parser ---")
        hlg_llm = HLGModule(use_llm=True)

        for inst in test_instructions[:3]:  # 只测 3 条省 token
            spec = hlg_llm.parse(inst)
            print(f"\n  Input:  {inst}")
            print(f"  Spec:   {spec.to_dict()}")
    else:
        print("\n  [Skipping LLM test - no QWEN_API_KEY set]")

    print(f"\n{'=' * 60}")
    print(f"  HLG test complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    test_hlg()
