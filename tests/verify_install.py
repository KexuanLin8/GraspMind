#!/usr/bin/env python3
"""Fast dependency and source-tree verification without downloading CLIP."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import transformers

from data.object_catalog import ALL_YCB_OBJECTS
from models import LCAFv2Network, GraspMindLoss


assert sys.version_info[:2] == (3, 10), f"Expected Python 3.10, got {sys.version}"
assert tuple(map(int, np.__version__.split(".")[:2])) == (1, 26)
assert len(ALL_YCB_OBJECTS) >= 17

model = LCAFv2Network(
    feat_dim=256,
    num_points=512,
    lang_encoder_type="learnable",
    use_rgb=True,
    use_refinement=False,
)
assert model.refinement is None
assert isinstance(GraspMindLoss(), torch.nn.Module)

model.eval()
with torch.no_grad():
    xyz = torch.randn(2, 512, 3)
    rgb = torch.rand(2, 512, 3)
    tokens = model.lang_encoder.tokenize_batch([
        "Pick up the red box.",
        "Grasp the cup by its handle.",
    ])
    outputs = model(xyz, tokens, rgb)

assert outputs["affordance"].shape == (2, 512)
assert outputs["grasp_pos_offset"].shape == (2, 512, 3)
assert outputs["grasp_rotation"].shape == (2, 512, 3, 3)
assert outputs["grasp_width"].shape == (2, 512)
assert outputs["grasp_score"].shape == (2, 512)

print(f"Python:       {sys.version.split()[0]}")
print(f"PyTorch:      {torch.__version__}")
print(f"CUDA:         {torch.cuda.is_available()}")
print(f"NumPy:        {np.__version__}")
print(f"Transformers: {transformers.__version__}")
print("Source tree, final-model defaults, and forward pass: OK")
