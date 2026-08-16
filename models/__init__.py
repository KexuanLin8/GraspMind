from .hlg_module import HLGModule, GraspSpec, RuleBasedParser, QwenParser
from .lcaf_network import LCAFNetwork, PointNetPPBackbone, LanguageEncoder
from .baselines import (
    CLIPConcatNetwork, CLIPCrossAttnNetwork, FiLMNetwork,
    Where2ActNetwork, LCAFNetworkPTv2,
    PointTransformerV2Backbone, build_model, MODEL_REGISTRY,
)
from .lcaf_v2 import (
    LCAFv2Network, GraspMindLoss, GraspPoseHeadV2,
    LocalRefinementModule, TokenPointInfoNCE, RGBAwarePointBackbone,
)
from .baselines_v2 import (
    AnyGraspLangFilter, LGDNet, CLIPFusionGrasp,
    build_baseline_v2, MODEL_V2_REGISTRY,
)


def build_v2(name: str, feat_dim: int = 256, num_points: int = 1024, **kwargs):
    """统一 v2 模型构建入口"""
    if name == "lcaf_v2":
        return LCAFv2Network(feat_dim=feat_dim, num_points=num_points, **kwargs)
    if name in MODEL_V2_REGISTRY:
        return build_baseline_v2(name, feat_dim=feat_dim, num_points=num_points, **kwargs)
    raise ValueError(f"Unknown v2 model: {name}")
