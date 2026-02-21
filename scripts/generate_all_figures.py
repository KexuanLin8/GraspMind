#!/usr/bin/env python3
"""
GraspMind - 论文全套可视化 v6 (ICCV 顶会规范)

结构严格分离 Baseline Comparison 和 Ablation Study:

  Section 4.2 - Comparison with Baselines:
    Fig 3: Baseline 定性对比 (Scene|GT|Ours|CLIP+Concat|FiLM|Where2Act|LCAF-orig)
    Fig 6: Per-granularity Baseline 柱状图
    Table 1: 主结果表 (LaTeX)

  Section 4.3 - Ablation Study:
    Fig 4: 消融定性对比 (Scene|GT|Full|-Lang|-CA|-IASC)
    Fig 5: 训练曲线 (仅消融变体)
    Table 2: 消融表 (LaTeX)

  其他:
    Fig 1: 仿真环境渲染
    Fig 2: 多粒度定性展示 (主模型能力)

风格: Times New Roman, Okabe-Ito 色盲友好, 300 DPI
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ============================================================
# Okabe-Ito 色盲友好调色板
# ============================================================

OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "purple": "#CC79A7", "sky_blue": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#999999",
}

# --- Baseline 方法配色 (Section 4.2) ---
BASELINE_COLORS = {
    "Ours (CLIP+CA)":  OI["blue"],
    "CLIP+Concat":     OI["sky_blue"],
    "FiLM":            OI["green"],
    "Where2Act":       OI["orange"],
    "LCAF (learned)":  OI["purple"],
    "LCAF+PTv2":       OI["vermillion"],
}
BASELINE_HATCHES = {
    "Ours (CLIP+CA)": "", "CLIP+Concat": "//", "FiLM": "\\\\",
    "Where2Act": "xx", "LCAF (learned)": "..", "LCAF+PTv2": "++",
}

# --- Ablation 配色 (Section 4.3) ---
ABLATION_COLORS = {
    "Full Model":     OI["blue"],
    "w/o Language":   OI["orange"],
    "w/o Cross-Attn": OI["green"],
    "w/o IASC":       OI["vermillion"],
}
ABLATION_HATCHES = {
    "Full Model": "", "w/o Language": "//",
    "w/o Cross-Attn": "\\\\", "w/o IASC": "xx",
}

# YCB 物体真实 RGB
REAL_COLORS = {
    "red":    np.array([0.85, 0.18, 0.15]),
    "yellow": np.array([0.92, 0.82, 0.15]),
    "brown":  np.array([0.60, 0.38, 0.18]),
    "blue":   np.array([0.18, 0.35, 0.78]),
    "white":  np.array([0.88, 0.88, 0.88]),
    "orange": np.array([0.95, 0.55, 0.10]),
    "green":  np.array([0.20, 0.68, 0.20]),
}
TABLE_COLOR = np.array([0.82, 0.78, 0.72])

GRANULARITIES = ["object", "attribute", "spatial", "functional", "part", "mixed"]
GRAN_LABELS   = ["Object", "Attribute", "Spatial", "Functional", "Part", "Mixed"]


# ============================================================
# 实验数据: 自动从训练 log 中提取
# ============================================================

def _parse_best_from_log(log_dir):
    """
    从训练 log 目录中提取 best epoch 的所有指标.
    返回 (overall_dict, per_gran_dict) 或 (None, None).

    overall_dict: {"corr": float, "auc": float, "top10": float}
    per_gran_dict: {"object": float, "attribute": float, ...}
    """
    log_dir = Path(log_dir)
    best_entry = None
    best_corr = -999

    # 搜索候选文件: 优先 jsonl, 然后 train.log, 然后 *_train.log
    candidates = [log_dir / "train_log_v2.jsonl", log_dir / "train.log"]
    # 也搜索目录下所有 *_train.log (tee 输出的 stdout log)
    if log_dir.exists():
        for extra in sorted(log_dir.glob("*_train.log")):
            if extra not in candidates:
                candidates.append(extra)

    for fpath in candidates:
        if not fpath.exists():
            continue
        is_jsonl = "jsonl" in fpath.name
        with open(str(fpath)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if is_jsonl:
                    try:
                        d = json.loads(line)
                        vc = d.get("val_corr", 0)
                        if vc > best_corr:
                            best_corr = vc
                            best_entry = d
                    except Exception:
                        pass
                else:
                    # stdout 格式: Epoch X/Y | ... | corr=0.xxx | top10=0.xxx | auc=0.xxx
                    if "corr=" not in line:
                        continue
                    try:
                        parts = line.split("|")
                        d = {}
                        for part in parts:
                            part = part.strip()
                            if part.startswith("corr="):
                                d["val_corr"] = float(part.split("=")[1])
                            elif part.startswith("top10="):
                                d["val_top10_prec"] = float(part.split("=")[1])
                            elif part.startswith("auc="):
                                d["val_auc_approx"] = float(part.split("=")[1])
                        vc = d.get("val_corr", 0)
                        if vc > best_corr:
                            best_corr = vc
                            best_entry = d
                    except Exception:
                        pass
        if best_entry is not None:
            break  # 优先用 jsonl

    if best_entry is None:
        return None, None

    overall = {
        "corr":  best_entry.get("val_corr", 0),
        "auc":   best_entry.get("val_auc_approx", 0),
        "top10": best_entry.get("val_top10_prec", 0),
    }

    # 分粒度: log 中字段名为 val_corr_object_level 等
    per_gran = {}
    type_map = {
        "object_level": "object", "attribute_level": "attribute",
        "spatial_level": "spatial", "functional_level": "functional",
        "part_level": "part", "mixed": "mixed",
    }
    for log_key, gran_key in type_map.items():
        val = best_entry.get(f"val_corr_{log_key}", 0)
        per_gran[gran_key] = val

    return overall, per_gran


def auto_collect_results():
    """
    收集实验结果. 优先从 eval_results.json (统一评估) 读取, 回退到 log 解析.
    返回 (BASELINE_OVERALL, BASELINE_PER_GRAN, ABLATION_OVERALL, ABLATION_PER_GRAN).
    """
    H = Path.home() / "GraspMind"

    # --- 优先从统一评估结果文件读取 ---
    eval_json = H / "outputs" / "eval_results.json"
    if eval_json.exists():
        print(f"  Loading unified eval results from: {eval_json}")
        with open(str(eval_json)) as f:
            eval_data = json.load(f)

        bl_ov, bl_pg, ab_ov, ab_pg = {}, {}, {}, {}
        for category, target_ov, target_pg in [
            ("baselines", bl_ov, bl_pg),
            ("ablations", ab_ov, ab_pg),
        ]:
            for name, data in eval_data.get(category, {}).items():
                target_ov[name] = data["overall"]
                target_pg[name] = data["per_gran"]
                ov = data["overall"]
                pg = data["per_gran"]
                pg_str = "  ".join(f"{g}={pg.get(g,0):.3f}" for g in GRANULARITIES)
                print(f"    {name:25s} -> corr={ov['corr']:.4f}  auc={ov['auc']:.4f}  "
                      f"top10={ov['top10']:.4f}")
                print(f"    {'':25s}    per-gran: {pg_str}")

        return bl_ov, bl_pg, ab_ov, ab_pg

    # --- 回退: 从训练 log 解析 ---
    print("  [WARN] eval_results.json not found, falling back to log parsing")
    print("         Run 'python3 scripts/evaluate_all.py' first for accurate results!")

    B = H / "outputs_baselines"
    baseline_dirs = {
        "Ours (CLIP+CA)":  [B / "clip_crossattn" / "logs", B],
        "CLIP+Concat":     [B / "clip_concat" / "logs",    B],
        "FiLM":            [B / "film" / "logs",            B],
        "Where2Act":       [B / "where2act" / "logs",       B],
        "LCAF (learned)":  [H / "outputs_multi" / "logs"],
        "LCAF+PTv2":       [B / "lcaf_ptv2" / "logs",      B],
    }
    ablation_dirs = {
        "Full Model":     [B / "clip_crossattn" / "logs"],
        "w/o Language":   [B / "where2act" / "logs"],
        "w/o Cross-Attn": [B / "clip_concat" / "logs"],
        "w/o IASC":       [B / "clip_crossattn_no_iasc" / "logs"],
    }

    def _collect(dirs_map):
        overall_dict = {}
        per_gran_dict = {}
        for name, log_dirs in dirs_map.items():
            ov, pg = None, None
            for log_dir in log_dirs:
                ov, pg = _parse_best_from_log(log_dir)
                if ov is not None:
                    break
            if ov is not None:
                overall_dict[name] = ov
                per_gran_dict[name] = pg
                pg_str = "  ".join(f"{g}={pg.get(g,0):.3f}" for g in GRANULARITIES)
                print(f"    {name:25s} -> corr={ov['corr']:.4f}  auc={ov['auc']:.4f}  "
                      f"top10={ov['top10']:.4f}")
                print(f"    {'':25s}    per-gran: {pg_str}")
            else:
                overall_dict[name] = {"corr": 0, "auc": 0, "top10": 0}
                per_gran_dict[name] = {g: 0 for g in GRANULARITIES}
                print(f"    {name:25s} -> [NOT FOUND] (searched: {[str(d) for d in log_dirs]})")
        return overall_dict, per_gran_dict

    print("  Auto-collecting Baseline results...")
    bl_ov, bl_pg = _collect(baseline_dirs)
    print("  Auto-collecting Ablation results...")
    ab_ov, ab_pg = _collect(ablation_dirs)

    return bl_ov, bl_pg, ab_ov, ab_pg


# 全局变量, 在 main() 中自动填充
BASELINE_OVERALL = {}
BASELINE_PER_GRAN = {}
ABLATION_OVERALL = {}
ABLATION_PER_GRAN = {}


# ============================================================
# 样式 (Times New Roman)
# ============================================================

def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "lines.linewidth": 1.8,
    })


def save_fig(fig, out_path, dpi=300):
    """保存 PNG + PDF 双格式."""
    out_path = Path(out_path)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight', facecolor='white')
    pdf_path = out_path.with_suffix('.pdf')
    fig.savefig(str(pdf_path), bbox_inches='tight', facecolor='white')
    print(f"    -> {out_path}")
    print(f"    -> {pdf_path}")


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    H = Path.home() / "GraspMind"
    p.add_argument("--data_dir",   default=str(H / "data" / "scenes_multiobj"))
    p.add_argument("--scenes_dir", default=str(H / "data" / "scenes"))
    p.add_argument("--output_dir", default=str(H / "outputs" / "paper_figures_v6"))
    # 主模型 (Ours = CLIP+CrossAttn)
    p.add_argument("--ckpt_ours",     default=str(H / "outputs_baselines" / "clip_crossattn" / "checkpoints" / "best.pt"))
    # Baselines
    p.add_argument("--ckpt_clip_concat", default=str(H / "outputs_baselines" / "clip_concat" / "checkpoints" / "best.pt"))
    p.add_argument("--ckpt_film",        default=str(H / "outputs_baselines" / "film" / "checkpoints" / "best.pt"))
    p.add_argument("--ckpt_where2act",   default=str(H / "outputs_baselines" / "where2act" / "checkpoints" / "best.pt"))
    p.add_argument("--ckpt_lcaf_orig",   default=str(H / "outputs_multi" / "checkpoints" / "best.pt"))
    # Ablation (基于 CLIP+CA)
    # Full Model = ckpt_ours
    # w/o Language = ckpt_where2act
    # w/o Cross-Attn = ckpt_clip_concat
    p.add_argument("--ckpt_abl_noiasc",  default=str(H / "outputs_baselines" / "clip_crossattn_no_iasc" / "checkpoints" / "best.pt"))
    return p.parse_args()


# ============================================================
# 点云绘制
# ============================================================

def get_point_colors(labels, objects_list, ycb_info):
    N = len(labels)
    colors = np.tile(TABLE_COLOR, (N, 1))
    for i, obj_id in enumerate(objects_list):
        mask = labels == (i + 1)
        info = ycb_info.get(obj_id, {})
        rgb = REAL_COLORS.get(info.get("color", "grey"), np.array([0.5, 0.5, 0.5]))
        colors[mask] = rgb
    return colors


def plot_scene(ax, pc, labels, objects_list, ycb_info, ps=22):
    colors = get_point_colors(labels, objects_list, ycb_info)
    bg = labels == 0
    if bg.any():
        ax.scatter(pc[bg, 0], pc[bg, 1], c=[TABLE_COLOR], s=ps * 0.3,
                   alpha=0.3, edgecolors='none', rasterized=True, zorder=1)
    fg = ~bg
    if fg.any():
        ax.scatter(pc[fg, 0], pc[fg, 1], c=colors[fg], s=ps,
                   alpha=0.88, edgecolors='white', linewidths=0.15,
                   rasterized=True, zorder=2)
    for i, obj_id in enumerate(objects_list):
        mask = labels == (i + 1)
        if mask.sum() < 10:
            continue
        cx, cy = pc[mask, 0].mean(), pc[mask, 1].mean()
        info = ycb_info.get(obj_id, {})
        txt = f"{info.get('color', '')} {info.get('category', '?')}"
        ax.annotate(txt.strip(), (cx, cy), fontsize=5.5, ha='center', va='center',
                    fontweight='bold', color='white', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=0.72))
    ax.set_aspect('equal'); ax.set_xlim(-0.38, 0.38); ax.set_ylim(-0.38, 0.38); ax.axis('off')


def plot_aff(ax, pc, labels, aff, ps=22, cmap='viridis'):
    vmax = max(aff.max(), 0.3)
    bg = labels == 0
    fg = ~bg
    if bg.any():
        ax.scatter(pc[bg, 0], pc[bg, 1], c='#D5D0C8', s=ps * 0.3,
                   alpha=0.3, edgecolors='none', rasterized=True, zorder=1)
    if fg.any():
        order = np.argsort(aff[fg])
        ax.scatter(pc[fg][order, 0], pc[fg][order, 1],
                   c=aff[fg][order], cmap=cmap, s=ps,
                   vmin=0, vmax=vmax, alpha=0.88,
                   edgecolors='white', linewidths=0.15,
                   rasterized=True, zorder=2)
    ax.set_aspect('equal'); ax.set_xlim(-0.38, 0.38); ax.set_ylim(-0.38, 0.38); ax.axis('off')


# ============================================================
# 模型加载 (支持所有模型类型)
# ============================================================

def load_any_model(ckpt_path, device="cpu"):
    """
    从 checkpoint 自动加载正确类型的模型.
    checkpoint['args']['model'] 记录了模型类型.
    """
    import torch
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from models.lcaf_network import LCAFNetwork
    from models.baselines import build_model

    p = Path(ckpt_path)
    if not p.exists():
        return None
    ckpt = torch.load(str(p), map_location=device, weights_only=False)
    sa = ckpt.get("args", {})
    model_name = sa.get("model", "lcaf")
    feat_dim = sa.get("feat_dim", 256)
    num_points = sa.get("num_points", 1024)

    if model_name == "lcaf":
        model = LCAFNetwork(feat_dim=feat_dim, num_points=num_points)
    else:
        model = build_model(model_name, feat_dim=feat_dim, num_points=num_points)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def load_scene(data_dir, sid):
    data_dir = Path(data_dir)
    pc = np.load(str(data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy")).astype(np.float32)
    lab = np.load(str(data_dir / "annotations" / f"{sid:06d}_object_labels.npy")).astype(np.int32)
    aff = np.load(str(data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy")).astype(np.float32)
    valid = np.linalg.norm(pc, axis=-1) > 0.001
    vpc, vlab = pc[valid], lab[valid]
    vaff = aff[valid] if len(aff) == len(pc) else np.zeros(valid.sum(), dtype=np.float32)
    n = 1024
    idx = np.random.choice(len(vpc), n, replace=(len(vpc) < n))
    return vpc[idx], vlab[idx], vaff[idx]


def predict(model, pc, instruction, device):
    import torch
    xyz = torch.from_numpy(pc).unsqueeze(0).float().to(device)
    tokens = model.lang_encoder.tokenize(instruction).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(xyz, tokens)["affordance"][0].cpu().numpy()


def _verify_spatial(cfg, spc, slab):
    inst = cfg.get("instruction", "")
    if "left" not in inst.lower() and "right" not in inst.lower():
        return True
    target_idx = cfg.get("target_idx", 0)
    target_mask = slab == (target_idx + 1)
    other_mask = (slab > 0) & (~target_mask)
    if target_mask.sum() < 10 or other_mask.sum() < 10:
        return False
    tmx = spc[target_mask, 0].mean()
    omx = spc[other_mask, 0].mean()
    if "right" in inst.lower():
        return tmx > omx + 0.03
    elif "left" in inst.lower():
        return tmx < omx - 0.03
    return True


def _select_best(model, configs, data_dir, device, inst_type, max_cand=15):
    best, best_corr = None, -999
    cands = [c for c in configs if c.get("instruction_type") == inst_type
             and c.get("num_objects", 0) >= 4]
    for cfg in cands[:max_cand]:
        try:
            spc, slab, saff = load_scene(data_dir, cfg["scene_id"])
        except Exception:
            continue
        if inst_type == "spatial_level" and not _verify_spatial(cfg, spc, slab):
            continue
        pred = predict(model, spc, cfg["instruction"], device)
        mask = slab > 0
        if mask.sum() < 20:
            continue
        corr = float(np.corrcoef(saff[mask], pred[mask])[0, 1])
        if not np.isnan(corr) and corr > best_corr:
            best_corr = corr
            best = (cfg, spc, slab, saff, pred, corr)
    return best


# ============================================================
# Fig 1: Simulation Environment
# ============================================================

def figure1_simulation(args, output_dir):
    print("  [Fig 1] Simulation Environment...")
    rgb_dir = Path(args.scenes_dir) / "rgb"
    if not rgb_dir.exists() or not HAS_PIL:
        print("    SKIP"); return

    all_pngs = sorted(rgb_dir.glob("*_base_camera.png"))
    if not all_pngs:
        print("    SKIP"); return

    n = len(all_pngs)
    start = max(1, n // 20)
    pool = all_pngs[start:]
    step = max(1, len(pool) // 8)
    candidates = [pool[i * step] for i in range(min(8, len(pool)))]

    selected = []
    for p in candidates:
        if len(selected) >= 6:
            break
        try:
            img = np.array(PILImage.open(str(p)))
            h, w = img.shape[:2]
            if img[h // 3:, w // 4: 3 * w // 4].std() > 20:
                selected.append(img)
        except Exception:
            continue

    if len(selected) < 6:
        step2 = max(1, n // 6)
        for i in range(6):
            if len(selected) >= 6: break
            try:
                selected.append(np.array(PILImage.open(str(all_pngs[i * step2]))))
            except Exception:
                pass

    num = len(selected)
    fig, axes = plt.subplots(1, num, figsize=(3.5 * num, 3.2))
    if num == 1: axes = [axes]
    for i, img in enumerate(selected):
        axes[i].imshow(img); axes[i].axis('off')

    fig.suptitle("ManiSkill3 Simulation Environment (PickSingleYCB-v1)",
                 fontsize=13, fontweight='bold', y=1.02)
    fig.subplots_adjust(wspace=0.03)

    out = output_dir / "fig1_simulation_env.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Fig 2: Multi-Granularity (主模型能力展示)
# ============================================================

def figure2_multigranularity(args, output_dir):
    print("  [Fig 2] Multi-Granularity Qualitative...")

    import torch
    data_dir = Path(args.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_any_model(args.ckpt_ours, device)
    if model is None:
        print("    SKIP: main model not found"); return

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from data.scene_generator import YCB_OBJECT_INFO as YCB_INFO

    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    types = ["object_level", "attribute_level", "spatial_level",
             "functional_level", "part_level", "mixed"]
    labels = ["Object", "Attribute", "Spatial", "Functional", "Part", "Mixed"]

    print("    Selecting best examples...")
    selected = []
    for ttype, tlabel in zip(types, labels):
        r = _select_best(model, configs, data_dir, device, ttype)
        if r:
            cfg, spc, slab, saff, pred, corr = r
            selected.append((cfg, spc, slab, saff, pred, tlabel))
            print(f"      {tlabel}: scene {cfg['scene_id']}, r={corr:.3f}")

    ncols = len(selected)
    if ncols == 0:
        print("    SKIP"); return

    fig, axes = plt.subplots(3, ncols, figsize=(3.3 * ncols + 1.0, 10),
                             gridspec_kw={"hspace": 0.20, "wspace": 0.06, "left": 0.07})
    if ncols == 1: axes = axes[:, np.newaxis]

    for col, (cfg, spc, slab, saff, pred, gl) in enumerate(selected):
        objs = cfg.get("objects", [])
        tobj = cfg.get("target_object", "")
        tinfo = YCB_INFO.get(tobj, {})
        inst = cfg["instruction"]
        tname = f"{tinfo.get('color', '')} {tinfo.get('category', '')}".strip()

        plot_scene(axes[0, col], spc, slab, objs, YCB_INFO, ps=20)
        plot_aff(axes[1, col], spc, slab, saff, ps=20)
        plot_aff(axes[2, col], spc, slab, pred, ps=20)

        axes[0, col].set_title(f'{gl}\n"{inst}"', fontsize=6, style='italic', pad=4)
        axes[0, col].text(0.5, -0.02, f'target: {tname}', fontsize=5.5,
                          ha='center', va='top', color='grey',
                          transform=axes[0, col].transAxes)

    for r, (rl, rc) in enumerate(zip(
            ["Scene", "Ground Truth", "Prediction (Ours)"],
            ['black', OI["grey"], OI["blue"]])):
        axes[r, 0].annotate(rl, xy=(0, 0.5), xycoords='axes fraction',
                            xytext=(-12, 0), textcoords='offset points',
                            fontsize=10, fontweight='bold', color=rc,
                            ha='right', va='center', rotation=90)

    sm = plt.cm.ScalarMappable(cmap='viridis', norm=Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.93, 0.15, 0.010, 0.55])
    cb = fig.colorbar(sm, cax=cax); cb.set_label("Affordance Score", fontsize=9)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("Multi-Granularity Language-Conditioned Affordance Prediction",
                 fontsize=12, fontweight='bold', y=0.99)

    out = output_dir / "fig2_multigranularity.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Fig 3: Baseline Qualitative Comparison (Section 4.2)
# ============================================================

def figure3_baseline_qualitative(args, output_dir):
    print("  [Fig 3] Baseline Qualitative Comparison...")

    import torch
    data_dir = Path(args.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from data.scene_generator import YCB_OBJECT_INFO as YCB_INFO

    # 加载所有 baseline 模型
    baseline_specs = [
        ("Ours",        args.ckpt_ours,        OI["blue"]),
        ("CLIP+Concat", args.ckpt_clip_concat, OI["sky_blue"]),
        ("FiLM",        args.ckpt_film,        OI["green"]),
        ("Where2Act",   args.ckpt_where2act,   OI["orange"]),
        ("LCAF (orig)", args.ckpt_lcaf_orig,   OI["purple"]),
    ]
    models = {}
    for name, path, _ in baseline_specs:
        m = load_any_model(path, device)
        if m is not None:
            models[name] = m
            print(f"    Loaded: {name}")

    if "Ours" not in models:
        print("    SKIP: main model required"); return

    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    # 选 3 个有代表性的场景
    scene_types = ["attribute_level", "spatial_level", "functional_level"]
    scene_labels = ["Attribute", "Spatial", "Functional"]
    samples = []
    for ttype, tlabel in zip(scene_types, scene_labels):
        r = _select_best(models["Ours"], configs, data_dir, device, ttype, max_cand=15)
        if r:
            cfg, spc, slab, saff, _, corr = r
            samples.append((cfg, spc, slab, saff, tlabel))
            print(f"      {tlabel}: scene {cfg['scene_id']}, r={corr:.3f}")

    nrows = len(samples)
    if nrows == 0:
        print("    SKIP"); return

    avail = [(n, c) for n, _, c in baseline_specs if n in models]
    ncols = 2 + len(avail)  # Scene + GT + baselines

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.8 * nrows),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    if nrows == 1: axes = axes[np.newaxis, :]

    for row, (cfg, spc, slab, saff, tlabel) in enumerate(samples):
        inst = cfg["instruction"]
        objs = cfg.get("objects", [])
        tobj = cfg.get("target_object", "")
        tinfo = YCB_INFO.get(tobj, {})
        tname = f"{tinfo.get('color', '')} {tinfo.get('category', '')}".strip()

        plot_scene(axes[row, 0], spc, slab, objs, YCB_INFO, ps=16)
        axes[row, 0].text(0.5, -0.04,
                          f'{tlabel}: target = {tname}\n"{inst}"',
                          fontsize=6, style='italic', ha='center', va='top',
                          transform=axes[row, 0].transAxes,
                          bbox=dict(boxstyle='round,pad=0.2', fc='#f5f5f5',
                                    ec='grey', alpha=0.9))

        plot_aff(axes[row, 1], spc, slab, saff, ps=16)

        for mc, (mname, _) in enumerate(avail):
            pred = predict(models[mname], spc, inst, device)
            plot_aff(axes[row, 2 + mc], spc, slab, pred, ps=16)

    # Column headers
    headers = ["Scene", "Ground Truth"] + [n for n, _ in avail]
    hcolors = ['black', OI["grey"]] + [c for _, c in avail]
    for j, (h, hc) in enumerate(zip(headers, hcolors)):
        axes[0, j].set_title(h, fontsize=9.5, fontweight='bold', color=hc, pad=6)

    sm = plt.cm.ScalarMappable(cmap='viridis', norm=Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.93, 0.15, 0.008, 0.65])
    cb = fig.colorbar(sm, cax=cax); cb.set_label("Affordance Score", fontsize=9)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("Comparison with Baselines",
                 fontsize=13, fontweight='bold', y=1.0)

    out = output_dir / "fig3_baseline_qualitative.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Fig 4: Ablation Qualitative (Section 4.3)
# ============================================================

def figure4_ablation_qualitative(args, output_dir):
    print("  [Fig 4] Ablation Qualitative...")

    import torch
    data_dir = Path(args.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from data.scene_generator import YCB_OBJECT_INFO as YCB_INFO

    # 消融基于 CLIP+CA:
    #   Full Model     = CLIP+CA (Ours)
    #   w/o Language    = Where2Act (geometry only)
    #   w/o Cross-Attn  = CLIP+Concat
    #   w/o IASC        = CLIP+CA trained without IASC curriculum
    ablation_specs = [
        ("Full Model",     args.ckpt_ours,                OI["blue"]),
        ("w/o Language",   args.ckpt_where2act,            OI["orange"]),
        ("w/o Cross-Attn", args.ckpt_clip_concat,          OI["green"]),
        ("w/o IASC",       args.ckpt_abl_noiasc,           OI["vermillion"]),
    ]
    models = {}
    for name, path, _ in ablation_specs:
        m = load_any_model(path, device)
        if m is not None:
            models[name] = m
            print(f"    Loaded: {name}")

    if "Full Model" not in models:
        print("    SKIP"); return

    with open(str(data_dir / "iasc_configs.json")) as f:
        configs = json.load(f)

    scene_types = ["attribute_level", "spatial_level", "functional_level"]
    scene_labels = ["Attribute", "Spatial", "Functional"]
    samples = []
    for ttype, tlabel in zip(scene_types, scene_labels):
        r = _select_best(models["Full Model"], configs, data_dir, device, ttype)
        if r:
            cfg, spc, slab, saff, _, corr = r
            samples.append((cfg, spc, slab, saff, tlabel))
            print(f"      {tlabel}: scene {cfg['scene_id']}, r={corr:.3f}")

    nrows = len(samples)
    if nrows == 0:
        print("    SKIP"); return

    avail = [(n, c) for n, _, c in ablation_specs if n in models]
    ncols = 2 + len(avail)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.8 * nrows),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    if nrows == 1: axes = axes[np.newaxis, :]

    for row, (cfg, spc, slab, saff, tlabel) in enumerate(samples):
        inst = cfg["instruction"]
        objs = cfg.get("objects", [])
        tobj = cfg.get("target_object", "")
        tinfo = YCB_INFO.get(tobj, {})
        tname = f"{tinfo.get('color', '')} {tinfo.get('category', '')}".strip()

        plot_scene(axes[row, 0], spc, slab, objs, YCB_INFO, ps=16)
        axes[row, 0].text(0.5, -0.04,
                          f'{tlabel}: target = {tname}\n"{inst}"',
                          fontsize=6, style='italic', ha='center', va='top',
                          transform=axes[row, 0].transAxes,
                          bbox=dict(boxstyle='round,pad=0.2', fc='#f5f5f5',
                                    ec='grey', alpha=0.9))

        plot_aff(axes[row, 1], spc, slab, saff, ps=16)

        for mc, (mname, _) in enumerate(avail):
            pred = predict(models[mname], spc, inst, device)
            plot_aff(axes[row, 2 + mc], spc, slab, pred, ps=16)

    headers = ["Scene", "Ground Truth"] + [n for n, _ in avail]
    hcolors = ['black', OI["grey"]] + [c for _, c in avail]
    for j, (h, hc) in enumerate(zip(headers, hcolors)):
        axes[0, j].set_title(h, fontsize=9.5, fontweight='bold', color=hc, pad=6)

    sm = plt.cm.ScalarMappable(cmap='viridis', norm=Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.93, 0.15, 0.008, 0.65])
    cb = fig.colorbar(sm, cax=cax); cb.set_label("Affordance Score", fontsize=9)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("Ablation Study: Effect of Each Component",
                 fontsize=13, fontweight='bold', y=1.0)

    out = output_dir / "fig4_ablation_qualitative.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Fig 5: Training Curves (消融变体 only, Section 4.3)
# ============================================================

def sliding_window(vals, window=5):
    """滑动窗口平滑, 置信带 = mean ± 1 std (避免 min/max 造成阶梯状)."""
    n = len(vals)
    means, lows, highs = np.zeros(n), np.zeros(n), np.zeros(n)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        c = vals[lo:hi]
        m = np.mean(c)
        s = np.std(c)
        means[i] = m
        lows[i] = m - s
        highs[i] = m + s
    return means, lows, highs


def parse_log(path):
    """解析训练 log, 自动处理多次训练追加的情况 (只保留最后一轮)."""
    raw_epochs, raw_corrs, raw_aucs = [], [], []
    is_jsonl = "jsonl" in path.name
    with open(str(path)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if is_jsonl:
                try:
                    d = json.loads(line)
                    raw_epochs.append(d["epoch"])
                    raw_corrs.append(d.get("val_corr", 0))
                    raw_aucs.append(d.get("val_auc_approx", 0))
                except Exception:
                    pass
            else:
                if "Epoch" not in line or "corr=" not in line:
                    continue
                try:
                    parts = line.split("|")
                    ep = int(parts[0].strip().split()[1].split("/")[0])
                    cv = av = None
                    for p in parts:
                        p = p.strip()
                        if p.startswith("corr="):
                            cv = float(p.split("=")[1])
                        elif p.startswith("auc="):
                            av = float(p.split("=")[1])
                    if cv is not None:
                        raw_epochs.append(ep)
                        raw_corrs.append(cv)
                        raw_aucs.append(av or 0)
                except (ValueError, IndexError):
                    pass

    if not raw_epochs:
        return np.array([]), np.array([]), np.array([])

    # 检测多次训练: epoch 回退说明新一轮训练开始, 只保留最后一轮
    last_start = 0
    for i in range(1, len(raw_epochs)):
        if raw_epochs[i] <= raw_epochs[i - 1] - 3:  # epoch 回退 ≥ 3 视为新一轮
            last_start = i
    raw_epochs = raw_epochs[last_start:]
    raw_corrs = raw_corrs[last_start:]
    raw_aucs = raw_aucs[last_start:]

    # 按 epoch 去重 (保留最后出现的值)
    seen = {}
    for i, ep in enumerate(raw_epochs):
        seen[ep] = (raw_corrs[i], raw_aucs[i])
    sorted_eps = sorted(seen.keys())
    epochs = [e for e in sorted_eps]
    corrs = [seen[e][0] for e in sorted_eps]
    aucs = [seen[e][1] for e in sorted_eps]

    return np.array(epochs), np.array(corrs), np.array(aucs)


def _find_log(dirs_list):
    """在多个目录中搜索 log 文件, 返回 (epochs, corrs, aucs) 或 None."""
    for sd in dirs_list:
        sd = Path(sd)
        for fname in ["train_log_v2.jsonl", "train.log"]:
            p = sd / fname
            if p.exists():
                ep, cr, au = parse_log(p)
                if len(ep) > 0:
                    return ep, cr, au
        # 回退: *_train.log (tee stdout)
        if sd.exists():
            for extra in sorted(sd.glob("*_train.log")):
                ep, cr, au = parse_log(extra)
                if len(ep) > 0:
                    return ep, cr, au
    return None


def _plot_curves_panel(ax_corr, ax_auc, dirs_dict, colors_dict):
    """在一对 axes 上绘制训练曲线, 返回是否绘制了内容."""
    found = False
    for name, d in dirs_dict.items():
        search_dirs = d if isinstance(d, list) else [d]
        result = _find_log(search_dirs)
        if result is None:
            continue
        ep, cr, au = result

        found = True
        color = colors_dict.get(name, OI["grey"])
        cr_m, cr_lo, cr_hi = sliding_window(cr, 5)
        au_m, au_lo, au_hi = sliding_window(au, 5)

        ax_corr.plot(ep, cr_m, color=color, label=name, linewidth=2.0, zorder=3)
        ax_corr.fill_between(ep, cr_lo, cr_hi, color=color, alpha=0.10, zorder=2)
        ax_auc.plot(ep, au_m, color=color, label=name, linewidth=2.0, zorder=3)
        ax_auc.fill_between(ep, au_lo, au_hi, color=color, alpha=0.10, zorder=2)

    return found


def figure5_training_curves(output_dir):
    print("  [Fig 5] Training Curves (Baselines + Ablation)...")
    H = Path.home() / "GraspMind"
    B = H / "outputs_baselines"

    # --- 上排: Baseline Comparison ---
    baseline_dirs = {
        "Ours (CLIP+CA)":  [B / "clip_crossattn" / "logs"],
        "CLIP+Concat":     [B / "clip_concat" / "logs"],
        "FiLM":            [B / "film" / "logs"],
        "Where2Act":       [B / "where2act" / "logs"],
        "LCAF (learned)":  [H / "outputs_multi" / "logs"],
        "LCAF+PTv2":       [B / "lcaf_ptv2" / "logs"],
    }
    bl_colors = {
        "Ours (CLIP+CA)":  "#D62728",  # 深红
        "CLIP+Concat":     "#0072B2",  # 深蓝
        "FiLM":            "#009E73",  # 深绿
        "Where2Act":       "#E69F00",  # 橙色
        "LCAF (learned)":  "#CC79A7",  # 粉紫
        "LCAF+PTv2":       "#8C564B",  # 棕色
    }

    # --- 下排: Ablation Study ---
    # Full Model     = CLIP+CA (Ours)
    # w/o Language    = Where2Act (geometry only)
    # w/o Cross-Attn  = CLIP+Concat
    # w/o IASC        = CLIP+CA on random multi-obj scenes
    ablation_dirs = {
        "Full Model":     [B / "clip_crossattn" / "logs"],
        "w/o Language":   [B / "where2act" / "logs"],
        "w/o Cross-Attn": [B / "clip_concat" / "logs"],
        "w/o IASC":       [B / "clip_crossattn_no_iasc" / "logs"],
    }
    abl_colors = {
        "Full Model":     "#0072B2",  # 深蓝
        "w/o Language":   "#E69F00",  # 橙色
        "w/o Cross-Attn": "#009E73",  # 深绿
        "w/o IASC":       "#D55E00",  # 朱红
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    # 上排: Baseline
    found_bl = _plot_curves_panel(axes[0, 0], axes[0, 1],
                                  baseline_dirs, bl_colors)
    # 下排: Ablation
    found_ab = _plot_curves_panel(axes[1, 0], axes[1, 1],
                                  ablation_dirs, abl_colors)

    if not found_bl and not found_ab:
        print("    SKIP"); plt.close(fig); return

    # 设置标题和轴标签
    row_configs = [
        ("Baseline Comparison", (0, 0.75), (0.45, 0.95)),
        ("Ablation Study", (0, 0.75), (0.45, 0.95)),
    ]
    for row_idx, (row_title, corr_ylim, auc_ylim) in enumerate(row_configs):
        ax_c, ax_a = axes[row_idx]
        for ax, yl, sub, ylim in [
            (ax_c, "Correlation", f"{row_title}: Validation Correlation", corr_ylim),
            (ax_a, "AUC",         f"{row_title}: Validation AUC",         auc_ylim),
        ]:
            ax.set_xlabel("Epoch")
            ax.set_ylabel(yl)
            ax.set_title(sub, fontsize=10, fontweight='bold')
            ax.legend(fontsize=7.5, frameon=True, framealpha=0.95,
                      loc='lower right', edgecolor='#cccccc')
            ax.grid(alpha=0.15)
            ax.set_ylim(ylim)

    fig.suptitle("Training Convergence", fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(h_pad=2.5)
    out = output_dir / "fig5_training_curves.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Fig 6: Per-Granularity Baseline Comparison (Section 4.2)
# ============================================================

def figure6_pergranularity_baselines(output_dir):
    print("  [Fig 6] Per-Granularity Baseline Comparison...")
    methods = list(BASELINE_PER_GRAN.keys())
    nm = len(methods)
    x = np.arange(len(GRANULARITIES))
    w = 0.80 / nm
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, mn in enumerate(methods):
        vals = [BASELINE_PER_GRAN[mn].get(g, 0) for g in GRANULARITIES]
        offset = (i - nm / 2 + 0.5) * w
        color = BASELINE_COLORS.get(mn, OI["grey"])
        hatch = BASELINE_HATCHES.get(mn, "")
        bars = ax.bar(x + offset, vals, w, label=mn, color=color,
                      hatch=hatch, edgecolor='white', linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            if v > 0.30:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.012,
                        f'{v:.2f}', ha='center', va='bottom',
                        fontsize=5.5, fontweight='bold')

    ax.set_ylabel("Correlation")
    ax.set_xticks(x)
    ax.set_xticklabels(GRAN_LABELS, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.legend(fontsize=8, loc='upper right', ncol=2, frameon=True, framealpha=0.95)
    ax.grid(axis='y', alpha=0.15, zorder=0)
    ax.set_title("Per-Granularity Performance Comparison", fontsize=12, fontweight='bold')

    out = output_dir / "fig6_pergranularity_baselines.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Table 1: Main Results (LaTeX, Section 4.2)
# ============================================================

def table1_main_results(output_dir):
    print("  [Table 1] Main Results (LaTeX)...")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Comparison with baseline methods on multi-object affordance prediction. "
        r"$\uparrow$ indicates higher is better. Best results in \textbf{bold}.}",
        r"\label{tab:main_results}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & Corr $\uparrow$ & AUC $\uparrow$ & Top-10\% Prec $\uparrow$ \\",
        r"\midrule",
    ]

    # 找最佳值
    best = {"corr": 0, "auc": 0, "top10": 0}
    for v in BASELINE_OVERALL.values():
        for k in best:
            best[k] = max(best[k], v[k])

    for name, vals in BASELINE_OVERALL.items():
        parts = []
        for k in ["corr", "auc", "top10"]:
            s = f"{vals[k]:.4f}"
            if vals[k] == best[k] and vals[k] > 0:
                s = r"\textbf{" + s + "}"
            parts.append(s)
        display_name = name.replace("(", r"(").replace(")", r")")
        lines.append(f"{display_name} & {' & '.join(parts)} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)

    out = output_dir / "table1_main_results.tex"
    with open(str(out), "w") as f:
        f.write(tex)
    print(f"    -> {out}")


# ============================================================
# Table 2: Ablation Study (LaTeX, Section 4.3)
# ============================================================

def table2_ablation(output_dir):
    print("  [Table 2] Ablation Study (LaTeX)...")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study. Each row removes one component from the full model.}",
        r"\label{tab:ablation}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Configuration & Corr $\uparrow$ & AUC $\uparrow$ & Top-10\% Prec $\uparrow$ \\",
        r"\midrule",
    ]

    for name, vals in ABLATION_OVERALL.items():
        parts = [f"{vals[k]:.4f}" for k in ["corr", "auc", "top10"]]
        if name == "Full Model":
            display = r"\textbf{Full Model (Ours)}"
            parts = [r"\textbf{" + p + "}" for p in parts]
        else:
            display = name
        lines.append(f"{display} & {' & '.join(parts)} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)

    out = output_dir / "table2_ablation.tex"
    with open(str(out), "w") as f:
        f.write(tex)
    print(f"    -> {out}")


# ============================================================
# Fig 7: Cross-Attention Interpretability
# ============================================================

def figure7_attention_visualization(args, output_dir):
    """
    可视化 Cross-Attention 的可解释性:
    展示模型在处理不同粒度指令时, 每个点对每个词的注意力权重.

    布局: 3 列 (3 个不同粒度的例子), 每列 2 行:
      上行: 点云 + affordance 热图
      下行: 每个词的平均注意力权重柱状图 (仅目标物体点的平均)
    """
    print("  [Fig 7] Cross-Attention Interpretability...")

    import torch
    data_dir = Path(args.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    model = load_any_model(args.ckpt_ours, device)
    if model is None:
        print("    SKIP: model not found"); return

    if not hasattr(model, 'cross_attention'):
        print("    SKIP: model has no cross_attention"); return

    # 加载配置
    config_path = data_dir / "iasc_configs.json"
    with open(str(config_path)) as f:
        configs = json.load(f)

    # 为每种粒度收集多个候选场景, 后面挑注意力最清晰的
    target_types = ["attribute", "spatial", "functional"]
    # 每种粒度的"关键词" -- 注意力应该集中在这些词上
    key_words = {
        "attribute": {"red", "blue", "green", "yellow", "white", "black", "small", "large", "big"},
        "spatial":   {"left", "right", "front", "back", "behind", "near", "far", "closest", "between"},
        "functional": {"drink", "pour", "eat", "clean", "store", "cut", "write", "cook", "wash"},
    }
    total = json.load(open(str(data_dir / "dataset_index.json")))["total_scenes"]
    val_start = int(total * 0.85)

    type_candidates = {t: [] for t in target_types}
    for c in configs:
        itype = c.get("instruction_type", "object_level").replace("_level", "").replace("_", "")
        if itype in target_types and c["scene_id"] >= val_start:
            type_candidates[itype].append(c)

    # 对每种粒度, 优先选指令中包含关键词的场景 (最多取 10 个候选)
    type_shortlist = {}
    for t in target_types:
        cands = type_candidates[t]
        # 按是否含关键词排序
        kw = key_words[t]
        scored = []
        for c in cands:
            inst_lower = c.get("instruction", "").lower()
            has_kw = any(w in inst_lower for w in kw)
            scored.append((has_kw, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        type_shortlist[t] = [s[1] for s in scored[:10]]

    if all(len(v) == 0 for v in type_shortlist.values()):
        print("    SKIP: no candidate scenes"); return

    # --- 辅助函数: 对单个场景计算注意力 ---
    def _compute_attn(cfg):
        """返回 (pc_s, labels_s, aff_pred, clean_words, avg_attn, avg_attn_norm, key_score)"""
        sid = cfg["scene_id"]
        instruction = cfg["instruction"]
        itype = cfg.get("instruction_type", "object").replace("_level", "").replace("_", "")

        pc_path = data_dir / "pointcloud" / f"{sid:06d}_base_camera.npy"
        aff_path = data_dir / "annotations" / f"{sid:06d}_base_camera_affordance.npy"
        label_path = data_dir / "annotations" / f"{sid:06d}_object_labels.npy"

        if not pc_path.exists():
            return None
        pc = np.load(str(pc_path)).astype(np.float32)
        aff_gt = np.load(str(aff_path)).astype(np.float32) if aff_path.exists() else np.zeros(len(pc))
        labels = np.load(str(label_path)).astype(np.int32) if label_path.exists() else np.zeros(len(pc), dtype=np.int32)

        n = 1024
        if len(pc) > n:
            idx_s = np.random.choice(len(pc), n, replace=False)
        elif len(pc) > 0:
            idx_s = np.random.choice(len(pc), n, replace=True)
        else:
            return None
        pc_s, aff_s, labels_s = pc[idx_s], aff_gt[idx_s], labels[idx_s]

        xyz_t = torch.from_numpy(pc_s).unsqueeze(0).to(device)
        tokens = model.lang_encoder.tokenize_batch([instruction]).to(device)

        with torch.no_grad():
            point_feat = model.point_backbone(xyz_t)
            if hasattr(model.lang_encoder, 'encode_with_sequence'):
                _, lang_seq, lang_pad_mask = model.lang_encoder.encode_with_sequence(tokens)
            else:
                lf = model.lang_encoder(tokens)
                lang_seq = lf.unsqueeze(1)
                lang_pad_mask = None

            fused, attn_weights = model.cross_attention(
                point_feat, lang_seq, key_padding_mask=lang_pad_mask,
                return_attn_weights=True,
            )
            aff_pred = model.affordance_head(fused).squeeze(0).cpu().numpy()

        attn_w = attn_weights.squeeze(0).cpu().numpy()  # (N, L)

        token_ids = tokens[0].cpu().numpy()
        if hasattr(model.lang_encoder, 'clip_tokenizer') and model.lang_encoder._clip_available:
            tokenizer = model.lang_encoder.clip_tokenizer
            decoded_tokens = tokenizer.convert_ids_to_tokens(token_ids)
            pad_id = tokenizer.pad_token_id or 0
        else:
            decoded_tokens = [f"t{i}" for i in range(len(token_ids))]
            pad_id = 0

        # 分离内容词和标点
        import string as _string
        punct_set = set(_string.punctuation)
        content_indices = []  # token 位置
        content_words = []
        for ti, (tok, tid) in enumerate(zip(decoded_tokens, token_ids)):
            if tid == pad_id or tok in ("<|startoftext|>", "<|endoftext|>", "[PAD]", "[CLS]", "[SEP]"):
                continue
            word = tok.replace("</w>", "").replace("##", "")
            if len(word) == 0:
                continue
            if all(c in punct_set for c in word):
                continue  # 标点不参与可视化, 但注意力重归一化到内容词上
            content_indices.append(ti)
            content_words.append(word)

        if len(content_indices) == 0:
            return None

        # 目标物体点, affordance 加权
        target_idx_val = cfg.get("target_idx", 0) + 1
        target_mask = (labels_s == target_idx_val)
        if target_mask.sum() < 5:
            target_mask = (aff_s > 0.1)
        if target_mask.sum() < 5:
            target_mask = np.ones(n, dtype=bool)

        # 只取内容词列, 重归一化 (将标点的注意力份额重分配给内容词)
        attn_content = attn_w[target_mask][:, content_indices]  # (n_target, n_content_words)
        row_sums = attn_content.sum(axis=1, keepdims=True)
        row_sums = np.clip(row_sums, 1e-8, None)
        attn_content_norm = attn_content / row_sums  # 逐行归一化

        aw = np.clip(aff_pred[target_mask], 0, None)
        if aw.sum() > 1e-6:
            aw = aw / aw.sum()
            avg_attn = (attn_content_norm * aw[:, None]).sum(axis=0)
        else:
            avg_attn = attn_content_norm.mean(axis=0)

        clean_words = content_words
        avg_attn_norm = avg_attn / avg_attn.max() if avg_attn.max() > 0 else avg_attn

        # 计算"关键词得分": 关键词的注意力占比越高越好
        kw = key_words.get(itype, set())
        kw_attn = sum(avg_attn[j] for j, w in enumerate(clean_words) if w.lower() in kw)
        key_score = kw_attn / (avg_attn.sum() + 1e-8)

        return {
            "cfg": cfg, "pc_s": pc_s, "labels_s": labels_s,
            "aff_pred": aff_pred, "clean_words": clean_words,
            "avg_attn": avg_attn, "avg_attn_norm": avg_attn_norm,
            "key_score": key_score, "instruction": instruction, "itype": itype,
        }

    # --- 为每种粒度选最佳场景 (关键词注意力占比最高的) ---
    examples = []
    for t in target_types:
        cands = type_shortlist.get(t, [])
        best_result = None
        best_score = -1
        for c in cands:
            result = _compute_attn(c)
            if result is not None and result["key_score"] > best_score:
                best_score = result["key_score"]
                best_result = result
        if best_result is not None:
            examples.append(best_result)
            print(f"      {t}: scene {best_result['cfg']['scene_id']}, "
                  f"key_score={best_score:.3f}, inst=\"{best_result['instruction']}\"")

    if len(examples) == 0:
        print("    SKIP: no valid examples"); return

    n_cols = len(examples)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 6.5),
                             gridspec_kw={"height_ratios": [1.2, 1]})
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    for col, ex in enumerate(examples):
        pc_s = ex["pc_s"]
        labels_s = ex["labels_s"]
        aff_pred = ex["aff_pred"]
        clean_words = ex["clean_words"]
        avg_attn = ex["avg_attn"]
        avg_attn_norm = ex["avg_attn_norm"]
        instruction = ex["instruction"]
        itype = ex["itype"]

        # --- 上行: 点云 + affordance ---
        ax_pc = axes[0, col]
        vmax = max(aff_pred.max(), 0.3)
        bg = labels_s == 0
        fg = ~bg
        if bg.any():
            ax_pc.scatter(pc_s[bg, 0], pc_s[bg, 1], c='#D5D0C8', s=8, alpha=0.3,
                          edgecolors='none', rasterized=True, zorder=1)
        if fg.any():
            order = np.argsort(aff_pred[fg])
            ax_pc.scatter(pc_s[fg][order, 0], pc_s[fg][order, 1],
                          c=aff_pred[fg][order], cmap='viridis', s=15,
                          vmin=0, vmax=vmax, alpha=0.88,
                          edgecolors='white', linewidths=0.15,
                          rasterized=True, zorder=2)
        ax_pc.set_aspect('equal')
        ax_pc.set_xlim(-0.38, 0.38)
        ax_pc.set_ylim(-0.38, 0.38)
        ax_pc.axis('off')

        # 标题: 粒度类型 + 指令
        short_inst = instruction if len(instruction) < 45 else instruction[:42] + "..."
        ax_pc.set_title(f"{itype.capitalize()}\n\"{short_inst}\"",
                        fontsize=8.5, fontweight='bold', pad=4)

        # --- 下行: 词级注意力柱状图 ---
        ax_bar = axes[1, col]
        n_words = len(clean_words)
        x_pos = np.arange(n_words)

        # 颜色: 高注意力词用深色, 低注意力词用浅色
        cmap_bar = plt.cm.YlOrRd
        bar_colors = [cmap_bar(v * 0.85 + 0.15) for v in avg_attn_norm]

        bars = ax_bar.bar(x_pos, avg_attn, color=bar_colors, edgecolor='white', linewidth=0.5)

        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(clean_words, rotation=45, ha='right', fontsize=7.5)
        ax_bar.set_ylabel("Attention", fontsize=8.5)
        ax_bar.set_xlim(-0.6, n_words - 0.4)
        ax_bar.tick_params(axis='y', labelsize=7)
        ax_bar.spines['top'].set_visible(False)
        ax_bar.spines['right'].set_visible(False)
        ax_bar.grid(axis='y', alpha=0.15)

    fig.suptitle("Cross-Attention Interpretability: Per-Word Attention Weights",
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout(h_pad=1.5)
    out = output_dir / "fig7_attention_visualization.png"
    save_fig(fig, out)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    global BASELINE_OVERALL, BASELINE_PER_GRAN, ABLATION_OVERALL, ABLATION_PER_GRAN

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    np.random.seed(42)

    print("=" * 60)
    print("  GraspMind Paper Figures v6")
    print(f"  Output: {output_dir}")
    print("=" * 60)

    # ---- 自动从 log 中收集实验数据 ----
    BASELINE_OVERALL, BASELINE_PER_GRAN, ABLATION_OVERALL, ABLATION_PER_GRAN = \
        auto_collect_results()

    # 不需要模型的图/表先跑
    table1_main_results(output_dir)
    table2_ablation(output_dir)
    figure5_training_curves(output_dir)
    figure6_pergranularity_baselines(output_dir)
    figure1_simulation(args, output_dir)

    # 需要模型推理的图
    figure2_multigranularity(args, output_dir)
    figure3_baseline_qualitative(args, output_dir)
    figure4_ablation_qualitative(args, output_dir)
    figure7_attention_visualization(args, output_dir)

    print(f"\n{'=' * 60}")
    print(f"  All done! Output: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
