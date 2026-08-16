#!/usr/bin/env python3
"""Summarize GraspMind v2 revision experiment outputs."""

import json
import argparse
from pathlib import Path


def best_from_log(log_path: Path):
    if not log_path.exists():
        return None
    rows = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    return max(rows, key=lambda r: r.get("val_corr", -1))


def main():
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--output_dir", default=str(project_root / "outputs" / "revision_summary"))
    parser.add_argument("--base_output_dir", default=str(project_root / "outputs"))
    args = parser.parse_args()

    out = Path(args.output_dir)
    base = Path(args.base_output_dir)
    lines = []

    lines.append("== Data Scaling ==")
    for name in ["lcaf_v2_data_10", "lcaf_v2_data_25", "lcaf_v2_data_50", "lcaf_v2_data_75"]:
        best = best_from_log(out / "logs_v2" / name / "train_log.jsonl")
        if best:
            lines.append(
                f"{name:22s} ep={best['epoch']:3d} corr={best.get('val_corr',0):.4f} "
                f"auc={best.get('val_auc',0):.4f} top10={best.get('val_top10_prec',0):.4f} "
                f"miou={best.get('val_miou',0):.4f}"
            )

    lines.append("\n== Parameter Sensitivity ==")
    for name in [
        "lcaf_v2_lg03", "lcaf_v2_lg05", "lcaf_v2_lg10",
        "lcaf_v2_refine64", "lcaf_v2_refine128", "lcaf_v2_refine256",
        "lcaf_v2_np512", "lcaf_v2_np2048",
    ]:
        best = best_from_log(out / "logs_v2" / name / "train_log.jsonl")
        if best:
            lines.append(
                f"{name:22s} ep={best['epoch']:3d} corr={best.get('val_corr',0):.4f} "
                f"auc={best.get('val_auc',0):.4f} top10={best.get('val_top10_prec',0):.4f} "
                f"trans_cm={best.get('val_grasp_trans_err',0)*100:.2f} "
                f"rot={best.get('val_grasp_rot_err_deg',0):.2f}"
            )

    lines.append("\n== Existing Main Runs ==")
    for name in ["graspmind_final", "graspmind_with_refinement", "graspmind_no_grasp", "anygrasp_lang", "clip_fusion", "lgd"]:
        best = best_from_log(base / "logs_v2" / name / "train_log.jsonl")
        if best:
            lines.append(
                f"{name:22s} corr={best.get('val_corr',0):.4f} auc={best.get('val_auc',0):.4f} "
                f"top10={best.get('val_top10_prec',0):.4f}"
            )

    rev_json = out / "revision_experiments" / "revision_results.json"
    if rev_json.exists():
        data = json.loads(rev_json.read_text())
        lines.append("\n== Runtime ==")
        r = data.get("runtime", {})
        if r:
            lines.append(
                f"params_m={r.get('params_m',0):.1f} tokenize_ms={r.get('tokenize_ms',0):.1f} "
                f"forward_ms={r.get('forward_ms',0):.1f} total_ms={r.get('total_decision_ms',0):.1f} "
                f"fps={r.get('fps',0):.2f}"
            )
        lines.append("\n== Contextual Robustness ==")
        for k, v in data.get("contextual_robustness", {}).items():
            lines.append(f"{k:20s} corr={v.get('corr',0):.4f} auc={v.get('auc',0):.4f} top10={v.get('top10_prec',0):.4f}")
        lines.append("\n== Textual Limitation Probes ==")
        for k, v in data.get("textual_limitations", {}).items():
            lines.append(f"{k:20s} corr={v.get('corr',0):.4f} auc={v.get('auc',0):.4f} top10={v.get('top10_prec',0):.4f}")

    summary = "\n".join(lines)
    out.mkdir(parents=True, exist_ok=True)
    (out / "revision_summary.txt").write_text(summary)
    print(summary)
    print(f"\nSaved: {out / 'revision_summary.txt'}")


if __name__ == "__main__":
    main()
