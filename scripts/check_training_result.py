#!/usr/bin/env python3
"""
GraspMind - 训练结果检查脚本

训练在后台运行、终端关闭后，用此脚本查看:
- 是否训练完成
- 最佳验证指标 (corr, loss)
- 最后若干 epoch 的日志
- checkpoint 文件是否存在

用法:
    python3 scripts/check_training_result.py
    python3 scripts/check_training_result.py --log ~/GraspMind/outputs_multi/logs/train.log
    python3 scripts/check_training_result.py --output_dir ~/GraspMind/outputs_multi
"""

import re
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Check GraspMind training result")
    parser.add_argument("--output_dir", type=str,
                        default=str(Path.home() / "GraspMind" / "outputs_multi"),
                        help="训练输出目录 (含 checkpoints/ 和 logs/)")
    parser.add_argument("--log", type=str, default=None,
                        help="直接指定 log 文件路径 (覆盖 output_dir 推断)")
    parser.add_argument("--tail", type=int, default=25,
                        help="打印 log 最后多少行")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    log_path = Path(args.log) if args.log else (out_dir / "logs" / "train.log")

    print("=" * 60)
    print("  GraspMind Training Result Check")
    print("=" * 60)
    print(f"  Output dir:  {out_dir}")
    print(f"  Log file:    {log_path}")
    print()

    # 1. 确定 log 文件 (优先 --log, 再 train.log, 再 jsonl)
    if args.log and Path(args.log).exists():
        log_path = Path(args.log)
    elif log_path.exists():
        pass
    else:
        jsonl_path = out_dir / "logs" / "train_log_v2.jsonl"
        if jsonl_path.exists():
            log_path = jsonl_path
        else:
            print("  [WARN] No log file found. Training may not have started.")
            print("  Tried: " + str(out_dir / "logs" / "train.log"))
            print("     and " + str(out_dir / "logs" / "train_log_v2.jsonl"))
            print("=" * 60)
            return

    # 2. 解析 log (支持 .log 或 .jsonl)
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # 找 "Training Complete!" 和 "Best val corr"
    completed = False
    best_corr = None
    best_loss = None
    best_epoch_line = None
    total_epochs = None

    if log_path.suffix == ".jsonl" or "jsonl" in log_path.name:
        # 解析 jsonl: 每行一个 epoch 的 metrics
        import json
        best_corr = None
        last_epoch = None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                last_epoch = d.get("epoch", 0)
                c = d.get("val_corr")
                if c is not None and (best_corr is None or c > best_corr):
                    best_corr = float(c)
                    best_loss = d.get("val_loss")
                    best_epoch_line = f"Epoch {last_epoch} corr={c:.4f}"
            except Exception:
                pass
        total_epochs = (last_epoch + 1) if last_epoch is not None else len(lines)
        completed = False  # jsonl 无法判断是否跑完，需看 checkpoint 或 process
    else:
        for line in lines:
            if "Training Complete!" in line:
                completed = True
            if "Best val corr:" in line:
                m = re.search(r"Best val corr:\s*([\d.]+)", line)
                if m:
                    best_corr = float(m.group(1))
            if "Best val loss:" in line:
                m = re.search(r"Best val loss:\s*([\d.]+)", line)
                if m:
                    best_loss = float(m.group(1))
            if "★ New best!" in line or "★ New best! corr=" in line:
                best_epoch_line = line.strip()
            em = re.search(r"Epoch\s+(\d+)/(\d+)", line)
            if em:
                total_epochs = int(em.group(2))

    # 3. 是否仍有训练进程 (可选)
    try:
        import subprocess
        r = subprocess.run(
            ["pgrep", "-f", "train.py"],
            capture_output=True, text=True, timeout=2,
        )
        still_running = bool(r.stdout.strip())
    except Exception:
        still_running = None

    # 4. 打印摘要
    print("  --- Summary ---")
    print(f"  Training completed:  {'Yes' if completed else 'No (check below)'}")
    if still_running is True:
        print("  Process:            Still running (train.py found)")
    elif still_running is False:
        print("  Process:            Not running")
    else:
        print("  Process:            (check with: pgrep -f train.py)")
    if total_epochs is not None:
        print(f"  Total epochs:        {total_epochs}")
    if best_corr is not None:
        print(f"  Best val corr:       {best_corr:.4f}")
    if best_loss is not None:
        print(f"  Best val loss:       {best_loss:.4f}")
    if best_epoch_line:
        print(f"  Last best log:       {best_epoch_line[:70]}...")
    print()

    # 5. Checkpoint 文件
    ckpt_dir = out_dir / "checkpoints"
    if ckpt_dir.exists():
        best_pt = ckpt_dir / "best.pt"
        latest_pt = ckpt_dir / "latest.pt"
        print("  --- Checkpoints ---")
        print(f"  best.pt:   {'Found' if best_pt.exists() else 'Missing'}")
        print(f"  latest.pt: {'Found' if latest_pt.exists() else 'Missing'}")
        if best_pt.exists():
            size_mb = best_pt.stat().st_size / (1024 * 1024)
            print(f"  best.pt size: {size_mb:.1f} MB")
    else:
        print("  --- Checkpoints ---")
        print("  Checkpoint dir not found: " + str(ckpt_dir))
    print()

    # 6. 最后 N 行 log
    print(f"  --- Last {args.tail} lines of log ---")
    if log_path.suffix == ".jsonl" or "jsonl" in log_path.name:
        import json
        for line in lines[-args.tail:]:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                print(f"  Epoch {d.get('epoch', '?'):>3} | "
                      f"val_corr={d.get('val_corr', 0):.4f} | "
                      f"val_loss={d.get('val_loss', 0):.4f} | "
                      f"top10={d.get('val_top10_prec', 0):.4f}")
            except Exception:
                print("  " + line[:80])
    else:
        for line in lines[-args.tail:]:
            print("  " + line.rstrip())
    print("=" * 60)


if __name__ == "__main__":
    main()
