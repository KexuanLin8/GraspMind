#!/usr/bin/env bash
# GraspMind - Run All New Experiments (Steps 1-4)
#
# Step 1: Efficiency Benchmark (no training)
# Step 2: Failure Case Analysis (no training)
# Step 3: Open-Vocabulary Generalization Test (no training)
# Step 4: Multi-Seed Training (requires GPU time)
#
# Usage:
#   cd ~/GraspMind && bash scripts/run_all_experiments.sh          # All steps
#   cd ~/GraspMind && bash scripts/run_all_experiments.sh --skip4   # Skip training

set -euo pipefail

SKIP_SEED_TRAINING=false
if [[ "${1:-}" == "--skip4" ]]; then
    SKIP_SEED_TRAINING=true
fi

echo "============================================================"
echo "  GraspMind - All New Experiments"
echo "============================================================"

echo ""
echo ">>> Step 1: Efficiency Benchmark"
python3 scripts/benchmark_efficiency.py

echo ""
echo ">>> Step 2: Failure Case Analysis"
python3 scripts/failure_analysis.py

echo ""
echo ">>> Step 3: Open-Vocabulary Generalization Test"
python3 scripts/openvocab_eval.py

if [ "$SKIP_SEED_TRAINING" = false ]; then
    echo ""
    echo ">>> Step 4: Multi-Seed Training"
    bash scripts/run_multiseed.sh
    echo ""
    echo ">>> Step 4b: Aggregate Seed Results"
    python3 scripts/aggregate_seeds.py
fi

echo ""
echo "============================================================"
echo "  All experiments complete!"
echo "  Results in: ~/GraspMind/outputs/paper_figures_v6/"
echo "============================================================"
