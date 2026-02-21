#!/bin/bash
# ============================================================
# GraspMind - Unified Evaluation + Figure Generation
#
# Step 1: Evaluate ALL models on the same IASC test set
# Step 2: Generate all paper figures with consistent metrics
#
# Usage:
#   cd ~/GraspMind && bash scripts/run_eval_and_plot.sh
# ============================================================

set -e

echo "============================================================"
echo "  Step 1: Unified Evaluation (all models on IASC test set)"
echo "============================================================"
cd ~/GraspMind && python3 scripts/evaluate_all.py

echo ""
echo "============================================================"
echo "  Step 2: Generate Paper Figures"
echo "============================================================"
cd ~/GraspMind && python3 scripts/generate_all_figures.py

echo ""
echo "  Done! Check outputs/paper_figures_v6/ for results."
echo ""
