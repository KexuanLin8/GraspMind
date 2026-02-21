# GraspMind

Official code for *"GraspMind: Multi-Granularity Language-Conditioned Affordance Prediction for Robotic Grasping"*.

## Project Structure

```
GraspMind/
├── models/              # Network architectures
│   ├── lcaf_network.py  # Main model (PointNet++ + CLIP + Cross-Attention)
│   ├── baselines.py     # Baseline models (CLIP+Concat, FiLM, Where2Act, etc.)
│   └── hlg_module.py    # Hierarchical language grounding module
├── data/                # Data generation (IASC)
│   ├── iasc_curriculum.py   # Instruction-Aware Scene Curriculum
│   ├── scene_generator.py   # Multi-object scene generator
│   ├── grasp_annotator.py   # Affordance annotation
│   └── generate_multiobj.py # Main data generation script
├── envs/                # Simulation environment
│   └── grasp_env.py     # ManiSkill3/SAPIEN grasping environment
└── scripts/             # Training, evaluation, and analysis
    ├── train.py         # Training entry point
    ├── evaluate.py      # Evaluation with per-granularity analysis
    ├── benchmark_efficiency.py  # Inference efficiency benchmark
    ├── noise_robustness.py      # Sensor noise robustness test
    ├── openvocab_eval.py        # Open-vocabulary generalization test
    └── failure_analysis.py      # Failure case analysis
```

## Requirements

- Python >= 3.9
- PyTorch >= 2.0
- ManiSkill3 / SAPIEN >= 3.0
- CLIP (via HuggingFace Transformers)

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Data Generation (IASC)

Generate multi-object scenes with the Instruction-Aware Scene Curriculum:

```bash
cd data
python generate_multiobj.py --num_scenes 8000 --output_dir ../data/scenes_multiobj
```

### 2. Training

```bash
python scripts/train.py \
    --data_dir data/scenes_multiobj \
    --model clip_crossattn \
    --epochs 200 \
    --batch_size 32 \
    --lr 1e-3
```

Ablation variants:

```bash
python scripts/train.py --ablation no_lang       # w/o Language
python scripts/train.py --ablation no_cross_attn  # w/o Cross-Attention (concat)
```

### 3. Evaluation

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/best.pt
```

### 4. Additional Experiments

```bash
python scripts/benchmark_efficiency.py   # Efficiency comparison (Table 4)
python scripts/noise_robustness.py       # Noise robustness (Table 6)
python scripts/openvocab_eval.py         # Open-vocabulary test (Table 5)
python scripts/failure_analysis.py       # Failure case analysis (Fig. 12)
```

## Multi-Seed Training

```bash
bash scripts/run_multiseed.sh
python scripts/aggregate_seeds.py
```

## Citation

```bibtex
@article{anonymous2025graspmind,
  title={GraspMind: Multi-Granularity Language-Conditioned Affordance Prediction for Robotic Grasping},
  author={Anonymous},
  journal={Expert Systems with Applications},
  year={2025}
}
```

## License

This project is released under the MIT License.
