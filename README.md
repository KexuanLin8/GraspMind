# GraspMind

Official reproduction package for the final GraspMind model: multi-granularity
language-conditioned dense affordance grounding and grasp-candidate prediction.

The final model is the single-stage configuration without local refinement.
Local refinement is retained only as an ablation and must be enabled explicitly
with `--with_refinement`.

## Contents

```text
GraspMind/
├── configs/
│   └── final_training.env.example
├── data/
│   ├── generate_multiobj_v2.py
│   ├── object_catalog.py
│   ├── iasc_curriculum.py
│   └── antipodal_sampler.py
├── envs/                         # optional closed-loop simulator
├── models/
│   ├── lcaf_network.py
│   ├── lcaf_v2.py               # final GraspMind network and losses
│   ├── baselines.py
│   └── baselines_v2.py
├── scripts/
│   ├── train_v2.py
│   ├── evaluate_v2.py
│   ├── generate_data.sh
│   ├── train_final.sh
│   ├── evaluate_final.sh
│   ├── run_ablation_suite.sh
│   ├── run_revision_suite.sh
│   └── smoke_test.sh
├── tests/verify_install.py
├── environment.yml
├── requirements.txt
├── requirements-simulation.txt
└── setup_env.sh
```

Generated datasets, checkpoints, Hugging Face caches, and paper PDFs are not
stored in the source repository.

## Tested platform

- Ubuntu 22.04
- Python 3.10
- PyTorch 2.4.0
- CUDA 12.1
- NVIDIA GPU with at least 24 GB memory recommended

The core training/data-generation path does not require ManiSkill. The optional
closed-loop simulator uses ManiSkill 3.0.1, SAPIEN 3.0.3, and mplib 0.1.1.

## 1. System prerequisites

Install the following Ubuntu packages using an account with package-management
permission:

```bash
sudo apt-get update
sudo apt-get install -y build-essential libgl1 libglib2.0-0 libsm6 \
    libxext6 libxrender1 libegl1 libxkbcommon-x11-0
```

Clone or extract the repository at a location represented below by
`<PROJECT_ROOT>`.

## 2. Create the environment

```bash
cd <PROJECT_ROOT>
chmod +x setup_env.sh scripts/*.sh
bash setup_env.sh
conda activate graspmind
```

To install the optional simulation stack:

```bash
cd <PROJECT_ROOT>
INSTALL_SIM=1 bash setup_env.sh
```

If ManiSkill assets are stored outside its default cache, set the asset root:

```bash
export MANISKILL_ASSET_DIR="<MANISKILL_ASSET_DIRECTORY>"
```

Do not install `mplib>=0.2.1` together with ManiSkill 3.0.1. ManiSkill 3.0.1
requires `mplib==0.1.1`; the optional requirements file pins this combination.

## 3. Configure CLIP

By default, Transformers downloads `openai/clip-vit-base-patch32` from Hugging
Face. For an offline installation, place a complete Transformers-format CLIP
snapshot in `<LOCAL_CLIP_DIRECTORY>` and set:

```bash
export GRASPMIND_CLIP_MODEL="<LOCAL_CLIP_DIRECTORY>"
```

The directory must contain `config.json`, tokenizer files, and either
`pytorch_model.bin` or `model.safetensors`. CLIP loading failures stop training;
the release does not silently replace CLIP with a randomly initialized encoder.

## 4. Smoke test

Run this before a full experiment:

```bash
cd <PROJECT_ROOT>
conda activate graspmind
bash scripts/smoke_test.sh
```

The smoke test generates 100 scenes, trains for three epochs, and checks that
`outputs/smoke/checkpoints_v2/smoke_test/best.pt` exists.

## 5. Generate the final IASC dataset

The paper uses 25,000 scenes, 4--6 objects per scene, 400 points per object, and
60 antipodal grasp candidates per target object.

```bash
cd <PROJECT_ROOT>
conda activate graspmind
export DATA_DIR="<DATA_DIR>"
export NUM_SCENES=25000
export SEED=42
bash scripts/generate_data.sh
```

Expected dataset structure:

```text
<DATA_DIR>/
├── dataset_index.json
├── iasc_configs.json
├── pointcloud/
│   └── 000000_base_camera.npy
└── annotations/
    ├── 000000_base_camera_affordance.npy
    ├── 000000_object_labels.npy
    └── 000000_grasp.npz
```

Per-scene instructions, object identities, target indices, instruction types,
and placement metadata are stored as records in `iasc_configs.json`.

## 6. Train the final model

The command below matches the final manuscript configuration: RGB input,
PointNet++ backbone, frozen CLIP ViT-B/32 text encoder, two token-to-point
cross-attention layers, no local refinement, and the joint affordance/grasp/
consistency/InfoNCE objective.

```bash
cd <PROJECT_ROOT>
conda activate graspmind
export DATA_DIR="<DATA_DIR>"
export OUTPUT_DIR="<OUTPUT_DIR>"
export BATCH_SIZE=12
export NUM_WORKERS=4
export SEED=42
bash scripts/train_final.sh 2>&1 | tee <OUTPUT_DIR>/train_final.log
```

The best checkpoint is written to:

```text
<OUTPUT_DIR>/checkpoints_v2/graspmind_final/best.pt
```

For a 24 GB GPU, start with batch size 12. If memory is insufficient, reduce
`BATCH_SIZE`; do not change `NUM_POINTS=1024` when reproducing paper metrics.

### Run inside tmux

```bash
tmux new -s graspmind
cd <PROJECT_ROOT>
conda activate graspmind
export DATA_DIR="<DATA_DIR>"
export OUTPUT_DIR="<OUTPUT_DIR>"
BATCH_SIZE=12 NUM_WORKERS=4 bash scripts/train_final.sh \
    2>&1 | tee <OUTPUT_DIR>/train_final.log
```

Detach with `Ctrl-b d` and reconnect using `tmux attach -t graspmind`.

### Resume an interrupted run

Only resume from a complete checkpoint file:

```bash
cd <PROJECT_ROOT>
conda activate graspmind
python scripts/train_v2.py \
    --model lcaf_v2 \
    --ckpt_name graspmind_final \
    --data_dir "<DATA_DIR>" \
    --output_dir "<OUTPUT_DIR>" \
    --epochs 80 \
    --batch_size 12 \
    --num_points 1024 \
    --num_workers 4 \
    --no_refine \
    --resume "<CHECKPOINT_PATH>" \
    --seed 42
```

## 7. Evaluate

```bash
cd <PROJECT_ROOT>
conda activate graspmind
export DATA_DIR="<DATA_DIR>"
export OUTPUT_DIR="<OUTPUT_DIR>"
export CHECKPOINT="<CHECKPOINT_PATH>"
bash scripts/evaluate_final.sh
```

Evaluation writes `evaluation_results.json` and LaTeX tables under
`<OUTPUT_DIR>/evaluation/`. The final reported metrics are Corr, AUC,
Top-10% Prec, mIoU@0.5, and Trans Err (cm).

## 8. Ablations and reviewer-requested experiments

Generate the non-confusable control dataset first:

```bash
cd <PROJECT_ROOT>
conda activate graspmind
DATA_DIR="<NO_IASC_DATA_DIR>" NUM_SCENES=25000 \
    bash scripts/generate_no_iasc_data.sh
```

Run model/component baselines:

```bash
cd <PROJECT_ROOT>
DATA_DIR="<DATA_DIR>" \
NO_IASC_DATA_DIR="<NO_IASC_DATA_DIR>" \
OUTPUT_DIR="<OUTPUT_DIR>" \
bash scripts/run_ablation_suite.sh
```

Run data-scaling, parameter-sensitivity, response-time, contextual-robustness,
and textual-limitation experiments:

```bash
cd <PROJECT_ROOT>
DATA_DIR="<DATA_DIR>" OUTPUT_DIR="<OUTPUT_DIR>" \
    bash scripts/run_revision_suite.sh
```

## Reproducibility notes

- The split is deterministic: 85% training and 15% held out.
- The default seed is 42.
- Spatial-language supervision is preserved by disabling global scene rotation.
- Missing training files raise an error instead of being replaced by random data.
- Checkpoints are written atomically to reduce corruption after interrupted I/O.
- `--with_refinement` is an optional ablation; the final model uses
  `--no_refine`.
- Exact GPU-level determinism can vary with CUDA/cuDNN kernels. Report software,
  driver, GPU, seed, and any batch-size changes with reproduced results.
