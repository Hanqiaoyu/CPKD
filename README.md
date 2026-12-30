# ShaSpec / CPKD — Cross-modal Privileged Knowledge Distillation for 3D Medical Image Classification

Official implementation of our CT-based pancreatic lesion classification framework.
CT is the **student** network that solves the main classification task; four frozen
MR networks (T1/T2 × texture/duct auxiliary tasks) act as **teachers** and inject
privileged cross-modal knowledge during training only. At inference time the model
uses **CT alone** — no extra cost.

## Overview

- **Main task**: CT classification (`logits_ct`)
- **Auxiliary tasks**: MR texture / duct classification with frozen teachers
- **Distillation**:
  - FKD — feature-level KL between CT features and fused MR features
  - PKD — logit-level KL between MR-injected CT head outputs and the pure-CT head
- **Dynamic weighting** — per-sample distillation weights from an EMA loss memory
  bank (hard samples get larger weights), with a warm-up stage
- **Clinical-rule rectification** — auxiliary texture/duct predictions rewrite the CT
  prediction when they agree (e.g. both predict class 0), and rectified samples are
  re-weighted in the memory bank
- Optional **CLUB** mutual-information minimization to decorrelate the direct/indirect
  MR feature paths (`--club 1`)

## Repository layout

```
ShaSpec_release/
├── train_CPKD.py              # training entry point (script)
├── train_CPKD.ipynb           # interactive notebook version (cell-by-cell)
├── DualNet_pretrain_v5.py     # PrivilegedDistillModel (student + frozen teachers)
├── DualNet_pretrain_v2.py     # Dynamic / Static distillation losses
├── DualNet_SS_missing.py      # U_Res3D_enc encoder
├── Res50.py, dsn.py           # building blocks used by DualNet_SS_missing
├── SL_CT_MR_data_pan_v1.py    # CLS_202503 dataset (h5 loading, modality path lookup)
├── data_aug.py                # augmentation transforms
├── models/                    # encoder zoo (MobileNet3D, Swin 3D, load_net factory)
├── utils/                     # losses, metrics, visualization, config, VNet, ResNet3D
├── configs/pan.yaml           # paths + teacher checkpoints
├── pretrained/                # put downloaded teacher checkpoints here (see its README)
├── data/                      # put/symlink the dataset here (see below)
└── outputs/                   # created at runtime: checkpoints, logs, tensorboard
```

## Installation

```bash
conda create -n shaspec python=3.11 -y
conda activate shaspec
# install PyTorch matching your CUDA from https://pytorch.org
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data preparation

Point `root_path` in `configs/pan.yaml` to the dataset root (default `./data`),
organized as:

```
data/
├── data_settings/
│   └── CLS_202503/
│       └── CT-T1-T2/
│           ├── benign_maligant/     # {train,val,external_test*_ids_labels.xlsx}
│           └── patho_type/          # {train,val,test_ids_labels.xlsx}
└── MultiModal_h5_data/
    ├── CT_h5_data/<subdir>/<ID>_*.h5          # image: [H, W, D] float
    └── MR_h5_data/MR_h5_data_*/
        ├── T1_data/<ID>_*.h5
        └── T2_data/<ID>_*.h5
```

Each excel sheet needs at least `ID` and a label column (`main_label_v2` when
available, otherwise `label`; `texture` / `duct` columns are used for the auxiliary
tasks and fall back to the main label when absent).

## Pretrained teachers

Download the four frozen MR teacher checkpoints into `pretrained/` (exact file
names required — see [pretrained/README.md](pretrained/README.md)).

## Training

**Jupyter**: open `train_CPKD.ipynb` and run the cells top-to-bottom — `QUICK_TEST = True`
smoke-tests the whole pipeline on an 8-sample subset; set it to `False` for a full run.

**Command line**:

```bash
# quick sanity check (tiny subset, frequent validation)
CUDA_VISIBLE_DEVICES=0 python train_CPKD.py --test_code 1

# full training
CUDA_VISIBLE_DEVICES=0 python train_CPKD.py --epochs 1000

# e.g. ResNet-18 CT encoder, T1 only, no clinical-rule branch
CUDA_VISIBLE_DEVICES=0 python train_CPKD.py --ct_net resnet18 --p_mode T1 --clinical 0
```

Key options:

| Option | Default | Description |
|---|---|---|
| `--task` | `3cls_bm_CT-T1-T2` | `Ncls_bm_...` sets the number of classes |
| `--ct_net` | `resnet18` | CT encoder: `vnet` / `resnet18` / `resnet34` / `mobile` / `swin` |
| `--p_mode` | `T1-T2` | MR modalities seen during training (`T1`, `T2`, `T1-T2`) |
| `--kd_mode` | `d` | `d` dynamic (memory-bank) / `s` static distillation |
| `--fkd_mode` | `kl` | FKD type: `kl` / `info` (InfoNCE) |
| `--warmup_epoch` | `0` | epochs before distillation kicks in |
| `--clinical` | `1` | enable clinical-rule rectification branch |
| `--club` | `0` | enable CLUB mutual-information minimization |
| `--mr_update` | `0` | `0` freeze teacher MR networks |
| `--trans` | `center_crop` | `center_crop` / `random_crop` / `center_aug` / `random_aug` |

Outputs (checkpoints, logs, TensorBoard) are written under
`outputs/` (see `snapshot_dir` in `configs/pan.yaml`). A checkpoint is saved only
when the average validation accuracy exceeds `--best_val_acc` (default `0.7`).

## Citation

If you find this code useful, please cite our paper (BibTeX to be added).

## License

To be decided (e.g. MIT / Apache-2.0).
