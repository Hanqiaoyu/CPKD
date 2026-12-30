# Clinical priors-inspired privileged knowledge distillation for reliable pancreatic lesion classification

This repository provides the implementation of Clinical Priors-inspired Knowledge Distillation (CPKD), a privileged multimodal learning framework for reliable pancreatic lesion classification. CPKD leverages magnetic resonance imaging (MRI) as a privileged modality during training to enhance the diagnostic capability of the primary computed tomography (CT) model, without requiring MRI during inference.

Specifically, CPKD incorporates two complementary components guided by clinical priors:

**Diagnosis-related Privileged Knowledge (DPK)**: Exploits clinically informed auxiliary tasks to capture diagnosis-related radiological characteristics from privileged MRI and transfers the acquired knowledge to the primary CT branch through dual-level knowledge distillation.

**Prior-guided Dual Calibration (PDC)**: Integrates biological prediction calibration and personalized distillation calibration to rectify biologically implausible predictions and adaptively strengthen knowledge transfer for challenging samples.

By incorporating clinical priors into both privileged knowledge acquisition and knowledge transfer, CPKD facilitates reliable CT-based pancreatic lesion classification while alleviating the dependence on multimodal imaging during inference.

## Repository layout

```

├── train_CPKD.py              # training entry point (script)
├── DualNet_pretrain_v5.py     # Privileged Distill Model  
├── DualNet_pretrain_v2.py     # Dynamic distillation losses
├── DualNet_SS_missing.py      #  ResNet3D   encoder
├── Res50.py, dsn.py           # building blocks used by DualNet_SS_missing
├── SL_CT_MR_data_pan_v1.py    # h5 loading, modality path lookup
├── data_aug.py                # augmentation transforms
├── models/                    # encoder zoo  
├── utils/                     # losses, metrics, visualization, config, VNet, ResNet3D
├── configs/pan.yaml           
├── pretrained/                # put downloaded teacher checkpoints here (see its README)
├── data/                      # put/symlink the dataset here (see below)
└── outputs/                  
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
Each excel sheet needs at least `ID` and a label column (`main_label_v2` when
available, otherwise `label`; `texture` / `duct` columns are used for the auxiliary
tasks and fall back to the main label when absent).

Key options:

| Option | Default | Description |
|---|---|---|
| `--task` | `3cls_bm_CT-T1-T2` | `Ncls_bm_...` sets the number of classes |
| `--ct_net` | `resnet18` | CT encoder: `resnet18` /`vnet`/ `resnet34` / `mobile` / `swin` |
| `--p_mode` | `T1-T2` | MR modalities seen during training (`T1`, `T2`, `T1-T2`) |
| `--kd_mode` | `d` | `d` dynamic / `s` static distillation |
| `--fkd_mode` | `kl` | FKD type: `kl` / `info` (InfoNCE) |
| `--warmup_epoch` | `0` | epochs before distillation kicks in |
| `--clinical` | `1` | enable clinical-rule rectification branch |
Outputs (checkpoints, logs, TensorBoard) are written under
`outputs/` (see `snapshot_dir` in `configs/pan.yaml`). A checkpoint is saved only
when the average validation accuracy exceeds `--best_val_acc` (default `0.7`).

## Citation

If you find this code useful, please cite our paper (BibTeX to be added).

## License

To be decided (e.g. MIT / Apache-2.0).
