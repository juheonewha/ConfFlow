# ConfFlow

ConfFlow recovers false-negative lesion evidence inside the decoder of a segmentation network.
At every decoder stage it splits the decoder feature into a *trusted* feature (confident
lesion evidence) and a *missed* feature (plausible but undetected lesion evidence). A
conditional rectified-flow velocity field learns to reconstruct the missed feature from noise,
conditioned on the trusted one. A false-negative refiner injects the generated feature back
into the decoder. This repository contains the U-Net host model for pancreatic tumor
segmentation on PANORAMA.

## Code map

| Paper | Code |
|---|---|
| Frequency-aware encoder (db2 subbands, three branches, φ_i, LinAttn) | `confflow/encoder.py`: `FrequencyAwareEncoder`, `WaveletSubbands3d`, `EncoderBranch`, `DepthwiseSeparableFusion`, `LinearAttention3d` |
| Tumor head TH_i, organ head OH_i | `confflow/network.py`: `ConfFlowStage.tumor_head`, `ConfFlowStage.organ_head` |
| Confidence-complementary gating (trusted clusters C_i, g^tp, g^fn) | `confflow/gating.py`: `trusted_clusters`; `ConfFlowStage.forward` |
| Projections Proj^h_i, Proj^l_i | `confflow/gating.py`: `FeatureProjection` |
| Velocity field v, flow-matching loss L^fm, K-step Euler generation | `confflow/flow.py`: `VelocityField`, `flow_matching_loss`, `euler_generate` |
| False-Negative Refiner FNR_i | `confflow/refiner.py`: `FalseNegativeRefiner` |
| Lesion trunk D_i and clean trunk D^c_i on the shared host decoder | `confflow/network.py`: `ConfFlowUNet` |
| SGHM, deep supervision, total objective | `confflow/losses.py`: `SGHMSegmentationLoss`, `deep_supervision_loss`; `train.py`: `compute_loss` |

## Requirements

Tested with Python 3.10, PyTorch 2.6.0 (CUDA 12.4) and MONAI 0.9.0.

```bash
pip install -r requirements.txt
```

## Data

Download PANORAMA and place it under one root directory using the relative paths listed in
`splits/` (`imagesTr/<case>_0000.nii.gz`, `labelsTr/<case>.nii.gz` for training and
`imagesTs/...`, `labelsTs/...` for testing). Labels are mapped to 0 = background,
1 = pancreas (PANORAMA label 4) and 2 = tumor (PANORAMA label 1). All other classes become
background.

| Split file | Cases | Use |
|---|---|---|
| `splits/panorama_tumor_trainval.txt` | 573 | tumor cases; 20% are held out for validation (seeded shuffle, seed 42) |
| `splits/panorama_healthy_train.txt` | 1,329 | tumor-free cases, training only |
| `splits/panorama_tumor_test.txt` | 103 | test cases |

Preprocessing: reorient to RAS, resample to 1 mm isotropic, clip the CT window to
[-175, 250] HU, scale to [0, 1], and pad to at least 96³. The results are stored as `.npy`.

```bash
python preprocess.py --mode train --data_root /path/to/PANORAMA --out_dir /path/to/npy_train \
    --lists splits/panorama_tumor_trainval.txt splits/panorama_healthy_train.txt
python preprocess.py --mode test --data_root /path/to/PANORAMA --out_dir /path/to/npy_test \
    --lists splits/panorama_tumor_test.txt
```

## Training

```bash
python train.py --npy_root /path/to/npy_train --logdir runs/confflow_panorama
```

Multi-GPU training uses `torchrun --nproc_per_node=<N> train.py ...`; `--batch_size` is per GPU.
A checkpoint is written every 5 epochs (`model_epoch_XXXX.pt`). Use `--resume <checkpoint>` to
continue a run.

## Evaluation

```bash
python evaluate.py --npy_root /path/to/npy_test --data_root /path/to/PANORAMA \
    --checkpoint confflow_panorama_unet_e424.pt --out_dir outputs/confflow_panorama
```

Predictions are compared with the original labels resampled to 1 mm (nearest neighbour).
Per-case and average organ/tumor Dice, NSD (2 mm tolerance), IoU and HD95 are written to
`metrics.csv`. Inference draws Gaussian noise for the Euler steps. The random generator is
seeded once (`--seed 42`) and the cases run in the order of the test split file, so the
results can be reproduced.

The checkpoint used for the reported results is `confflow_panorama_unet_e424.pt`
(epoch index 424); see the Releases page.

## Hyperparameters

| | |
|---|---|
| Host | residual U-Net, channels (16, 32, 64, 128, 256), stride 2, 2 residual units, instance norm |
| Frequency-aware encoder | db2 wavelet; branches {x, x_aaa, x_aad} |
| Gating | top-k = 3, cluster width s = 8 voxels, peak NMS 5³, ε = 1e-4 |
| Flow | C = 16, K = 2 Euler steps, one velocity field shared by all stages |
| FNR | dilation d_i = (4, 2, 2, 1) from the coarsest to the finest stage |
| SGHM | α = 1, τ = 5 |
| Loss weights | deep supervision w = (0.1, 0.2, 0.3, 0.4), λ_org = 1, λ_fm = 1 |
| Optimization | AdamW, constant lr 1e-4, weight decay 1e-5, batch size 4, fp16 AMP, 96³ crops (1:1 positive/negative) |
| Inference | sliding window 96³, overlap 0.5, Gaussian weighting |

## Acknowledgements

The surface-distance metrics in `confflow/metrics.py` are adapted from DeepMind's
[surface-distance](https://github.com/deepmind/surface-distance) (Apache License 2.0).
