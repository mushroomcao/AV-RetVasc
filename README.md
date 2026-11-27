# AV-RetVasc model training and benchmarking

This repository contains the model training and evaluation scripts used to validate and benchmark **AV-RetVasc: an ultra-wide-field retinal vascular segmentation dataset from real-world retinal vascular disease scenarios**. The comparison covers six retinal vessel segmentation models trained with a shared four-stage protocol, plus an independent 2D nnU-Net baseline.

## Setup and training

```bash
python -m pip install -r requirements.txt
python train.py --data-root /path/to/data --output results
```

By default, `train.py` trains UNet, UNet++, ConvNeXt, Attention UNet, Swin Transformer, and Swin UNet on CUDA. Use `--models unet swin_unet` to select specific architectures or `--pretrained` to initialize the encoders with ImageNet weights.

## Data layout and five-fold cross-validation

The data root must contain `image/` and five split directories, `splits/fold0/` through `splits/fold4/`. Each fold contains `train.txt` and `val.txt`. Each row contains four comma-separated fields in this order: the original image name, the image path, the artery mask path, and the vein mask path. The three paths are relative to `image/`. The file `val.txt` defines the held-out test set for that fold.

Before training, the script verifies that all folds use the same image pool, each fold has disjoint training and test sets with an approximately 4:1 ratio, and every image appears in exactly one test set. Each model is initialized independently for each fold and uses the same training set throughout all four stages. The script saves the final checkpoint from each stage and evaluates on the held-out fold after training. When preparing splits, assign all images from the same patient to the same test fold. The script validates splits by image path.

## Four-stage training protocol

Input images are resized from 1556 × 1924 to 2048 × 2560 (height × width) using bilinear interpolation. Artery and vein masks are resized using nearest-neighbor interpolation. Training augmentations include random horizontal and vertical flips, rotations, and brightness and contrast jitter. Elastic deformation is applied during patch training.

| Stage | Input | Samples per image per epoch | Task | Epochs | Learning rate |
|---|---|---:|---|---:|---:|
| Stage 1 | 384 × 384 patch | 25 | Binary vessel segmentation | 100 | 0.001 |
| Stage 2 | 640 × 640 patch | 15 | Binary vessel segmentation | 60 | 0.0005 |
| Stage 3 | 2048 × 2560 full image | 1 | Binary vessel segmentation | 30 | 0.0001 |
| Stage 4 | 2048 × 2560 full image | 1 | Background, artery, and vein segmentation | 30 | 0.00005 |

Each patch has a 70% probability of being sampled around a vessel pixel. The crop is shifted as needed to stay within the image. Images without vessel pixels are sampled uniformly. Stages 1–3 combine the artery and vein masks and use binary cross-entropy with a positive-class weight of 10. Stage 4 combines soft Dice loss and weighted cross-entropy, each with a coefficient of 0.5. Cross-entropy class weights are 0.1, 1.0, and 1.0 for background, artery, and vein, respectively. Pixels annotated as both artery and vein receive the soft target `[0, 0.5, 0.5]`.

All stages use AdamW with a weight decay of 0.0001, a three-epoch linear warm-up, and cosine annealing.

## Checkpoints and metrics

Checkpoints are saved to `results/<model>/fold<k>/stage<1-4>/final.pth`. Each model's `metrics.json` contains per-image Dice and IoU scores and the mean across the five folds. Vessel scores come from Stage 3. Artery and vein scores come from Stage 4 and compare argmax predictions with the soft targets, where each overlap pixel contributes 0.5 to each vessel class.

## Repository layout

| Path | Contents |
|---|---|
| `train.py` | Shared training and evaluation entry point for the six models |
| `preprocess/` | Script for extracting vessel masks from blue brush annotations |
| `dataset/` | Shared dataset loading, fold validation, and patch sampling |
| `models/` | Custom segmentation model implementations |