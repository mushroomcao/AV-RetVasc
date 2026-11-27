"""Train the four-stage UWF segmentation protocol for each of five folds."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from dataset.dataset import UWFVesselDataset, load_folds


MODELS = ("unet", "unetpp", "convnext", "attention_unet", "swin_transformer", "swin_unet")
# Patch size, patches per image, epochs, learning rate, batch size, accumulation.
STAGES = (
    (384, 25, 100, 1e-3, 8, 1),
    (640, 15, 60, 5e-4, 4, 1),
    (None, 1, 30, 1e-4, 1, 8),
    (None, 1, 30, 5e-5, 1, 8),
)


def build_model(name, pretrained):
    if name in ("unet", "unetpp"):
        import segmentation_models_pytorch as smp

        architecture = smp.Unet if name == "unet" else smp.UnetPlusPlus
        return architecture("efficientnet-b3", encoder_weights="imagenet" if pretrained else None, classes=3)
    from importlib import import_module

    class_name = {
        "attention_unet": "AttentionUNet",
        "convnext": "ConvNeXtUNet",
        "swin_transformer": "SwinTransformerSeg",
        "swin_unet": "SwinUNet",
    }[name]
    return getattr(import_module(f"models.{name}"), class_name)(pretrained=pretrained)


def vessel_logits(logits):
    return torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]


def segmentation_loss(logits, target, binary):
    logits = logits.float()
    if binary:
        return F.binary_cross_entropy_with_logits(
            vessel_logits(logits), target, pos_weight=logits.new_tensor(10.0))

    probabilities = logits.softmax(1)
    axes = (0, 2, 3)
    overlap = (probabilities * target).sum(dim=axes)
    dice = (2 * overlap + 1e-6) / (
        probabilities.sum(dim=axes) + target.sum(dim=axes) + 1e-6)
    # Normalize by assigned class weight mass, as in weighted hard-label CE.
    weighted_target = target * logits.new_tensor([0.1, 1.0, 1.0]).view(1, 3, 1, 1)
    ce = -(weighted_target * logits.log_softmax(1)).sum() / weighted_target.sum()
    return 0.5 * (1 - dice.mean()) + 0.5 * ce


def train_stage(model, train, stage, path, args, autocast):
    patch_size, patches, epochs, lr, batch_size, accumulation = STAGES[stage - 1]
    binary = stage < 4
    dataset = UWFVesselDataset(train, training=True, binary=binary,
                               patch_size=patch_size, patches_per_image=patches)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=args.device.type == "cuda", persistent_workers=args.workers > 0)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(loader) / accumulation)
    warmup = 3 * steps
    scheduler = SequentialLR(optimizer, [
        LinearLR(optimizer, start_factor=0.1, total_iters=warmup),
        CosineAnnealingLR(optimizer, T_max=epochs * steps - warmup),
    ], milestones=[warmup])

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=args.device)
        for batch, (images, labels) in enumerate(loader):
            images, labels = images.to(args.device), labels.to(args.device)
            with autocast():
                logits = model(images)
            loss = segmentation_loss(logits, labels, binary)
            group_size = min(accumulation, len(loader) - (batch // accumulation) * accumulation)
            (loss / group_size).backward()
            total_loss += loss.detach()
            if (batch + 1) % accumulation == 0 or batch + 1 == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        print(f"{path.parent} epoch {epoch}/{epochs} loss={total_loss.item() / len(loader):.4f}",
              flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "stage": stage, "epoch": epochs}, path)


def scores(prediction, target):
    predicted = prediction.float()
    intersection = (predicted * target).sum().item()
    total = predicted.sum().item() + target.sum().item()
    if not total:
        return {"dice": 1.0, "iou": 1.0}
    return {"dice": 2 * intersection / total, "iou": intersection / (total - intersection)}


@torch.inference_mode()
def evaluate_fold(binary_model, model, test, device, autocast):
    binary_model.eval()
    model.eval()
    results = []
    for sample, (images, targets) in zip(test, DataLoader(UWFVesselDataset(test), batch_size=1)):
        images, target = images.to(device), targets[0].to(device)
        with autocast():
            binary = vessel_logits(binary_model(images).float())[0] > 0
            classes = model(images).argmax(1)[0]
        results.append({
            "image": str(sample[0]),
            "vessel": scores(binary, target[1] + target[2]),
            "artery": scores(classes == 1, target[1]),
            "vein": scores(classes == 2, target[2]),
        })
    return results


def summarize(folds):
    categories = ("vessel", "artery", "vein")
    metrics = ("dice", "iou")
    return {
        category: {
            metric: sum(sum(row[category][metric] for row in fold) / len(fold)
                        for fold in folds) / len(folds)
            for metric in metrics
        }
        for category in categories
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet encoder weights")
    args = parser.parse_args()

    folds = load_folds(args.data_root / "splits", args.data_root / "image")

    def autocast():
        if args.device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    for name in dict.fromkeys(args.models):
        model_results = []
        for fold, (train, test) in enumerate(folds):
            model = build_model(name, args.pretrained).to(args.device)
            fold_dir = args.output / name / f"fold{fold}"
            for stage in range(1, 5):
                train_stage(model, train, stage, fold_dir / f"stage{stage}" / "final.pth", args, autocast)

            binary_model = build_model(name, pretrained=False).to(args.device)
            binary_checkpoint = torch.load(fold_dir / "stage3" / "final.pth",
                                           map_location="cpu", weights_only=True)
            binary_model.load_state_dict(binary_checkpoint["model_state_dict"])
            model_results.append(evaluate_fold(binary_model, model, test, args.device, autocast))
            del model, binary_model, binary_checkpoint

        report = {"mean_across_folds": summarize(model_results), "folds": model_results}
        (args.output / name / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
