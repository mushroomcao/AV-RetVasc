"""Shared image loading, patch sampling and soft labels for all four stages."""

import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


FULL_SIZE = (2048, 2560)
FOLDS = 5
SOFT_LABELS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.5, 0.5]],
                       dtype=np.float32)


def read_split(path, image_root):
    samples = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if not row or not row[0].strip() or row[0].lstrip().startswith("#"):
                continue
            if len(row) != 4 or not all(field.strip() for field in row):
                raise ValueError(f"{path}: expected original,image,artery_mask,vein_mask")
            image, artery, vein = ((image_root / field.strip()).resolve() for field in row[1:])
            if image in samples:
                raise ValueError(f"{path}: duplicate image {image}")
            for file in (image, artery, vein):
                if not file.is_file():
                    raise FileNotFoundError(f"{path}: {file}")
            samples[image] = (image, artery, vein)
    return samples


def load_folds(split_root, image_root):
    folds = []
    dataset = {}
    tested = set()
    for fold in range(FOLDS):
        directory = split_root / f"fold{fold}"
        train = read_split(directory / "train.txt", image_root)
        test = read_split(directory / "val.txt", image_root)
        if not train or not test or train.keys() & test.keys() or tested & test.keys():
            raise ValueError(f"{directory}: empty split, train/test overlap or repeated test image")
        pool = train | test
        if fold == 0:
            dataset = pool
        if pool != dataset or not len(dataset) // FOLDS <= len(test) <= -(-len(dataset) // FOLDS):
            raise ValueError(f"{directory}: expected the same dataset and approximately 20% test images")
        tested.update(test)
        folds.append((list(train.values()), list(test.values())))
    if tested != dataset.keys():
        raise ValueError("Every image must occur in exactly one test fold")
    return folds


class UWFVesselDataset(Dataset):
    def __init__(self, samples, *, training=False, binary=False, patch_size=None,
                 patches_per_image=1):
        self.samples = samples
        self.binary = binary
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.transform = None
        if training:
            import albumentations as A

            transforms = [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            ]
            if patch_size is not None:
                transforms.append(A.ElasticTransform(alpha=30, sigma=5, p=0.3))
            self.transform = A.Compose(transforms)

    def __len__(self):
        return len(self.samples) * self.patches_per_image

    def __getitem__(self, index):
        image_path, artery_path, vein_path = self.samples[index % len(self.samples)]
        height, width = FULL_SIZE
        with Image.open(image_path) as original:
            image = np.asarray(original.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))
        masks = []
        for path in (artery_path, vein_path):
            with Image.open(path) as mask:
                masks.append(np.asarray(mask.convert("L").resize(
                    (width, height), Image.Resampling.NEAREST)) > 0)

        # Store overlap as its own mask value through nearest-neighbor transforms.
        label = masks[0].astype(np.uint8) + 2 * masks[1].astype(np.uint8)
        if self.patch_size is not None:
            size = self.patch_size
            y = random.randint(0, height - size)
            x = random.randint(0, width - size)
            if random.random() < 0.7:
                vessels = np.flatnonzero(label)
                if vessels.size:
                    cy, cx = divmod(int(random.choice(vessels)), width)
                    y = min(max(cy - size // 2, 0), height - size)
                    x = min(max(cx - size // 2, 0), width - size)
            image = image[y:y + size, x:x + size]
            label = label[y:y + size, x:x + size]

        if self.transform is not None:
            transformed = self.transform(image=image, mask=label)
            image, label = transformed["image"], transformed["mask"]

        image = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().div_(255)
        target = (label != 0).astype(np.float32) if self.binary else SOFT_LABELS[label].transpose(2, 0, 1)
        return image, torch.from_numpy(target)
