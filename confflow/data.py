"""PANORAMA data lists, label mapping and transforms."""

import os
import random

import numpy as np
from monai import transforms
from monai.transforms.transform import MapTransform

PANORAMA_ORGAN_LABEL = 4   # pancreas
PANORAMA_LESION_LABEL = 1  # PDAC
ORGAN_LABEL = 1
TUMOR_LABEL = 2


def remap_panorama_label(arr: np.ndarray) -> np.ndarray:
    """PANORAMA labels -> {0: background, 1: pancreas, 2: tumor}; all other classes -> 0."""
    out = np.zeros_like(arr)
    out[arr == PANORAMA_ORGAN_LABEL] = ORGAN_LABEL
    out[arr == PANORAMA_LESION_LABEL] = TUMOR_LABEL
    return out


def case_name(path: str) -> str:
    return os.path.basename(path).split(".")[0]


def read_split(path: str):
    """Reads lines '<image relpath> <label relpath>' and returns (image, label, case name) tuples."""
    pairs = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1], case_name(parts[1])))
    return pairs


def train_val_split(pairs, val_fraction: float = 0.2, seed: int = 42):
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n_val = int(len(pairs) * val_fraction)
    return pairs[n_val:], pairs[:n_val]


class LoadNpyd(MapTransform):
    """Loads <root>/images/<name>_image.npy (and <root>/labels/<name>_label.npy) as float32."""

    def __init__(self, root: str, with_label: bool = True) -> None:
        super().__init__(keys=["image", "label"] if with_label else ["image"])
        self.root = root
        self.with_label = with_label

    def __call__(self, data):
        d = dict(data)
        name = d["name"]
        d["image"] = np.load(os.path.join(self.root, "images", f"{name}_image.npy")).astype(np.float32)
        if self.with_label:
            d["label"] = np.load(os.path.join(self.root, "labels", f"{name}_label.npy")).astype(np.float32)
        return d


class LoadNiftiLabeld(MapTransform):
    """Loads the original NIfTI label and maps it to {0, 1, 2}."""

    def __init__(self) -> None:
        super().__init__(keys=["label"])
        self.loader = transforms.LoadImaged(keys=["label"])

    def __call__(self, data):
        d = self.loader(dict(data))
        d["label"] = remap_panorama_label(np.asarray(d["label"]))
        return d


def train_transforms(npy_root: str, roi=(96, 96, 96)):
    return transforms.Compose([
        LoadNpyd(npy_root),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=roi,
            pos=1, neg=1, num_samples=1, image_key="image", image_threshold=0,
        ),
        transforms.RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=0),
        transforms.RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=1),
        transforms.RandFlipd(keys=["image", "label"], prob=0.2, spatial_axis=2),
        transforms.RandRotate90d(keys=["image", "label"], prob=0.2, max_k=3),
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.15),
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.15),
        transforms.ToTensord(keys=["image", "label"]),
    ])


def val_transforms(npy_root: str):
    return transforms.Compose([
        LoadNpyd(npy_root),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.ToTensord(keys=["image", "label"]),
    ])


def test_transforms(npy_root: str):
    """Image: preprocessed npy (RAS, 1 mm). Label: original NIfTI resampled to RAS, 1 mm (nearest)."""
    return transforms.Compose([
        LoadNpyd(npy_root, with_label=False),
        LoadNiftiLabeld(),
        transforms.AddChanneld(keys=["image", "label"]),
        transforms.Orientationd(keys=["label"], axcodes="RAS"),
        transforms.Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode="nearest"),
        transforms.ToTensord(keys=["image", "label"]),
    ])
