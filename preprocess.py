"""Convert PANORAMA NIfTI volumes to .npy (RAS, 1 mm isotropic, CT window [-175, 250] -> [0, 1]).

Training set (image + label, padded to at least 96^3):
    python preprocess.py --mode train --data_root <PANORAMA root> --out_dir <train npy dir> \
        --lists splits/panorama_tumor_trainval.txt splits/panorama_healthy_train.txt
Test set (image only; evaluate.py reads the original NIfTI labels):
    python preprocess.py --mode test --data_root <PANORAMA root> --out_dir <test npy dir> \
        --lists splits/panorama_tumor_test.txt
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
from monai import transforms
from monai.transforms.transform import MapTransform

from confflow.data import read_split, remap_panorama_label


class RemapLabeld(MapTransform):
    def __call__(self, data):
        d = dict(data)
        d["label"] = remap_panorama_label(d["label"])
        return d


def build_pipeline(mode: str):
    if mode == "train":
        return transforms.Compose([
            transforms.LoadImaged(keys=["image", "label"]),
            RemapLabeld(keys=["label"]),
            transforms.AddChanneld(keys=["image", "label"]),
            transforms.Orientationd(keys=["image", "label"], axcodes="RAS"),
            transforms.Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
            transforms.ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
            transforms.SpatialPadd(keys=["image", "label"], mode=["minimum", "constant"], spatial_size=[96, 96, 96]),
        ])
    return transforms.Compose([
        transforms.LoadImaged(keys=["image"]),
        transforms.AddChanneld(keys=["image"]),
        transforms.Orientationd(keys=["image"], axcodes="RAS"),
        transforms.Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        transforms.ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
        transforms.SpatialPadd(keys=["image"], mode="minimum", spatial_size=[96, 96, 96]),
    ])


def process(task):
    mode, image_path, label_path, name, out_dir = task
    out_image = os.path.join(out_dir, "images", f"{name}_image.npy")
    out_label = os.path.join(out_dir, "labels", f"{name}_label.npy")
    if os.path.exists(out_image) and (mode == "test" or os.path.exists(out_label)):
        return name, "skip"
    try:
        sample = {"image": image_path}
        if mode == "train":
            sample["label"] = label_path
        d = build_pipeline(mode)(sample)
        np.save(out_image, np.asarray(d["image"])[0].astype(np.float16))
        if mode == "train":
            np.save(out_label, np.asarray(d["label"])[0].astype(np.uint8))
        return name, "ok"
    except Exception as exc:
        return name, f"error: {exc}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["train", "test"], required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--lists", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    if args.mode == "train":
        os.makedirs(os.path.join(args.out_dir, "labels"), exist_ok=True)
    tasks, seen = [], set()
    for list_path in args.lists:
        for image_rel, label_rel, name in read_split(list_path):
            if name in seen:
                continue
            seen.add(name)
            tasks.append((args.mode, os.path.join(args.data_root, image_rel),
                          os.path.join(args.data_root, label_rel), name, args.out_dir))
    with Pool(args.workers) as pool:
        for i, (name, status) in enumerate(pool.imap_unordered(process, tasks), start=1):
            print(f"[{i}/{len(tasks)}] {name}: {status}", flush=True)


if __name__ == "__main__":
    main()
