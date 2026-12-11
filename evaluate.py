"""Evaluate ConfFlow (U-Net host) on the PANORAMA test split.

python evaluate.py --npy_root <test npy dir> --data_root <PANORAMA root> \
    --checkpoint <weights.pt> --out_dir outputs/confflow_panorama
"""

import argparse
import csv
import os

import nibabel as nib
import numpy as np
import torch
from monai import data
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscreted, Compose

from confflow import ConfFlowUNet, load_weights
from confflow.data import read_split, test_transforms
from confflow.metrics import cal_confusion, cal_dice_nsd

SPACING = (1.0, 1.0, 1.0)
HEADER = [
    "name",
    "organ_dice", "organ_nsd", "organ_iou", "organ_hd95",
    "tumor_dice", "tumor_nsd", "tumor_iou", "tumor_hd95",
    "tumor_fp", "tumor_fp_vol_mm3", "tumor_precision", "tumor_fp_ratio_gt",
]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npy_root", required=True, help="output of `preprocess.py --mode test`")
    p.add_argument("--data_root", required=True, help="PANORAMA root containing the label paths of --test_list")
    p.add_argument("--test_list", default="splits/panorama_tumor_test.txt")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fm_steps", type=int, default=2)
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--subbands", default="aaa,aad")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_pred", action="store_true")
    return p.parse_args()


def finite_mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def main():
    args = get_args()
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    items = []
    for _, label_rel, name in read_split(args.test_list):
        label_path = os.path.join(args.data_root, label_rel)
        if os.path.isfile(label_path):
            items.append({"name": name, "label": label_path})
    loader = data.DataLoader(data.Dataset(items, transform=test_transforms(args.npy_root)),
                             batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)
    post = Compose([
        AsDiscreted(keys="pred", argmax=True, to_onehot=3),
        AsDiscreted(keys="label", to_onehot=3),
    ])

    model = ConfFlowUNet(fm_steps=args.fm_steps, top_k=args.top_k, subbands=tuple(args.subbands.split(",")))
    load_weights(model, args.checkpoint)
    model = model.cuda().eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            name = batch["name"][0]
            batch["pred"] = sliding_window_inference(batch["image"].cuda(), (96, 96, 96), 1, model,
                                                     overlap=args.overlap, mode="gaussian")
            batch = [post(item) for item in data.decollate_batch(batch)][0]
            pred = batch["pred"].detach().cpu().numpy()
            label = batch["label"].detach().cpu().numpy()
            organ = cal_dice_nsd(pred[1], label[1], spacing_mm=SPACING)
            tumor = cal_dice_nsd(pred[2], label[2], spacing_mm=SPACING)
            conf = cal_confusion(pred[2], label[2], spacing_mm=SPACING)
            rows.append([name, *organ, *tumor, conf["fp"], conf["fp_volume_mm3"], conf["precision"],
                         conf["fp_ratio_to_gt"]])
            print(f"{name} organ dice={organ[0]:.4f} tumor dice={tumor[0]:.4f} nsd={tumor[1]:.4f}", flush=True)
            if args.save_pred:
                seg = np.zeros(pred.shape[1:], dtype=np.uint8)
                seg[pred[1] == 1] = 1
                seg[pred[2] == 1] = 2
                affine = np.asarray(batch["label_meta_dict"]["affine"])
                nib.save(nib.Nifti1Image(seg, affine), os.path.join(args.out_dir, f"{name}_pred.nii.gz"))

    rows.append(["average"] + [finite_mean([r[i] for r in rows]) for i in range(1, len(HEADER))])
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(", ".join(f"{h}={v:.4f}" for h, v in zip(HEADER[1:9], rows[-1][1:9])))


if __name__ == "__main__":
    main()
