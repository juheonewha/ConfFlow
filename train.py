"""Train ConfFlow (U-Net host) on PANORAMA.

Single GPU:  python train.py --npy_root <train npy dir> --logdir runs/confflow_panorama
Multi GPU:   torchrun --nproc_per_node=<N> train.py ...   (--batch_size is per GPU)
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from monai import data
from monai.inferers import sliding_window_inference
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from confflow import ConfFlowUNet, load_weights
from confflow.data import read_split, train_transforms, train_val_split, val_transforms
from confflow.losses import SGHMSegmentationLoss, deep_supervision_loss
from confflow.metrics import cal_dice


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npy_root", required=True, help="output of `preprocess.py --mode train`")
    p.add_argument("--tumor_list", default="splits/panorama_tumor_trainval.txt")
    p.add_argument("--healthy_list", default="splits/panorama_healthy_train.txt")
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--logdir", required=True)
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=4, help="per GPU")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--val_every", type=int, default=100, help="0 disables validation")
    p.add_argument("--val_overlap", type=float, default=0.5)
    p.add_argument("--resume", default=None, help="checkpoint saved by this script")
    p.add_argument("--fm_steps", type=int, default=2)
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--subbands", default="aaa,aad")
    p.add_argument("--sghm_alpha", type=float, default=1.0)
    p.add_argument("--sghm_tau", type=float, default=5.0)
    p.add_argument("--lambda_fm", type=float, default=1.0)
    p.add_argument("--lambda_org", type=float, default=1.0)
    return p.parse_args()


def build_model(args) -> ConfFlowUNet:
    return ConfFlowUNet(fm_steps=args.fm_steps, top_k=args.top_k, subbands=tuple(args.subbands.split(",")))


def _finite_or(value, fallback):
    if value is None:
        return fallback
    return value if torch.isfinite(value).all() else fallback


def compute_loss(model, x, y, seg_loss: SGHMSegmentationLoss, args, scaler=None):
    """One forward pass and the full training objective. Returns (loss, dict of terms)."""
    amp = scaler is not None
    raw = model.module if hasattr(model, "module") else model
    captured = []
    hook = raw.seg_head.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0]))
    with torch.autocast("cuda", enabled=amp):
        logits, out = model(x, y)
        base = seg_loss.base_loss(logits, y)
    hook.remove()
    scale = scaler.get_scale() if amp else 1.0
    (grad_psi,) = torch.autograd.grad(base * scale, captured[0], retain_graph=True)
    weights = seg_loss.voxel_weights(grad_psi, y, logits.dtype)
    with torch.autocast("cuda", enabled=amp):
        l_seg, wce = seg_loss(logits, y, weights)
        l_ds = deep_supervision_loss(out["deep_logits"], y)
        zero = logits.float().sum() * 0.0
        flow = None
        if out["fm"] is not None:
            flow = args.lambda_fm * out["fm"]
        if out["organ"] is not None:
            organ = args.lambda_org * out["organ"]
            flow = organ if flow is None else flow + organ
        l_flow = _finite_or(flow, zero)
        loss = l_seg + l_ds + l_flow
    return loss, {"wce": wce, "deep_sup": l_ds, "fm_org": l_flow}


def train_one_epoch(model, loader, optimizer, scaler, seg_loss, args, epoch, rank):
    model.train()
    sums, count, t0 = {}, 0, time.time()
    for step, batch in enumerate(loader):
        x = batch["image"].cuda(non_blocking=True)
        y = batch["label"].cuda(non_blocking=True)
        for p in model.parameters():
            p.grad = None
        loss, terms = compute_loss(model, x, y, seg_loss, args, scaler)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        count += 1
        for k, v in {"loss": loss, **terms}.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach().float().mean())
        if rank == 0 and (step % 20 == 0 or step == len(loader) - 1):
            avg = " ".join(f"{k}={v / count:.4f}" for k, v in sums.items())
            print(f"epoch {epoch} step {step + 1}/{len(loader)} {avg} ({time.time() - t0:.1f}s)", flush=True)
    for p in model.parameters():
        p.grad = None
    return {k: v / max(count, 1) for k, v in sums.items()}


@torch.no_grad()
def validate(model, loader, overlap):
    model.eval()
    organ, tumor = [], []
    for batch in loader:
        x = batch["image"].cuda()
        y = batch["label"][0, 0].numpy()
        logits = sliding_window_inference(x, (96, 96, 96), 1, model, overlap=overlap, mode="gaussian")
        pred = logits.argmax(dim=1)[0].cpu().numpy()
        for cls, store in ((1, organ), (2, tumor)):
            d = cal_dice((pred == cls).astype(np.uint8), (y == cls).astype(np.uint8))
            if np.isfinite(d):
                store.append(d)
    return float(np.mean(organ)) if organ else float("nan"), float(np.mean(tumor)) if tumor else float("nan")


def save_checkpoint(path, model, optimizer, scaler, epoch, best):
    torch.save({
        "epoch": epoch,
        "best_tumor_dice": best,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }, path)


def main():
    args = get_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = True
    if args.seed is not None:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
    if rank == 0:
        os.makedirs(args.logdir, exist_ok=True)
        print(vars(args), flush=True)

    tumor_train, tumor_val = train_val_split(read_split(args.tumor_list), args.val_fraction, args.split_seed)
    healthy = read_split(args.healthy_list) if args.healthy_list else []
    train_items = [{"name": n} for _, _, n in tumor_train + healthy]
    val_items = [{"name": n} for _, _, n in tumor_val]
    if rank == 0:
        print(f"train: {len(tumor_train)} tumor + {len(healthy)} healthy, val: {len(val_items)}", flush=True)

    train_ds = data.Dataset(train_items, transform=train_transforms(args.npy_root))
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=0)
    train_loader = data.DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                   num_workers=args.workers, pin_memory=True)
    val_loader = data.DataLoader(data.Dataset(val_items, transform=val_transforms(args.npy_root)),
                                 batch_size=1, shuffle=False, num_workers=max(1, args.workers // 2))

    raw_model = build_model(args).cuda()
    model = raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = None if args.no_amp else torch.amp.GradScaler("cuda")
    start_epoch, best = 0, 0.0
    if args.resume:
        ckpt = load_weights(raw_model, args.resume)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best = float(ckpt.get("best_tumor_dice", 0.0))
    if distributed:
        model = DistributedDataParallel(raw_model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()
    seg_loss = SGHMSegmentationLoss(alpha=args.sghm_alpha, tau=args.sghm_tau)

    for epoch in range(start_epoch, args.max_epochs):
        sampler.set_epoch(epoch)
        t0 = time.time()
        stats = train_one_epoch(model, train_loader, optimizer, scaler, seg_loss, args, epoch, rank)
        if rank == 0:
            print(f"epoch {epoch} done: loss={stats.get('loss', float('nan')):.4f} ({time.time() - t0:.0f}s)", flush=True)
            if (epoch + 1) % args.save_every == 0:
                save_checkpoint(os.path.join(args.logdir, f"model_epoch_{epoch:04d}.pt"),
                                raw_model, optimizer, scaler, epoch, best)
            save_checkpoint(os.path.join(args.logdir, "model_last.pt"), raw_model, optimizer, scaler, epoch, best)
        if args.val_every > 0 and (epoch + 1) % args.val_every == 0:
            if rank == 0:
                organ_dice, tumor_dice = validate(raw_model, val_loader, args.val_overlap)
                print(f"epoch {epoch} val: organ dice={organ_dice:.4f} tumor dice={tumor_dice:.4f}", flush=True)
                if tumor_dice > best:
                    best = tumor_dice
                    save_checkpoint(os.path.join(args.logdir, "model_best.pt"), raw_model, optimizer, scaler, epoch, best)
            if distributed:
                dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
