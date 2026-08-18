"""
Training script for the restoration model.

Usage:
    python train.py --data_root /path/to/train --epochs 40 --batch_size 16

The 'train' folder must contain GT/ and NoisyLR/ subfolders (paired .npy files).
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import build_model
from dataset import RestorationDataset

try:
    from pytorch_msssim import ssim as ssim_fn
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False


def combined_loss(pred, target):
    l1 = F.l1_loss(pred, target)
    if HAS_SSIM:
        # ssim_fn expects (N,C,H,W) in [0,1]
        ssim_val = ssim_fn(pred, target, data_range=1.0, size_average=True)
        ssim_loss = 1 - ssim_val
        return 0.5 * l1 + 0.5 * ssim_loss, l1.item(), ssim_loss.item()
    else:
        return l1, l1.item(), 0.0


def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse.item() == 0:
        return 100.0
    return (10 * torch.log10(1.0 / mse)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to 'train' folder containing GT/ and NoisyLR/")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--scale", type=int, default=2, help="Super-resolution factor (128->256 = 2)")
    parser.add_argument("--out", type=str, default="checkpoints")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true", default=True,
                        help="Use automatic mixed precision (recommended for low VRAM GPUs)")
    parser.add_argument("--no_amp", dest="amp", action="store_false")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    use_amp = args.amp and device.type == "cuda"
    print(f"Mixed precision (AMP): {use_amp}")
    if not HAS_SSIM:
        print("WARNING: pytorch_msssim not installed, training with L1 loss only. "
              "Install with: pip install pytorch-msssim")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    Path(args.out).mkdir(parents=True, exist_ok=True)

    train_ds = RestorationDataset(args.data_root, split="train", augment=True)
    val_ds = RestorationDataset(args.data_root, split="val", augment=False)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = build_model(degradation_scale=args.scale, in_ch=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_psnr = -1.0
    best_path = Path(args.out) / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        for lr_img, gt_img in train_loader:
            lr_img, gt_img = lr_img.to(device, non_blocking=True), gt_img.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(lr_img)
                loss, l1_val, ssim_val = combined_loss(pred, gt_img)

            if not torch.isfinite(loss):
                print(f"  WARNING: non-finite loss ({loss.item()}), skipping this batch")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        val_psnr_total = 0.0
        with torch.no_grad():
            for lr_img, gt_img in val_loader:
                lr_img, gt_img = lr_img.to(device), gt_img.to(device)
                pred = model(lr_img)
                val_psnr_total += psnr(pred, gt_img)
        val_psnr = val_psnr_total / len(val_loader)

        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | train_loss: {train_loss:.4f} | "
              f"val_psnr: {val_psnr:.2f} dB | lr: {scheduler.get_last_lr()[0]:.2e} | "
              f"time: {elapsed:.1f}s")

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save({
                "model_state_dict": model.state_dict(),
                "scale": args.scale,
                "in_ch": 1,
                "val_psnr": val_psnr,
                "epoch": epoch,
            }, best_path)
            print(f"  -> saved new best model (val_psnr={val_psnr:.2f})")

    # also save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "scale": args.scale,
        "in_ch": 1,
        "val_psnr": val_psnr,
        "epoch": args.epochs,
    }, Path(args.out) / "final_model.pt")

    print(f"\nTraining done. Best val PSNR: {best_val_psnr:.2f} dB")
    print(f"Best model saved to: {best_path}")


if __name__ == "__main__":
    main()
