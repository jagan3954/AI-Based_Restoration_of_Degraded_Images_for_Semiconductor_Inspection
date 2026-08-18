"""
Evaluate the trained model on the held-out validation split:
  - Computes PSNR, SSIM, LPIPS (averaged over val set) -> use these numbers in slide 6
  - Saves a grid of input/output/GT comparison images -> use this image in slide 6

Usage:
    python check_predictions.py --data_root train\\train --weights checkpoints_v3\\best_model.pt

Requires: pip install lpips matplotlib pytorch-msssim
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from model import build_model
from dataset import RestorationDataset

try:
    from pytorch_msssim import ssim as ssim_fn
except ImportError:
    ssim_fn = None

try:
    import lpips
except ImportError:
    lpips = None


def psnr(pred, target):
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return 100.0
    return 10 * np.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to 'train' folder containing GT/ and NoisyLR/")
    parser.add_argument("--weights", type=str, default="checkpoints_v3/best_model.pt")
    parser.add_argument("--out_image", type=str, default="predictions_check.png")
    parser.add_argument("--n_samples", type=int, default=4,
                        help="How many example images to show in the comparison grid")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    ckpt = torch.load(args.weights, map_location=device)
    scale = ckpt.get("scale", 2)
    in_ch = ckpt.get("in_ch", 1)
    model = build_model(degradation_scale=scale, in_ch=in_ch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded model from {args.weights} (trained val_psnr at save time: {ckpt.get('val_psnr', 'N/A')})")

    # Load val split (same deterministic split used during training)
    val_ds = RestorationDataset(args.data_root, split="val", augment=False)
    print(f"Validation samples: {len(val_ds)}")

    lpips_model = None
    if lpips is not None:
        print("Loading LPIPS model (downloads weights on first run)...")
        lpips_model = lpips.LPIPS(net="alex").to(device)
        lpips_model.eval()
    else:
        print("WARNING: lpips not installed, skipping LPIPS metric. Install with: pip install lpips")

    # ---- Compute metrics over the full val set ----
    psnr_scores, ssim_scores, lpips_scores = [], [], []

    with torch.no_grad():
        for i in range(len(val_ds)):
            lr_img, gt_img = val_ds[i]
            lr_img = lr_img.unsqueeze(0).to(device)
            gt_img = gt_img.unsqueeze(0).to(device)

            pred = model(lr_img).clamp(0, 1)

            psnr_scores.append(psnr(pred, gt_img))

            if ssim_fn is not None:
                ssim_val = ssim_fn(pred, gt_img, data_range=1.0, size_average=True).item()
                ssim_scores.append(ssim_val)

            if lpips_model is not None:
                # LPIPS expects 3-channel images in [-1, 1]
                pred_3ch = pred.repeat(1, 3, 1, 1) * 2 - 1
                gt_3ch = gt_img.repeat(1, 3, 1, 1) * 2 - 1
                lp = lpips_model(pred_3ch, gt_3ch).item()
                lpips_scores.append(lp)

            if (i + 1) % 50 == 0:
                print(f"  evaluated {i+1}/{len(val_ds)}")

    print("\n" + "=" * 50)
    print("RESULTS (use these in Slide 6)")
    print("=" * 50)
    print(f"PSNR:  {np.mean(psnr_scores):.2f} dB  (higher is better)")
    if ssim_scores:
        print(f"SSIM:  {np.mean(ssim_scores):.4f}  (0-1, higher is better)")
    if lpips_scores:
        print(f"LPIPS: {np.mean(lpips_scores):.4f}  (lower is better)")
    print("=" * 50)

    # ---- Save comparison image grid ----
    n = args.n_samples
    step = max(1, len(val_ds) // n)
    fig, axes = plt.subplots(3, n, figsize=(4 * n, 12))
    if n == 1:
        axes = axes.reshape(3, 1)

    with torch.no_grad():
        for i in range(n):
            idx = min(i * step, len(val_ds) - 1)
            lr_img, gt_img = val_ds[idx]
            pred = model(lr_img.unsqueeze(0).to(device)).squeeze(0).cpu().clamp(0, 1)

            axes[0, i].imshow(lr_img.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[0, i].set_title(f"Degraded input #{idx}")
            axes[1, i].imshow(pred.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[1, i].set_title("Model output")
            axes[2, i].imshow(gt_img.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[2, i].set_title("Ground truth")
            for r in range(3):
                axes[r, i].axis("off")

    plt.tight_layout()
    plt.savefig(args.out_image, dpi=150)
    print(f"\nSaved comparison grid to: {args.out_image}")


if __name__ == "__main__":
    main()
