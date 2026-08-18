# AI-Based Restoration of Degraded Semiconductor Inspection Images

Restores noisy, low-resolution semiconductor inspection images (speckle noise +
Gaussian noise + 2x super-resolution, combined) using a compact U-Net with
residual blocks.

## Results (on held-out validation split, 320 images)

| Metric | Score |
|--------|-------|
| PSNR   | 28.64 dB |
| SSIM   | 0.7856 |
| LPIPS  | 0.2581 |

Average inference time: **5.89 ms/image** on an NVIDIA RTX 3050 Laptop GPU (4GB VRAM).

See `predictions_check.png` for visual before/after/ground-truth comparisons.

## Setup

```bash
git clone <this-repo-url>
cd <repo-name>

# Install PyTorch with CUDA support (adjust cu121 to match your CUDA version if needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

CPU-only fallback (slower, no GPU needed): `pip install torch torchvision` (omit the `--index-url` line), then everything below works the same, just slower.

## Data format

The model expects paired `.npy` files:
- Input (degraded): grayscale, `(128, 128)`, `float32`, values roughly in `[0, 1]`
- Target (clean): grayscale, `(256, 256)`, `float32`, values in `[0, 1]`

Expected folder structure for training data:
```
train/
├── GT/            # clean, high-res ground truth images
│   ├── 000000.npy
│   └── ...
└── NoisyLR/       # degraded, low-res input images (same filenames as GT)
    ├── 000000.npy
    └── ...
```

## Running inference (evaluation script)

This is the script used to benchmark the model on the test set:

```bash
python evaluate.py --input_dir <path_to_test_npy_folder> --output_dir <path_to_save_outputs> --weights checkpoints_v3/best_model.pt
```

- `--input_dir`: folder containing test `.npy` files (either one file per image, or a single stacked `(N, H, W)` array — both are handled automatically)
- `--output_dir`: where restored `.npy` outputs are written (created if it doesn't exist)
- `--weights`: path to the trained model checkpoint (included in this repo, see below)

No manual edits are required — all paths are passed via command-line arguments.

## Reproducing training from scratch

```bash
python train.py --data_root train --epochs 80 --batch_size 8 --num_workers 4 --out checkpoints --no_amp
```

**Note on `--no_amp`:** we initially trained with mixed precision (AMP) enabled for
speed, but hit numerical instability (NaN losses) caused by the SSIM loss term
underflowing in fp16. Training is stable and reaches the reported results with
AMP disabled. This is a known interaction between SSIM-based losses and fp16
autocast; worth revisiting with loss-term-specific autocast exclusion in future
work.

Key training settings:
- **Loss**: 0.5 × L1 + 0.5 × (1 − SSIM)
- **Optimizer**: AdamW, lr=2e-4, cosine annealing schedule
- **Gradient clipping**: max norm 1.0
- **Augmentation**: random horizontal/vertical flips + 90° rotations
- **Train/val split**: 90/10, deterministic (seed=42), carved out of the training set since no separate validation set was provided

Training takes ~55 minutes for 80 epochs on an RTX 3050 Laptop GPU (4GB VRAM).

## Checking predictions / computing metrics

To reproduce the PSNR/SSIM/LPIPS numbers above and regenerate the comparison image:

```bash
python check_predictions.py --data_root train --weights checkpoints_v3/best_model.pt --n_samples 4
```
## OUTPUT TEST:
![alt text](<Screenshot 2026-08-17 180620.png>)
### IMAGE
![alt text](predictions_check-1.png)

## Repository contents

| File | Purpose |
|------|---------|
| `model.py` | Model architecture (compact U-Net with residual blocks) |
| `dataset.py` | Data loading, train/val split, augmentation |
| `train.py` | Training script |
| `evaluate.py` | Inference script (used for benchmarking — see above) |
| `check_predictions.py` | Computes PSNR/SSIM/LPIPS and saves comparison visuals |
| `checkpoints_v3/best_model.pt` | Final trained model weights |
| `test_outputs/` | Model's restored outputs on the provided test set |
| `predictions_check.png` | Visual before/after/ground-truth comparison grid |
| `requirements.txt` | Python dependencies |

## Model architecture

Compact U-Net (5.28M parameters) with:
- 3-level encoder-decoder with residual blocks at each scale
- Global residual connection: the network predicts a correction on top of a
  bicubic-upsampled input rather than the full image from scratch, which
  converges faster — useful given the constrained training time
- PixelShuffle-based upsampling for the super-resolution component

A single unified model handles all three degradation types (speckle noise,
Gaussian noise, 2x super-resolution) simultaneously, rather than requiring
separate models per degradation type.
