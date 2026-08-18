"""
Evaluation / inference script — run AS-IS by KLA's benchmarking team.

Usage:
    python evaluate.py --input_dir /path/to/test_images --output_dir /path/to/output --weights checkpoints/best_model.pt

Loads the trained model, runs inference on all .npy files in input_dir
(handles both one-file-per-image and a single stacked (N,H,W) array),
and writes restored outputs as .npy files to output_dir.

No manual edits should be required — paths are passed via CLI args.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from model import build_model


def load_model(weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)
    scale = ckpt.get("scale", 2)
    in_ch = ckpt.get("in_ch", 1)
    model = build_model(degradation_scale=scale, in_ch=in_ch)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_inputs(input_dir):
    """
    Returns a list of (id_string, np.ndarray) pairs.
    Handles:
      - many .npy files, one image each
      - a single .npy file containing a stacked (N, H, W) array
    """
    input_dir = Path(input_dir)
    npy_files = sorted(input_dir.glob("*.npy"))

    if len(npy_files) == 0:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")

    items = []
    if len(npy_files) == 1:
        arr = np.load(npy_files[0])
        if arr.ndim == 3:
            # stacked array (N, H, W)
            for i in range(arr.shape[0]):
                items.append((f"{i:06d}", arr[i]))
            return items
        elif arr.ndim == 2:
            items.append((npy_files[0].stem, arr))
            return items

    # many individual files
    for f in npy_files:
        arr = np.load(f)
        items.append((f.stem, arr))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to directory containing test .npy image(s)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to directory where restored .npy outputs are written")
    parser.add_argument("--weights", type=str, default="checkpoints/best_model.pt",
                        help="Path to trained model weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.weights}")
    model = load_model(args.weights, device)

    print(f"Loading inputs from {args.input_dir}")
    items = load_inputs(args.input_dir)
    print(f"Found {len(items)} images to restore")

    total_time = 0.0
    with torch.no_grad():
        for i, (img_id, arr) in enumerate(items):
            arr = arr.astype(np.float32)
            arr = np.clip(arr, 0.0, 1.0)

            x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)

            t0 = time.time()
            pred = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - t0
            total_time += elapsed

            out = pred.squeeze(0).squeeze(0).cpu().numpy()
            out = np.clip(out, 0.0, 1.0).astype(np.float32)

            np.save(output_dir / f"{img_id}.npy", out)

            if (i + 1) % 50 == 0 or (i + 1) == len(items):
                print(f"  processed {i+1}/{len(items)}")

    avg_time_ms = (total_time / len(items)) * 1000
    print(f"\nDone. Restored {len(items)} images.")
    print(f"Average inference time per image: {avg_time_ms:.2f} ms")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
