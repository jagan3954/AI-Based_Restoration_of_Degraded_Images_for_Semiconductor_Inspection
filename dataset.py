"""
Dataset loader for the semiconductor restoration task.

Structure (confirmed from actual data):
  train/GT/000000.npy       -> (256, 256) float32, range [0, 1]      (clean, high-res)
  train/NoisyLR/000000.npy  -> (128, 128) float32, range ~[-0.01, 1.33] (noisy, low-res)

Task: 2x super-resolution + denoising, combined in one step.
Filenames match 1:1 between GT and NoisyLR.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import random


class RestorationDataset(Dataset):
    def __init__(self, root, split="train", val_fraction=0.1, seed=42, augment=True):
        """
        root: path to the 'train' folder that contains GT/ and NoisyLR/
        split: 'train' or 'val' - we carve out val_fraction from the training set
               since no separate val set was given.
        augment: apply flips/rotations (safe, label-preserving augmentations)
        """
        root = Path(root)
        self.gt_dir = root / "GT"
        self.lr_dir = root / "NoisyLR"

        gt_files = sorted(self.gt_dir.glob("*.npy"))
        ids = [f.stem for f in gt_files]

        # deterministic train/val split
        rng = random.Random(seed)
        ids_shuffled = ids[:]
        rng.shuffle(ids_shuffled)
        n_val = max(1, int(len(ids_shuffled) * val_fraction))
        val_ids = set(ids_shuffled[:n_val])

        if split == "train":
            self.ids = [i for i in ids if i not in val_ids]
        elif split == "val":
            self.ids = [i for i in ids if i in val_ids]
        else:
            self.ids = ids  # 'all'

        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        file_id = self.ids[idx]
        gt = np.load(self.gt_dir / f"{file_id}.npy").astype(np.float32)
        lr = np.load(self.lr_dir / f"{file_id}.npy").astype(np.float32)

        # NoisyLR can slightly exceed [0,1] due to noise - clip so the model
        # sees a sane input range while GT stays as the true clean target.
        lr = np.clip(lr, 0.0, 1.0)
        gt = np.clip(gt, 0.0, 1.0)

        if self.augment:
            # Same random flip/rotation applied to both (label-preserving)
            if random.random() < 0.5:
                gt = np.fliplr(gt).copy()
                lr = np.fliplr(lr).copy()
            if random.random() < 0.5:
                gt = np.flipud(gt).copy()
                lr = np.flipud(lr).copy()
            k = random.randint(0, 3)
            if k > 0:
                gt = np.rot90(gt, k).copy()
                lr = np.rot90(lr, k).copy()

        gt_t = torch.from_numpy(gt).unsqueeze(0)   # (1, 256, 256)
        lr_t = torch.from_numpy(lr).unsqueeze(0)   # (1, 128, 128)

        return lr_t, gt_t


class TestDataset(Dataset):
    """
    For inference: loads .npy files from a directory (no GT available).
    Handles either:
      - one .npy file per image in a folder, OR
      - a single stacked .npy file of shape (N, H, W)
    """
    def __init__(self, test_dir):
        test_dir = Path(test_dir)
        self.files = sorted(test_dir.glob("*.npy"))
        self.stacked = None
        self.stacked_ids = None

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npy files found in {test_dir}")

        # Detect if it's a single stacked array vs many per-image files
        if len(self.files) == 1:
            arr = np.load(self.files[0])
            if arr.ndim == 3:  # (N, H, W) stacked
                self.stacked = arr.astype(np.float32)
                self.stacked_ids = [f"{i:06d}" for i in range(arr.shape[0])]

    def __len__(self):
        if self.stacked is not None:
            return len(self.stacked_ids)
        return len(self.files)

    def get_id(self, idx):
        if self.stacked is not None:
            return self.stacked_ids[idx]
        return self.files[idx].stem

    def __getitem__(self, idx):
        if self.stacked is not None:
            img = self.stacked[idx]
        else:
            img = np.load(self.files[idx]).astype(np.float32)

        img = np.clip(img, 0.0, 1.0)
        img_t = torch.from_numpy(img).unsqueeze(0)
        return img_t, self.get_id(idx)


if __name__ == "__main__":
    ds = RestorationDataset(r"D:\vscode\programs\semicon\train", split="train")
    val_ds = RestorationDataset(r"D:\vscode\programs\semicon\train", split="val")
    print(f"Train: {len(ds)}, Val: {len(val_ds)}")
    lr, gt = ds[0]
    print("LR shape:", lr.shape, "GT shape:", gt.shape)
    print("LR range:", lr.min().item(), lr.max().item())
    print("GT range:", gt.min().item(), gt.max().item())
