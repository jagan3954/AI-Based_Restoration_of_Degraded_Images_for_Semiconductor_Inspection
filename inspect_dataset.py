"""
Run this INSIDE (or pointing at) your extracted dataset folder.
Just double-click, or run: python inspect_dataset.py

Edit ROOT below to wherever you extracted the zip.
"""

import numpy as np
from pathlib import Path

ROOT = r"D:\vscode\programs\semicon\train"   # points at the outer train/ folder, which contains train/GT and train/NoisyLR

root = Path(ROOT)

print(f"Scanning: {root.resolve()}\n")

# 1. Show folder structure (top 2 levels)
print("=== Folder structure ===")
for p in sorted(root.rglob("*")):
    if p.is_dir() and "__MACOSX" not in str(p):
        depth = len(p.relative_to(root).parts)
        if depth <= 2:
            n_files = len(list(p.glob("*.npy")))
            print(f"{'  ' * depth}{p.name}/  ({n_files} .npy files)")

# 2. Sample one .npy file from EVERY leaf folder that contains .npy files
print("\n=== Sample file info per folder ===")
seen_dirs = set()
for npy_file in root.rglob("*.npy"):
    if "__MACOSX" in str(npy_file):
        continue
    parent = npy_file.parent
    if parent in seen_dirs:
        continue
    seen_dirs.add(parent)

    try:
        arr = np.load(npy_file)
        print(f"\n{npy_file.relative_to(root)}")
        print(f"  shape: {arr.shape}")
        print(f"  dtype: {arr.dtype}")
        print(f"  min/max: {arr.min():.4f} / {arr.max():.4f}")
    except Exception as e:
        print(f"\n{npy_file.relative_to(root)}  -> ERROR loading: {e}")

print("\n=== Total .npy file counts per folder ===")
folder_counts = {}
for npy_file in root.rglob("*.npy"):
    if "__MACOSX" in str(npy_file):
        continue
    key = str(npy_file.parent.relative_to(root))
    folder_counts[key] = folder_counts.get(key, 0) + 1

for k, v in sorted(folder_counts.items()):
    print(f"  {k}: {v} files")
