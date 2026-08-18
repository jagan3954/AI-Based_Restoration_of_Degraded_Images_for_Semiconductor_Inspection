"""
Run this FIRST, before installing anything:
    python check_cuda.py

It detects your NVIDIA driver's CUDA version and tells you the exact
pip install command to use so torch actually finds your GPU.
"""

import subprocess
import re
import sys


def get_nvidia_cuda_version():
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return None
        match = re.search(r"CUDA Version:\s*([\d.]+)", result.stdout)
        if match:
            return match.group(1)
    except FileNotFoundError:
        return None
    return None


def recommend_torch_index(cuda_version):
    """
    Map driver CUDA version -> best matching torch wheel index.
    Torch wheels don't need exact match, just <= driver's CUDA version.
    """
    if cuda_version is None:
        return None

    major_minor = float(".".join(cuda_version.split(".")[:2]))

    if major_minor >= 12.4:
        return "cu124", "https://download.pytorch.org/whl/cu124"
    elif major_minor >= 12.1:
        return "cu121", "https://download.pytorch.org/whl/cu121"
    elif major_minor >= 11.8:
        return "cu118", "https://download.pytorch.org/whl/cu118"
    else:
        return None, None


def main():
    print("=" * 60)
    print("CUDA / GPU check")
    print("=" * 60)

    cuda_version = get_nvidia_cuda_version()

    if cuda_version is None:
        print("\n❌ Could not detect NVIDIA driver via `nvidia-smi`.")
        print("   Either you don't have an NVIDIA GPU driver installed,")
        print("   or nvidia-smi isn't on your PATH.")
        print("\n   Fix: install/update your NVIDIA driver from")
        print("   https://www.nvidia.com/Download/index.aspx")
        print("   then re-run this script.")
        sys.exit(1)

    print(f"\n✅ NVIDIA driver found. Max supported CUDA version: {cuda_version}")

    tag, index_url = recommend_torch_index(cuda_version)

    if tag is None:
        print(f"\n⚠️  Your driver's CUDA version ({cuda_version}) is quite old.")
        print("   Consider updating your NVIDIA driver for best compatibility.")
        print("   Falling back to CPU-only torch (training will be much slower).")
        print("\n   Run:")
        print("   pip install torch")
        sys.exit(0)

    print(f"\n📦 Recommended install command:")
    print(f"\n   pip install torch --index-url {index_url}")
    print(f"\n   Then verify with:")
    print(f"   python -c \"import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))\"")


if __name__ == "__main__":
    main()
