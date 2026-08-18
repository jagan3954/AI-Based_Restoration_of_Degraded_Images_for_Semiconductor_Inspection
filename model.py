"""
Compact restoration U-Net for semiconductor inspection images.
Handles: speckle noise, gaussian noise, super-resolution (unified single model).

Design notes (for your slide 4 - Proposed Solution):
- Encoder-decoder U-Net with residual blocks at each scale (better gradient flow,
  standard choice for low-level vision tasks).
- PixelShuffle upsampling in the decoder tail handles the super-resolution case
  natively (learns to produce 2x/4x output resolution from the same backbone).
- Global residual connection: model predicts a *correction* on top of a bicubic-
  upsampled input, which is easier to learn than predicting the full image from
  scratch, and converges much faster - important given your 2-day budget.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        res = self.act(self.conv1(x))
        res = self.conv2(res)
        return x + res


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.res = ResBlock(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.act(self.conv(x))
        return self.res(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.fuse = nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1)
        self.res = ResBlock(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, skip):
        x = self.act(self.up(x))
        x = torch.cat([x, skip], dim=1)
        x = self.act(self.fuse(x))
        return self.res(x)


class RestorationNet(nn.Module):
    """
    Unified restoration network.

    Args:
        scale: super-resolution factor (1 = denoising only, 2 or 4 = also upsamples)
        base_ch: base channel width (32 is a good speed/quality tradeoff for 2-day training)
    """
    def __init__(self, in_ch=1, out_ch=1, base_ch=32, scale=1):
        super().__init__()
        self.scale = scale

        self.stem = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        self.down1 = DownBlock(base_ch, base_ch * 2)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)
        self.down3 = DownBlock(base_ch * 4, base_ch * 8)

        self.bottleneck = nn.Sequential(
            ResBlock(base_ch * 8),
            ResBlock(base_ch * 8),
        )

        self.up3 = UpBlock(base_ch * 8, base_ch * 4, base_ch * 4)
        self.up2 = UpBlock(base_ch * 4, base_ch * 2, base_ch * 2)
        self.up1 = UpBlock(base_ch * 2, base_ch, base_ch)

        # Super-resolution tail: only active if scale > 1
        if scale > 1:
            self.sr_upsample = nn.Sequential(
                nn.Conv2d(base_ch, base_ch * (scale ** 2), 3, padding=1),
                nn.PixelShuffle(scale),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.out_conv = nn.Conv2d(base_ch, out_ch, 3, padding=1)

    def forward(self, x):
        # Global residual reference: bicubic-upsample the (possibly low-res) input
        # so the network only has to learn a correction, not the whole image.
        if self.scale > 1:
            ref = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        else:
            ref = x

        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)

        b = self.bottleneck(s3)

        u3 = self.up3(b, s2)
        u2 = self.up2(u3, s1)
        u1 = self.up1(u2, s0)

        if self.scale > 1:
            u1 = self.sr_upsample(u1)

        correction = self.out_conv(u1)
        out = ref + correction
        return torch.clamp(out, 0.0, 1.0)


def build_model(degradation_scale=1, in_ch=1):
    """
    degradation_scale: 1 for denoising-only training runs,
                        2 or 4 for super-resolution training runs.
    in_ch: 1 for grayscale SEM-style images, 3 for RGB (adjust once we see the data).
    """
    return RestorationNet(in_ch=in_ch, out_ch=in_ch, base_ch=32, scale=degradation_scale)


if __name__ == "__main__":
    # Quick sanity check
    m = build_model(degradation_scale=1, in_ch=1)
    x = torch.randn(2, 1, 128, 128)
    y = m(x)
    print("denoise output:", y.shape)

    m_sr = build_model(degradation_scale=2, in_ch=1)
    x_lr = torch.randn(2, 1, 64, 64)
    y_sr = m_sr(x_lr)
    print("SR output:", y_sr.shape)

    n_params = sum(p.numel() for p in m.parameters())
    print(f"Params: {n_params/1e6:.2f}M")
