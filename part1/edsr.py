"""
edsr.py -- EDSR-baseline (Lim et al., CVPRW 2017) for x4 super-resolution.

The architecture and the parameter names follow the BasicSR implementation, so the
official checkpoint  EDSR_Mx4_f64b16_DIV2K_official-*.pth  loads with strict=True:

    conv_first -> 16 x ResidualBlockNoBN -> conv_after_body (+ global skip)
               -> Upsample (2 x [conv + PixelShuffle(2)]) -> conv_last

"Mx4_f64b16" = baseline model ("M"), x4, 64 feature channels, 16 residual blocks.
Unlike SRCNN/VDSR, EDSR works on the LR image directly (no bicubic pre-upsampling),
removes batch-norm, and upsamples at the very end with sub-pixel convolution.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn


class ResidualBlockNoBN(nn.Module):
    """conv -> ReLU -> conv, added back to the input (no batch normalisation)."""

    def __init__(self, num_feat: int = 64, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv2(self.relu(self.conv1(x)))
        return x + out * self.res_scale


class Upsample(nn.Sequential):
    """Sub-pixel upsampler: each x2 step = conv (C -> 4C) + PixelShuffle(2)."""

    def __init__(self, scale: int, num_feat: int):
        layers = []
        if scale & (scale - 1) == 0:  # 2, 4, 8, ...
            for _ in range(int(math.log2(scale))):
                layers += [nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1), nn.PixelShuffle(2)]
        elif scale == 3:
            layers += [nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1), nn.PixelShuffle(3)]
        else:
            raise ValueError(f"Unsupported scale {scale}")
        super().__init__(*layers)


class EDSR(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 16,
        upscale: int = 4,
        res_scale: float = 1.0,
        img_range: float = 255.0,
        rgb_mean=(0.4488, 0.4371, 0.4040),  # DIV2K training-set mean
    ):
        super().__init__()
        self.img_range = img_range
        # Not a learnable parameter and not stored in the checkpoint
        self.register_buffer("mean", torch.tensor(rgb_mean).view(1, 3, 1, 1), persistent=False)

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[ResidualBlockNoBN(num_feat, res_scale) for _ in range(num_block)])
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

    def forward(self, x):
        """x: (B, 3, H, W) RGB in [0, 1]  ->  (B, 3, 4H, 4W) RGB (roughly in [0, 1])."""
        x = (x - self.mean) * self.img_range          # mean shift + scale to [0, 255]
        x = self.conv_first(x)                        # shallow features
        res = self.conv_after_body(self.body(x)) + x  # deep features + global skip
        x = self.conv_last(self.upsample(res))        # sub-pixel upsampling + RGB
        return x / self.img_range + self.mean         # undo the normalisation


def find_checkpoint(ckpt_dir: Path) -> Path:
    """Return the single *.pth / *.pt file in ckpt_dir (the file name is long and truncated in VS Code)."""
    files = sorted(list(Path(ckpt_dir).glob("*.pth")) + list(Path(ckpt_dir).glob("*.pt")))
    if not files:
        raise FileNotFoundError(f"No .pth/.pt checkpoint found in {ckpt_dir}")
    return files[0]


def load_edsr(ckpt_path: Path, device, scale: int = 4) -> EDSR:
    """Build the x4 EDSR-baseline and load the official weights (strict key matching)."""
    model = EDSR(upscale=scale)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    # BasicSR stores weights under 'params' (or 'params_ema'); fall back to a raw state dict
    state = ckpt.get("params_ema", ckpt.get("params", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} does not match the BasicSR EDSR layout.\n"
            f"Keys in file (first 5): {list(state)[:5]}\n{e}"
        )
    return model.to(device).eval()