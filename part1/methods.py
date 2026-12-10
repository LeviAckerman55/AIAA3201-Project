"""
methods.py -- the Part 1 baseline upscalers.

Every method is a callable:   upscaler(list of LR uint8 RGB frames) -> list of HR uint8 RGB frames
so the runner can treat them all identically.

    bicubic            classic interpolation (absolute baseline)
    lanczos            Lanczos-4 interpolation
    edsr               EDSR-baseline x4, each frame processed independently (no temporal info)
    edsr_ft            the same network fine-tuned on the REDS train sample (see train_edsr.py), opt-in
    bicubic_tavg       bicubic upscaling + weighted average over neighbouring frames
    bicubic_tavg_usm   the same, followed by unsharp masking ("advanced idea")
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional

import cv2
import numpy as np
import torch

import config
from edsr import find_checkpoint, load_edsr

Frames = List[np.ndarray]  # list of uint8 RGB (H, W, 3)


class Upscaler:
    name = "base"

    def __call__(self, lr_frames: Frames) -> Frames:
        raise NotImplementedError


# ==========================================================================
# 1) Classic interpolation
# ==========================================================================
class InterpolationUpscaler(Upscaler):
    """Per-frame spatial resampling with an OpenCV interpolation kernel."""

    def __init__(self, name: str, cv_flag: int, scale: int = config.SCALE):
        self.name, self.flag, self.scale = name, cv_flag, scale

    def __call__(self, lr_frames: Frames) -> Frames:
        out = []
        for f in lr_frames:
            h, w = f.shape[:2]
            # explicit output size avoids rounding surprises from fx/fy
            out.append(cv2.resize(f, (w * self.scale, h * self.scale), interpolation=self.flag))
        return out


# ==========================================================================
# 2) EDSR (single-frame residual CNN)
# ==========================================================================
class EDSRUpscaler(Upscaler):
    """
    Runs the pretrained EDSR-baseline on every frame independently.
    `tile` > 0 splits large inputs into tile x tile LR patches (with overlap) to save GPU memory;
    leave it at 0 for REDS / Vimeo-sized frames.
    """

    def __init__(self, ckpt_path, device, scale: int = config.SCALE, tile: int = 0, tile_pad: int = 16):
        self.name = "edsr"
        self.device, self.scale, self.tile, self.pad = device, scale, tile, tile_pad
        self.model = load_edsr(ckpt_path, device, scale)
        # warm-up so that cuDNN autotuning does not pollute the runtime measurement
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 64, 64, device=device))

    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tile <= 0:
            return self.model(x)
        s, t, p = self.scale, self.tile, self.pad
        _, c, h, w = x.shape
        out = x.new_zeros(1, c, h * s, w * s)
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)                 # core region
                ya, xa = max(y0 - p, 0), max(x0 - p, 0)                 # core + overlap margin
                yb, xb = min(y1 + p, h), min(x1 + p, w)
                patch = self.model(x[:, :, ya:yb, xa:xb])
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                    patch[:, :, (y0 - ya) * s:(y1 - ya) * s, (x0 - xa) * s:(x1 - xa) * s]
        return out

    def __call__(self, lr_frames: Frames) -> Frames:
        out = []
        for f in lr_frames:
            x = torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            y = self._forward(x).clamp_(0, 1)
            out.append((y[0].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy())
        return out


# ==========================================================================
# 3) Temporal baseline: multi-frame averaging (+ optional unsharp masking)
# ==========================================================================
def temporal_weights(offsets: np.ndarray, sigma: Optional[float]) -> np.ndarray:
    """Normalised weights for frame offsets (-r..r). sigma=None -> uniform, else Gaussian in time."""
    w = np.ones(len(offsets)) if sigma is None else np.exp(-0.5 * (offsets / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 0.6, threshold: int = 0) -> np.ndarray:
    """
    Unsharp masking:  out = img + amount * (img - GaussianBlur(img)).
    The difference image is the high-frequency detail; adding it back sharpens edges.
    Differences smaller than `threshold` are ignored so that flat regions / noise are not amplified.
    """
    f = img.astype(np.float32)
    detail = f - cv2.GaussianBlur(f, (0, 0), sigma)
    if threshold > 0:
        detail[np.abs(detail) < threshold] = 0
    return np.clip(f + amount * detail, 0, 255).round().astype(np.uint8)


class TemporalAverager(Upscaler):
    """
    Upscale every frame with `base` (bicubic), then replace frame t with the weighted average of
    frames t-r ... t+r. At the clip borders the window is truncated and the weights renormalised.
    No motion compensation is used, so this suppresses noise / flicker on static content but blurs
    (ghosts) moving objects -- exactly the trade-off Part 2 (EDVR, TecoGAN) addresses with alignment.
    """

    def __init__(self, name: str, base: Upscaler, radius: int = 2, sigma: Optional[float] = None,
                 usm: Optional[dict] = None):
        self.name, self.base, self.radius, self.sigma, self.usm = name, base, radius, sigma, usm

    def __call__(self, lr_frames: Frames) -> Frames:
        up = np.stack(self.base(lr_frames))  # (T, H, W, 3) uint8; kept as uint8 to save memory
        T = len(up)
        out = []
        for t in range(T):
            lo, hi = max(0, t - self.radius), min(T - 1, t + self.radius)
            w = temporal_weights(np.arange(lo, hi + 1) - t, self.sigma)
            avg = np.tensordot(w, up[lo:hi + 1].astype(np.float32), axes=1)  # weighted sum over time
            avg = np.clip(avg, 0, 255).round().astype(np.uint8)
            if self.usm:
                avg = unsharp_mask(avg, **self.usm)
            out.append(avg)
        return out


# ==========================================================================
# Factory used by run_part1.py
# ==========================================================================
DEFAULT_METHODS = ["bicubic", "lanczos", "edsr", "bicubic_tavg", "bicubic_tavg_usm"]
ALL_METHODS = DEFAULT_METHODS + ["edsr_ft"]  # edsr_ft needs a checkpoint from train_edsr.py, so it is opt-in


def build_methods(names, device, args) -> "OrderedDict[str, Upscaler]":
    bicubic = InterpolationUpscaler("bicubic", cv2.INTER_CUBIC)
    usm = dict(sigma=args.usm_sigma, amount=args.usm_amount, threshold=args.usm_threshold)

    methods = OrderedDict()
    for n in names:
        if n == "bicubic":
            methods[n] = bicubic
        elif n == "lanczos":
            methods[n] = InterpolationUpscaler("lanczos", cv2.INTER_LANCZOS4)
        elif n == "edsr":
            ckpt = args.ckpt or find_checkpoint(config.EDSR_CKPT_DIR)
            print(f"[EDSR] loading {ckpt}")
            methods[n] = EDSRUpscaler(ckpt, device, tile=args.tile)
        elif n == "edsr_ft":  # same network, weights fine-tuned on the REDS train sample
            ckpt = args.ft_ckpt or find_checkpoint(config.EDSR_FINETUNED_DIR)
            print(f"[EDSR-ft] loading {ckpt}")
            methods[n] = EDSRUpscaler(ckpt, device, tile=args.tile)
        elif n == "bicubic_tavg":
            methods[n] = TemporalAverager(n, bicubic, args.radius, args.tsigma)
        elif n == "bicubic_tavg_usm":
            methods[n] = TemporalAverager(n, bicubic, args.radius, args.tsigma, usm)
        else:
            raise ValueError(f"Unknown method '{n}'. Choose from {ALL_METHODS}")
    return methods