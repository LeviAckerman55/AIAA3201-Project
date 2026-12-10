"""
fusion.py -- from pixel-wise uncertainty to a blending mask, and the fusion of the two models' outputs.
Pure numpy / OpenCV (no torch), all functions work on whole clips.

Pipeline
    u   (T, H, W)  TTA standard deviation, in 0..255 grey-level units (see hybrid.py)
    1. spatial smoothing (Gaussian, sigma_s): uncertainty is a property of REGIONS (grass, water, foliage), not of
       single pixels, and a smooth mask avoids visible seams between the two models' textures.
    2. soft threshold between two clip-level statistics:  m = clip((u_s - tau_lo) / (tau_hi - tau_lo), 0, 1)
       tau_lo / tau_hi are percentiles of u_s over the WHOLE clip (or absolute values if given), so that the mask
       does not jump from frame to frame because of a per-frame normalisation.
    3. temporal smoothing (Gaussian, sigma_t) of the mask -> no flicker caused by the gating itself.
    m = 0: trust the fidelity model (BasicVSR++);  m = 1: use the generative model (RealBasicVSR).

Fusion modes
    blend   out = (1 - m) * F + m * G
    detail  out = F + m * (HF(G) - HF(F)),   HF(x) = x - GaussianBlur(x):  keeps the colours / structure of the
            fidelity model everywhere and only transplants the generative model's high-frequency detail.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ==========================================================================
# Uncertainty -> mask
# ==========================================================================
def smooth_uncertainty(unc: np.ndarray, sigma: float) -> np.ndarray:
    """Per-frame Gaussian smoothing of (T, H, W); returns float16 to keep clip-sized arrays small."""
    out = np.empty(unc.shape, np.float16)
    for t in range(unc.shape[0]):
        f = unc[t].astype(np.float32)
        out[t] = cv2.GaussianBlur(f, (0, 0), sigma) if sigma > 0 else f
    return out


def temporal_smooth(mask: np.ndarray, sigma_t: float) -> np.ndarray:
    """Gaussian smoothing along time of (T, H, W) with replicated borders (no-op for sigma_t <= 0 or T == 1)."""
    T = mask.shape[0]
    if sigma_t <= 0 or T == 1:
        return mask
    r = max(1, int(round(2 * sigma_t)))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_t) ** 2)
    w = (w / w.sum()).astype(np.float32)
    out = np.empty_like(mask)
    for t in range(T):
        acc = np.zeros(mask.shape[1:], np.float32)
        for k, wk in zip(range(-r, r + 1), w):
            acc += wk * mask[min(max(t + k, 0), T - 1)].astype(np.float32)
        out[t] = acc
    return out


def compute_mask(unc: np.ndarray, sigma_s: float = 6.0, q_lo: float = 50.0, q_hi: float = 90.0,
                 tau_lo: Optional[float] = None, tau_hi: Optional[float] = None, sigma_t: float = 1.0,
                 alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    unc (T, H, W) in grey levels (0..255). Returns (mask in [0, alpha], smoothed uncertainty, info dict).
    tau_lo / tau_hi given -> absolute thresholds in grey levels; otherwise clip-level percentiles q_lo / q_hi.
    """
    u_s = smooth_uncertainty(unc, sigma_s)
    sample = u_s[:, ::4, ::4].astype(np.float32).ravel()  # sub-sample: percentiles of a 90M-pixel clip are slow
    lo = float(np.percentile(sample, q_lo)) if tau_lo is None else float(tau_lo)
    hi = float(np.percentile(sample, q_hi)) if tau_hi is None else float(tau_hi)
    hi = max(hi, lo + 1e-6)
    mask = np.empty(u_s.shape, np.float16)
    for t in range(u_s.shape[0]):
        mask[t] = np.clip((u_s[t].astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    mask = temporal_smooth(mask, sigma_t)
    mask = (mask.astype(np.float32) * alpha).astype(np.float16)
    info = {"unc_mean": float(sample.mean()), "tau_lo": lo, "tau_hi": hi,
            "mask_ratio": float((mask[:, ::4, ::4] > 0.5 * alpha).mean())}
    return mask, u_s, info


# ==========================================================================
# Fusion
# ==========================================================================
def _to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).round().astype(np.uint8)


def fuse_blend(fid: Sequence[np.ndarray], gen: Sequence[np.ndarray], mask) -> List[np.ndarray]:
    """(1 - m) * F + m * G, frame by frame. `mask` is (T, H, W) or a scalar."""
    out = []
    for t, (f, g) in enumerate(zip(fid, gen)):
        m = (np.float32(mask) if np.isscalar(mask) else mask[t].astype(np.float32)[..., None])
        out.append(_to_u8((1.0 - m) * f.astype(np.float32) + m * g.astype(np.float32)))
    return out


def fuse_detail(fid: Sequence[np.ndarray], gen: Sequence[np.ndarray], mask, sigma: float = 3.0) -> List[np.ndarray]:
    """F + m * (HF(G) - HF(F)): only the high-frequency band of the generative result is transplanted."""
    out = []
    for t, (f, g) in enumerate(zip(fid, gen)):
        m = (np.float32(mask) if np.isscalar(mask) else mask[t].astype(np.float32)[..., None])
        f32, g32 = f.astype(np.float32), g.astype(np.float32)
        hf_f = f32 - cv2.GaussianBlur(f32, (0, 0), sigma)
        hf_g = g32 - cv2.GaussianBlur(g32, (0, 0), sigma)
        out.append(_to_u8(f32 + m * (hf_g - hf_f)))
    return out


# ==========================================================================
# Visualisation helpers
# ==========================================================================
def colorize(values: np.ndarray, vmax: float) -> np.ndarray:
    """(H, W) float -> uint8 RGB heat map (JET), values / vmax clipped to [0, 1]."""
    v = np.clip(values.astype(np.float32) / max(vmax, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def uncertainty_vmax(u_s: np.ndarray) -> float:
    """One colour scale for the whole clip (99.5th percentile) so that heat maps of different frames compare."""
    return float(np.percentile(u_s[:, ::4, ::4].astype(np.float32), 99.5))


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return _to_u8((1 - alpha) * rgb.astype(np.float32) + alpha * heat.astype(np.float32))


# ==========================================================================
# Chunking (long clips are processed in overlapping windows to bound GPU memory)
# ==========================================================================
def iter_chunks(T: int, chunk: int, overlap: int):
    """
    Yield (w0, w1, a, b): the model sees frames [w0, w1) and the frames [a, b) are kept. The kept parts tile
    [0, T) exactly; the window extends `overlap` frames beyond each kept part (when available) so that the
    recurrent propagation is warmed up at chunk borders. chunk <= 0 or chunk >= T -> a single window.
    """
    if chunk <= 0 or T <= chunk:
        yield 0, T, 0, T
        return
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        yield max(0, a - overlap), min(T, b + overlap), a, b
