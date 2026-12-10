"""
metrics.py -- evaluation metrics for Part 1 (and reusable for Part 2 / 3).

    PSNR, SSIM   pixel accuracy (SSIM = 11x11 Gaussian window, sigma 1.5, same as BasicSR/EDVR)
    LPIPS        perceptual distance to the ground truth (needs `pip install lpips`)
    tLPIPS       temporal flicker: how much the frame-to-frame LPIPS of the result differs from the
                 frame-to-frame LPIPS of the ground truth (Chu et al., TecoGAN). Lower is better.
    FID          Frechet Inception Distance between the SR frames and the HR frames of ONE clip, i.e. every
                 clip is treated as its own distribution of frames (as instructed by the teacher). Needs
                 `pip install pytorch-fid` (the Inception weights are downloaded on first use).

All functions take uint8 RGB numpy frames.

Note on per-clip FID: a clip has only 7 (Vimeo) to 100 (REDS) frames, far fewer than the 2048 Inception
feature dimensions, so the covariance matrices are rank-deficient and the value is a noisy, biased estimate
(it is NOT comparable to a dataset-level FID over thousands of images). It is still fine for ranking methods
on the same clips. See `frechet_distance` for how the distance is computed exactly in that regime.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


# ==========================================================================
# Pixel metrics
# ==========================================================================
def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma in [16, 235] (the 'Y channel' convention of the VSR literature). Returns float32 (H, W, 1)."""
    x = img.astype(np.float32) / 255.0
    y = 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2] + 16.0
    return y[..., None]


def _prepare(a: np.ndarray, b: np.ndarray, border: int, y_channel: bool):
    """Optionally convert to Y and crop `border` pixels, returning two float32 arrays."""
    if y_channel:
        a, b = rgb_to_y(a), rgb_to_y(b)
    else:
        a, b = a.astype(np.float32), b.astype(np.float32)
    if border > 0:
        a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    return a, b


def psnr(a: np.ndarray, b: np.ndarray, border: int = 0, y_channel: bool = False) -> float:
    a, b = _prepare(a, b, border, y_channel)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-10 else 10.0 * np.log10(255.0 ** 2 / mse)  # cap identical images at 100 dB


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])  # (size, size)


def ssim(a: np.ndarray, b: np.ndarray, device, border: int = 0, y_channel: bool = False) -> float:
    """
    Structural similarity, computed on the GPU. Statistics are gathered with a 'valid' Gaussian
    convolution (equivalent to BasicSR's cv2 implementation that discards a 5 px margin), then averaged
    over all pixels and channels.
    """
    a, b = _prepare(a, b, border, y_channel)
    x = torch.from_numpy(a).to(device).permute(2, 0, 1)[None].double()
    y = torch.from_numpy(b).to(device).permute(2, 0, 1)[None].double()
    c = x.shape[1]
    win = _gaussian_window().to(device).double()[None, None].repeat(c, 1, 1, 1)
    conv = lambda t: F.conv2d(t, win, groups=c)  # noqa: E731

    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_x, mu_y = conv(x), conv(y)
    var_x = conv(x * x) - mu_x ** 2
    var_y = conv(y * y) - mu_y ** 2
    cov = conv(x * y) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * cov + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2))
    return float(s.mean())


# ==========================================================================
# Perceptual metrics (optional dependency: lpips)
# ==========================================================================
class PerceptualMetrics:
    """Wraps the AlexNet-based LPIPS. `available` is False if the package / weights cannot be loaded."""

    def __init__(self, device, enable: bool = True):
        self.device, self.net, self.available = device, None, False
        if not enable:
            return
        try:
            import lpips  # pip install lpips
            self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            self.available = True
        except Exception as e:  # missing package, or no internet to fetch the AlexNet backbone
            print(f"[metrics] LPIPS disabled ({type(e).__name__}: {e})")

    @torch.no_grad()
    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """LPIPS between two uint8 RGB images (inputs are rescaled to [-1, 1] as LPIPS expects)."""
        to_t = lambda im: torch.from_numpy(im).to(self.device).permute(2, 0, 1)[None].float() / 127.5 - 1.0  # noqa: E731
        return float(self.net(to_t(a), to_t(b)).item())


# ==========================================================================
# FID (per clip)
# ==========================================================================
def frechet_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """
    Frechet distance between two Gaussians fitted to the feature sets feat_a (n1, d) and feat_b (n2, d):

        FID = |mu_a - mu_b|^2 + Tr(S_a) + Tr(S_b) - 2 Tr( (S_a S_b)^(1/2) )

    The textbook implementation takes a d x d matrix square root (d = 2048), which is slow and numerically
    fragile when n < d (singular covariances; pytorch-fid has to add an epsilon to the diagonal). Here the
    trace term is computed exactly instead: with centred features A (n1 x d), B (n2 x d) and
    S_a = A^T A / (n1-1), S_b = B^T B / (n2-1), the non-zero eigenvalues of S_a S_b equal the squared singular
    values of A B^T / sqrt((n1-1)(n2-1)), hence

        Tr( (S_a S_b)^(1/2) ) = sum of singular values of  A B^T / sqrt((n1-1)(n2-1)).

    This only needs an SVD of an (n1 x n2) matrix, and is exact for any n1, n2 >= 2.
    """
    a, b = feat_a.astype(np.float64), feat_b.astype(np.float64)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("FID needs at least 2 frames per set")
    mu_a, mu_b = a.mean(0), b.mean(0)
    a, b = a - mu_a, b - mu_b
    c = np.sqrt((len(a) - 1) * (len(b) - 1))
    tr_sqrt = np.linalg.svd(a @ b.T / c, compute_uv=False).sum()
    tr_a = (a ** 2).sum() / (len(a) - 1)
    tr_b = (b ** 2).sum() / (len(b) - 1)
    return max(0.0, float(((mu_a - mu_b) ** 2).sum() + tr_a + tr_b - 2.0 * tr_sqrt))  # clamp float round-off


class FIDMetric:
    """
    Extracts the 2048-d pool3 Inception-v3 features (the standard FID network from `pytorch-fid`) of a list
    of frames. `available` is False if the package or its weights cannot be loaded (e.g. no internet; in that
    case download pt_inception-2015-12-05-*.pth manually into the torch hub cache, ~/.cache/torch/hub/checkpoints).
    """

    def __init__(self, device, enable: bool = True, batch_size: int = 8):
        self.device, self.net, self.available, self.bs = device, None, False, batch_size
        if not enable:
            return
        try:
            from pytorch_fid.inception import InceptionV3  # pip install pytorch-fid
            self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
            self.available = True
        except Exception as e:
            print(f"[metrics] FID disabled ({type(e).__name__}: {e})")

    @torch.no_grad()
    def features(self, frames: List[np.ndarray]) -> np.ndarray:
        """uint8 RGB frames -> (n, 2048) features. The net resizes to 299x299 and normalises internally."""
        out = []
        for i in range(0, len(frames), self.bs):
            x = torch.from_numpy(np.stack(frames[i:i + self.bs])).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0                      # (B, 3, H, W) in [0, 1]
            out.append(self.net(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
        return np.concatenate(out, 0)


class ClipEvaluator:
    """
    Evaluates one clip against its ground truth. The ground-truth quantities that do not depend on the
    method (frame-to-frame LPIPS for tLPIPS, Inception features for FID) are computed once here and
    re-used for every method.

    eval_idx=None  : hr_frames covers the whole clip (REDS); all metrics incl. tLPIPS and FID are computed.
    eval_idx=k     : hr_frames holds ONE ground-truth frame that belongs to output frame k (Vimeo-90K: the
                     centre frame im4). Only that frame is scored with PSNR / SSIM / LPIPS; tLPIPS and FID
                     are skipped because they need several ground-truth frames.
    """

    def __init__(self, hr_frames: List[np.ndarray], device, perceptual: PerceptualMetrics,
                 border: int = 0, y_channel: bool = False, fid: Optional[FIDMetric] = None,
                 eval_idx: Optional[int] = None):
        self.hr, self.device, self.perc, self.fid = hr_frames, device, perceptual, fid
        self.border, self.y, self.eval_idx = border, y_channel, eval_idx
        self.gt_temporal, self.hr_feats = None, None
        if eval_idx is not None:
            assert len(hr_frames) == 1, "eval_idx expects exactly one ground-truth frame"
            return  # single-frame evaluation: no temporal metrics, no FID
        if perceptual.available and len(hr_frames) > 1:
            self.gt_temporal = [perceptual.distance(hr_frames[t], hr_frames[t - 1]) for t in range(1, len(hr_frames))]
        self.hr_feats = fid.features(hr_frames) if fid is not None and fid.available and len(hr_frames) > 1 else None

    def evaluate(self, sr_frames: List[np.ndarray]) -> Dict[str, float]:
        if self.eval_idx is not None:
            sr_frames = [sr_frames[self.eval_idx]]  # keep only the output frame that has a ground truth
        assert len(sr_frames) == len(self.hr), "SR / GT frame count mismatch"
        assert sr_frames[0].shape == self.hr[0].shape, f"SR {sr_frames[0].shape} vs GT {self.hr[0].shape}"

        res = {
            "psnr": float(np.mean([psnr(s, g, self.border, self.y) for s, g in zip(sr_frames, self.hr)])),
            "ssim": float(np.mean([ssim(s, g, self.device, self.border, self.y) for s, g in zip(sr_frames, self.hr)])),
        }
        if self.perc.available:
            res["lpips"] = float(np.mean([self.perc.distance(s, g) for s, g in zip(sr_frames, self.hr)]))
            if self.gt_temporal is not None:
                sr_temporal = [self.perc.distance(sr_frames[t], sr_frames[t - 1]) for t in range(1, len(sr_frames))]
                res["tlpips"] = float(np.mean(np.abs(np.array(sr_temporal) - np.array(self.gt_temporal))))
        if self.hr_feats is not None:
            # clip-level FID: distribution of SR frames vs distribution of HR frames of the same clip
            res["fid"] = frechet_distance(self.fid.features(sr_frames), self.hr_feats)
        return res