"""
noref_metrics.py -- evaluation WITHOUT ground truth (VideoLQ, wild videos). Everything is computed from the LR input
and the SR output only. None of these numbers replaces PSNR / SSIM / LPIPS against a GT -- they are indicators.

    lr_psnr     PSNR( area-downsample(SR), LR ): does the result stay consistent with what was actually observed?
                High = faithful to the input; a denoising / generative model is *expected* to be lower than a
                faithful one (it removes noise that is in the LR), so read it together with the others.
    warp_err    temporal warping error: mean |SR_t - warp(SR_{t-1})| (grey levels) where the warp uses Farneback
                optical flow estimated on the LR frames and occluded / unreliable pixels are masked out
                (forward-backward check). Lower = more temporally stable. Caveat: blurrier results score lower.
    tlpips_lq   tLPIPS with the bicubic-upscaled LR clip as the reference for "natural" frame-to-frame change:
                mean_t | LPIPS(SR_t, SR_{t-1}) - LPIPS(Bic_t, Bic_{t-1}) |. Lower = flicker closer to the input's.
    ewarp       E*_warp as reported by STAR / SeedVR2: masked squared warping error of grey values in [0, 1], x1e3
                (Lai et al.). Same definition, but the flow here is Farneback on the LR frames (the papers use a
                learned flow network), so absolute numbers are NOT comparable with the papers -- only between
                the methods of this report. Lower = better.
    niqe, ilniqe, clipiqa, musiq, brisque   single-image no-reference scores from pyiqa (pip install pyiqa), computed
                on every `stride`-th frame. niqe / ilniqe / brisque: lower is better; clipiqa / musiq: higher is
                better. ("LNIQE" in the STAR table is IL-NIQE = pyiqa's `ilniqe`; it is slow, hence the stride.)
    dover       video-level quality (aesthetic + technical fused score, higher is better), OPTIONAL: only if the
                installed pyiqa provides a 'dover' model that accepts a video tensor; otherwise use eval_dover.py,
                which calls the official DOVER repository on the written result videos.

These perceptual scores reward sharp / "crisp" textures and were designed for natural images: a generative model
can score well while hallucinating. They complement, never replace, the fidelity indicators (lr_psnr).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch

from metrics import PerceptualMetrics, psnr  # Part 1

LOWER_BETTER = {"niqe": True, "ilniqe": True, "brisque": True, "musiq": False, "clipiqa": False, "dover": False}
VIDEO_METRICS = {"dover"}


class IQAMetrics:
    """Optional wrappers of pyiqa no-reference metrics; a metric that cannot be created (package missing, weights
    cannot be downloaded) is skipped with a message."""

    def __init__(self, names: Sequence[str], device):
        self.device, self.metrics = device, OrderedDict()
        self.video = set(n for n in names if n in VIDEO_METRICS)
        for n in names:
            try:
                import pyiqa  # pip install pyiqa
                self.metrics[n] = pyiqa.create_metric(n, device=device)
            except Exception as e:
                print(f"[noref] metric '{n}' disabled ({type(e).__name__}: {e})")

    @torch.no_grad()
    def score(self, frames: List[np.ndarray]) -> Dict[str, float]:
        res = {}
        for n, m in [(n, m) for n, m in self.metrics.items() if n not in VIDEO_METRICS]:
            vals = []
            for f in frames:
                x = torch.from_numpy(f).permute(2, 0, 1)[None].float().div(255.0).to(self.device)
                vals.append(float(m(x).mean()))
            res[n] = float(np.mean(vals))
        return res

    @torch.no_grad()
    def score_video(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """Video-level metrics (DOVER): input (1, T, 3, H, W) in [0, 1]. Best effort -- the API of the installed
        pyiqa version decides; on failure the metric is disabled with a message."""
        res = {}
        for n in [n for n in self.video if n in self.metrics]:
            try:
                x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].float().div(255.0).to(self.device)
                res[n] = float(self.metrics[n](x).mean())
            except Exception as e:
                print(f"[noref] video metric '{n}' failed ({type(e).__name__}: {e}); disabled. Use eval_dover.py.")
                self.video.discard(n)
                self.metrics.pop(n, None)
        return res


class NoRefEvaluator:
    """Per clip: estimate the LR optical flow once, then score any number of SR results."""

    def __init__(self, lr_frames: List[np.ndarray], device, perceptual: PerceptualMetrics,
                 iqa: Optional[IQAMetrics] = None, iqa_stride: int = 5, scale: int = 4):
        self.lr, self.scale, self.perc, self.iqa, self.iqa_stride = lr_frames, scale, perceptual, iqa, iqa_stride
        T = len(lr_frames)
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in lr_frames]
        self.flows, self.valid = [], []  # for t = 1..T-1: flow t -> t-1 and a validity mask (LR resolution)
        for t in range(1, T):
            fwd = cv2.calcOpticalFlowFarneback(gray[t], gray[t - 1], None, 0.5, 4, 21, 3, 5, 1.1, 0)
            bwd = cv2.calcOpticalFlowFarneback(gray[t - 1], gray[t], None, 0.5, 4, 21, 3, 5, 1.1, 0)
            self.flows.append(fwd)
            self.valid.append(self._consistency_mask(fwd, bwd))
        self.ref_temporal = None
        if perceptual.available and T > 1:
            bic = [cv2.resize(f, (f.shape[1] * scale, f.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
                   for f in lr_frames]
            self.ref_temporal = [perceptual.distance(bic[t], bic[t - 1]) for t in range(1, T)]

    @staticmethod
    def _grid(h, w):
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return xs, ys

    def _consistency_mask(self, fwd, bwd):
        """Forward-backward check (Sundaram et al.): valid where fwd(p) + bwd(p + fwd(p)) is close to 0."""
        h, w = fwd.shape[:2]
        xs, ys = self._grid(h, w)
        mx, my = xs + fwd[..., 0], ys + fwd[..., 1]
        bwd_w = cv2.remap(bwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = ((fwd + bwd_w) ** 2).sum(-1)
        mag = (fwd ** 2).sum(-1) + (bwd_w ** 2).sum(-1)
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        return (diff < 0.01 * mag + 0.5) & inside

    def evaluate(self, sr: List[np.ndarray]) -> Dict[str, float]:
        assert len(sr) == len(self.lr), "SR / LR frame count mismatch"
        T, s = len(sr), self.scale
        h, w = self.lr[0].shape[:2]
        H, W = sr[0].shape[:2]
        res: Dict[str, float] = {}

        # consistency with the observed LR frames
        res["lr_psnr"] = float(np.mean([psnr(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), l)
                                        for f, l in zip(sr, self.lr)]))

        # temporal warping error
        if T > 1:
            xs, ys = self._grid(H, W)
            errs, sq_errs = [], []
            for t in range(1, T):
                flow = cv2.resize(self.flows[t - 1], (W, H), interpolation=cv2.INTER_LINEAR) * s
                warped = cv2.remap(sr[t - 1], xs + flow[..., 0], ys + flow[..., 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                valid = cv2.resize(self.valid[t - 1].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                if valid.any():
                    err = np.abs(sr[t].astype(np.float32) - warped.astype(np.float32)).mean(-1)
                    errs.append(float(err[valid].mean()))
                    d = (sr[t].astype(np.float32) - warped.astype(np.float32)) / 255.0
                    sq_errs.append(float((d ** 2).mean(-1)[valid].mean()))
            if errs:
                res["warp_err"] = float(np.mean(errs))
                res["ewarp"] = 1000.0 * float(np.mean(sq_errs))

        # tLPIPS against the bicubic-upscaled input
        if self.ref_temporal is not None:
            tmp = [self.perc.distance(sr[t], sr[t - 1]) for t in range(1, T)]
            res["tlpips_lq"] = float(np.mean(np.abs(np.array(tmp) - np.array(self.ref_temporal))))

        # single-image no-reference scores (optional)
        if self.iqa is not None and self.iqa.metrics:
            res.update(self.iqa.score(sr[::self.iqa_stride]))
            res.update(self.iqa.score_video(sr))
        return res
