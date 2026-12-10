"""
hybrid.py -- the Part 3 methods: fidelity model, generative model, TTA uncertainty and the uncertainty-aware hybrid.

                    +-----------------------+
   LR clip  ------> | BasicVSR++ (fidelity) | ---> F  (faithful, smoother)
      |             +-----------------------+
      |   K augmented copies (flips / time reversal), outputs mapped back
      +-----------> BasicVSR++ x K  -------------> u = pixel-wise std over the K outputs   (TTA uncertainty)
      |             +-----------------------+
      +-----------> | RealBasicVSR (gener.) | ---> G  (sharp, realistic, partly hallucinated)
                    +-----------------------+
                         m = mask(u)   ->   hybrid = (1 - m) * F + m * G

TTA uncertainty: if the fidelity model really "knows" a region (text, edges, faces ...), its prediction does not
depend on whether the input was flipped / played backwards; where it is guessing (grass, water, foliage) the K
predictions disagree. The per-pixel standard deviation across the K de-augmented outputs is therefore a cheap
epistemic-uncertainty estimate that needs no extra training.

Methods (names used by run_part3.py)
    bicubic          Part 1 reference
    basicvsr_pp      fidelity model alone
    edvr_reds        second fidelity model (Part 2's EDVR-L, REDS, 5 frames) alone
    realbasicvsr     generative model alone
    hybrid           (1-m) F + m G with the TTA mask                        <- the proposed pipeline
    hybrid_detail    F + m (HF(G) - HF(F)): transplant only high-frequency detail
    hybrid_edvr      same as `hybrid`, but EDVR-REDS is the fidelity model (its own TTA uncertainty)
    blend50          0.5 F + 0.5 G, no uncertainty                          (ablation: is the mask useful?)
    hybrid_inv       (1-m) G + m F: mask inverted                           (ablation: is the mask *informative*?)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

import fusion
from basicvsr_pp import default_basicvsr_pp_ckpt, load_basicvsr_pp
from methods import Upscaler  # Part 1
from edvr import default_edvr_ckpt, edvr_infer_frame, load_edvr  # Part 2
from realbasicvsr import default_realbasicvsr_ckpt, load_realbasicvsr

Frames = List[np.ndarray]  # list of uint8 RGB (H, W, 3)

# method name -> which intermediate results it needs
# 'fid'/'unc' = BasicVSR++ plain / with TTA uncertainty, 'efid'/'eunc' = the same for EDVR-REDS, 'gen' = RealBasicVSR
METHOD_NEEDS = {
    "basicvsr_pp": ("fid",),
    "edvr_reds": ("efid",),
    "realbasicvsr": ("gen",),
    "hybrid": ("fid", "gen", "unc"),
    "hybrid_detail": ("fid", "gen", "unc"),
    "hybrid_inv": ("fid", "gen", "unc"),
    "hybrid_edvr": ("efid", "gen", "eunc"),
    "blend50": ("fid", "gen"),
}
PART3_METHODS = list(METHOD_NEEDS)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """(3, H, W) float [0, 1] -> uint8 (H, W, 3)."""
    return (x.clamp(0, 1).permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()


def to_input(frames: Frames, device) -> torch.Tensor:
    """list of uint8 (h, w, 3) -> (1, T, 3, h, w) float [0, 1] on `device`."""
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255.0)
    return x.unsqueeze(0).to(device)


# ==========================================================================
# Test-time augmentations (all exactly invertible on the output)
# ==========================================================================
# tensors are (N, T, C, H, W): time = dim 1, height = -2, width = -1
AUGMENTATIONS = {
    "id": (lambda x: x, lambda x: x),
    "hflip": (lambda x: x.flip(-1), lambda x: x.flip(-1)),
    "vflip": (lambda x: x.flip(-2), lambda x: x.flip(-2)),
    "hvflip": (lambda x: x.flip(-1).flip(-2), lambda x: x.flip(-1).flip(-2)),
    "transpose": (lambda x: x.transpose(-1, -2), lambda x: x.transpose(-1, -2)),
    "rot90": (lambda x: torch.rot90(x, 1, (-2, -1)), lambda x: torch.rot90(x, -1, (-2, -1))),
    "rev": (lambda x: x.flip(1), lambda x: x.flip(1)),  # play the clip backwards
}
DEFAULT_TTA = ["id", "hflip", "vflip", "rev"]


# ==========================================================================
# Chunked inference helper (shared by both models)
# ==========================================================================
@dataclass
class FidelityResult:
    frames: Frames                         # BasicVSR++ output (identity augmentation), uint8
    unc: Optional[np.ndarray] = None       # (T, H, W) float16, TTA std in grey levels (0..255), None if K == 1
    tta_mean: Optional[Frames] = None      # mean of the K de-augmented outputs, uint8
    t_plain: float = 0.0                   # seconds spent on the identity pass (= cost of BasicVSR++ alone)
    t_extra: float = 0.0                   # seconds spent on the K-1 additional passes (cost of the uncertainty)


class BasicVSRPPUpscaler(Upscaler):
    """BasicVSR++ on whole clips, in overlapping windows of `chunk` frames (+ `overlap` context frames each side)."""

    def __init__(self, ckpt_path, device, chunk: int = 40, overlap: int = 4):
        self.name, self.device, self.chunk, self.overlap = "basicvsr_pp", device, chunk, overlap
        self.model = load_basicvsr_pp(ckpt_path, device)
        print(f"[BasicVSR++] {getattr(ckpt_path, 'name', ckpt_path)}  chunk={chunk} overlap={overlap}")
        with torch.no_grad():  # warm-up: cuDNN set-up must not pollute the runtime measurement
            self.model(torch.zeros(1, 3, 3, 64, 64, device=device))

    @torch.no_grad()
    def run(self, lr_frames: Frames, augs: Sequence[str] = ("id",), want_mean: bool = False) -> FidelityResult:
        """Identity pass + TTA passes. Statistics are accumulated on the GPU window by window (Welford), so only
        K outputs of ONE window are alive at a time."""
        assert augs and augs[0] == "id", "the first augmentation must be 'id'"
        T, K = len(lr_frames), len(augs)
        frames: Frames = []
        unc_parts: List[np.ndarray] = []
        mean_frames: Frames = []
        t_plain = t_extra = 0.0

        for w0, w1, a, b in fusion.iter_chunks(T, self.chunk, self.overlap):
            x = to_input(lr_frames[w0:w1], self.device)
            core = slice(a - w0, b - w0)
            mean = m2 = None
            for k, name in enumerate(augs, start=1):
                fwd, inv = AUGMENTATIONS[name]
                _sync(self.device)
                t0 = time.perf_counter()
                y = inv(self.model(fwd(x))).clamp_(0, 1)[0]  # (Tw, 3, H, W)
                _sync(self.device)
                dt = time.perf_counter() - t0
                if name == "id":
                    t_plain += dt
                    frames += [to_uint8(f) for f in y[core]]
                else:
                    t_extra += dt
                if K > 1 or want_mean:
                    t0 = time.perf_counter()
                    if mean is None:
                        mean, m2 = y.clone(), torch.zeros_like(y)
                    else:
                        d = y - mean
                        mean += d / k
                        m2 += d * (y - mean)
                    _sync(self.device)
                    t_extra += time.perf_counter() - t0
                del y
            if K > 1:
                std = (m2 / (K - 1)).sqrt().mean(dim=1) * 255.0       # channel-mean std, grey levels
                unc_parts.append(std[core].half().cpu().numpy())
            if want_mean:
                mean_frames += [to_uint8(f) for f in mean[core]]
            del x, mean, m2
        unc = np.concatenate(unc_parts, 0) if unc_parts else None
        return FidelityResult(frames, unc, mean_frames if want_mean else None, t_plain, t_extra)

    def __call__(self, lr_frames: Frames) -> Frames:
        return self.run(lr_frames).frames


class RealBasicVSRUpscaler(Upscaler):
    """RealBasicVSR on whole clips, in overlapping windows (like BasicVSRPPUpscaler)."""

    def __init__(self, ckpt_path, device, chunk: int = 40, overlap: int = 4, prefer_ema: bool = False):
        self.name, self.device, self.chunk, self.overlap = "realbasicvsr", device, chunk, overlap
        self.model = load_realbasicvsr(ckpt_path, device, prefer_ema)
        print(f"[RealBasicVSR] {getattr(ckpt_path, 'name', ckpt_path)}  chunk={chunk} overlap={overlap}")
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 3, 64, 64, device=device))

    @torch.no_grad()
    def __call__(self, lr_frames: Frames) -> Frames:
        out: Frames = []
        for w0, w1, a, b in fusion.iter_chunks(len(lr_frames), self.chunk, self.overlap):
            y = self.model(to_input(lr_frames[w0:w1], self.device)).clamp_(0, 1)[0]
            out += [to_uint8(f) for f in y[a - w0:b - w0]]
            del y
        return out


class EDVRFidelity(Upscaler):
    """
    Part 2's EDVR-L (REDS) as a second fidelity model, with the same `run(lr, augs)` interface as BasicVSRPPUpscaler.
    EDVR is a sliding-window model (one forward pass per output frame), so TTA is done frame by frame: for every
    augmentation the LR clip is augmented once (cheap, on the CPU), the SR of the corresponding frame is computed and
    mapped back. Time reversal only changes which augmented frame is used (index T-1-t) and the window order.
    """

    def __init__(self, ckpt_path, device, padding="reflection_circle", tile=0):
        self.name, self.device, self.padding, self.tile = "edvr_reds", device, padding, tile
        self.model, self.cfg = load_edvr(ckpt_path, device)
        print(f"[EDVR] {getattr(ckpt_path, 'name', ckpt_path)} -> {self.cfg}")
        with torch.no_grad():
            self.model(torch.zeros(1, self.model.num_frame, 3, 32, 32, device=device))

    @torch.no_grad()
    def run(self, lr_frames: Frames, augs: Sequence[str] = ("id",), want_mean: bool = False) -> FidelityResult:
        assert augs and augs[0] == "id", "the first augmentation must be 'id'"
        T, K = len(lr_frames), len(augs)
        clip = torch.from_numpy(np.stack(lr_frames)).permute(0, 3, 1, 2).float().div_(255.0)  # (T, 3, h, w) CPU
        aug_clips = [AUGMENTATIONS[a][0](clip.unsqueeze(0))[0] for a in augs]
        frames: Frames = []
        mean_frames: Frames = []
        unc = None
        t_plain = t_extra = 0.0
        for t in range(T):
            mean = m2 = None
            for k, (name, xa) in enumerate(zip(augs, aug_clips), start=1):
                ta = T - 1 - t if name == "rev" else t
                _sync(self.device)
                t0 = time.perf_counter()
                y = edvr_infer_frame(self.model, xa, ta, self.device, self.padding, self.tile)
                y = AUGMENTATIONS[name][1](y[None, None])[0, 0].clamp(0, 1)  # undo the spatial part (rev: no-op)
                _sync(self.device)
                dt = time.perf_counter() - t0
                if name == "id":
                    t_plain += dt
                    frames.append(to_uint8(y))
                else:
                    t_extra += dt
                if K > 1 or want_mean:
                    if mean is None:
                        mean, m2 = y.clone(), torch.zeros_like(y)
                    else:
                        d = y - mean
                        mean += d / k
                        m2 += d * (y - mean)
            if K > 1:
                if unc is None:
                    unc = np.empty((T,) + tuple(mean.shape[1:]), np.float16)
                unc[t] = ((m2 / (K - 1)).sqrt().mean(0) * 255.0).half().cpu().numpy()
            if want_mean:
                mean_frames.append(to_uint8(mean))
        return FidelityResult(frames, unc, mean_frames if want_mean else None, t_plain, t_extra)

    def __call__(self, lr_frames: Frames) -> Frames:
        return self.run(lr_frames).frames


# ==========================================================================
# The hybrid pipeline
# ==========================================================================
@dataclass
class FidBranch:
    """Results of one fidelity model on one clip."""
    plain: Optional[Frames] = None             # plain output (identity augmentation)
    fuse: Optional[Frames] = None              # the result used inside the hybrids (plain or TTA mean)
    mask: Optional[np.ndarray] = None          # (T, H, W) in [0, alpha]
    unc: Optional[np.ndarray] = None           # smoothed uncertainty (T, H, W) grey levels
    info: Dict[str, float] = field(default_factory=dict)  # unc_mean, tau_lo, tau_hi, mask_ratio
    t_plain: float = 0.0                       # seconds: the model alone
    t_unc: float = 0.0                         # seconds: extra TTA passes + mask computation


@dataclass
class ClipOutputs:
    """Everything computed once per clip and shared by all methods."""
    bvsr: FidBranch = field(default_factory=FidBranch)   # BasicVSR++
    edvr: FidBranch = field(default_factory=FidBranch)   # EDVR-REDS
    gen: Optional[Frames] = None
    t_gen: float = 0.0


class HybridPipeline:
    def __init__(self, bvsr, edvr, generative, args):
        self.bvsr, self.edvr, self.generative, self.args = bvsr, edvr, generative, args

    def _branch(self, model, lr_frames, with_unc: bool) -> FidBranch:
        a, br = self.args, FidBranch()
        res = model.run(lr_frames, a.tta_augs if with_unc else ["id"],
                        want_mean=(a.fidelity_output == "tta_mean" and with_unc))
        br.plain = res.frames
        br.fuse = res.tta_mean if res.tta_mean is not None else res.frames
        br.t_plain = res.t_plain
        if with_unc:
            t0 = time.perf_counter()
            br.mask, br.unc, br.info = fusion.compute_mask(
                res.unc, a.unc_sigma, a.q_lo, a.q_hi, a.tau_lo, a.tau_hi, a.unc_tsigma, a.alpha)
            br.t_unc = res.t_extra + (time.perf_counter() - t0)
        return br

    def compute(self, lr_frames: Frames, needs: set) -> ClipOutputs:
        """Run only what the requested methods need: a subset of {'fid','unc','efid','eunc','gen'}."""
        out = ClipOutputs()
        if "fid" in needs or "unc" in needs:
            out.bvsr = self._branch(self.bvsr, lr_frames, "unc" in needs)
        if "efid" in needs or "eunc" in needs:
            out.edvr = self._branch(self.edvr, lr_frames, "eunc" in needs)
        if "gen" in needs:
            _sync(self.generative.device)
            t0 = time.perf_counter()
            out.gen = self.generative(lr_frames)
            out.t_gen = time.perf_counter() - t0
        return out

    def branch_for(self, name: str, o: ClipOutputs) -> Optional[FidBranch]:
        """Which fidelity branch (and hence which mask) a hybrid method uses."""
        return o.edvr if name == "hybrid_edvr" else o.bvsr

    def compose(self, name: str, o: ClipOutputs):
        """Return (frames, seconds) for a method name given the shared outputs."""
        if name == "basicvsr_pp":
            return o.bvsr.plain, o.bvsr.t_plain
        if name == "edvr_reds":
            return o.edvr.plain, o.edvr.t_plain
        if name == "realbasicvsr":
            return o.gen, o.t_gen
        br = self.branch_for(name, o)
        t0 = time.perf_counter()
        if name in ("hybrid", "hybrid_edvr"):
            frames = fusion.fuse_blend(br.fuse, o.gen, br.mask)
        elif name == "hybrid_detail":
            frames = fusion.fuse_detail(br.fuse, o.gen, br.mask, self.args.detail_sigma)
        elif name == "hybrid_inv":
            frames = fusion.fuse_blend(br.fuse, o.gen, (self.args.alpha - br.mask.astype(np.float32)).astype(np.float16))
        elif name == "blend50":
            frames = fusion.fuse_blend(br.fuse, o.gen, 0.5)
        else:
            raise ValueError(f"Unknown Part 3 method '{name}'. Choose from {PART3_METHODS}")
        t_fuse = time.perf_counter() - t0
        total = br.t_plain + o.t_gen + t_fuse + (0.0 if name == "blend50" else br.t_unc)
        return frames, total


def build_pipeline(names, device, args) -> HybridPipeline:
    """Load only the networks that the requested methods need."""
    needs = set()
    for n in names:
        needs |= set(METHOD_NEEDS.get(n, ()))
    bvsr = edvr = gen = None
    if needs & {"fid", "unc"}:
        bvsr = BasicVSRPPUpscaler(args.basicvsr_ckpt or default_basicvsr_pp_ckpt(), device, args.chunk, args.overlap)
    if needs & {"efid", "eunc"}:
        edvr = EDVRFidelity(args.edvr_reds_ckpt or default_edvr_ckpt("reds"), device, args.edvr_padding, args.tile)
    if "gen" in needs:
        gen = RealBasicVSRUpscaler(args.realbasicvsr_ckpt or default_realbasicvsr_ckpt(), device, args.chunk,
                                   args.overlap, args.realbasicvsr_ema)
    return HybridPipeline(bvsr, edvr, gen, args)
