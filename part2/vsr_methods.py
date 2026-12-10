"""
vsr_methods.py -- the Part 2 methods as callables  list of LR uint8 RGB frames -> list of SR uint8 RGB frames,
i.e. the same interface as the Part 1 methods, so the shared experiment loop (run_part1.run_experiment) can
treat all of them identically.

    edvr_reds      EDVR-L trained on REDS (5-frame window)             official checkpoint, inference only
    edvr_vimeo     EDVR-L trained on Vimeo-90K (7-frame window)        official checkpoint, inference only
    tecogan        TecoGAN generator (recurrent, perceptual GAN model) official checkpoint, inference only
    edvr_reds_ft   edvr_reds fine-tuned with train_edvr.py             opt-in
    tecogan_ft     tecogan fine-tuned with train_tecogan.py            opt-in
plus every Part 1 method (bicubic, lanczos, edsr, edsr_ft, bicubic_tavg, bicubic_tavg_usm), built by Part 1's
`build_methods`, so one table can show the whole accuracy-vs-perception comparison.
"""
from collections import OrderedDict
from typing import List

import numpy as np
import torch

import config
from ckpt_utils import find_checkpoint
from edvr import default_edvr_ckpt, edvr_infer_frame, load_edvr
from methods import ALL_METHODS as PART1_METHODS, Upscaler  # Part 1
from methods import build_methods as build_part1_methods
from tecogan import default_tecogan_ckpt, load_tecogan, tecogan_infer_sequence

Frames = List[np.ndarray]  # list of uint8 RGB (H, W, 3)
PART2_METHODS = ["edvr_reds", "edvr_vimeo", "tecogan", "edvr_vimeo_ft", "tecogan_ft"]
ALL_METHODS = PART1_METHODS + PART2_METHODS
DEFAULT_METHODS = ["edvr_reds", "edvr_vimeo", "tecogan"]  # Part 1 reference + the Part 2 models


def to_tensor_clip(frames: Frames) -> torch.Tensor:
    """list of uint8 (H, W, 3) -> float tensor (T, 3, H, W) in [0, 1] (kept on the CPU, windows move to the GPU)."""
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255.0)


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) float [0, 1] -> uint8 (H, W, 3)."""
    return (img.permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()


# ==========================================================================
# EDVR: sliding window, one forward pass per output frame
# ==========================================================================
class EDVRUpscaler(Upscaler):
    """
    For frame t the model sees the window t-N ... t+N (N = 2 for the 5-frame REDS model, 3 for the 7-frame Vimeo
    model) and outputs the SR of frame t. Near the clip start / end the missing frames are filled by mirroring
    (`padding`, see edvr.generate_frame_indices). `tile` > 0 processes tile x tile LR blocks to save GPU memory.
    """

    def __init__(self, name, ckpt_path, device, padding="reflection_circle", tile=0):
        self.name, self.device, self.padding, self.tile = name, device, padding, tile
        self.model, self.cfg = load_edvr(ckpt_path, device)
        print(f"[EDVR] {name}: {ckpt_path.name if hasattr(ckpt_path, 'name') else ckpt_path} -> {self.cfg}")
        with torch.no_grad():  # warm-up so that cuDNN set-up does not pollute the runtime measurement
            self.model(torch.zeros(1, self.model.num_frame, 3, 32, 32, device=device))

    def __call__(self, lr_frames: Frames) -> Frames:
        frames = to_tensor_clip(lr_frames)
        return [to_uint8(edvr_infer_frame(self.model, frames, t, self.device, self.padding, self.tile))
                for t in range(len(lr_frames))]


# ==========================================================================
# TecoGAN: recurrent, one forward pass per frame in temporal order
# ==========================================================================
class TecoGANUpscaler(Upscaler):
    """Runs the recurrence over the whole clip: every output frame is computed from the previous output."""

    def __init__(self, name, ckpt_path, device, degradation=None, flow_input_order="curr_prev"):
        self.name, self.device = name, device
        self.model, self.cfg = load_tecogan(ckpt_path, device, degradation, flow_input_order)
        print(f"[TecoGAN] {name}: {ckpt_path.name if hasattr(ckpt_path, 'name') else ckpt_path} -> {self.cfg}")
        with torch.no_grad():
            self.model(torch.zeros(1, 3, 32, 32, device=device), torch.zeros(1, 3, 32, 32, device=device),
                       torch.zeros(1, 3, 32 * self.model.scale, 32 * self.model.scale, device=device))

    def __call__(self, lr_frames: Frames) -> Frames:
        outs = tecogan_infer_sequence(self.model, to_tensor_clip(lr_frames), self.device)
        return [to_uint8(o) for o in outs]


# ==========================================================================
# Factory used by run_part2.py
# ==========================================================================
def build_methods(names, device, args) -> "OrderedDict[str, Upscaler]":
    """Build the requested methods (Part 1 and Part 2 names mixed) in the requested order."""
    part1 = build_part1_methods([n for n in names if n in PART1_METHODS], device, args)

    methods = OrderedDict()
    for n in names:
        if n in part1:
            methods[n] = part1[n]
        elif n == "edvr_reds":
            methods[n] = EDVRUpscaler(n, args.edvr_reds_ckpt or default_edvr_ckpt("reds"), device, args.edvr_padding, args.tile)
        elif n == "edvr_vimeo":
            methods[n] = EDVRUpscaler(n, args.edvr_vimeo_ckpt or default_edvr_ckpt("vimeo"), device, args.edvr_padding, args.tile)
        elif n == "edvr_vimeo_ft":
            ckpt = args.edvr_ft_ckpt or find_checkpoint(config.EDVR_FINETUNED_DIR)
            methods[n] = EDVRUpscaler(n, ckpt, device, args.edvr_padding, args.tile)
        elif n == "tecogan":
            methods[n] = TecoGANUpscaler(n, args.tecogan_ckpt or default_tecogan_ckpt(), device,
                                         args.tecogan_degradation, args.tecogan_flow_order)
        elif n == "tecogan_ft":
            ckpt = args.tecogan_ft_ckpt or find_checkpoint(config.TECOGAN_FINETUNED_DIR)
            methods[n] = TecoGANUpscaler(n, ckpt, device, args.tecogan_degradation, args.tecogan_flow_order)
        else:
            raise ValueError(f"Unknown method '{n}'. Choose from {ALL_METHODS}")
    return methods