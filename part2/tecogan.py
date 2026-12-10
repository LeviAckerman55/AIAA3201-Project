"""
tecogan.py -- the TecoGAN generator (Chu et al., TOG 2020), i.e. the frame-recurrent network "FRNet" of FRVSR.

Only the generator is needed for inference: the spatio-temporal discriminator and the perceptual / warping
losses exist only during training. The architecture follows the PyTorch port of TecoGAN (skycrapers/TecoGAN-PyTorch).

How the generator works (one LR frame at a time, in order; the output of frame t-1 is fed back in)
    1. FNet  : estimates the optical flow between the current LR frame and the previous LR frame
    2. the flow is up-sampled x4 (and its magnitude multiplied by 4) and used to WARP the previous HR output
       onto the current frame (backward warping with bilinear sampling)
    3. space-to-depth turns the warped HR frame (4H x 4W x 3) into an LR-sized tensor (H x W x 48)
    4. SRNet : [current LR frame, warped previous HR frame as 48 channels] -> 10 residual blocks -> two
       transposed-conv x2 up-sampling steps -> RGB residual, added to the (bi)linearly up-sampled LR frame.
Because every output is built from the previous output, detail accumulates over time and the result is far less
flickery than frame-wise SR -- but errors can also be propagated and hallucinated textures persist.
For the very first frame the "previous" frame and HR output are all zeros.

Checkpoint note: the OFFICIAL TecoGAN weights are a TensorFlow checkpoint (.data/.index/.meta). Convert them once with
convert_tecogan_tf.py, which writes a PyTorch file using this module's parameter names. `load_tecogan` matches names
first; if they differ (another port of the model) but the sequence of tensor shapes is identical, by position.
"""
import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from ckpt_utils import CKPT_EXTS, find_checkpoint, read_state_dict


# ==========================================================================
# Helpers
# ==========================================================================
def space_to_depth(x: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """(n, c, s*h, s*w) -> (n, s*s*c, h, w); same channel order as tf.space_to_depth."""
    n, c, in_h, in_w = x.size()
    out_h, out_w = in_h // scale, in_w // scale
    x = x.reshape(n, c, out_h, scale, out_w, scale).permute(0, 3, 5, 1, 2, 4)
    return x.reshape(n, scale * scale * c, out_h, out_w)


def backward_warp(x: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear", padding_mode: str = "border"):
    """Sample x at (pixel position + flow). x: (n, c, h, w); flow: (n, 2, h, w) in pixels, channel 0 = dx, 1 = dy."""
    n, c, h, w = x.size()
    iu = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(n, -1, h, -1)
    iv = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(n, -1, -1, w)
    grid = torch.cat([iu, iv], 1)
    flow = torch.cat([flow[:, 0:1] / ((w - 1.0) / 2.0), flow[:, 1:2] / ((h - 1.0) / 2.0)], dim=1)  # pixels -> [-1, 1]
    return F.grid_sample(x, (grid + flow).permute(0, 2, 3, 1), mode=mode, padding_mode=padding_mode, align_corners=True)


def get_upsample_func(scale: int, degradation: str):
    """'BI' (bicubic-downsampled LR): bilinear; 'BD' (blur-downsampled LR): bicubic. Used for LR frame and LR flow."""
    mode = "bilinear" if degradation.upper() == "BI" else "bicubic"
    return lambda t: F.interpolate(t, scale_factor=scale, mode=mode, align_corners=False)


# ==========================================================================
# Networks
# ==========================================================================
class FNet(nn.Module):
    """Small encoder-decoder (U-Net without skips) predicting the LR optical flow between two frames."""

    def __init__(self, in_nc: int = 3, nf: int = 32, flow_input_order: str = "curr_prev"):
        super().__init__()
        self.flow_input_order = flow_input_order  # which frame comes first in the 6-channel input
        lrelu = lambda: nn.LeakyReLU(0.2, inplace=True)  # noqa: E731
        conv = lambda i, o: nn.Conv2d(i, o, 3, 1, 1, bias=True)  # noqa: E731
        up = lambda: nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)  # noqa: E731
        self.encoder1 = nn.Sequential(conv(2 * in_nc, nf), lrelu(), conv(nf, nf), lrelu(), nn.MaxPool2d(2))
        self.encoder2 = nn.Sequential(conv(nf, 2 * nf), lrelu(), conv(2 * nf, 2 * nf), lrelu(), nn.MaxPool2d(2))
        self.encoder3 = nn.Sequential(conv(2 * nf, 4 * nf), lrelu(), conv(4 * nf, 4 * nf), lrelu(), nn.MaxPool2d(2))
        self.decoder1 = nn.Sequential(conv(4 * nf, 8 * nf), lrelu(), conv(8 * nf, 8 * nf), lrelu(), up())
        self.decoder2 = nn.Sequential(conv(8 * nf, 4 * nf), lrelu(), conv(4 * nf, 4 * nf), lrelu(), up())
        self.decoder3 = nn.Sequential(conv(4 * nf, 2 * nf), lrelu(), conv(2 * nf, 2 * nf), lrelu(), up())
        self.flow = nn.Sequential(conv(2 * nf, nf), lrelu(), conv(nf, 2))

    def forward(self, lr_curr, lr_prev):
        """H and W must be multiples of 8 (three 2x poolings). Returns the flow in LR pixels, shape (n, 2, h, w)."""
        pair = [lr_curr, lr_prev] if self.flow_input_order == "curr_prev" else [lr_prev, lr_curr]
        out = self.encoder1(torch.cat(pair, dim=1))
        out = self.encoder3(self.encoder2(out))
        out = self.decoder3(self.decoder2(self.decoder1(out)))
        return torch.tanh(self.flow(out)) * 24.0  # |flow| < 24 LR pixels


class ResidualBlock(nn.Module):
    def __init__(self, nf: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x), inplace=True))


class SRNet(nn.Module):
    """Super-resolves the current LR frame given the (space-to-depth) warped previous HR output."""

    def __init__(self, in_nc, out_nc, nf, nb, upsample_func, scale):
        super().__init__()
        self.conv_in = nn.Sequential(nn.Conv2d((1 + scale ** 2) * in_nc, nf, 3, 1, 1, bias=True), nn.ReLU(inplace=True))
        self.resblocks = nn.Sequential(*[ResidualBlock(nf) for _ in range(nb)])
        self.conv_up = nn.Sequential(
            nn.ConvTranspose2d(nf, nf, 3, 2, 1, output_padding=1, bias=True), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(nf, nf, 3, 2, 1, output_padding=1, bias=True), nn.ReLU(inplace=True))
        self.conv_out = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)
        self.upsample_func = upsample_func

    def forward(self, lr_curr, hr_prev_tran):
        out = self.conv_in(torch.cat([lr_curr, hr_prev_tran], dim=1))
        out = self.conv_out(self.conv_up(self.resblocks(out)))
        return out + self.upsample_func(lr_curr)  # the network only predicts the residual to the interpolated frame


class FRNet(nn.Module):
    """Frame-recurrent generator = FNet + SRNet. forward() produces ONE frame; see `tecogan_infer_sequence`."""

    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=10, scale=4, degradation="BI", flow_input_order="curr_prev",
                 fnet_nf=32):
        super().__init__()
        self.scale = scale
        self.upsample_func = get_upsample_func(scale, degradation)
        self.fnet = FNet(in_nc, fnet_nf, flow_input_order)
        self.srnet = SRNet(in_nc, out_nc, nf, nb, self.upsample_func, scale)

    def forward(self, lr_curr, lr_prev, hr_prev):
        lr_flow = self.fnet(lr_curr, lr_prev)                        # flow current -> previous, in LR pixels
        hr_flow = self.scale * self.upsample_func(lr_flow)           # to HR resolution (and HR pixel units)
        hr_prev_warp = backward_warp(hr_prev, hr_flow)               # previous HR output aligned to the current frame
        return self.srnet(lr_curr, space_to_depth(hr_prev_warp, self.scale))

    def forward_sequence(self, lr_seq: torch.Tensor) -> torch.Tensor:
        """lr_seq: (n, t, 3, h, w) -> (n, t, 3, 4h, 4w), differentiable (used by train_tecogan.py)."""
        n, t, c, h, w = lr_seq.shape
        lr_prev = torch.zeros_like(lr_seq[:, 0])
        hr_prev = lr_seq.new_zeros(n, c, h * self.scale, w * self.scale)
        outs = []
        for i in range(t):
            hr_prev = self(lr_seq[:, i], lr_prev, hr_prev)
            lr_prev = lr_seq[:, i]
            outs.append(hr_prev)
        return torch.stack(outs, dim=1)


# ==========================================================================
# Loading
# ==========================================================================
def infer_tecogan_config(state: Dict[str, torch.Tensor]) -> dict:
    """Read nf / nb / scale from the weights when the parameter names are the expected ones, else use the defaults."""
    cfg = dict(in_nc=3, out_nc=3, nf=64, nb=10, scale=4, fnet_nf=32)
    if "srnet.conv_in.0.weight" in state:
        nf, cin = state["srnet.conv_in.0.weight"].shape[:2]
        cfg.update(nf=int(nf), scale=int(round(math.sqrt(cin / cfg["in_nc"] - 1))))
        cfg["nb"] = len({k.split(".")[2] for k in state if k.startswith("srnet.resblocks.")})
    if "fnet.encoder1.0.weight" in state:
        cfg["fnet_nf"] = int(state["fnet.encoder1.0.weight"].shape[0])
    return cfg


def _load_by_position(model: nn.Module, state: Dict[str, torch.Tensor]) -> bool:
    """Match tensors by order when the names differ; only done if every single shape agrees."""
    mine, theirs = list(model.state_dict().items()), list(state.items())
    if len(mine) != len(theirs) or any(a.shape != b.shape for (_, a), (_, b) in zip(mine, theirs)):
        return False
    model.load_state_dict({m: t for (m, _), (_, t) in zip(mine, theirs)})
    return True


def load_tecogan(ckpt_path, device, degradation: str = None, flow_input_order: str = "curr_prev"):
    """Build the FRNet that matches the checkpoint and load its weights. Returns (model in eval mode, config)."""
    degradation = degradation or config.TECOGAN_DEGRADATION
    state = read_state_dict(ckpt_path)
    cfg = infer_tecogan_config(state)
    model = FRNet(degradation=degradation, flow_input_order=flow_input_order, **cfg)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        if _load_by_position(model, state):
            print(f"[TecoGAN] parameter names differ from this code's but all {len(state)} tensor shapes match in "
                  f"order -> loaded by position")
        else:
            raise RuntimeError(
                f"TecoGAN: checkpoint {ckpt_path} does not match the FRNet defined in tecogan.py.\n"
                f"  missing keys    ({len(result.missing_keys)}): {result.missing_keys[:6]}\n"
                f"  unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:6]}\n"
                f"Run `python inspect_ckpt.py {ckpt_path}` and compare the names / shapes with FRNet.")
    cfg.update(degradation=degradation)
    return model.to(device).eval(), cfg


def default_tecogan_ckpt():
    """
    A PyTorch TecoGAN checkpoint: first a *.pth in checkpoints/TecoGAN, then the output of convert_tecogan_tf.py in
    checkpoints/TecoGAN_converted. The official release is a TensorFlow checkpoint (.data/.index/.meta) and has to be
    converted once.
    """
    for folder in (config.TECOGAN_CKPT_DIR, config.TECOGAN_CONVERTED_DIR):
        if folder.exists() and any(p.is_file() and p.name.endswith(CKPT_EXTS) for p in folder.iterdir()):
            return find_checkpoint(folder)
    raise FileNotFoundError(
        f"No PyTorch TecoGAN checkpoint found in {config.TECOGAN_CKPT_DIR} or {config.TECOGAN_CONVERTED_DIR}.\n"
        f"The official TecoGAN release is a TensorFlow checkpoint; convert it once with\n"
        f"    pip install tensorflow-cpu     # only needed for the conversion\n"
        f"    python convert_tecogan_tf.py\n"
        f"(or pass a converted file with --tecogan-ckpt).")


# ==========================================================================
# Recurrent inference
# ==========================================================================
@torch.no_grad()
def tecogan_infer_sequence(model: FRNet, frames: torch.Tensor, device) -> List[torch.Tensor]:
    """
    frames: (T, 3, H, W) float [0, 1] (CPU or GPU). Runs the recurrence over the whole clip in temporal order and
    returns T tensors (3, 4H, 4W) on the CPU, clamped to [0, 1]. H and W are reflection-padded to multiples of 8
    (needed by FNet) and the padding is cropped from the outputs.
    """
    t, c, h, w = frames.shape
    ph, pw = (-h) % 8, (-w) % 8
    s = model.scale
    lr_prev = torch.zeros(1, c, h + ph, w + pw, device=device)
    hr_prev = torch.zeros(1, c, (h + ph) * s, (w + pw) * s, device=device)
    outs = []
    for i in range(t):
        lr = frames[i:i + 1].to(device)
        if ph or pw:
            lr = F.pad(lr, (0, pw, 0, ph), mode="reflect")
        hr_prev = model(lr, lr_prev, hr_prev)  # fed back un-clamped, like in training
        lr_prev = lr
        outs.append(hr_prev[0, :, :h * s, :w * s].clamp(0, 1).cpu())
    return outs