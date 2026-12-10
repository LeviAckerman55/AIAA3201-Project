"""
realbasicvsr.py -- RealBasicVSR (Chan et al., CVPR 2022): the GENERATIVE model of Part 3.

Pure-PyTorch re-implementation of the mmediting network `RealBasicVSRNet` (x4). Parameter names equal the official
ones, so `RealBasicVSR_x4.pth` loads with strict key matching.

Architecture:
  * image-cleaning module: 20 residual blocks applied to every LR frame independently, predicting a residual that
    removes noise / compression artefacts BEFORE propagation (this is what makes the model robust to real-world
    degradations; without it propagation would spread the artefacts over the whole clip).
  * BasicVSR backbone: SPyNet flow + two recurrent branches (backward, forward) with 20 residual blocks each;
    features are warped with the optical flow, fused (1x1 conv) and upsampled x4 with two pixel-shuffle stages.
  The network was trained with a GAN + perceptual loss on realistically degraded videos, so it produces sharp,
  clean but partly *hallucinated* textures -- exactly what the uncertainty-aware hybrid tries to restrict.

Input  : (N, T, 3, h, w) RGB in [0, 1]      Output: (N, T, 3, 4h, 4w) (not clamped)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ckpt_utils import find_checkpoint, load_strict  # Part 2
from mm_ckpt import read_generator_state
from vsr_blocks import PixelShufflePack, ResidualBlocksWithInputConv, SPyNet, flow_warp


class BasicVSRNet(nn.Module):
    """BasicVSR: bidirectional recurrent propagation with flow warping (no deformable alignment)."""

    def __init__(self, mid_channels=64, num_blocks=30):
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.forward_resblocks = ResidualBlocksWithInputConv(mid_channels + 3, mid_channels, num_blocks)
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 1, 1, 0, bias=True)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def compute_flow(self, lrs):
        n, t, c, h, w = lrs.size()
        lrs_1 = lrs[:, :-1].reshape(-1, c, h, w)
        lrs_2 = lrs[:, 1:].reshape(-1, c, h, w)
        flows_backward = self.spynet(lrs_1, lrs_2).view(n, t - 1, 2, h, w)
        flows_forward = self.spynet(lrs_2, lrs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def forward(self, lrs):
        n, t, c, h, w = lrs.size()
        if t > 1:
            flows_forward, flows_backward = self.compute_flow(lrs)

        # backward-in-time propagation
        outputs = []
        feat_prop = lrs.new_zeros(n, self.mid_channels, h, w)
        for i in range(t - 1, -1, -1):
            if i < t - 1:
                feat_prop = flow_warp(feat_prop, flows_backward[:, i])
            feat_prop = self.backward_resblocks(torch.cat([lrs[:, i], feat_prop], dim=1))
            outputs.append(feat_prop)
        outputs = outputs[::-1]

        # forward-in-time propagation + reconstruction
        feat_prop = torch.zeros_like(feat_prop)
        for i in range(t):
            lr_curr = lrs[:, i]
            if i > 0:
                feat_prop = flow_warp(feat_prop, flows_forward[:, i - 1])
            feat_prop = self.forward_resblocks(torch.cat([lr_curr, feat_prop], dim=1))
            out = self.lrelu(self.fusion(torch.cat([outputs[i], feat_prop], dim=1)))
            out = self.lrelu(self.upsample1(out))
            out = self.lrelu(self.upsample2(out))
            out = self.lrelu(self.conv_hr(out))
            out = self.conv_last(out) + self.img_upsample(lr_curr)
            outputs[i] = out
        return torch.stack(outputs, dim=1)


class RealBasicVSRNet(nn.Module):
    def __init__(self, mid_channels=64, num_propagation_blocks=20, num_cleaning_blocks=20,
                 dynamic_refine_thres=255, max_cleaning_times=3):
        super().__init__()
        self.dynamic_refine_thres = dynamic_refine_thres / 255.0
        self.max_cleaning_times = max_cleaning_times
        self.image_cleaning = nn.Sequential(
            ResidualBlocksWithInputConv(3, mid_channels, num_cleaning_blocks),
            nn.Conv2d(mid_channels, 3, 3, 1, 1, bias=True),
        )
        self.basicvsr = BasicVSRNet(mid_channels, num_propagation_blocks)
        self.scale = 4

    def forward(self, lqs):
        n, t, c, h, w = lqs.size()
        for _ in range(self.max_cleaning_times):  # at most 3 cleaning passes; the official threshold stops after 1
            flat = lqs.reshape(-1, c, h, w)
            residues = self.image_cleaning(flat)
            lqs = (flat + residues).view(n, t, c, h, w)
            if torch.mean(torch.abs(residues)) < self.dynamic_refine_thres:
                break
        return self.basicvsr(lqs)


def load_realbasicvsr(ckpt_path, device, prefer_ema: bool = False) -> RealBasicVSRNet:
    """Build the network, load the official weights (strict) and put it in eval mode on `device`."""
    model = RealBasicVSRNet()
    load_strict(model, read_generator_state(ckpt_path, prefer_ema), "RealBasicVSR", ckpt_path)
    return model.to(device).eval()


def default_realbasicvsr_ckpt():
    import config
    return find_checkpoint(config.REALBASICVSR_CKPT_DIR)
