"""
vsr_blocks.py -- building blocks shared by BasicVSR++ and RealBasicVSR (pure PyTorch, no mmcv / mmediting needed).

The parameter NAMES are identical to the official mmediting implementation, so the released checkpoints load with
strict key matching:

    SPyNet                     spynet.basic_module.<level>.basic_module.<i>.conv.{weight,bias}  (+ mean / std buffers)
    ResidualBlocksWithInputConv  main.0 (input conv), main.2.<i>.conv1 / conv2 (residual blocks)
    PixelShufflePack           upsample_conv.{weight,bias}

Flow convention used everywhere: flow (N, 2, H, W) holds the displacement (dx, dy) in pixels, and
flow_warp(x, flow)(p) = x(p + flow(p)), i.e. `flow` maps coordinates of the TARGET frame to coordinates in x.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================================
# Warping
# ==========================================================================
def flow_warp(x: torch.Tensor, flow: torch.Tensor, padding_mode: str = "zeros") -> torch.Tensor:
    """Backward-warp x (N, C, H, W) with flow (N, 2, H, W) (pixel units, channel 0 = dx, 1 = dy), bilinear."""
    n, _, h, w = x.shape
    ys = torch.arange(h, device=x.device, dtype=x.dtype).view(h, 1).expand(h, w)
    xs = torch.arange(w, device=x.device, dtype=x.dtype).view(1, w).expand(h, w)
    gx = xs.unsqueeze(0) + flow[:, 0]
    gy = ys.unsqueeze(0) + flow[:, 1]
    gx = 2.0 * gx / max(w - 1, 1) - 1.0  # normalise to [-1, 1] (align_corners=True convention)
    gy = 2.0 * gy / max(h - 1, 1) - 1.0
    grid = torch.stack((gx, gy), dim=3)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


# ==========================================================================
# SPyNet (optical flow, 6-level pyramid)
# ==========================================================================
class _ConvAct(nn.Module):
    """Conv (+ ReLU). Named `.conv` to match mmcv's ConvModule keys."""

    def __init__(self, cin, cout, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 7, 1, 3)
        self.act = nn.ReLU(inplace=False) if relu else None

    def forward(self, x):
        x = self.conv(x)
        return self.act(x) if self.act is not None else x


class SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(_ConvAct(8, 32), _ConvAct(32, 64), _ConvAct(64, 32),
                                          _ConvAct(32, 16), _ConvAct(16, 2, relu=False))

    def forward(self, x):
        return self.basic_module(x)


class SPyNet(nn.Module):
    """Spatial-pyramid optical-flow network. forward(ref, supp) returns the flow (N,2,H,W) from `ref` to `supp`,
    i.e. warping `supp` with it reproduces `ref`. Inputs are RGB in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def compute_flow(self, ref, supp):
        n, _, h, w = ref.size()
        ref = [(ref - self.mean) / self.std]
        supp = [(supp - self.mean) / self.std]
        for _ in range(5):  # image pyramid
            ref.append(F.avg_pool2d(ref[-1], kernel_size=2, stride=2, count_include_pad=False))
            supp.append(F.avg_pool2d(supp[-1], kernel_size=2, stride=2, count_include_pad=False))
        ref, supp = ref[::-1], supp[::-1]  # coarse -> fine

        flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
        for level in range(len(ref)):
            if level == 0:
                flow_up = flow
            else:
                flow_up = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            warped = flow_warp(supp[level], flow_up, padding_mode="border")
            flow = flow_up + self.basic_module[level](torch.cat([ref[level], warped, flow_up], dim=1))
        return flow

    def forward(self, ref, supp):
        h, w = ref.shape[2:4]
        w_up = w if (w % 32) == 0 else 32 * (w // 32 + 1)  # the pyramid needs multiples of 32
        h_up = h if (h % 32) == 0 else 32 * (h // 32 + 1)
        ref = F.interpolate(ref, size=(h_up, w_up), mode="bilinear", align_corners=False)
        supp = F.interpolate(supp, size=(h_up, w_up), mode="bilinear", align_corners=False)
        flow = F.interpolate(self.compute_flow(ref, supp), size=(h, w), mode="bilinear", align_corners=False)
        flow = torch.stack((flow[:, 0] * (float(w) / float(w_up)), flow[:, 1] * (float(h) / float(h_up))), dim=1)
        return flow


# ==========================================================================
# Residual blocks / upsampling
# ==========================================================================
class ResidualBlockNoBN(nn.Module):
    """x + conv2(relu(conv1(x))) -- no batch norm."""

    def __init__(self, mid_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class ResidualBlocksWithInputConv(nn.Module):
    """conv(in -> out) + LeakyReLU, followed by `num_blocks` residual blocks."""

    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Sequential(*[ResidualBlockNoBN(out_channels) for _ in range(num_blocks)]),
        )

    def forward(self, x):
        return self.main(x)


class PixelShufflePack(nn.Module):
    """conv + pixel shuffle (x`scale` upsampling)."""

    def __init__(self, in_channels, out_channels, scale_factor, upsample_kernel=3):
        super().__init__()
        self.scale_factor = scale_factor
        self.upsample_conv = nn.Conv2d(in_channels, out_channels * scale_factor * scale_factor,
                                       upsample_kernel, padding=(upsample_kernel - 1) // 2)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)
