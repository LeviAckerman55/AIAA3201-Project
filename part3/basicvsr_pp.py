"""
basicvsr_pp.py -- BasicVSR++ (Chan et al., CVPR 2022): the FIDELITY model of Part 3.

Pure-PyTorch re-implementation of the mmediting network `BasicVSRPlusPlus` (x4, c64n7: 64 channels, 7 residual
blocks per propagation branch). Parameter names equal the official ones, so the released checkpoint
`basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth` loads with strict key matching.

Architecture (what the code below does):
  1. SPyNet estimates optical flow between neighbouring LR frames (both directions).
  2. A per-frame feature extractor (conv + 5 residual blocks) gives spatial features.
  3. Grid propagation: four recurrent branches run over the whole clip -- backward_1, forward_1, backward_2,
     forward_2. Every branch receives the features of the previous branches ("grid" connections), and aligns the
     propagated feature to the current frame with FLOW-GUIDED DEFORMABLE ALIGNMENT of SECOND ORDER, i.e. it uses the
     features of frame t-1 AND t-2 (flow-warped as a cheap prior; a conv predicts residual offsets + a modulation
     mask for a deformable convolution with 16 groups).
  4. Reconstruction: the 5 feature streams are fused by 5 residual blocks and upsampled x4 with two pixel-shuffle
     stages; a bilinear x4 copy of the LR frame is added as global skip.

Deformable convolution uses torchvision.ops.deform_conv2d (mmcv is NOT required).
Input  : (N, T, 3, h, w) RGB in [0, 1]      Output: (N, T, 3, 4h, 4w) (not clamped)
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

from ckpt_utils import find_checkpoint, load_strict  # Part 2
from mm_ckpt import read_generator_state
from vsr_blocks import PixelShufflePack, ResidualBlocksWithInputConv, SPyNet, flow_warp

BRANCHES = ["backward_1", "forward_1", "backward_2", "forward_2"]


class SecondOrderDeformableAlignment(nn.Module):
    """
    Modulated deformable conv whose offsets are predicted from (warped features of t-1, current feature, warped
    features of t-2, flow to t-1, flow to t-2) and added to the optical flow. The first half of the deformable groups
    follows the flow to t-1, the second half the flow to t-2.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, deform_groups=16,
                 max_residue_magnitude=10):
        super().__init__()
        self.out_channels, self.kernel_size, self.padding = out_channels, kernel_size, padding
        self.deform_groups, self.max_residue_magnitude = deform_groups, max_residue_magnitude
        self.weight = nn.Parameter(torch.zeros(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.conv_offset = nn.Sequential(
            nn.Conv2d(3 * out_channels + 4, out_channels, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, 27 * deform_groups, 3, 1, 1),
        )

    def forward(self, x, extra_feat, flow_1, flow_2):
        out = self.conv_offset(torch.cat([extra_feat, flow_1, flow_2], dim=1))
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
        offset_1, offset_2 = torch.chunk(offset, 2, dim=1)
        # flow channels are (dx, dy); deformable-conv offsets are (dy, dx) pairs -> flip, then repeat for every
        # (group, kernel position)
        offset_1 = offset_1 + flow_1.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
        offset_2 = offset_2 + flow_2.flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
        offset = torch.cat([offset_1, offset_2], dim=1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(x, offset, self.weight, self.bias, stride=(1, 1),
                             padding=(self.padding, self.padding), dilation=(1, 1), mask=mask)


class BasicVSRPlusPlus(nn.Module):
    def __init__(self, mid_channels=64, num_blocks=7, max_residue_magnitude=10):
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.feat_extract = ResidualBlocksWithInputConv(3, mid_channels, 5)

        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for i, name in enumerate(BRANCHES):
            self.deform_align[name] = SecondOrderDeformableAlignment(
                2 * mid_channels, mid_channels, 3, padding=1, deform_groups=16,
                max_residue_magnitude=max_residue_magnitude)
            self.backbone[name] = ResidualBlocksWithInputConv((2 + i) * mid_channels, mid_channels, num_blocks)

        self.reconstruction = ResidualBlocksWithInputConv(5 * mid_channels, mid_channels, 5)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.scale = 4

    # ------------------------------------------------------------------
    def compute_flow(self, lqs):
        """flows_backward[:, i] = flow frame i -> i+1 ; flows_forward[:, i] = flow frame i+1 -> i  (N, T-1, 2, h, w)."""
        n, t, c, h, w = lqs.size()
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
        flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
        flows_forward = self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def propagate(self, feats: Dict[str, List[torch.Tensor]], flows, name: str):
        """One recurrent branch over the whole clip; fills feats[name] (indexed by frame)."""
        T = len(feats["spatial"])
        n, _, h, w = feats["spatial"][0].shape
        backward = "backward" in name
        frame_idx = list(range(T))
        flow_idx = list(range(-1, T - 1))
        if backward:
            frame_idx = frame_idx[::-1]
            flow_idx = frame_idx
        earlier = BRANCHES[:BRANCHES.index(name)]  # branches whose features are already available

        feat_prop = flows.new_zeros(n, self.mid_channels, h, w)
        out_list: List[torch.Tensor] = []
        for i, idx in enumerate(frame_idx):
            feat_current = feats["spatial"][idx]
            if i > 0:  # second-order flow-guided deformable alignment
                flow_n1 = flows[:, flow_idx[i]]
                cond_n1 = flow_warp(feat_prop, flow_n1)
                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)
                if i > 1:
                    feat_n2 = out_list[-2]
                    flow_n2 = flows[:, flow_idx[i - 1]]
                    flow_n2 = flow_n1 + flow_warp(flow_n2, flow_n1)  # compose the two flows
                    cond_n2 = flow_warp(feat_n2, flow_n2)
                cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                feat_prop = torch.cat([feat_prop, feat_n2], dim=1)
                feat_prop = self.deform_align[name](feat_prop, cond, flow_n1, flow_n2)

            feat = torch.cat([feat_current] + [feats[k][idx] for k in earlier] + [feat_prop], dim=1)
            feat_prop = feat_prop + self.backbone[name](feat)
            out_list.append(feat_prop)
        feats[name] = out_list[::-1] if backward else out_list
        return feats

    def upsample(self, lqs, feats):
        out = []
        for i in range(lqs.size(1)):
            hr = torch.cat([feats["spatial"][i]] + [feats[k][i] for k in BRANCHES], dim=1)
            hr = self.reconstruction(hr)
            hr = self.lrelu(self.upsample1(hr))
            hr = self.lrelu(self.upsample2(hr))
            hr = self.lrelu(self.conv_hr(hr))
            hr = self.conv_last(hr) + self.img_upsample(lqs[:, i])
            out.append(hr)
        return torch.stack(out, dim=1)

    def forward(self, lqs: torch.Tensor) -> torch.Tensor:
        n, t, c, h, w = lqs.size()
        feats: Dict[str, List[torch.Tensor]] = {}
        feats_ = self.feat_extract(lqs.reshape(-1, c, h, w)).view(n, t, -1, h, w)
        feats["spatial"] = [feats_[:, i] for i in range(t)]
        if t > 1:
            flows_forward, flows_backward = self.compute_flow(lqs)
        else:  # single frame: no motion, the branches reduce to plain residual blocks
            flows_forward = flows_backward = lqs.new_zeros(n, 0, 2, h, w)
        for it in (1, 2):
            for direction in ("backward", "forward"):
                name = f"{direction}_{it}"
                flows = flows_backward if direction == "backward" else flows_forward
                feats = self.propagate(feats, flows, name)
        return self.upsample(lqs, feats)


def load_basicvsr_pp(ckpt_path, device) -> BasicVSRPlusPlus:
    """Build the network, load the official weights (strict) and put it in eval mode on `device`."""
    model = BasicVSRPlusPlus()
    load_strict(model, read_generator_state(ckpt_path), "BasicVSR++", ckpt_path)
    return model.to(device).eval()


def default_basicvsr_pp_ckpt():
    import config
    return find_checkpoint(config.BASICVSRPP_CKPT_DIR)
