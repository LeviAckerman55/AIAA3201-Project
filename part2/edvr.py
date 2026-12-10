"""
edvr.py -- EDVR (Wang et al., CVPRW 2019): video SR with PCD alignment and TSA fusion.

The network and its parameter names follow the BasicSR implementation, so the official checkpoints
    EDVR_REDS_SR_L_x4_SR_REDS_official-*.pth        (EDVR-L, 5 input frames)
    EDVR_Vimeo90K_SR_L_x4_SR_Vimeo90K_official-*.pth (EDVR-L, 7 input frames)
load with strict key matching. The only difference to BasicSR is the deformable convolution: BasicSR needs a
compiled CUDA extension (DCNv2), here `torchvision.ops.deform_conv2d` is used instead (same maths, same
parameter layout), so nothing has to be compiled.

How EDVR works (one output frame from a window of 2N+1 LR frames; N = 2 for REDS, 3 for Vimeo-90K)
    1. every frame -> shallow features, 5 residual blocks, then a 3-level feature pyramid (strides 1, 2, 4)
    2. PCD alignment: every neighbour frame is aligned to the centre frame. From coarse (L3) to fine (L1) an
       offset field is predicted from [neighbour, centre] features and a *deformable convolution* samples the
       neighbour features at the shifted positions; coarser offsets/features are up-sampled and refine the next
       level, and a final "cascading" deformable conv refines the result (Pyramid, Cascading, Deformable).
    3. TSA fusion: Temporal attention = per-pixel similarity between each aligned frame and the centre frame
       (a soft weight, so badly aligned frames are suppressed), then a 1x1 conv fuses all frames, then Spatial
       attention (a small pyramid) re-weights the fused features pixel by pixel.
    4. reconstruction: 40 residual blocks, two PixelShuffle up-sampling steps, + bilinear-upscaled centre frame.
Because the architecture hyper-parameters (channels, number of frames, blocks) are read from the checkpoint
itself (`infer_edvr_config`), the same code runs the REDS and the Vimeo model and any fine-tuned copy of them.
"""
import math
import re
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

import config
from ckpt_utils import find_checkpoint, load_strict, read_state_dict
from edsr import ResidualBlockNoBN  # identical block (conv-ReLU-conv + skip) to Part 1


def make_layer(block, num_blocks: int, **kwargs) -> nn.Sequential:
    return nn.Sequential(*[block(**kwargs) for _ in range(num_blocks)])


# ==========================================================================
# Deformable convolution (modulated, "DCNv2") with its offset predictor
# ==========================================================================
class DCNv2Pack(nn.Module):
    """
    Modulated deformable 3x3 conv whose offsets and modulation masks are predicted from a second feature map.
        forward(x, feat):  x = features to sample from, feat = features that decide where to sample.
    Parameters: weight, bias (the conv itself) and conv_offset (the offset/mask predictor) -- same names as BasicSR.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, deformable_groups=8):
        super().__init__()
        self.stride, self.padding, self.dilation, self.dg, self.k = stride, padding, dilation, deformable_groups, kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # per deformable group and kernel tap: 2 offsets (dy, dx) + 1 mask value
        self.conv_offset = nn.Conv2d(in_channels, deformable_groups * 3 * kernel_size * kernel_size,
                                     kernel_size, stride, padding, dilation, bias=True)
        nn.init.zeros_(self.conv_offset.weight)  # start as an ordinary conv (offset 0, mask 0.5)
        nn.init.zeros_(self.conv_offset.bias)

    def forward(self, x, feat):
        out = self.conv_offset(feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)   # (B, 2*dg*k*k, H, W), interleaved (dy, dx) per tap as torchvision expects
        mask = torch.sigmoid(mask)            # (B, dg*k*k, H, W), in (0, 1)
        return deform_conv2d(x, offset, self.weight, self.bias, stride=(self.stride,) * 2,
                             padding=(self.padding,) * 2, dilation=(self.dilation,) * 2, mask=mask)


# ==========================================================================
# PCD alignment
# ==========================================================================
class PCDAlignment(nn.Module):
    """Pyramid, Cascading and Deformable alignment of a neighbour frame's features to the reference frame."""

    def __init__(self, num_feat=64, deformable_groups=8):
        super().__init__()
        self.offset_conv1, self.offset_conv2, self.offset_conv3 = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        self.dcn_pack, self.feat_conv = nn.ModuleDict(), nn.ModuleDict()
        for i in range(3, 0, -1):  # pyramid levels l3 (coarsest) -> l1 (finest)
            level = f"l{i}"
            self.offset_conv1[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
            if i == 3:
                self.offset_conv2[level] = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            else:
                self.offset_conv2[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
                self.offset_conv3[level] = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.dcn_pack[level] = DCNv2Pack(num_feat, num_feat, 3, padding=1, deformable_groups=deformable_groups)
            if i < 3:
                self.feat_conv[level] = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        # cascading refinement at full resolution
        self.cas_offset_conv1 = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        self.cas_offset_conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.cas_dcnpack = DCNv2Pack(num_feat, num_feat, 3, padding=1, deformable_groups=deformable_groups)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, nbr_feat_l: List[torch.Tensor], ref_feat_l: List[torch.Tensor]):
        """nbr_feat_l / ref_feat_l: features of the neighbour / reference frame at L1, L2, L3 (index 0 = L1)."""
        upsampled_offset, upsampled_feat = None, None
        for i in range(3, 0, -1):
            level = f"l{i}"
            offset = torch.cat([nbr_feat_l[i - 1], ref_feat_l[i - 1]], dim=1)
            offset = self.lrelu(self.offset_conv1[level](offset))
            if i == 3:
                offset = self.lrelu(self.offset_conv2[level](offset))
            else:  # also look at the (up-sampled) coarser-level offset
                offset = self.lrelu(self.offset_conv2[level](torch.cat([offset, upsampled_offset], dim=1)))
                offset = self.lrelu(self.offset_conv3[level](offset))

            feat = self.dcn_pack[level](nbr_feat_l[i - 1], offset)  # deformable sampling of the neighbour
            if i < 3:
                feat = self.feat_conv[level](torch.cat([feat, upsampled_feat], dim=1))
            if i > 1:
                feat = self.lrelu(feat)
            if i > 1:
                upsampled_offset = self.upsample(offset) * 2  # x2 resolution -> offsets are twice as large in pixels
                upsampled_feat = self.upsample(feat)

        offset = torch.cat([feat, ref_feat_l[0]], dim=1)
        offset = self.lrelu(self.cas_offset_conv2(self.lrelu(self.cas_offset_conv1(offset))))
        return self.lrelu(self.cas_dcnpack(feat, offset))


# ==========================================================================
# TSA fusion
# ==========================================================================
class TSAFusion(nn.Module):
    """Temporal and Spatial Attention fusion of the aligned features of all frames."""

    def __init__(self, num_feat=64, num_frame=5, center_frame_idx=2):
        super().__init__()
        self.center_frame_idx = center_frame_idx
        # temporal attention (before the fusion conv)
        self.temporal_attn1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.temporal_attn2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.feat_fusion = nn.Conv2d(num_frame * num_feat, num_feat, 1, 1)
        # spatial attention (after the fusion conv)
        self.max_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.avg_pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.spatial_attn1 = nn.Conv2d(num_frame * num_feat, num_feat, 1)
        self.spatial_attn2 = nn.Conv2d(num_feat * 2, num_feat, 1)
        self.spatial_attn3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn4 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn5 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn_l1 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn_l2 = nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1)
        self.spatial_attn_l3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.spatial_attn_add1 = nn.Conv2d(num_feat, num_feat, 1)
        self.spatial_attn_add2 = nn.Conv2d(num_feat, num_feat, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, aligned_feat):
        """aligned_feat: (B, T, C, H, W) -> (B, C, H, W)"""
        b, t, c, h, w = aligned_feat.size()
        # --- temporal attention: similarity of every frame with the centre frame, per pixel ---
        embedding_ref = self.temporal_attn1(aligned_feat[:, self.center_frame_idx].clone())
        embedding = self.temporal_attn2(aligned_feat.reshape(-1, c, h, w)).reshape(b, t, -1, h, w)
        corr_l = [torch.sum(embedding[:, i] * embedding_ref, 1).unsqueeze(1) for i in range(t)]  # each (B, 1, H, W)
        corr_prob = torch.sigmoid(torch.cat(corr_l, dim=1))                                      # (B, T, H, W)
        corr_prob = corr_prob.unsqueeze(2).expand(b, t, c, h, w).contiguous().reshape(b, -1, h, w)
        aligned_feat = aligned_feat.reshape(b, -1, h, w) * corr_prob                            # down-weight bad frames

        # --- fusion ---
        feat = self.lrelu(self.feat_fusion(aligned_feat))

        # --- spatial attention (pyramid) ---
        attn = self.lrelu(self.spatial_attn1(aligned_feat))
        attn = self.lrelu(self.spatial_attn2(torch.cat([self.max_pool(attn), self.avg_pool(attn)], dim=1)))
        attn_level = self.lrelu(self.spatial_attn_l1(attn))
        attn_level = self.lrelu(self.spatial_attn_l2(torch.cat([self.max_pool(attn_level), self.avg_pool(attn_level)], dim=1)))
        attn_level = self.upsample(self.lrelu(self.spatial_attn_l3(attn_level)))
        attn = self.lrelu(self.spatial_attn3(attn)) + attn_level
        attn = self.upsample(self.lrelu(self.spatial_attn4(attn)))
        attn = self.spatial_attn5(attn)
        attn_add = self.spatial_attn_add2(self.lrelu(self.spatial_attn_add1(attn)))
        attn = torch.sigmoid(attn)
        return feat * attn * 2 + attn_add  # "* 2": at initialisation attn ~ 0.5 so the product is close to identity


# ==========================================================================
# EDVR
# ==========================================================================
class EDVR(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_frame=5, deformable_groups=8,
                 num_extract_block=5, num_reconstruct_block=10, center_frame_idx=None):
        super().__init__()
        self.center_frame_idx = num_frame // 2 if center_frame_idx is None else center_frame_idx
        self.num_frame = num_frame

        # per-frame feature extraction + 3-level pyramid
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.feature_extraction = make_layer(ResidualBlockNoBN, num_extract_block, num_feat=num_feat)
        self.conv_l2_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l2_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_l3_1 = nn.Conv2d(num_feat, num_feat, 3, 2, 1)
        self.conv_l3_2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # alignment + fusion
        self.pcd_align = PCDAlignment(num_feat=num_feat, deformable_groups=deformable_groups)
        self.fusion = TSAFusion(num_feat=num_feat, num_frame=num_frame, center_frame_idx=self.center_frame_idx)

        # reconstruction + x4 up-sampling
        self.reconstruction = make_layer(ResidualBlockNoBN, num_reconstruct_block, num_feat=num_feat)
        self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
        self.upconv2 = nn.Conv2d(num_feat, 64 * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x):
        """x: (B, T, 3, H, W) RGB in [0, 1], H and W multiples of 4  ->  (B, 3, 4H, 4W): the SR of the centre frame."""
        b, t, c, h, w = x.size()
        assert h % 4 == 0 and w % 4 == 0, "EDVR needs H and W divisible by 4 (use edvr_forward_padded)"
        assert t == self.num_frame, f"this EDVR expects {self.num_frame} frames, got {t}"
        x_center = x[:, self.center_frame_idx].contiguous()

        # features of every frame at three scales
        feat_l1 = self.lrelu(self.conv_first(x.reshape(-1, c, h, w)))
        feat_l1 = self.feature_extraction(feat_l1)
        feat_l2 = self.lrelu(self.conv_l2_2(self.lrelu(self.conv_l2_1(feat_l1))))
        feat_l3 = self.lrelu(self.conv_l3_2(self.lrelu(self.conv_l3_1(feat_l2))))
        feat_l1 = feat_l1.reshape(b, t, -1, h, w)
        feat_l2 = feat_l2.reshape(b, t, -1, h // 2, w // 2)
        feat_l3 = feat_l3.reshape(b, t, -1, h // 4, w // 4)

        # align every frame (the centre frame aligns to itself) to the centre frame
        ci = self.center_frame_idx
        ref_feat_l = [feat_l1[:, ci].clone(), feat_l2[:, ci].clone(), feat_l3[:, ci].clone()]
        aligned = []
        for i in range(t):
            nbr_feat_l = [feat_l1[:, i].clone(), feat_l2[:, i].clone(), feat_l3[:, i].clone()]
            aligned.append(self.pcd_align(nbr_feat_l, ref_feat_l))
        aligned = torch.stack(aligned, dim=1)  # (B, T, C, H, W)

        feat = self.fusion(aligned)
        out = self.reconstruction(feat)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        return out + F.interpolate(x_center, scale_factor=4, mode="bilinear", align_corners=False)


# ==========================================================================
# Loading
# ==========================================================================
def infer_edvr_config(state: Dict[str, torch.Tensor]) -> dict:
    """Read the architecture hyper-parameters off the weights (works for EDVR-M/L, 5 or 7 frames, TSA models)."""
    if "fusion.feat_fusion.weight" not in state:
        raise ValueError("This checkpoint has no TSA fusion module; only EDVR models with TSA are supported.")
    nf = state["conv_first.weight"].shape[0]
    count = lambda prefix: len({k.split(".")[1] for k in state if k.startswith(prefix)})  # noqa: E731
    return dict(
        num_feat=nf,
        num_frame=state["fusion.feat_fusion.weight"].shape[1] // nf,
        deformable_groups=state["pcd_align.dcn_pack.l3.conv_offset.weight"].shape[0] // (3 * 9),
        num_extract_block=count("feature_extraction."),
        num_reconstruct_block=count("reconstruction."),
    )


# The original EDVR repository (xinntao/EDVR, files named EDVR_REDS_SR_L.pth / EDVR_Vimeo90K_SR_L.pth) uses other
# parameter names than BasicSR (EDVR_*_official-<hash>.pth). Both hold the same weights, so the old names are
# translated to the BasicSR names used in this file (same mapping as BasicSR's convert_edvr.py).
_ORIGINAL_EDVR_RENAMES = [
    (r"^fea_L(\d)_conv(\d)\.", r"conv_l\1_\2."),
    (r"^recon_trunk\.", "reconstruction."),
    (r"^HRconv\.", "conv_hr."),
    (r"^tsa_fusion\.tAtt_(\d)\.", r"fusion.temporal_attn\1."),
    (r"^tsa_fusion\.fea_fusion\.", "fusion.feat_fusion."),
    (r"^tsa_fusion\.sAtt_add_(\d)\.", r"fusion.spatial_attn_add\1."),
    (r"^tsa_fusion\.sAtt_L(\d)\.", r"fusion.spatial_attn_l\1."),
    (r"^tsa_fusion\.sAtt_(\d)\.", r"fusion.spatial_attn\1."),
    (r"^pcd_align\.L(\d)_offset_conv(\d)\.", r"pcd_align.offset_conv\2.l\1."),
    (r"^pcd_align\.L(\d)_dcnpack\.conv_offset_mask\.", r"pcd_align.dcn_pack.l\1.conv_offset."),
    (r"^pcd_align\.L(\d)_dcnpack\.", r"pcd_align.dcn_pack.l\1."),
    (r"^pcd_align\.L(\d)_fea_conv\.", r"pcd_align.feat_conv.l\1."),
    (r"^pcd_align\.cas_dcnpack\.conv_offset_mask\.", "pcd_align.cas_dcnpack.conv_offset."),
]


def convert_original_edvr_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename parameters of the original EDVR repository to the BasicSR names used by `EDVR` above."""
    out = {}
    for k, v in state.items():
        for pattern, repl in _ORIGINAL_EDVR_RENAMES:
            k = re.sub(pattern, repl, k)
        out[k] = v
    return out


def load_edvr(ckpt_path, device):
    """Build the EDVR that matches the checkpoint and load its weights. Returns (model in eval mode, config dict)."""
    state = read_state_dict(ckpt_path)
    if "fea_L2_conv1.weight" in state:  # original-repository naming
        print("[EDVR] checkpoint uses the original EDVR parameter names -> converting to BasicSR names")
        state = convert_original_edvr_keys(state)
    cfg = infer_edvr_config(state)
    model = EDVR(**cfg)
    load_strict(model, state, "EDVR", ckpt_path)
    return model.to(device).eval(), cfg


def default_edvr_ckpt(which: str):
    """Auto-detect the official checkpoint: which = 'reds' or 'vimeo'."""
    return find_checkpoint(config.EDVR_REDS_CKPT_DIR if which == "reds" else config.EDVR_VIMEO_CKPT_DIR)


# ==========================================================================
# Sliding-window inference
# ==========================================================================
def generate_frame_indices(crt_idx: int, num_total: int, num_frames: int, padding: str = "reflection_circle") -> List[int]:
    """
    Indices of the num_frames-frame window centred on crt_idx. Near the clip borders the missing frames are taken
    from inside the clip: 'replicate' repeats the edge frame, 'reflection' mirrors around it, and
    'reflection_circle' (what the official EDVR REDS test uses) mirrors around the window centre.
    """
    last, half = num_total - 1, num_frames // 2
    out = []
    for i in range(crt_idx - half, crt_idx + half + 1):
        if i < 0:
            j = {"replicate": 0, "reflection": -i, "reflection_circle": crt_idx + half - i}[padding]
        elif i > last:
            j = {"replicate": last, "reflection": 2 * last - i, "reflection_circle": (crt_idx - half) - (i - last)}[padding]
        else:
            j = i
        out.append(min(max(j, 0), last))  # clips shorter than the window: stay inside the clip
    return out


@torch.no_grad()
def edvr_forward_padded(model: EDVR, window: torch.Tensor, tile: int = 0, tile_pad: int = 16) -> torch.Tensor:
    """
    window: (1, T, 3, H, W) in [0, 1] on the model's device -> (1, 3, 4H, 4W).
    Pads H, W to multiples of 4 (reflection) and crops the result back. With tile > 0 (a multiple of 4, in LR pixels)
    the frame is processed in tile x tile blocks with `tile_pad` pixels of context on every side, to save GPU memory.
    """
    assert tile % 4 == 0 and tile_pad % 4 == 0, "tile and tile_pad must be multiples of 4"
    _, t, c, h, w = window.shape
    ph, pw = (-h) % 4, (-w) % 4
    if ph or pw:
        window = F.pad(window.reshape(t, c, h, w), (0, pw, 0, ph), mode="reflect").reshape(1, t, c, h + ph, w + pw)
    H, W = h + ph, w + pw

    if tile <= 0:
        out = model(window)
    else:
        out = window.new_zeros(1, c, H * 4, W * 4)
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                y1, x1 = min(y0 + tile, H), min(x0 + tile, W)                    # core block
                ya, xa = max(y0 - tile_pad, 0), max(x0 - tile_pad, 0)            # core + context
                yb, xb = min(y1 + tile_pad, H), min(x1 + tile_pad, W)
                patch = model(window[..., ya:yb, xa:xb])
                out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = \
                    patch[:, :, (y0 - ya) * 4:(y1 - ya) * 4, (x0 - xa) * 4:(x1 - xa) * 4]
    return out[:, :, :h * 4, :w * 4]


@torch.no_grad()
def edvr_infer_frame(model: EDVR, frames: torch.Tensor, t: int, device, padding: str = "reflection_circle",
                     tile: int = 0) -> torch.Tensor:
    """SR of frame t of `frames` (T, 3, H, W) float [0, 1] (CPU or GPU): returns (3, 4H, 4W) clamped to [0, 1]."""
    idx = generate_frame_indices(t, frames.shape[0], model.num_frame, padding)
    window = frames[idx].unsqueeze(0).to(device)
    return edvr_forward_padded(model, window, tile).clamp_(0, 1)[0]