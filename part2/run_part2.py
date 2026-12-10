"""
run_part2.py -- Part 2 driver: run EDVR and TecoGAN (and, for comparison, the Part 1 methods), evaluate, save.

It writes EXACTLY the same outputs as run_part1.py (the experiment loop is shared), into
<project>/outputs/part2/<dataset>/ :
    per_clip.csv, summary.csv, summary.tex      metric tables (mean over clips)
    videos/<method>/<clip>.mp4                  result videos (hand-in material)
    frames/<method>/<clip>/*.png                PNG frames for the first --save-frames-clips clips (for figures)

Typical usage (run from <project>/code/part2/):

    # REDS validation set, all 30 clips x 100 frames: EDVR (REDS + Vimeo model) vs TecoGAN
    python run_part2.py --dataset reds_val

    # quick test: 3 clips, 20 frames each
    python run_part2.py --dataset reds_val --max-clips 3 --max-frames 20

    # Vimeo-90K: im1..im7 are fed, only im4 is scored (PSNR/SSIM/LPIPS) against target/im4.png
    python run_part2.py --dataset vimeo

    # your own low-resolution video (no ground truth -> no metrics, only runtime + output videos)
    python run_part2.py --dataset wild --input /path/to/my_clip.mp4

    # only the Part 2 models, or including the fine-tuned ones (report these on reds_val, not on reds_train!)
    python run_part2.py --dataset reds_val --methods edvr_reds tecogan
    python run_part2.py --dataset reds_val --methods edvr_reds edvr_vimeo edvr_vimeo_ft tecogan tecogan_ft

Metrics per clip: PSNR, SSIM, LPIPS, tLPIPS, FID and ms/frame (see Part 1's metrics.py); on Vimeo-90K only PSNR,
SSIM, LPIPS of the centre frame and ms/frame.
"""
import argparse
from pathlib import Path

import torch

import config
from run_part1 import run_experiment, select_clips  # Part 1: shared clip selection + experiment loop
from vsr_methods import ALL_METHODS, DEFAULT_METHODS, build_methods


def parse_args():
    p = argparse.ArgumentParser(description="Project 1 / Part 2: EDVR and TecoGAN video super-resolution")
    # --- data (same as Part 1) ---
    p.add_argument("--dataset", required=True, choices=["reds_val", "reds_train", "vimeo", "wild"])
    p.add_argument("--input", help="[wild] path to a video file or a folder of frames")
    p.add_argument("--clips", nargs="*", help="[reds] only these clip names, e.g. --clips 000 027")
    p.add_argument("--max-clips", type=int, default=None, help="evenly sub-sample this many clips")
    p.add_argument("--max-frames", type=int, default=None, help="use only the first N frames of each clip (REDS / wild)")
    # --- methods ---
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS,
                   help="Part 2: edvr_reds edvr_vimeo tecogan (+ opt-in fine-tuned edvr_vimeo_ft tecogan_ft); "
                        "Part 1 methods can be listed too for a combined table")
    p.add_argument("--edvr-reds-ckpt", default=None, help="default: auto-detect in checkpoints/EDVR_REDS_SR_L")
    p.add_argument("--edvr-vimeo-ckpt", default=None, help="default: auto-detect in checkpoints/EDVR_Vimeo90K_SR_L")
    p.add_argument("--edvr-ft-ckpt", default=None, help="for edvr_reds_ft; default: checkpoints/EDVR_REDS_finetuned_x4")
    p.add_argument("--edvr-padding", default="reflection_circle", choices=["reflection_circle", "reflection", "replicate"],
                   help="how the EDVR window is filled at the first / last frames of a clip")
    p.add_argument("--tecogan-ckpt", default=None, help="default: auto-detect in checkpoints/TecoGAN")
    p.add_argument("--tecogan-ft-ckpt", default=None, help="for tecogan_ft; default: checkpoints/TecoGAN_finetuned_x4")
    p.add_argument("--tecogan-degradation", default=config.TECOGAN_DEGRADATION, choices=["BI", "BD"],
                   help="BI = bicubic-downsampled LR (the data of this project), BD = blur-downsampled LR")
    p.add_argument("--tecogan-flow-order", default="curr_prev", choices=["curr_prev", "prev_curr"],
                   help="order of the two frames fed to the flow network; only change it if TecoGAN output shows "
                        "ghosting after the first frame (see README_part2.md, troubleshooting)")
    p.add_argument("--tile", type=int, default=0, help="EDVR / EDSR tile size in LR pixels, multiple of 4 (0 = whole frame)")
    # Part 1 methods (only used if listed in --methods)
    p.add_argument("--ckpt", default=None, help="EDSR checkpoint (default: auto-detect in checkpoints/EDSR_baseline_x4)")
    p.add_argument("--ft-ckpt", default=None, help="fine-tuned EDSR checkpoint for 'edsr_ft'")
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--tsigma", type=float, default=None)
    p.add_argument("--usm-sigma", type=float, default=1.5)
    p.add_argument("--usm-amount", type=float, default=0.6)
    p.add_argument("--usm-threshold", type=int, default=0)
    # --- evaluation (same as Part 1) ---
    p.add_argument("--no-lpips", action="store_true", help="skip LPIPS / tLPIPS")
    p.add_argument("--no-fid", action="store_true", help="skip the per-clip FID")
    p.add_argument("--y-channel", action="store_true", help="compute PSNR/SSIM on the Y channel only")
    p.add_argument("--border", type=int, default=0, help="pixels cropped from each border before PSNR/SSIM")
    # --- output (same as Part 1) ---
    p.add_argument("--out", default=None, help="output folder (default: outputs/part2/<dataset>)")
    p.add_argument("--no-video", action="store_true", help="do not write result videos")
    p.add_argument("--save-videos-clips", type=int, default=None,
                       help="write result videos only for the first N clips (default: all)")
    p.add_argument("--save-frames-clips", type=int, default=2, help="write PNG frames for the first N clips")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_root = Path(args.out) if args.out else config.OUT_ROOT / args.dataset
    clips = select_clips(args)
    methods = build_methods(args.methods, device, args)
    run_experiment(args, clips, methods, device, out_root)


if __name__ == "__main__":
    main()