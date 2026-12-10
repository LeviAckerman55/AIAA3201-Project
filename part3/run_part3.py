"""
run_part3.py -- Part 3 (Direction C, uncertainty-aware adaptive hybrid) driver.

Methods (see hybrid.py):  bicubic  basicvsr_pp  edvr_reds  realbasicvsr  hybrid  hybrid_edvr  hybrid_detail  blend50  hybrid_inv
Datasets: videolq (NEW, 50 real-world clips, no GT)  reds_val  reds_train  vimeo  wild

Typical usage (run from <project>/code/part3/):

    # VideoLQ: no ground truth -> reference-free metrics + videos + uncertainty maps
    python run_part3.py --dataset videolq
    python run_part3.py --dataset videolq --max-clips 5 --max-frames 30        # quick test

    # your own wild video
    python run_part3.py --dataset wild --input /path/to/clip.mp4

    # benchmarks WITH ground truth (same metrics / protocol as Parts 1 and 2)
    python run_part3.py --dataset reds_val
    python run_part3.py --dataset vimeo --max-clips 7824

    # ablations / the EDVR variant (anything listed in --methods is computed once per clip and shared)
    python run_part3.py --dataset videolq --methods bicubic basicvsr_pp edvr_reds realbasicvsr hybrid hybrid_edvr blend50 hybrid_inv

Outputs go to <project>/outputs/part3/<dataset>/ and have the SAME layout as Parts 1 / 2:
    per_clip.csv, summary.csv, summary.tex      metric tables (mean over clips)
    videos/<method>/<clip>.mp4                  result videos (hand-in material)
    frames/<method>/<clip>/*.png                PNG frames for the first --save-frames-clips clips
plus, when a hybrid method is run:
    videos/uncertainty/<clip>.mp4 , frames/uncertainty/<clip>/*.png   TTA uncertainty heat map (colour scale shared
                                                                       over the clip)
    frames/mask/<clip>/*.png                                          the blending mask m (white = generative model)
    (the *_edvr variant writes uncertainty_edvr / mask_edvr instead)

Metrics. With ground truth (reds_*, vimeo): PSNR, SSIM, LPIPS, tLPIPS, FID exactly as in Parts 1 / 2 (Vimeo: centre
frame only). Without ground truth (videolq, wild): lr_psnr, warp_err, ewarp, tlpips_lq and optional pyiqa scores (niqe ilniqe clipiqa musiq [brisque dover]) (see
noref_metrics.py). Always: ms/frame; for hybrids unc_mean (mean TTA std, grey levels) and mask_ratio (fraction of
pixels given to the generative model with weight > 0.5). Runtime of a hybrid = its fidelity model + the extra TTA
passes + RealBasicVSR + fusion.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import my_datasets as datasets
import fusion
import videolq
from hybrid import DEFAULT_TTA, AUGMENTATIONS, METHOD_NEEDS, PART3_METHODS, build_pipeline
from methods import InterpolationUpscaler  # Part 1
from metrics import ClipEvaluator, FIDMetric, PerceptualMetrics  # Part 1
from noref_metrics import IQAMetrics, LOWER_BETTER, NoRefEvaluator
from run_part1 import select_clips as select_clips_part1  # Part 1

import cv2

ALL_METHODS = ["bicubic"] + PART3_METHODS
DEFAULT_METHODS = ["bicubic", "basicvsr_pp", "realbasicvsr", "hybrid"]
METRIC_COLS = ["psnr", "ssim", "lpips", "tlpips", "fid", "lr_psnr", "warp_err", "ewarp", "tlpips_lq",
               "niqe", "ilniqe", "brisque", "clipiqa", "musiq", "dover", "unc_mean", "mask_ratio", "ms_per_frame"]
HYBRIDS = ("hybrid", "hybrid_edvr", "hybrid_detail", "hybrid_inv")


def parse_args():
    p = argparse.ArgumentParser(description="Project 1 / Part 3: uncertainty-aware hybrid VSR (BasicVSR++ + RealBasicVSR)")
    # --- data ---
    p.add_argument("--dataset", required=True, choices=["videolq", "reds_val", "reds_train", "vimeo", "wild"])
    p.add_argument("--input", help="[wild] path to a video file or a folder of frames")
    p.add_argument("--clips", nargs="*", help="[videolq / reds] only these clip names, e.g. --clips 000 027")
    p.add_argument("--max-clips", type=int, default=None, help="evenly sub-sample this many clips")
    p.add_argument("--max-frames", type=int, default=None, help="use only the first N frames of each clip")
    # --- methods ---
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    p.add_argument("--basicvsr-ckpt", default=None, help="default: auto-detect in checkpoints/BasicVSR++")
    p.add_argument("--realbasicvsr-ckpt", default=None, help="default: auto-detect in checkpoints/RealBasicVSR_x4")
    p.add_argument("--realbasicvsr-ema", action="store_true", help="use the 'generator_ema' weights if the file has them")
    p.add_argument("--edvr-reds-ckpt", default=None, help="[edvr_reds, hybrid_edvr] default: checkpoints/EDVR_REDS_SR_L")
    p.add_argument("--edvr-padding", default="reflection_circle", choices=["reflection_circle", "reflection", "replicate"])
    p.add_argument("--tile", type=int, default=0, help="EDVR tile size in LR pixels, multiple of 4 (0 = whole frame)")
    p.add_argument("--chunk", type=int, default=40,
                   help="BasicVSR++ / RealBasicVSR process windows of this many frames (0 = whole clip); lower it if the GPU runs out of memory")
    p.add_argument("--overlap", type=int, default=4, help="context frames added on each side of a window")
    # --- uncertainty / fusion ---
    p.add_argument("--tta-augs", nargs="+", default=DEFAULT_TTA, choices=list(AUGMENTATIONS),
                   help="test-time augmentations; 'id' must come first. More = better estimate, slower")
    p.add_argument("--fidelity-output", default="plain", choices=["plain", "tta_mean"],
                   help="fidelity result used INSIDE the hybrids: the plain output or the mean over the TTA outputs")
    p.add_argument("--unc-sigma", type=float, default=6.0, help="spatial Gaussian smoothing of the uncertainty (HR pixels)")
    p.add_argument("--q-lo", type=float, default=50.0, help="clip-level percentile of u below which the mask is 0")
    p.add_argument("--q-hi", type=float, default=90.0, help="clip-level percentile of u above which the mask is 1")
    p.add_argument("--tau-lo", type=float, default=None, help="absolute threshold (grey levels) instead of --q-lo")
    p.add_argument("--tau-hi", type=float, default=None, help="absolute threshold (grey levels) instead of --q-hi")
    p.add_argument("--unc-tsigma", type=float, default=1.0, help="temporal Gaussian smoothing of the mask (frames)")
    p.add_argument("--alpha", type=float, default=1.0, help="maximum weight of the generative model")
    p.add_argument("--detail-sigma", type=float, default=3.0, help="[hybrid_detail] low-pass sigma")
    # --- evaluation ---
    p.add_argument("--no-lpips", action="store_true", help="skip LPIPS / tLPIPS / tlpips_lq")
    p.add_argument("--no-fid", action="store_true", help="skip the per-clip FID (GT datasets only)")
    p.add_argument("--y-channel", action="store_true")
    p.add_argument("--border", type=int, default=0)
    p.add_argument("--noref", default="auto", choices=["auto", "yes", "no"],
                   help="reference-free metrics: auto = only for datasets without ground truth")
    p.add_argument("--iqa", nargs="*", default=["niqe", "ilniqe", "clipiqa", "musiq"],
                   help="pyiqa no-reference metrics (niqe ilniqe clipiqa musiq brisque dover); empty list = none")
    p.add_argument("--iqa-stride", type=int, default=5, help="score every N-th frame with the pyiqa metrics")
    # --- output ---
    p.add_argument("--out", default=None, help="output folder (default: outputs/part3/<dataset>)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--save-videos-clips", type=int, default=None, help="write videos only for the first N clips")
    p.add_argument("--save-frames-clips", type=int, default=2, help="write PNG frames for the first N clips")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.tta_augs[0] != "id":
        p.error("--tta-augs must start with 'id'")
    if len(set(args.tta_augs)) != len(args.tta_augs):
        p.error("--tta-augs contains duplicates")
    if any(m in HYBRIDS for m in args.methods) and len(args.tta_augs) < 2:
        p.error("hybrid methods need at least two TTA augmentations (e.g. id hflip)")
    return args


def select_clips(args):
    if args.dataset == "videolq":
        return videolq.get_videolq_clips(args.clips, args.max_clips, args.max_frames)
    return select_clips_part1(args)  # reds_val / reds_train / vimeo / wild, exactly as in Parts 1 and 2


def latex_table(summary: pd.DataFrame) -> str:
    cols = [c for c in METRIC_COLS if c in summary.columns]
    head = {"psnr": "PSNR$\\uparrow$", "ssim": "SSIM$\\uparrow$", "lpips": "LPIPS$\\downarrow$",
            "tlpips": "tLPIPS$\\downarrow$", "fid": "FID$\\downarrow$", "lr_psnr": "LR-PSNR$\\uparrow$",
            "warp_err": "WarpErr$\\downarrow$", "ewarp": "$E^*_{warp}\\downarrow$", "ilniqe": "ILNIQE$\\downarrow$", "dover": "DOVER$\\uparrow$", "tlpips_lq": "tLPIPS$_{LQ}\\downarrow$",
            "niqe": "NIQE$\\downarrow$", "brisque": "BRISQUE$\\downarrow$", "musiq": "MUSIQ$\\uparrow$",
            "clipiqa": "CLIPIQA$\\uparrow$", "unc_mean": "$\\bar u$", "mask_ratio": "gen.\\ ratio",
            "ms_per_frame": "ms/frame"}
    fmt = {"ssim": "{:.4f}", "lpips": "{:.4f}", "tlpips": "{:.4f}", "tlpips_lq": "{:.4f}", "mask_ratio": "{:.3f}",
           "ms_per_frame": "{:.0f}"}
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for method, row in summary.iterrows():
        cells = [("--" if pd.isna(row[c]) else fmt.get(c, "{:.2f}").format(row[c])) for c in cols]
        lines.append(method.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_root = Path(args.out) if args.out else config.OUT_ROOT / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)
    clips = select_clips(args)

    names = list(args.methods)
    needs = set()
    for n in names:
        needs |= set(METHOD_NEEDS.get(n, ()))
    pipeline = build_pipeline(names, device, args)
    bicubic = InterpolationUpscaler("bicubic", cv2.INTER_CUBIC)

    perceptual = PerceptualMetrics(device, enable=not args.no_lpips)
    fid = FIDMetric(device, enable=not args.no_fid)
    iqa = IQAMetrics(args.iqa, device) if args.iqa else None
    print(f"Dataset: {args.dataset} | clips: {len(clips)} | methods: {names} | device: {device}")
    print(f"TTA: {args.tta_augs} | mask: percentiles {args.q_lo}-{args.q_hi}, sigma_s={args.unc_sigma}, "
          f"sigma_t={args.unc_tsigma}, alpha={args.alpha}")

    records = []
    for ci, clip in enumerate(clips):
        lr = clip.load_lr()
        hr = clip.load_hr()
        evaluator = ClipEvaluator(hr, device, perceptual, args.border, args.y_channel, fid, clip.eval_idx) if hr else None
        use_noref = args.noref == "yes" or (args.noref == "auto" and not hr)
        noref = NoRefEvaluator(lr, device, perceptual, iqa, args.iqa_stride) if use_noref else None
        frame_names = clip.frame_names(len(lr))
        print(f"\n[{ci + 1}/{len(clips)}] clip {clip.name}: {len(lr)} frames, LR {lr[0].shape[1]}x{lr[0].shape[0]}")

        # ---- run the networks ONCE per clip; every method below is a view / composition of these results ----
        outs = pipeline.compute(lr, needs)

        for mname in names:
            if mname == "bicubic":
                sync(device)
                t0 = time.perf_counter()
                sr = bicubic(lr)
                sec = time.perf_counter() - t0
            else:
                sr, sec = pipeline.compose(mname, outs)

            rec = {"dataset": args.dataset, "clip": clip.name, "method": mname,
                   "n_frames": len(sr), "ms_per_frame": 1000.0 * sec / len(sr)}
            if mname in HYBRIDS:
                info = pipeline.branch_for(mname, outs).info
                rec["unc_mean"] = info["unc_mean"]
                if mname != "hybrid_inv":  # (the inverted mask has the complementary ratio; not recorded)
                    rec["mask_ratio"] = info["mask_ratio"]
            if evaluator:
                rec.update(evaluator.evaluate(sr))
            if noref:
                rec.update(noref.evaluate(sr))
            records.append(rec)
            print("   {:<14s} ".format(mname) + "  ".join(
                f"{k}={v:.4f}" if k in ("ssim", "lpips", "tlpips", "tlpips_lq", "mask_ratio") else f"{k}={v:.2f}"
                for k, v in rec.items() if k not in ("dataset", "clip", "method", "n_frames")))

            if not args.no_video and (args.save_videos_clips is None or ci < args.save_videos_clips):
                datasets.write_video(out_root / "videos" / mname / f"{clip.name}.mp4", sr, clip.fps)
            if ci < args.save_frames_clips:
                for f, n in zip(sr, frame_names):
                    datasets.write_image(out_root / "frames" / mname / clip.name / f"{n}.png", f)

        # ---- uncertainty heat maps / masks (one set per fidelity model that produced them) ----
        for tag, br in (("", outs.bvsr), ("_edvr", outs.edvr)):
            if br.unc is None:
                continue
            vmax = fusion.uncertainty_vmax(br.unc)
            heat = [fusion.colorize(br.unc[t], vmax) for t in range(len(frame_names))]
            if not args.no_video and (args.save_videos_clips is None or ci < args.save_videos_clips):
                datasets.write_video(out_root / "videos" / f"uncertainty{tag}" / f"{clip.name}.mp4", heat, clip.fps)
            if ci < args.save_frames_clips:
                for t, n in enumerate(frame_names):
                    datasets.write_image(out_root / "frames" / f"uncertainty{tag}" / clip.name / f"{n}.png", heat[t])
                    m8 = (np.clip(br.mask[t].astype(np.float32), 0, 1) * 255).round().astype(np.uint8)
                    datasets.write_image(out_root / "frames" / f"mask{tag}" / clip.name / f"{n}.png",
                                         np.repeat(m8[..., None], 3, axis=2))
        del outs
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # ---- tables ----
    df = pd.DataFrame(records)
    df.to_csv(out_root / "per_clip.csv", index=False)
    cols = [c for c in METRIC_COLS if c in df.columns]
    summary = df.groupby("method", sort=False)[cols].mean()  # mean over clips (NaN-skipping)
    summary.to_csv(out_root / "summary.csv")
    (out_root / "summary.tex").write_text(latex_table(summary))
    print("\n=== Summary (mean over clips) ===")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    if any(c in summary.columns for c in LOWER_BETTER):
        print("(niqe / ilniqe / brisque / ewarp / warp_err: lower is better; clipiqa / musiq / dover: higher is better)")
    print(f"\nSaved to {out_root}")


if __name__ == "__main__":
    main()
