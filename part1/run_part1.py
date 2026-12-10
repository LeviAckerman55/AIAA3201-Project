"""
run_part1.py -- Part 1 driver: run the baseline methods, evaluate them, save videos / frames / tables.

Typical usage (run from <project>/code/part1/):

    # REDS validation set, all 30 clips x 100 frames, all methods
    python run_part1.py --dataset reds_val

    # quick test: 3 clips, 20 frames each
    python run_part1.py --dataset reds_val --max-clips 3 --max-frames 20

    # Vimeo-90K test set (evenly sampled 50 septuplets by default; the full set has 7824).
    # im1..im7 are fed to the method, only im4 is scored (PSNR/SSIM/LPIPS) against target/im4.png.
    python run_part1.py --dataset vimeo

    # your own low-resolution video (no ground truth -> no metrics, only runtime + output videos)
    python run_part1.py --dataset wild --input /path/to/my_clip.mp4

    # include the EDSR fine-tuned with train_edsr.py (report this on reds_val, not on reds_train!)
    python run_part1.py --dataset reds_val --methods bicubic edsr edsr_ft

Metrics per clip: PSNR, SSIM, LPIPS, tLPIPS, FID (SR frames vs HR frames of that clip, see metrics.py)
and ms/frame. Tables average these over clips. On Vimeo-90K only PSNR, SSIM, LPIPS (centre frame) and
ms/frame are reported; the tLPIPS / FID columns are simply absent from its tables.

Outputs go to <project>/outputs/part1/<dataset>/ :
    per_clip.csv, summary.csv, summary.tex      metric tables (mean over clips)
    videos/<method>/<clip>.mp4                  result videos (hand-in material)
    frames/<method>/<clip>/*.png                PNG frames for the first --save-frames-clips clips (for figures)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

import config
import my_datasets 
from methods import ALL_METHODS, DEFAULT_METHODS, build_methods
from metrics import ClipEvaluator, FIDMetric, PerceptualMetrics

METRIC_COLS = ["psnr", "ssim", "lpips", "tlpips", "fid", "ms_per_frame"]  # column order in all tables


# ==========================================================================
# Command line
# ==========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Project 1 / Part 1: baseline video super-resolution")
    # --- data ---
    p.add_argument("--dataset", required=True, choices=["reds_val", "reds_train", "vimeo", "wild"])
    p.add_argument("--input", help="[wild] path to a video file or a folder of frames")
    p.add_argument("--clips", nargs="*", help="[reds] only these clip names, e.g. --clips 000 027")
    p.add_argument("--max-clips", type=int, default=None, help="evenly sub-sample this many clips")
    p.add_argument("--max-frames", type=int, default=None, help="use only the first N frames of each clip")
    # --- methods ---
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS,
                   help="'edsr_ft' (fine-tuned EDSR from train_edsr.py) is only run when listed explicitly")
    p.add_argument("--ckpt", default=None, help="EDSR checkpoint (default: auto-detect in checkpoints/EDSR_baseline_x4)")
    p.add_argument("--ft-ckpt", default=None,
                   help="fine-tuned EDSR checkpoint for 'edsr_ft' (default: auto-detect in checkpoints/EDSR_finetuned_x4)")
    p.add_argument("--tile", type=int, default=0, help="EDSR tile size in LR pixels (0 = whole frame)")
    # temporal averaging
    p.add_argument("--radius", type=int, default=2, help="temporal window = frames t-r ... t+r")
    p.add_argument("--tsigma", type=float, default=None, help="Gaussian temporal weight sigma (default: uniform)")
    # unsharp mask
    p.add_argument("--usm-sigma", type=float, default=1.5)
    p.add_argument("--usm-amount", type=float, default=0.6)
    p.add_argument("--usm-threshold", type=int, default=0)
    # --- evaluation ---
    p.add_argument("--no-lpips", action="store_true", help="skip LPIPS / tLPIPS")
    p.add_argument("--no-fid", action="store_true", help="skip the per-clip FID")
    p.add_argument("--y-channel", action="store_true", help="compute PSNR/SSIM on the Y channel only")
    p.add_argument("--border", type=int, default=0, help="pixels cropped from each border before PSNR/SSIM")
    # --- output ---
    p.add_argument("--out", default=None, help="output folder (default: outputs/part1/<dataset>)")
    p.add_argument("--no-video", action="store_true", help="do not write result videos")
    p.add_argument("--save-videos-clips", type=int, default=None,
                   help="write result videos only for the first N clips (default: all)")
    p.add_argument("--save-frames-clips", type=int, default=2, help="write PNG frames for the first N clips")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ==========================================================================
# Helpers
# ==========================================================================
def select_clips(args):
    if args.dataset == "reds_val":
        return my_datasets.get_reds_clips("val", args.clips, args.max_clips, args.max_frames)
    if args.dataset == "reds_train":
        return my_datasets.get_reds_clips("train", args.clips, args.max_clips, args.max_frames)
    if args.dataset == "vimeo":
        if args.max_clips is None:
            args.max_clips = 50
            print("[vimeo] --max-clips not given, evaluating 50 evenly spaced septuplets (use --max-clips to change)")
        return my_datasets.get_vimeo_clips(args.max_clips)  # all 7 input frames are used; --max-frames is ignored
    if args.input is None:
        raise SystemExit("--dataset wild needs --input <video or frame folder>")
    return my_datasets.get_wild_clip(args.input, args.max_frames)


def sync(device):
    """Wait for queued GPU work so that wall-clock timing is meaningful."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def latex_table(summary: pd.DataFrame) -> str:
    """Small booktabs table you can paste into the CVPR report."""
    cols = [c for c in METRIC_COLS if c in summary.columns]
    head = {"psnr": "PSNR$\\uparrow$", "ssim": "SSIM$\\uparrow$", "lpips": "LPIPS$\\downarrow$",
            "tlpips": "tLPIPS$\\downarrow$", "fid": "FID$\\downarrow$", "ms_per_frame": "ms/frame"}
    fmt = {"psnr": "{:.2f}", "ssim": "{:.4f}", "lpips": "{:.4f}", "tlpips": "{:.4f}", "fid": "{:.2f}",
           "ms_per_frame": "{:.0f}"}
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for method, row in summary.iterrows():
        lines.append(method.replace("_", "\\_") + " & " + " & ".join(fmt[c].format(row[c]) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)

# ==========================================================================
# Experiment loop (shared with run_part2.py so both parts write identical outputs)
# ==========================================================================
def run_experiment(args, clips, methods, device, out_root: Path):
    """
    For every clip: load LR (+ GT), run every method (timed), score it, save videos / frames; finally write
    per_clip.csv, summary.csv and summary.tex into out_root and return the summary DataFrame.
    `methods` maps a method name to a callable  list-of-LR-frames -> list-of-SR-frames.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    perceptual = PerceptualMetrics(device, enable=not args.no_lpips)
    fid = FIDMetric(device, enable=not args.no_fid)
    print(f"Dataset: {args.dataset} | clips: {len(clips)} | methods: {list(methods)} | device: {device}")

    records = []
    for ci, clip in enumerate(clips):
        lr = clip.load_lr()
        hr = clip.load_hr()  # None for wild video
        # Vimeo: clip.eval_idx = 3 -> feed im1..im7, score only im4 (no tLPIPS / FID); REDS: eval_idx is None
        evaluator = ClipEvaluator(hr, device, perceptual, args.border, args.y_channel, fid, clip.eval_idx) if hr else None
        names = clip.frame_names(len(lr))
        print(f"\n[{ci + 1}/{len(clips)}] clip {clip.name}: {len(lr)} frames, LR {lr[0].shape[1]}x{lr[0].shape[0]}")

        for mname, method in methods.items():
            # ---- run the method (timed) ----
            sync(device)
            t0 = time.perf_counter()
            sr = method(lr)
            sync(device)
            sec = time.perf_counter() - t0

            # ---- evaluate against ground truth ----
            rec = {"dataset": args.dataset, "clip": clip.name, "method": mname,
                   "n_frames": len(sr), "ms_per_frame": 1000.0 * sec / len(sr)}
            if evaluator:
                rec.update(evaluator.evaluate(sr))
            records.append(rec)
            print("   {:<18s} ".format(mname) + "  ".join(
                f"{k}={v:.4f}" if k in ("ssim", "lpips", "tlpips") else f"{k}={v:.2f}"
                for k, v in rec.items() if k not in ("dataset", "clip", "method", "n_frames")))

            # ---- save results ----
            if not args.no_video and (args.save_videos_clips is None or ci < args.save_videos_clips):
                my_datasets.write_video(out_root / "videos" / mname / f"{clip.name}.mp4", sr, clip.fps)
            if ci < args.save_frames_clips:
                for f, n in zip(sr, names):
                    my_datasets.write_image(out_root / "frames" / mname / clip.name / f"{n}.png", f)

    # ---- tables ----
    df = pd.DataFrame(records)
    df.to_csv(out_root / "per_clip.csv", index=False)
    metric_cols = [c for c in METRIC_COLS if c in df.columns]
    summary = df.groupby("method", sort=False)[metric_cols].mean()  # mean over clips
    summary.to_csv(out_root / "summary.csv")
    (out_root / "summary.tex").write_text(latex_table(summary))

    print("\n=== Summary (mean over clips) ===")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {out_root}")
    return summary


# ==========================================================================
# Main
# ==========================================================================
def main():
    args = parse_args()
    device = torch.device(args.device)
    out_root = Path(args.out) if args.out else config.OUT_ROOT / args.dataset
    clips = select_clips(args)
    methods = build_methods(args.methods, device, args)
    run_experiment(args, clips, methods, device, out_root)

if __name__ == "__main__":
    main()