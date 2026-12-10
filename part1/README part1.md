# Part 1 – Baselines (Interpolation, EDSR, Temporal Averaging)

Place these files in `project/code/part1/` and run everything from that folder.

```
code/part1/
├── config.py       # all paths / constants (project root is auto-detected, or set VSR_ROOT)
├── datasets.py     # REDS / Vimeo-90K / wild-video loading, image + video I/O
├── edsr.py         # EDSR-baseline x4 (BasicSR layout) + checkpoint loader
├── methods.py      # bicubic, Lanczos, EDSR, EDSR fine-tuned, temporal averaging, unsharp masking
├── metrics.py      # PSNR, SSIM, LPIPS, tLPIPS, per-clip FID
├── run_part1.py    # driver: run -> evaluate -> save videos / frames / tables
└── train_edsr.py   # (optional) patch-based fine-tuning of EDSR on the REDS train sample
```

## Requirements
`torch`, `numpy`, `opencv-python`, `pandas`; for the perceptual metrics `pip install lpips pytorch-fid`
(both download network weights on first use; if that fails the metric is skipped with a message, or pass
`--no-lpips` / `--no-fid`); optional: `ffmpeg` (H.264 videos).

## Methods
| name | description |
|---|---|
| `bicubic` | OpenCV bicubic x4 |
| `lanczos` | OpenCV Lanczos-4 x4 |
| `edsr` | pretrained EDSR-baseline x4, one frame at a time (no temporal modelling) |
| `edsr_ft` | the same network fine-tuned with `train_edsr.py` (opt-in: add it to `--methods`) |
| `bicubic_tavg` | bicubic + weighted average of frames t-r..t+r (no motion compensation) |
| `bicubic_tavg_usm` | the above + unsharp masking |

## Metrics
PSNR, SSIM, LPIPS, tLPIPS (flicker), FID, and ms/frame, averaged over clips.
**Vimeo-90K** is evaluated differently: all 7 input frames (`input/.../im1..im7.png`) are fed to the method, but
`target/` only contains `im4.png`, so only the centre frame is scored (PSNR / SSIM / LPIPS vs `target/im4.png`).
tLPIPS and FID are not computed for Vimeo (the columns are absent from its tables); `--max-frames` is ignored there.
**On REDS, FID is computed per clip**: the Inception features of the SR frames of a clip are compared with those of the
HR frames of the same clip, i.e. each clip is treated as one distribution. A clip has only 7–100 frames (< 2048
feature dims), so this is a noisy, biased estimate that is only meaningful for comparing methods on the same
clips, not against published dataset-level FID values. The Frechet distance is computed exactly via an SVD of the
small frame-by-frame matrix (see `metrics.frechet_distance`).

## Commands
```bash
python run_part1.py --dataset reds_val --max-clips 3 --max-frames 20   # quick test
python run_part1.py --dataset reds_val                                 # 30 clips x 100 frames
python run_part1.py --dataset vimeo --max-clips 100                    # Vimeo-90K subset (centre frame im4 only)
python run_part1.py --dataset reds_train                               # the 20 train-sample clips
python run_part1.py --dataset wild --input ~/my_video.mp4              # your own footage (no GT -> no metrics)

# ablations on the temporal baseline (tune on reds_train, report on reds_val)
python run_part1.py --dataset reds_train --methods bicubic_tavg --radius 1
python run_part1.py --dataset reds_train --methods bicubic_tavg_usm --usm-amount 1.0 --usm-sigma 1.0
```

## Optional: fine-tune EDSR on the train sample
```bash
python train_edsr.py                          # starts from the official weights, 3000 steps, lr 1e-5
python train_edsr.py --iters 10000 --lr 5e-5  # longer / larger step
python run_part1.py --dataset reds_val --methods bicubic edsr edsr_ft
```
The last 4 train clips (016–019) are held out to monitor PSNR and choose the best checkpoint; the log
(`train_log.csv`) also lists the pretrained model's PSNR at iteration 0 so you can see whether fine-tuning helped.
The weights are saved to `checkpoints/EDSR_finetuned_x4/` (the official checkpoint is never modified).
**Report `edsr_ft` on `reds_val` / Vimeo, not on `reds_train`**, which contains its training clips.

## Outputs (`project/outputs/part1/<dataset>/`)
`per_clip.csv`, `summary.csv`, `summary.tex` (paste into the report), `videos/<method>/<clip>.mp4`,
`frames/<method>/<clip>/*.png` (first 2 clips, for zoom-in figures).