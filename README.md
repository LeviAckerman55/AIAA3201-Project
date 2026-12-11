# Project 1 — Video Super-Resolution (×4)

| Part | Folder | Content |
|---|---|---|
| 1 | `code/part1/` | Baselines: bicubic / Lanczos, EDSR (frame-wise), temporal averaging (± unsharp masking), optional EDSR fine-tuning |
| 2 | `code/part2/` | SOTA reproduction: EDVR (REDS / Vimeo-90K), TecoGAN, optional fine-tuning of EDVR and TecoGAN |
| 3 | `code/part3/` | Direction C: BasicVSR++ (fidelity) + RealBasicVSR (generative) with test-time-augmentation uncertainty, evaluated also on VideoLQ |

Each part has its own README with the full description, all options and example commands:
**[`code/part1/README part1.md`](code/part1/README%20part1.md)**,
**[`code/part2/README part2.md`](code/part2/README%20part2.md)**,
**[`code/part3/README_part3.md`](code/part3/README_part3.md)**.
This file only covers what is common to all three.

## Folder layout

```
project/
├── code/
│   ├── part1/   part2/   part3/      (part2 re-uses part1, part3 re-uses part1 + part2: keep all three folders)
│   └── part3/DOVER/                  optional, only for the DOVER metric (see the Part 3 README)
├── checkpoints/                      pretrained weights, one sub-folder per model (names are set in the config.py files)
│   ├── EDSR_baseline_x4/   EDVR_REDS_SR_L/   EDVR_Vimeo90K_SR_L/   TecoGAN/
│   └── BasicVSR++/   RealBasicVSR_x4/
├── videoLQ/                          VideoLQ dataset, used by Part 3  →  videoLQ/<000…049>/00000000.png …
├── wild_video/play_piano.mp4         wild video (320x240, 84 frames)
└── outputs/part1, part2, part3/      created by the scripts (tables, videos, frames)
```
The project root is detected automatically (two folders above each `config.py`); set the environment variable `VSR_ROOT`
if the code lives elsewhere.

## Dependencies

Python 3.8 or newer and a CUDA GPU (CPU works but is very slow).

```bash
pip install torch torchvision numpy opencv-python pandas scipy       # all parts
pip install lpips pytorch-fid                                   # LPIPS / tLPIPS / FID (weights are downloaded on first use)
pip install tensorflow-cpu     # Part 2 only, and only once: converts the official TecoGAN TensorFlow checkpoint
pip install pyiqa matplotlib   # Part 3 only: no-reference metrics (NIQE, IL-NIQE, CLIP-IQA, MUSIQ) and figures
```
Optional: `ffmpeg` (H.264 result videos; without it `mp4v` is used), and the official
[DOVER](https://github.com/VQAssessment/DOVER) repository for the DOVER score (Part 3 README, "Metrics").
No mmcv / mmediting is needed: EDVR, TecoGAN, BasicVSR++ and RealBasicVSR are implemented in plain PyTorch
(deformable convolution through `torchvision.ops.deform_conv2d`).

## Data

* **REDS and Vimeo-90K** (course data) are read from the course server path set in **one place**:
  `DATA_ROOT` in `code/part1/config.py` (currently `/data/disk1/shared/aiaa3201/project1_video_sr`). **Change it to the
  location of the data on your machine**; Parts 2 and 3 import this setting, so nothing else has to be edited. The expected
  sub-folders (`val_sharp`, `val_sharp_bicubic`, `train_sample_sharp`, `train_sample_bicubic`, `vimeo90k_test`) are listed in that file.
* **VideoLQ** (Part 3): put the folder `videoLQ/` directly under the project root, next to `code/`
  (`videoLQ/000/00000000.png … videoLQ/049/…`).

  https://drive.google.com/drive/folders/1-1iJRNdqdFZWOnoUU4xG1Z1QhwsGwMDy
* **Checkpoints**: put each model's file(s) into its folder under `checkpoints/` as shown above; the `*.pth` inside is found
  automatically (TecoGAN needs the one-off conversion described in the Part 2 README).
  
  RealBasicVSR: https://drive.google.com/file/d/1OYR1J2GXE90Zu2gVU5xc0t0P_UmKH7ID

  BasicVSR++: https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth

## Run

Run each part from its own folder; example (see the part READMEs for everything else):

```bash
cd code/part1 && python run_part1.py --dataset reds_val                # → outputs/part1/reds_val/
cd code/part2 && python run_part2.py --dataset reds_val                # → outputs/part2/reds_val/
cd code/part3 && python run_part3.py --dataset videolq                 # → outputs/part3/videolq/
```
All three write the same kind of output: `summary.csv` / `per_clip.csv` / `summary.tex` (metrics), `videos/<method>/<clip>.mp4`
and `frames/<method>/<clip>/*.png`.
