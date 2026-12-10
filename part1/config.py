"""
config.py -- central place for every path and constant used by Part 1.

Expected location of this file:  <PROJECT_ROOT>/code/part1/config.py
so PROJECT_ROOT is two directories above this file. You can override it with
the environment variable VSR_ROOT if you keep the code somewhere else:

    export VSR_ROOT=/home/yzhang676/project
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Project layout (matches the folder tree on the course server)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("VSR_ROOT", Path(__file__).resolve().parents[2]))

DATA_ROOT = Path("/data/disk1/shared/aiaa3201/project1_video_sr")
CKPT_ROOT = PROJECT_ROOT / "checkpoints"
OUT_ROOT = PROJECT_ROOT / "outputs" / "part1"

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
# REDS: clip folders (000, 001, ...) each containing 00000000.png ... 00000099.png
REDS_SPLITS = {
    # split name: (LR folder, HR / ground-truth folder)
    "val": (DATA_ROOT / "val_sharp_bicubic", DATA_ROOT / "val_sharp"),
    "train": (DATA_ROOT / "train_sample_bicubic", DATA_ROOT / "train_sample_sharp"),
}

# Vimeo-90K septuplet test set: input/<seq>/<clip>/im1..im7.png (LR, 448x256)
#                               target/<seq>/<clip>/im1..im7.png (HR, 1792x1024)
VIMEO_ROOT = DATA_ROOT / "vimeo90k_test"
VIMEO_LR = VIMEO_ROOT / "low_resolution"
VIMEO_HR = VIMEO_ROOT / "target"

# Frame rates used only when writing the output .mp4 files
FPS = {"reds": 24, "vimeo": 7}

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
SCALE = 4  # every dataset in this project is x4
EDSR_CKPT_DIR = CKPT_ROOT / "EDSR_baseline_x4"  # the *.pth inside is auto-detected
# where train_edsr.py saves the fine-tuned weights (kept apart so the official checkpoint is never touched)
EDSR_FINETUNED_DIR = CKPT_ROOT / "EDSR_finetuned_x4_3000_1e-5"