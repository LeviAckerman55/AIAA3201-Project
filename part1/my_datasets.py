"""
datasets.py -- locating clips and reading / writing frames and videos.

All frames are handled as uint8 RGB numpy arrays of shape (H, W, 3).
A `Clip` bundles the LR frame paths, the HR (ground-truth) frame paths when they exist,
and the frame rate used when writing the result video.

Supported sources
    reds_val / reds_train : REDS clips, <split>_bicubic/<clip>/%08d.png  <->  <split>_sharp/<clip>/%08d.png
    vimeo                 : Vimeo-90K septuplets: input/<seq>/<clip>/im1..7.png are fed, only im4 is scored
                            against target/<seq>/<clip>/im4.png (the only ground-truth frame available)
    wild                  : your own video file (or a folder of frames); no ground truth
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ==========================================================================
# Image / video I/O
# ==========================================================================
def read_image(path) -> np.ndarray:
    """Read an image file as uint8 RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image(path, img: np.ndarray) -> None:
    """Write a uint8 RGB image (creates parent folders)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def list_images(folder) -> List[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def read_video(path, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """Decode a video file into a list of uint8 RGB frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def write_video(path, frames: Sequence[np.ndarray], fps: float) -> None:
    """
    Write RGB frames to an .mp4 file.
    OpenCV only produces the 'mp4v' codec, which many players / browsers cannot show,
    so if ffmpeg is installed the file is re-encoded to H.264 (yuv420p) afterwards.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()

    if shutil.which("ffmpeg"):
        tmp = path.with_suffix(".tmp.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(tmp)]
        if subprocess.run(cmd).returncode == 0:
            tmp.replace(path)
        elif tmp.exists():
            tmp.unlink()


# ==========================================================================
# Clip description
# ==========================================================================
@dataclass
class Clip:
    name: str
    fps: float
    lr_paths: List[Path] = field(default_factory=list)   # LR frame files (empty for video input)
    hr_paths: List[Path] = field(default_factory=list)   # GT frame files (empty if no ground truth)
    video_path: Optional[Path] = None                    # set for wild video input
    max_frames: Optional[int] = None
    # If set, the ground truth is a SINGLE frame (hr_paths has one entry) that belongs to output frame number
    # `eval_idx`. All LR frames are still fed to the method, but only that output frame is scored, and the
    # temporal metrics (tLPIPS, FID) are skipped. Used for Vimeo-90K: feed im1..im7, score im4 vs target/im4.png.
    eval_idx: Optional[int] = None

    @property
    def has_gt(self) -> bool:
        return len(self.hr_paths) > 0

    def load_lr(self) -> List[np.ndarray]:
        if self.video_path is not None:
            return read_video(self.video_path, self.max_frames)
        return [read_image(p) for p in self.lr_paths]

    def load_hr(self) -> Optional[List[np.ndarray]]:
        return [read_image(p) for p in self.hr_paths] if self.has_gt else None

    def frame_names(self, n: int) -> List[str]:
        """File stems used when saving individual output frames."""
        if self.lr_paths:
            return [p.stem for p in self.lr_paths]
        return [f"{i:08d}" for i in range(n)]


def _subsample_evenly(items: list, k: int) -> list:
    """Pick k items spread evenly over the list (keeps clip selection reproducible)."""
    if k is None or k >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


# ==========================================================================
# Dataset-specific clip discovery
# ==========================================================================
def get_reds_clips(split: str = "val", clip_names: Optional[Sequence[str]] = None,
                   max_clips: Optional[int] = None, max_frames: Optional[int] = None) -> List[Clip]:
    """REDS: clip '027' pairs LR <split>_bicubic/027 with HR <split>_sharp/027, frame by frame."""
    lr_root, hr_root = config.REDS_SPLITS[split]
    names = sorted(p.name for p in lr_root.iterdir() if p.is_dir())
    if clip_names:
        missing = set(clip_names) - set(names)
        if missing:
            raise ValueError(f"Clips not found in {lr_root}: {sorted(missing)}")
        names = [n for n in names if n in set(clip_names)]
    names = _subsample_evenly(names, max_clips)

    clips = []
    for n in names:
        lr = list_images(lr_root / n)[:max_frames]
        hr = list_images(hr_root / n)[:max_frames]
        assert len(lr) == len(hr), f"REDS clip {n}: {len(lr)} LR vs {len(hr)} HR frames"
        clips.append(Clip(n, config.FPS["reds"], lr, hr))
    return clips


VIMEO_CENTER = "im4"  # the only frame that has a ground truth in this copy of Vimeo-90K


def get_vimeo_clips(max_clips: Optional[int] = None) -> List[Clip]:
    """
    Vimeo-90K septuplets. The method is given all seven LR frames input/<seq>/<clip>/im1..im7.png, but the
    target/ folder only holds the centre frame, so evaluation compares the SR of im4 with target/<seq>/<clip>/im4.png.
    (No max_frames option here: truncating the input would move / remove the centre frame.)
    """
    clip_dirs = [(s.name, c.name) for s in sorted(config.VIMEO_LR.iterdir()) if s.is_dir()
                 for c in sorted(s.iterdir()) if c.is_dir()]
    clip_dirs = _subsample_evenly(clip_dirs, max_clips)

    clips = []
    for seq, sub in clip_dirs:
        lr = list_images(config.VIMEO_LR / seq / sub)                       # im1 ... im7, all fed to the method
        centre = [i for i, p in enumerate(lr) if p.stem == VIMEO_CENTER]
        hr = config.VIMEO_HR / seq / sub / f"{VIMEO_CENTER}.png"
        assert len(lr) == 7 and centre, f"Vimeo clip {seq}/{sub}: expected im1..im7 in input/, found {[p.name for p in lr]}"
        assert hr.exists(), f"Vimeo clip {seq}/{sub}: missing ground truth {hr}"
        clips.append(Clip(f"{seq}_{sub}", config.FPS["vimeo"], lr, [hr], eval_idx=centre[0]))
    return clips


def get_wild_clip(path, max_frames: Optional[int] = None, fps: Optional[float] = None) -> List[Clip]:
    """Your own footage: a video file or a folder of frames. There is no ground truth."""
    path = Path(path)
    if path.is_dir():
        return [Clip(path.name, fps or 24, list_images(path)[:max_frames])]
    cap = cv2.VideoCapture(str(path))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.release()
    return [Clip(path.stem, fps or video_fps, video_path=path, max_frames=max_frames)]