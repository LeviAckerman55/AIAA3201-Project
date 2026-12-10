"""
videolq.py -- the VideoLQ dataset (Chan et al., RealBasicVSR): 50 real-world low-quality clips (internet videos with
unknown noise / blur / compression), 100 frames each, NO ground truth.

    <PROJECT_ROOT>/videoLQ/<clip>/00000000.png ... 00000099.png      (clips 000 ... 049)

A VideoLQ `Clip` therefore has no hr_paths: only reference-free metrics (noref_metrics.py), runtime and the output
videos are produced for it, exactly like the 'wild' video of Parts 1 / 2.
"""
from typing import List, Optional, Sequence

import config
from my_datasets import Clip, _subsample_evenly, list_images  # Part 1


def get_videolq_clips(clip_names: Optional[Sequence[str]] = None, max_clips: Optional[int] = None,
                      max_frames: Optional[int] = None) -> List[Clip]:
    root = config.VIDEOLQ_ROOT
    if not root.exists():
        raise FileNotFoundError(f"VideoLQ folder {root} does not exist (expected <project>/videoLQ/<clip>/*.png)")
    names = sorted(p.name for p in root.iterdir() if p.is_dir())
    if clip_names:
        missing = set(clip_names) - set(names)
        if missing:
            raise ValueError(f"Clips not found in {root}: {sorted(missing)}")
        names = [n for n in names if n in set(clip_names)]
    names = _subsample_evenly(names, max_clips)

    clips = []
    for n in names:
        frames = list_images(root / n)[:max_frames]
        if not frames:
            raise FileNotFoundError(f"No images in {root / n}")
        clips.append(Clip(n, config.FPS["videolq"], frames))  # no hr_paths -> no ground truth
    return clips
