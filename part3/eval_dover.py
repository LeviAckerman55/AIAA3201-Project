"""
eval_dover.py -- DOVER video-quality score (higher is better) for the result videos of run_part3.py, using the
OFFICIAL DOVER repository (https://github.com/VQAssessment/DOVER). Only needed if `--iqa dover` does not work with
your pyiqa version.

Setup (once):   git clone https://github.com/VQAssessment/DOVER ; cd DOVER ; pip install -e . ; and download the
                pretrained weights as described in its README (pretrained_weights/DOVER.pth).
Run:            python eval_dover.py --dover-dir /path/to/DOVER --dataset videolq
It calls DOVER's `evaluate_one_video.py -v <video>` for every outputs/part3/<dataset>/videos/<method>/<clip>.mp4,
keeps the raw output in dover_logs/ and parses the fused overall score (printed as a percentage in [0, 100]; stored
here as a fraction in [0, 1], the scale used in the STAR / SeedVR2 tables). Writes dover.csv (per clip) and
dover_summary.csv (mean per method). NOTE: written against DOVER's README; the parsing may need a tweak if its
output format changed -- check dover_logs/ if scores come out empty.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

import config


def parse_score(text):
    """Prefer the line with the fused / overall score; fall back to the last percentage printed."""
    match = re.search(
        r"Normalized fused overall score\s*"
        r"\(scale in \[0,\s*1\]\):\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        text,
        re.I
    )

    if match is None:
        raise ValueError("DOVER fused overall score not found")

    score = float(match.group(1))

    if not 0 <= score <= 1:
        raise ValueError(f"Invalid DOVER score: {score}")

    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dover-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", nargs="*", default=None, help="default: every folder in videos/ except uncertainty*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.out) if a.out else config.OUT_ROOT / a.dataset
    methods = a.methods or sorted(p.name for p in (root / "videos").iterdir()
                                  if p.is_dir() and not p.name.startswith("uncertainty"))
    (root / "dover_logs").mkdir(exist_ok=True)
    rows = []
    for m in methods:
        for v in sorted((root / "videos" / m).glob("*.mp4")):
            r = subprocess.run([sys.executable, "evaluate_one_video.py", "-v", str(v.resolve()), "--device", "cuda", "-fusion"], cwd=a.dover_dir,
                               capture_output=True, text=True)
            (root / "dover_logs" / f"{m}_{v.stem}.log").write_text(r.stdout + "\n" + r.stderr)
            rows.append({"method": m, "clip": v.stem, "dover": parse_score(r.stdout)})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(root / "dover.csv", index=False)
    df.groupby("method", sort=False)["dover"].mean().to_csv(root / "dover_summary.csv")
    print(df.groupby("method", sort=False)["dover"].mean())


if __name__ == "__main__":
    main()
