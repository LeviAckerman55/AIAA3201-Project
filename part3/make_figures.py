"""
make_figures.py -- qualitative comparison figure for the report (no torch needed).

Reads the PNG frames written by run_part3.py (outputs/part3/<dataset>/frames/...) and draws, for one frame of one clip:
  top row   : the hybrid result with the two zoom boxes, the TTA uncertainty heat map, the blending mask
  zoom rows : crop A (most UNCERTAIN region -> generative model) and crop B (a textured but CERTAIN region ->
              fidelity model) for every method
Crop positions are chosen automatically from the mask (override with --box-a X Y / --box-b X Y, HR pixels).

    python make_figures.py --dataset videolq --clip 003 --frame 00000050
    python make_figures.py --dataset videolq --clip 003 --frame 00000050 --methods bicubic basicvsr_pp edvr_reds realbasicvsr hybrid
Needs run_part3.py to have been run with --save-frames-clips covering that clip, with the listed methods + a hybrid.
Output: outputs/part3/<dataset>/figures/<clip>_<frame>.png (+ the individual crops as PNG next to it).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config


def read(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def pick_boxes(mask, ref_rgb, size):
    """Box A: highest mean mask. Box B: lowest mean mask among boxes whose gradient energy is above the median."""
    H, W = mask.shape
    size = min(size, H, W)
    m = cv2.boxFilter(mask.astype(np.float32), -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    g = cv2.boxFilter(grad, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    valid = np.zeros_like(m, bool)  # box centres whose whole box lies inside the image
    valid[size // 2: H - size // 2, size // 2: W - size // 2] = True
    ma = np.where(valid, m, -1)
    ya, xa = np.unravel_index(np.argmax(ma), ma.shape)
    textured = valid & (g > np.median(g[valid]))
    mb = np.where(textured, m, 9)
    yb, xb = np.unravel_index(np.argmin(mb), mb.shape)
    to_xy = lambda y, x: (int(x - size // 2), int(y - size // 2))  # noqa: E731
    return to_xy(ya, xa), to_xy(yb, xb), size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--frame", required=True, help="frame stem, e.g. 00000050")
    ap.add_argument("--methods", nargs="+", default=["bicubic", "basicvsr_pp", "realbasicvsr", "hybrid"])
    ap.add_argument("--tag", default="", choices=["", "_edvr"], help="'_edvr': use the uncertainty / mask of hybrid_edvr")
    ap.add_argument("--patch", type=int, default=128, help="crop size in HR pixels")
    ap.add_argument("--box-a", nargs=2, type=int, default=None)
    ap.add_argument("--box-b", nargs=2, type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = Path(a.out) if a.out else config.OUT_ROOT / a.dataset
    fr = lambda m: root / "frames" / m / a.clip / f"{a.frame}.png"  # noqa: E731
    imgs = {m: read(fr(m)) for m in a.methods}
    heat, mask = read(fr("uncertainty" + a.tag)), read(fr("mask" + a.tag))[..., 0] / 255.0
    ref = imgs[a.methods[0]]
    box_a, box_b, s = pick_boxes(mask, ref, a.patch)
    if a.box_a:
        box_a = tuple(a.box_a)
    if a.box_b:
        box_b = tuple(a.box_b)
    boxes = {"A (uncertain)": (box_a, "red"), "B (certain)": (box_b, "cyan")}
    crop = lambda im, b: im[b[1]:b[1] + s, b[0]:b[0] + s]  # noqa: E731

    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    n = len(a.methods)
    fig = plt.figure(figsize=(3.2 * max(n, 3), 3.2 * 1.9))
    gs = fig.add_gridspec(3, max(n, 3), height_ratios=[1.6, 1, 1], hspace=0.08, wspace=0.03)
    top = [("hybrid (" + a.methods[-1] + ")", imgs[a.methods[-1]]), ("TTA uncertainty", heat),
           ("blending mask (white = generative)", np.repeat((mask * 255).astype(np.uint8)[..., None], 3, 2))]
    for i, (title, im) in enumerate(top):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        for (x, y), c in [(v[0], v[1]) for v in boxes.values()]:
            ax.add_patch(plt.Rectangle((x, y), s, s, fill=False, ec=c, lw=2))
    for r, (label, (b, c)) in enumerate(boxes.items(), start=1):
        for i, m in enumerate(a.methods):
            ax = fig.add_subplot(gs[r, i])
            ax.imshow(crop(imgs[m], b))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(c); sp.set_linewidth(2)
            if r == 1:
                ax.set_title(m, fontsize=10)
            if i == 0:
                ax.set_ylabel(label, fontsize=9)
            cv2.imwrite(str(fig_dir / f"{a.clip}_{a.frame}_{label[0]}_{m}.png"),
                        cv2.cvtColor(crop(imgs[m], b), cv2.COLOR_RGB2BGR))
    out = fig_dir / f"{a.clip}_{a.frame}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}; boxes A={box_a} B={box_b} size={s}")


if __name__ == "__main__":
    main()
