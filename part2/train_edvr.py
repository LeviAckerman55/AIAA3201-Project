"""
train_edvr.py -- (optional) patch-based fine-tuning of EDVR-L (REDS, 5 frames) on the REDS train sample.

Part 2 only requires the official checkpoint for inference; this script is the optional "fine-tuning on a small
subset". It follows exactly the protocol of Part 1's train_edsr.py:

    * Start from the official EDVR_REDS_SR_L weights and fine-tune with a small learning rate.
    * train sample = 20 REDS clips (000-019). The LAST --val-clips of them (default 4) are held out and only used
      to monitor PSNR and to pick the best checkpoint; the rest are used for training. The REDS validation set
      (val_sharp*) and Vimeo-90K are never touched, so report the fine-tuned model (`--methods edvr_reds_ft`) on those.
    * Iteration 0 (= the official weights) is evaluated first and logged, so you can see whether fine-tuning helped;
      the best held-out model is saved in BasicSR format ({'params': state_dict}) into
      checkpoints/EDVR_REDS_finetuned_x4/ (the official checkpoint is never modified).

A training step
    1. the DataLoader reads `--batch-windows` windows of 5 consecutive LR frames + the HR centre frame,
    2. from every window it cuts `--patches-per-window` random aligned patches (LR p x p in all 5 frames  <->  HR 4p x 4p
       of the centre frame) with random flips / 90-degree rotations (identical for all frames),
    3. EDVR predicts the centre frame; loss = Charbonnier (a smooth L1) against the HR patch; Adam + cosine decay.
Every --val-every steps the held-out frames are super-resolved at full size with the same sliding window as in
inference, and the mean PSNR is computed (bicubic is logged for reference).

Caveat: the official REDS model was trained on (nearly) all REDS clips, so the held-out train clips are probably not
"unseen" for the *starting* weights; compare iteration 0 vs the best iteration (same clips), and report final numbers
on reds_val / Vimeo as in Part 1. EDVR-L is large: if you run out of GPU memory lower --patch, --batch-windows or
--patches-per-window.

Usage (run from <project>/code/part2/):
    python train_edvr.py                           # 2000 iterations, lr 1e-5
    python train_edvr.py --iters 5000 --lr 2e-5
    python run_part2.py --dataset reds_val --methods edvr_reds edvr_reds_ft
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config
import datasets
from edvr import default_edvr_ckpt, edvr_infer_frame, load_edvr
from metrics import psnr
from train_edsr import infinite  # Part 1: endless iterator over a DataLoader
from vsr_methods import to_tensor_clip, to_uint8


# ==========================================================================
# Data: random aligned (5 LR frames -> HR centre frame) patches with augmentation
# ==========================================================================
class WindowPatchDataset(Dataset):
    """One item = one window of `num_frame` consecutive frames; several patches are cut from every window read."""

    def __init__(self, clips, num_frame: int, patch: int, scale: int, patches_per_window: int):
        half = num_frame // 2
        self.items = []  # (LR paths of the window, HR path of its centre frame); windows never cross a clip border
        for c in clips:
            for t in range(half, len(c.lr_paths) - half):
                self.items.append((c.lr_paths[t - half:t + half + 1], c.hr_paths[t]))
        self.p, self.s, self.k = patch, scale, patches_per_window

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _augment(lp: np.ndarray, hp: np.ndarray):
        """lp: (T, p, p, 3) window patch, hp: (P, P, 3). Same random flip / rotation for both (8 dihedral transforms)."""
        if random.random() < 0.5:
            lp, hp = lp[:, :, ::-1], hp[:, ::-1]      # horizontal flip
        if random.random() < 0.5:
            lp, hp = lp[:, ::-1], hp[::-1]            # vertical flip
        r = random.randint(0, 3)
        if r:
            lp, hp = np.rot90(lp, r, axes=(1, 2)), np.rot90(hp, r, axes=(0, 1))
        return np.ascontiguousarray(lp), np.ascontiguousarray(hp)

    def __getitem__(self, i):
        lr_paths, hr_path = self.items[i]
        lrs = [datasets.read_image(p) for p in lr_paths]
        hr = datasets.read_image(hr_path)
        h, w = lrs[0].shape[:2]
        lr_out, hr_out = [], []
        for _ in range(self.k):
            y, x = random.randint(0, h - self.p), random.randint(0, w - self.p)            # LR top-left corner
            lp = np.stack([f[y:y + self.p, x:x + self.p] for f in lrs])                    # same crop in every frame
            hp = hr[y * self.s:(y + self.p) * self.s, x * self.s:(x + self.p) * self.s]    # matching HR region
            lp, hp = self._augment(lp, hp)
            lr_out.append(lp)
            hr_out.append(hp)
        lr_t = torch.from_numpy(np.stack(lr_out)).permute(0, 1, 4, 2, 3).float() / 255.0   # (K, T, 3, p, p)
        hr_t = torch.from_numpy(np.stack(hr_out)).permute(0, 3, 1, 2).float() / 255.0      # (K, 3, P, P)
        return lr_t, hr_t


def collate(batch):
    """Merge (windows x patches) into one flat batch of samples."""
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


def charbonnier(pred, target, eps: float = 1e-6):
    """Smooth L1 used for EDVR training: mean sqrt((x - y)^2 + eps)."""
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps))


# ==========================================================================
# Validation on held-out clips (full frames, same sliding window as inference)
# ==========================================================================
@torch.no_grad()
def validate(model, val_clips, device, frame_step: int, scale: int, padding: str):
    """Mean RGB PSNR of the model, and of plain bicubic as a reference, on every `frame_step`-th held-out frame."""
    model.eval()
    p_model, p_bicubic = [], []
    for clip in val_clips:
        lr_frames = [datasets.read_image(p) for p in clip.lr_paths]
        frames = to_tensor_clip(lr_frames)
        for t in range(0, len(lr_frames), frame_step):
            hr = datasets.read_image(clip.hr_paths[t])
            sr = to_uint8(edvr_infer_frame(model, frames, t, device, padding))
            lr = lr_frames[t]
            bic = cv2.resize(lr, (lr.shape[1] * scale, lr.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
            p_model.append(psnr(sr, hr))
            p_bicubic.append(psnr(bic, hr))
    model.train()
    return float(np.mean(p_model)), float(np.mean(p_bicubic))


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune EDVR-L (REDS) on the REDS train sample")
    p.add_argument("--iters", type=int, default=2000, help="number of optimisation steps")
    p.add_argument("--lr", type=float, default=1e-5, help="initial learning rate (cosine decay to 1%%)")
    p.add_argument("--dcn-lr-mul", type=float, default=1.0, help="learning-rate multiplier of the deformable-conv parameters")
    p.add_argument("--init-ckpt", default=None, help="weights to start from (default: official EDVR_REDS_SR_L checkpoint)")
    p.add_argument("--patch", type=int, default=64, help="LR patch size (HR patch = 4x)")
    p.add_argument("--batch-windows", type=int, default=2, help="5-frame windows read per step")
    p.add_argument("--patches-per-window", type=int, default=2, help="patches cut from each window (batch = product)")
    p.add_argument("--val-clips", type=int, default=4, help="hold out the last N train clips for validation")
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-frame-step", type=int, default=20, help="validate on every N-th frame of the held-out clips")
    p.add_argument("--padding", default="reflection_circle", choices=["reflection_circle", "reflection", "replicate"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="mixed-precision (fp16) training on GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output folder (default: checkpoints/EDVR_REDS_finetuned_x4)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out) if args.out else config.EDVR_FINETUNED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- model: official weights; the number of frames is read from the checkpoint ----
    init = args.init_ckpt or default_edvr_ckpt("reds")
    print(f"initialising from {init}")
    model, cfg = load_edvr(init, device)
    model.train()
    print(f"EDVR config: {cfg}")

    # ---- data split: first clips -> train, last clips -> held-out validation ----
    clips = datasets.get_reds_clips("train")
    assert len(clips) > args.val_clips >= 1, f"need more than {args.val_clips} train clips, found {len(clips)}"
    train_clips, val_clips = clips[:-args.val_clips], clips[-args.val_clips:]
    print(f"train clips: {[c.name for c in train_clips]}\nheld-out clips: {[c.name for c in val_clips]}")

    ds = WindowPatchDataset(train_clips, cfg["num_frame"], args.patch, config.SCALE, args.patches_per_window)
    loader = DataLoader(ds, batch_size=args.batch_windows, shuffle=True, num_workers=args.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    batches = infinite(loader)

    # ---- optimiser (the deformable-conv parameters can get their own learning-rate multiplier) ----
    dcn = [p for n, p in model.named_parameters() if "dcn" in n]
    rest = [p for n, p in model.named_parameters() if "dcn" not in n]
    opt = torch.optim.Adam([{"params": rest, "lr": args.lr}, {"params": dcn, "lr": args.lr * args.dcn_lr_mul}])
    cosine = lambda it: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * it / args.iters))  # noqa: E731  1.0 -> 0.01
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    # ---- baseline numbers before any update (iteration 0 = official weights) ----
    v_model, v_bic = validate(model, val_clips, device, args.val_frame_step, config.SCALE, args.padding)
    print(f"[iter 0] held-out PSNR: model {v_model:.3f} dB | bicubic {v_bic:.3f} dB")
    log = [{"iter": 0, "loss": "", "val_psnr": v_model, "bicubic_psnr": v_bic}]

    def save(it, val):
        torch.save({"params": model.state_dict(), "iter": it, "val_psnr": val},
                   out_dir / "EDVR_Vimeo90K_SR_L_finetuned_best.pth")

    best = v_model
    save(0, v_model)  # so that the folder always holds a loadable file (the starting weights at worst)

    # ---- training loop ----
    run_loss, n_loss, t0 = 0.0, 0, time.time()
    for it in range(1, args.iters + 1):
        lr_b, hr_b = next(batches)
        lr_b, hr_b = lr_b.to(device, non_blocking=True), hr_b.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            loss = charbonnier(model(lr_b), hr_b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        n_loss += 1

        if it % args.val_every == 0 or it == args.iters:
            v_model, v_bic = validate(model, val_clips, device, args.val_frame_step, config.SCALE, args.padding)
            mean_loss = run_loss / n_loss   # average training loss since the previous validation
            flag = ""
            if v_model > best:
                best = v_model
                save(it, v_model)
                flag = "  <- new best, saved"
            print(f"[iter {it}/{args.iters}] loss {mean_loss:.4f} | held-out PSNR {v_model:.3f} dB "
                  f"(bicubic {v_bic:.3f}) | {time.time() - t0:.0f}s{flag}")
            log.append({"iter": it, "loss": mean_loss, "val_psnr": v_model, "bicubic_psnr": v_bic})
            run_loss, n_loss = 0.0, 0

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "loss", "val_psnr", "bicubic_psnr"])
        w.writeheader(); w.writerows(log)
    print(f"\nbest held-out PSNR {best:.3f} dB (iteration-0 / official: {log[0]['val_psnr']:.3f} dB)")
    print(f"checkpoint: {out_dir / 'EDVR_Vimeo90K_SR_L_finetuned_best.pth'}")
    if best <= log[0]["val_psnr"] + 1e-9:
        print("Fine-tuning did not beat the official weights on the held-out clips; the saved file is the "
              "starting model. Try a different --lr / --iters, and say so in the report.")


if __name__ == "__main__":
    main()