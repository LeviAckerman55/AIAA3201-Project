"""
train_tecogan.py -- (optional) short fine-tuning of the TecoGAN generator on the REDS train sample.

Part 2 only requires the released TecoGAN model for inference, and training a GAN is explicitly not required.
This script is a deliberately small, GENERATOR-ONLY fine-tuning of the recurrent network (no discriminator, no
VGG/feature loss), following exactly the protocol of Part 1's train_edsr.py:

    * Start from the released weights and fine-tune with a small learning rate.
    * train sample = 20 REDS clips (000-019). The LAST --val-clips of them (default 4) are held out and only used
      to monitor the metrics and to pick the best checkpoint; the rest are used for training. The REDS validation set
      and Vimeo-90K are never touched, so report the fine-tuned model (`--methods tecogan_ft`) on those.
    * Iteration 0 (= the released weights) is evaluated first and logged; the best held-out model is saved in the
      format {'params': state_dict} into checkpoints/TecoGAN_finetuned_x4/ (the released checkpoint is never modified).

A training step
    1. the DataLoader reads `--batch-seqs` sequences of `--seq-len` consecutive frame pairs (LR + HR),
    2. from every sequence it cuts `--patches-per-seq` random aligned patches (the same crop in every frame), with random
       flips and random temporal reversal,
    3. the recurrent generator is unrolled over the sequence (first frame: zero "previous" frame, as at inference) and
       loss = w_pixel * L1(SR_t, HR_t)  +  w_temporal * L1((SR_t - SR_{t-1}) - (HR_t - HR_{t-1}))  [+ w_lpips * LPIPS].
       The temporal term asks the *change* between consecutive output frames to match the change in the ground truth, which
       penalises flicker without needing optical flow. Adam + cosine decay, gradient clipping (recurrent nets can blow up).

Expect a trade-off: a pixel-wise fine-tune pushes the GAN model towards distortion-oriented behaviour (higher PSNR, smoother
textures, possibly worse LPIPS). Which one wins is itself a result worth reporting: use --select-by lpips to keep the model
with the best held-out LPIPS instead of PSNR, or --w-lpips > 0 to keep a perceptual term in the loss (needs `pip install lpips`).

Usage (run from <project>/code/part2/):
    python train_tecogan.py                             # 2000 iterations, lr 1e-5
    python train_tecogan.py --iters 5000 --w-lpips 0.1 --select-by lpips
    python run_part2.py --dataset reds_val --methods tecogan tecogan_ft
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config
import datasets
from metrics import PerceptualMetrics, psnr
from tecogan import default_tecogan_ckpt, load_tecogan, tecogan_infer_sequence
from train_edsr import infinite  # Part 1: endless iterator over a DataLoader
from vsr_methods import to_tensor_clip, to_uint8


# ==========================================================================
# Data: random aligned LR/HR patch sequences with augmentation
# ==========================================================================
class SequencePatchDataset(Dataset):
    """One item = `seq_len` consecutive frame pairs of one clip; several patch sequences are cut from every item."""

    def __init__(self, clips, seq_len: int, patch: int, scale: int, patches_per_seq: int):
        self.items = []  # (LR paths, HR paths) of every window of seq_len consecutive frames inside a clip
        for c in clips:
            for t in range(0, len(c.lr_paths) - seq_len + 1):
                self.items.append((c.lr_paths[t:t + seq_len], c.hr_paths[t:t + seq_len]))
        self.p, self.s, self.k = patch, scale, patches_per_seq

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _augment(lp: np.ndarray, hp: np.ndarray):
        """lp: (T, p, p, 3), hp: (T, P, P, 3). Same flips for LR and HR, random temporal reversal."""
        if random.random() < 0.5:
            lp, hp = lp[:, :, ::-1], hp[:, :, ::-1]   # horizontal flip
        if random.random() < 0.5:
            lp, hp = lp[:, ::-1], hp[:, ::-1]         # vertical flip
        if random.random() < 0.5:
            lp, hp = lp[::-1], hp[::-1]               # play the sequence backwards
        return np.ascontiguousarray(lp), np.ascontiguousarray(hp)

    def __getitem__(self, i):
        lr_paths, hr_paths = self.items[i]
        lrs = [datasets.read_image(p) for p in lr_paths]
        hrs = [datasets.read_image(p) for p in hr_paths]
        h, w = lrs[0].shape[:2]
        lr_out, hr_out = [], []
        for _ in range(self.k):
            y, x = random.randint(0, h - self.p), random.randint(0, w - self.p)               # LR top-left corner
            lp = np.stack([f[y:y + self.p, x:x + self.p] for f in lrs])
            hp = np.stack([f[y * self.s:(y + self.p) * self.s, x * self.s:(x + self.p) * self.s] for f in hrs])
            lp, hp = self._augment(lp, hp)
            lr_out.append(lp)
            hr_out.append(hp)
        to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 1, 4, 2, 3).float() / 255.0  # noqa: E731
        return to_t(lr_out), to_t(hr_out)  # (K, T, 3, p, p), (K, T, 3, P, P)


def collate(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


# ==========================================================================
# Validation on held-out clips (full-size recurrent inference on the first frames of each clip)
# ==========================================================================
@torch.no_grad()
def validate(model, val_clips, device, val_frames: int, scale: int, perc: PerceptualMetrics):
    """Mean PSNR (and LPIPS if available) of the model, and PSNR of bicubic, over the first `val_frames` frames."""
    model.eval()
    p_model, p_bicubic, l_model = [], [], []
    for clip in val_clips:
        lr = [datasets.read_image(p) for p in clip.lr_paths[:val_frames]]
        hr = [datasets.read_image(p) for p in clip.hr_paths[:val_frames]]
        sr = [to_uint8(o) for o in tecogan_infer_sequence(model, to_tensor_clip(lr), device)]
        for s, g, l in zip(sr, hr, lr):
            bic = cv2.resize(l, (l.shape[1] * scale, l.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
            p_model.append(psnr(s, g))
            p_bicubic.append(psnr(bic, g))
            if perc.available:
                l_model.append(perc.distance(s, g))
    model.train()
    return float(np.mean(p_model)), float(np.mean(p_bicubic)), (float(np.mean(l_model)) if l_model else float("nan"))


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune the TecoGAN generator on the REDS train sample (no discriminator)")
    p.add_argument("--iters", type=int, default=2000, help="number of optimisation steps")
    p.add_argument("--lr", type=float, default=1e-5, help="initial learning rate (cosine decay to 1%%)")
    p.add_argument("--init-ckpt", default=None, help="weights to start from (default: released TecoGAN checkpoint)")
    p.add_argument("--degradation", default=config.TECOGAN_DEGRADATION, choices=["BI", "BD"])
    p.add_argument("--flow-order", default="curr_prev", choices=["curr_prev", "prev_curr"],
                   help="same meaning as in run_part2.py; must match what worked at inference")
    p.add_argument("--patch", type=int, default=64, help="LR patch size, multiple of 8 (HR patch = 4x)")
    p.add_argument("--seq-len", type=int, default=7, help="frames unrolled per training sequence")
    p.add_argument("--batch-seqs", type=int, default=2, help="sequences read per step")
    p.add_argument("--patches-per-seq", type=int, default=2, help="patch sequences cut from each one (batch = product)")
    p.add_argument("--w-pixel", type=float, default=1.0)
    p.add_argument("--w-temporal", type=float, default=1.0, help="weight of the frame-difference consistency loss")
    p.add_argument("--w-lpips", type=float, default=0.0, help="weight of an LPIPS term (needs the lpips package)")
    p.add_argument("--clip-grad", type=float, default=1.0, help="max gradient norm (0 = off)")
    p.add_argument("--val-clips", type=int, default=4, help="hold out the last N train clips for validation")
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-frames", type=int, default=20, help="validate on the first N frames of each held-out clip")
    p.add_argument("--select-by", default="psnr", choices=["psnr", "lpips"], help="criterion for the saved best model")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="mixed-precision (fp16) training on GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output folder (default: checkpoints/TecoGAN_finetuned_x4)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    assert args.patch % 8 == 0, "--patch must be a multiple of 8 (the flow network down-samples 3 times)"
    device = torch.device(args.device)
    out_dir = Path(args.out) if args.out else config.TECOGAN_FINETUNED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- model: released weights ----
    init = args.init_ckpt or default_tecogan_ckpt()
    print(f"initialising from {init}")
    model, cfg = load_tecogan(init, device, args.degradation, args.flow_order)
    model.train()
    print(f"TecoGAN config: {cfg}")

    perc = PerceptualMetrics(device, enable=True)  # LPIPS is always logged when the package is installed
    if (args.w_lpips > 0 or args.select_by == "lpips") and not perc.available:
        raise SystemExit("--w-lpips / --select-by lpips need the lpips package: pip install lpips")

    # ---- data split: first clips -> train, last clips -> held-out validation ----
    clips = datasets.get_reds_clips("train")
    assert len(clips) > args.val_clips >= 1, f"need more than {args.val_clips} train clips, found {len(clips)}"
    train_clips, val_clips = clips[:-args.val_clips], clips[-args.val_clips:]
    print(f"train clips: {[c.name for c in train_clips]}\nheld-out clips: {[c.name for c in val_clips]}")

    ds = SequencePatchDataset(train_clips, args.seq_len, args.patch, config.SCALE, args.patches_per_seq)
    loader = DataLoader(ds, batch_size=args.batch_seqs, shuffle=True, num_workers=args.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    batches = infinite(loader)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    cosine = lambda it: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * it / args.iters))  # noqa: E731  1.0 -> 0.01
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    def score(psnr_v, lpips_v):  # larger is better
        return psnr_v if args.select_by == "psnr" else -lpips_v

    # ---- baseline numbers before any update (iteration 0 = released weights) ----
    v_psnr, v_bic, v_lpips = validate(model, val_clips, device, args.val_frames, config.SCALE, perc)
    print(f"[iter 0] held-out PSNR: model {v_psnr:.3f} dB | bicubic {v_bic:.3f} dB | LPIPS {v_lpips:.4f}")
    log = [{"iter": 0, "loss": "", "val_psnr": v_psnr, "bicubic_psnr": v_bic, "val_lpips": v_lpips}]

    def save(it, val_psnr):
        torch.save({"params": model.state_dict(), "iter": it, "val_psnr": val_psnr},
                   out_dir / "TecoGAN_finetuned_best.pth")

    best = score(v_psnr, v_lpips)
    save(0, v_psnr)  # so that the folder always holds a loadable file (the starting weights at worst)

    # ---- training loop ----
    run_loss, n_loss, t0 = 0.0, 0, time.time()
    for it in range(1, args.iters + 1):
        lr_b, hr_b = next(batches)                                     # (B, T, 3, p, p), (B, T, 3, 4p, 4p)
        lr_b, hr_b = lr_b.to(device, non_blocking=True), hr_b.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            sr = model.forward_sequence(lr_b)                          # recurrent unroll over the sequence
            loss = args.w_pixel * F.l1_loss(sr, hr_b)
            if args.w_temporal > 0:                                    # match the frame-to-frame change of the ground truth
                loss = loss + args.w_temporal * F.l1_loss(sr[:, 1:] - sr[:, :-1], hr_b[:, 1:] - hr_b[:, :-1])
            if args.w_lpips > 0:
                loss = loss + args.w_lpips * perc.net(sr.flatten(0, 1).float() * 2 - 1,
                                                      hr_b.flatten(0, 1).float() * 2 - 1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.clip_grad > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        n_loss += 1

        if it % args.val_every == 0 or it == args.iters:
            v_psnr, v_bic, v_lpips = validate(model, val_clips, device, args.val_frames, config.SCALE, perc)
            mean_loss = run_loss / n_loss   # average training loss since the previous validation
            flag = ""
            if score(v_psnr, v_lpips) > best:
                best = score(v_psnr, v_lpips)
                save(it, v_psnr)
                flag = "  <- new best, saved"
            print(f"[iter {it}/{args.iters}] loss {mean_loss:.4f} | held-out PSNR {v_psnr:.3f} dB (bicubic {v_bic:.3f}) "
                  f"| LPIPS {v_lpips:.4f} | {time.time() - t0:.0f}s{flag}")
            log.append({"iter": it, "loss": mean_loss, "val_psnr": v_psnr, "bicubic_psnr": v_bic, "val_lpips": v_lpips})
            run_loss, n_loss = 0.0, 0

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "loss", "val_psnr", "bicubic_psnr", "val_lpips"])
        w.writeheader(); w.writerows(log)
    print(f"\nbest held-out {args.select_by}: see train_log.csv (iteration 0 / released weights: "
          f"PSNR {log[0]['val_psnr']:.3f} dB, LPIPS {log[0]['val_lpips']:.4f})")
    print(f"checkpoint: {out_dir / 'TecoGAN_finetuned_best.pth'}")
    if best <= score(log[0]["val_psnr"], log[0]["val_lpips"]) + 1e-9:
        print("Fine-tuning did not beat the released weights on the held-out clips by the chosen criterion; the saved "
              "file is the starting model. Try a different --lr / --iters / --select-by, and say so in the report.")


if __name__ == "__main__":
    main()