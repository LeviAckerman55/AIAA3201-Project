"""
train_edsr.py -- (optional) patch-based fine-tuning of EDSR-baseline x4 on the REDS train sample.

Part 1 only requires the pretrained checkpoint for inference; this script is the "small patch-based training
run" the project description mentions as optional. By default it STARTS FROM THE OFFICIAL WEIGHTS and fine-tunes
them with a small learning rate (use --from-scratch to train from random initialisation instead, which will
need far more iterations than 20 clips can support).

Data protocol (so that nothing you report was seen during training)
    * train sample = 20 REDS clips (000-019). The LAST --val-clips of them (default 4) are held out and only
      used to monitor PSNR and to pick the best checkpoint. The rest are used for training.
    * The REDS validation set (val_sharp*) and Vimeo-90K are never touched here, so report the fine-tuned model
      (`--methods edsr_ft`) on those, NOT on reds_train (which contains its training clips).

How a training step works
    1. a DataLoader reads `--batch-frames` full REDS frame pairs (LR 320x180, HR 1280x720) from disk,
    2. from every pair it cuts `--patches-per-frame` random aligned patches (LR p x p  <->  HR 4p x 4p),
       applies random flips / 90-degree rotations (the same on LR and HR), and returns them as one batch,
    3. EDSR upsamples the LR patches, the loss is L1 against the HR patches, Adam + cosine learning-rate decay.
    Every --val-every steps, full frames of the held-out clips are upscaled and the mean PSNR is computed; the
    best model is saved in BasicSR format ({'params': state_dict}) so `run_part1.py --ckpt` can load it.

Usage (run from <project>/code/part1/):
    python train_edsr.py                           # fine-tune: 3000 iterations, lr 1e-5
    python train_edsr.py --iters 10000 --lr 5e-5   # longer / larger step
    python run_part1.py --dataset reds_val --methods bicubic edsr edsr_ft
"""
import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config
import my_datasets as my_datasets
from edsr import EDSR, find_checkpoint, load_edsr
from metrics import psnr


# ==========================================================================
# Data: random aligned LR/HR patches with augmentation
# ==========================================================================
class PatchDataset(Dataset):
    """
    One item = one REDS frame pair. Reading a 720p PNG is far more expensive than cropping it, so several
    patches are taken from every frame that is read.
    """

    def __init__(self, clips, patch: int, scale: int, patches_per_frame: int):
        self.pairs = [(lr, hr) for c in clips for lr, hr in zip(c.lr_paths, c.hr_paths)]
        self.p, self.s, self.k = patch, scale, patches_per_frame

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _augment(lr: np.ndarray, hr: np.ndarray):
        """Same random flip / rotation for both images (8 dihedral transforms)."""
        if random.random() < 0.5:
            lr, hr = lr[:, ::-1], hr[:, ::-1]      # horizontal flip
        if random.random() < 0.5:
            lr, hr = lr[::-1], hr[::-1]            # vertical flip
        r = random.randint(0, 3)
        if r:
            lr, hr = np.rot90(lr, r), np.rot90(hr, r)
        return np.ascontiguousarray(lr), np.ascontiguousarray(hr)

    def __getitem__(self, i):
        lr_path, hr_path = self.pairs[i]
        lr, hr = my_datasets.read_image(lr_path), my_datasets.read_image(hr_path)
        h, w = lr.shape[:2]
        lr_patches, hr_patches = [], []
        for _ in range(self.k):
            y, x = random.randint(0, h - self.p), random.randint(0, w - self.p)       # LR top-left corner
            lp = lr[y:y + self.p, x:x + self.p]
            hp = hr[y * self.s:(y + self.p) * self.s, x * self.s:(x + self.p) * self.s]  # matching HR region
            lp, hp = self._augment(lp, hp)
            lr_patches.append(lp)
            hr_patches.append(hp)
        to_t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255.0  # noqa: E731
        return to_t(lr_patches), to_t(hr_patches)


def collate(batch):
    """Merge (frames x patches) into one flat batch of patches."""
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


def infinite(loader):
    """Iterate over the DataLoader forever (the number of iterations, not epochs, controls training length)."""
    while True:
        for batch in loader:
            yield batch


# ==========================================================================
# Validation on held-out clips (full frames)
# ==========================================================================
@torch.no_grad()
def validate(model, val_clips, device, frame_step: int, scale: int):
    """Mean RGB PSNR of the model, and of plain bicubic as a reference, on every `frame_step`-th held-out frame."""
    model.eval()
    p_model, p_bicubic = [], []
    for clip in val_clips:
        for lr_path, hr_path in list(zip(clip.lr_paths, clip.hr_paths))[::frame_step]:
            lr, hr = my_datasets.read_image(lr_path), my_datasets.read_image(hr_path)
            x = torch.from_numpy(lr).to(device).permute(2, 0, 1)[None].float() / 255.0
            sr = (model(x).clamp_(0, 1)[0].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
            bic = cv2.resize(lr, (lr.shape[1] * scale, lr.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
            p_model.append(psnr(sr, hr))
            p_bicubic.append(psnr(bic, hr))
    model.train()
    return float(np.mean(p_model)), float(np.mean(p_bicubic))


# ==========================================================================
# Main
# ==========================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune EDSR-baseline x4 on the REDS train sample")
    p.add_argument("--iters", type=int, default=3000, help="number of optimisation steps")
    p.add_argument("--lr", type=float, default=None, help="initial learning rate (default 1e-5 fine-tune, 1e-4 from scratch)")
    p.add_argument("--from-scratch", action="store_true", help="random init instead of the official weights")
    p.add_argument("--init-ckpt", default=None, help="weights to start from (default: official EDSR checkpoint)")
    p.add_argument("--patch", type=int, default=48, help="LR patch size (HR patch = 4x)")
    p.add_argument("--batch-frames", type=int, default=4, help="frames read per step")
    p.add_argument("--patches-per-frame", type=int, default=8, help="patches cut from each frame (batch = product)")
    p.add_argument("--val-clips", type=int, default=4, help="hold out the last N train clips for validation")
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-frame-step", type=int, default=20, help="validate on every N-th frame of the held-out clips")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="mixed-precision (fp16) training on GPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output folder (default: checkpoints/EDSR_finetuned_x4)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out) if args.out else config.EDSR_FINETUNED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    lr_rate = args.lr or (1e-4 if args.from_scratch else 1e-5)

    # ---- data split: first clips -> train, last clips -> held-out validation ----
    clips = my_datasets.get_reds_clips("train")
    assert len(clips) > args.val_clips >= 1, f"need more than {args.val_clips} train clips, found {len(clips)}"
    train_clips, val_clips = clips[:-args.val_clips], clips[-args.val_clips:]
    print(f"train clips: {[c.name for c in train_clips]}\nheld-out clips: {[c.name for c in val_clips]}")

    ds = PatchDataset(train_clips, args.patch, config.SCALE, args.patches_per_frame)
    loader = DataLoader(ds, batch_size=args.batch_frames, shuffle=True, num_workers=args.workers,
                        collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    batches = infinite(loader)

    # ---- model / optimiser ----
    if args.from_scratch:
        model = EDSR(upscale=config.SCALE).to(device)
    else:
        init = args.init_ckpt or find_checkpoint(config.EDSR_CKPT_DIR)
        print(f"initialising from {init}")
        model = load_edsr(init, device, config.SCALE)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=lr_rate * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    l1 = nn.L1Loss()

    # ---- baseline numbers before any update (iteration 0 = pretrained weights) ----
    v_model, v_bic = validate(model, val_clips, device, args.val_frame_step, config.SCALE)
    print(f"[iter 0] held-out PSNR: model {v_model:.3f} dB | bicubic {v_bic:.3f} dB")
    log = [{"iter": 0, "loss": "", "val_psnr": v_model, "bicubic_psnr": v_bic}]

    def save(it, val):
        torch.save({"params": model.state_dict(), "iter": it, "val_psnr": val},
                   out_dir / "EDSR_Mx4_finetuned_best.pth")

    best = v_model
    save(0, v_model)  # so that the folder always holds a loadable file (the starting weights at worst)

    # ---- training loop ----
    run_loss, n_loss, t0 = 0.0, 0, time.time()
    for it in range(1, args.iters + 1):
        lr_b, hr_b = next(batches)
        lr_b, hr_b = lr_b.to(device, non_blocking=True), hr_b.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            loss = l1(model(lr_b), hr_b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        n_loss += 1

        if it % args.val_every == 0 or it == args.iters:
            v_model, v_bic = validate(model, val_clips, device, args.val_frame_step, config.SCALE)
            mean_loss = run_loss / n_loss   # average training L1 since the previous validation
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
    print(f"\nbest held-out PSNR {best:.3f} dB (iteration-0 / pretrained: {log[0]['val_psnr']:.3f} dB)")
    print(f"checkpoint: {out_dir / 'EDSR_Mx4_finetuned_best.pth'}")
    if best <= log[0]["val_psnr"] + 1e-9:
        print("Fine-tuning did not beat the pretrained weights on the held-out clips; the saved file is the "
              "starting model. Try a different --lr / --iters, and say so in the report.")


if __name__ == "__main__":
    main()