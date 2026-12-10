# Part 2 – SOTA reproduction (EDVR, TecoGAN)

Place these files in `project/code/part2/` (next to `project/code/part1/`) and run everything from that folder.
Part 2 re-uses the Part 1 code (`datasets.py`, `metrics.py`, `edsr.py`, `methods.py`, `run_part1.py`) and writes
**exactly the same outputs as Part 1**, into `outputs/part2/<dataset>/`.

```
code/part2/
├── config.py          # re-exports Part 1's config, adds the checkpoint folders, outputs go to outputs/part2
├── ckpt_utils.py      # find / read checkpoints (handles {'params': ...}, 'module.' prefixes, ...)
├── edvr.py            # EDVR (PCD alignment + TSA fusion), BasicSR-compatible, deformable conv via torchvision
├── tecogan.py         # TecoGAN generator (frame-recurrent FNet + SRNet), recurrent inference
├── convert_tecogan_tf.py  # ONE-OFF: official TecoGAN TensorFlow checkpoint -> PyTorch file (needs `pip install tensorflow-cpu`)
├── vsr_methods.py     # EDVR / TecoGAN wrapped as "list of LR frames -> list of SR frames" (+ all Part 1 methods)
├── run_part2.py       # driver: run -> evaluate -> save videos / frames / tables (same as run_part1.py)
├── train_edvr.py      # (optional) fine-tune EDVR-L (REDS) on the REDS train sample
├── train_tecogan.py   # (optional) fine-tune the TecoGAN generator on the REDS train sample (no discriminator)
└── inspect_ckpt.py    # prints what is inside the checkpoint folders (use it if a model fails to load)
```
Requirements: those of Part 1 plus `torchvision` (for the deformable convolution – nothing needs to be compiled).
`run_part1.py` was refactored slightly (the experiment loop is now a function, `run_experiment`); use the new version.

## One-off step: convert the TecoGAN checkpoint
The official TecoGAN release is a **TensorFlow** checkpoint (`TecoGAN.data-00000-of-00001`, `.index`, `.meta`), the EDVR files are
ordinary PyTorch `.pth` files (BasicSR names, loaded as they are). Convert TecoGAN once:
```bash
pip install tensorflow-cpu                  # only for this step; or run it on any machine that has TF and copy the .pth over
python convert_tecogan_tf.py --list         # optional: shows the variables and which ones are taken as the generator
python convert_tecogan_tf.py                # -> checkpoints/TecoGAN_converted/TecoGAN_converted.pth
```
No variable names of the TF code are assumed: the generator's variables are paired in creation order with the parameters of
`tecogan.FRNet`, and **every** pair is shape-checked (the number of residual blocks is inferred), so a wrong mapping aborts
with a table of mismatches instead of silently producing garbage. The official folder is not modified; `run_part2.py` finds
the converted file by itself.

## Methods
| name | description |
|---|---|
| `edvr_reds` | EDVR-L (REDS model, 5-frame window), official checkpoint, inference only |
| `edvr_vimeo` | EDVR-L (Vimeo-90K model, 7-frame window), official checkpoint, inference only |
| `tecogan` | TecoGAN generator (recurrent, perceptual GAN model), released checkpoint, inference only |
| `edvr_reds_ft` / `tecogan_ft` | the same models fine-tuned with `train_edvr.py` / `train_tecogan.py` (opt-in) |
| `bicubic`, `lanczos`, `edsr`, `edsr_ft`, `bicubic_tavg`, `bicubic_tavg_usm` | the Part 1 methods, for a combined table |

Default: `bicubic edsr edvr_reds edvr_vimeo tecogan`. The architecture hyper-parameters (channels, window length, number of
blocks) are read from the checkpoint, so the REDS model, the Vimeo model and fine-tuned copies all load with the same code.
EDVR needs the whole clip in memory (sliding window); TecoGAN is recurrent and must see the frames in order.

## Commands
```bash
python inspect_ckpt.py                                                  # check the three checkpoint folders first
python run_part2.py --dataset reds_val --max-clips 2 --max-frames 20    # quick test
python run_part2.py --dataset reds_val                                  # 30 clips x 100 frames
python run_part2.py --dataset vimeo --max-clips 100                     # Vimeo-90K: feed im1..im7, score im4 only
python run_part2.py --dataset reds_train --clips 000 011 015            # see the note on REDS4 below
python run_part2.py --dataset wild --input ~/my_video.mp4               # your own footage (no GT -> no metrics)

# only the Part 2 models, GPU memory tight -> tiled EDVR
python run_part2.py --dataset reds_val --methods edvr_reds tecogan --tile 128
```
Metrics per clip: PSNR, SSIM, LPIPS, tLPIPS, FID, ms/frame (Vimeo: PSNR / SSIM / LPIPS of the centre frame, ms/frame).
EDVR / TecoGAN are expected to differ in the way the task describes: EDVR highest PSNR/SSIM, TecoGAN sharper (lower LPIPS),
and a more stable temporal behaviour (lower tLPIPS) than frame-wise EDSR; look at zoom-in crops and `ms_per_frame` too.

## Optional: fine-tuning (same setting and procedure as `train_edsr.py`)
```bash
python train_edvr.py                      # EDVR-L (REDS) from the official weights, 2000 steps, lr 1e-5
python train_tecogan.py                   # TecoGAN generator from the released weights, 2000 steps, lr 1e-5
python run_part2.py --dataset reds_val --methods edvr_reds edvr_reds_ft tecogan tecogan_ft
```
* Protocol: clips 016–019 of the train sample are held out to monitor PSNR and choose the best checkpoint, iteration 0
  (the original weights) is logged first, weights go to `checkpoints/EDVR_REDS_finetuned_x4/` and
  `checkpoints/TecoGAN_finetuned_x4/` (the official folders are never modified), logs to `train_log.csv`.
  **Report the fine-tuned models on `reds_val` / Vimeo, not on `reds_train`.**
* `train_tecogan.py` is a generator-only fine-tune (L1 + a frame-difference temporal loss, optional LPIPS term; no
  discriminator). It will tend to trade perceptual sharpness for PSNR – see `--select-by lpips` and `--w-lpips`.
* If you run out of GPU memory: lower `--patch`, `--batch-windows` / `--patches-per-window` (EDVR) or `--seq-len`,
  `--batch-seqs` (TecoGAN).

## Notes for the report
* **REDS4 / training data of the official EDVR REDS model.** As far as I know, the official EDVR REDS model was trained on
  the REDS train + validation clips *except* the four "REDS4" test clips, which are clips 000, 011, 015, 020 of the original
  training set. The provided `val_sharp` clips are original validation clips, i.e. probably part of that model's training data,
  so EDVR-REDS numbers on `reds_val` can be optimistic. Clips 000, 011, 015 of `train_sample` are REDS4 clips, so
  `--dataset reds_train --clips 000 011 015` is a cleaner test of EDVR-REDS. Vimeo-90K test septuplets are not in the Vimeo
  training set, so `edvr_vimeo` on Vimeo is clean. Please double-check this against the EDVR paper / repo before writing it.
* TecoGAN also needs the matching degradation: this project's LR data are bicubic-downsampled, i.e. the **BI** model
  (`--tecogan-degradation BI`, the default).

## Troubleshooting
* `RuntimeError: ... does not match the network defined in this code` → run `python inspect_ckpt.py` and compare the
  printed parameter names / shapes with `edvr.py` / `tecogan.py` (EDVR: BasicSR names and the original-repo names are both
  accepted; TecoGAN: names are matched first, then by position if all shapes agree).
* `convert_tecogan_tf.py` reports a shape mismatch → run it with `--list` and send me the output (the TF network then differs
  from `tecogan.py` somewhere and the definition has to be adapted).
* Two settings of the TecoGAN generator cannot be verified from the weights: `--tecogan-degradation BI|BD` (how the LR frame
  is up-sampled for the residual connection) and `--tecogan-flow-order`. Run `--max-clips 2 --max-frames 20 --methods bicubic
  tecogan` with BI (default) and with BD and keep the one with the higher PSNR / without ghosting.
* TecoGAN looks fine on the first frame of a clip but ghosted / smeared afterwards → try `--tecogan-flow-order prev_curr`
  (order of the two frames in the flow network input). A TecoGAN PSNR far below bicubic's is the same warning sign.
* CUDA out of memory with EDVR on large frames → `--tile 128` (LR pixels, multiple of 4).