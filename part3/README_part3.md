# Part 3 -- Direction C: uncertainty-aware adaptive hybrid (BasicVSR++ x RealBasicVSR)

Goal: *"Generative models often create artifacts. Calculate pixel-wise uncertainty; use BasicVSR++ for certain
regions and a generative model for uncertain textures."*

```
LR clip --> BasicVSR++ (fidelity)  ----------------------> F 
   |        BasicVSR++ on K augmented copies (TTA) -------> u = per-pixel std over the K outputs
   |        RealBasicVSR (generative, trained on real degradations) --> G
   +--> m = soft-threshold(smooth(u))        hybrid = (1 - m) * F + m * G
```
Variant: `hybrid_edvr` -- identical, with Part 2's EDVR-REDS as the fidelity model (its own TTA uncertainty).

## Layout
```
<project>/
  code/part1, part2, part3        (part3 imports part1 + part2: keep all three folders)
  checkpoints/BasicVSR++/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth
  checkpoints/RealBasicVSR_x4/RealBasicVSR_x4.pth
  checkpoints/EDVR_REDS_SR_L/...  (only for edvr_reds / hybrid_edvr)
  videoLQ/<000..049>/00000000.png ...
  outputs/part3/<dataset>/        (created)
```
| file | role |
|---|---|
| `config.py` | paths (re-uses Part 1/2 config), `VIDEOLQ_ROOT`, checkpoint folders |
| `vsr_blocks.py`, `basicvsr_pp.py`, `realbasicvsr.py` | pure-PyTorch BasicVSR++ / RealBasicVSR, official parameter names, **no mmcv / mmediting** (deformable conv = `torchvision.ops.deform_conv2d`) |
| `mm_ckpt.py` | reads mmediting checkpoints (strips `generator.`; tolerates unpicklable `meta`) |
| `hybrid.py` | TTA uncertainty, windowed inference, EDVR fidelity wrapper, the hybrid methods |
| `fusion.py` | uncertainty -> mask (spatial smoothing, clip-level soft threshold, temporal smoothing), blend / detail fusion |
| `videolq.py` | VideoLQ loader (no GT) |
| `noref_metrics.py` | metrics without ground truth |
| `run_part3.py` | driver, same outputs as Parts 1/2 |
| `make_figures.py` | report figure: full frame, uncertainty, mask, zoom crops (uncertain vs certain region) |
| `eval_dover.py` | optional DOVER through the official repo |

## Run (from `code/part3/`)
```bash
python run_part3.py --dataset videolq --max-clips 2 --max-frames 20      # smoke test
python run_part3.py --dataset videolq                                    # bicubic basicvsr_pp realbasicvsr hybrid
python run_part3.py --dataset videolq --methods bicubic basicvsr_pp edvr_reds realbasicvsr hybrid hybrid_edvr blend50 hybrid_inv hybrid_detail
python run_part3.py --dataset wild --input /path/to/clip.mp4
python run_part3.py --dataset reds_val          # with GT: PSNR/SSIM/LPIPS/tLPIPS/FID as in Parts 1/2
python run_part3.py --dataset vimeo --max-clips 7824
python make_figures.py --dataset videolq --clip 003 --frame 00000050
```
Networks run once per clip; all methods are compositions of those results, so listing many methods is cheap.
If the GPU runs out of memory lower `--chunk` (default 40 frames per window, 4 context frames each side) or add `--tile` (EDVR).

## Methods
`bicubic`, `basicvsr_pp`, `edvr_reds`, `realbasicvsr`, **`hybrid`**, `hybrid_edvr`, `hybrid_detail` (only the high-frequency
band of G is transplanted), and two ablations: `blend50` (constant 0.5, no uncertainty) and `hybrid_inv` (inverted mask).
The ablations answer "does the uncertainty map matter, and is it informative?" -- expect `hybrid` to beat both on
fidelity-type indicators at a similar perceptual score.

## Uncertainty (TTA)
`--tta-augs id hflip vflip rev` (default): the fidelity model is run on the original, h-flipped, v-flipped and time-reversed
clip; outputs are mapped back and `u` = std over the 4 outputs (mean over RGB, grey levels 0-255).
Where the model is sure (text, edges, faces) its answer does not depend on the augmentation; where it guesses (grass, water,
foliage) the outputs disagree. More augmentations (`hvflip transpose rot90`) = better estimate, proportionally slower.
Mask: Gaussian smoothing `--unc-sigma 6`, then `m = clip((u - tau_lo)/(tau_hi - tau_lo), 0, 1)` with tau_lo/tau_hi = the
`--q-lo 50` / `--q-hi 90` percentiles over the *whole clip* (no per-frame normalisation -> no flicker from the gating), then
temporal smoothing `--unc-tsigma 1`. Use `--tau-lo/--tau-hi` for absolute thresholds once you have looked at `unc_mean`.
`--alpha` caps the generative weight. `--fidelity-output tta_mean` uses the TTA average instead of the plain output as F.
Caveat: percentile thresholds always route a similar share of pixels to G; the printed `mask_ratio` and the heat maps tell
you how the threshold behaves, and absolute thresholds make the system adapt to content.

## Metrics
* with GT (reds_*, vimeo): identical to Parts 1/2.
* without GT (videolq, wild): `lr_psnr` (consistency of SR with the observed LR; a denoising model is *expected* to be lower),
  `warp_err` (MAE, grey levels) and **`ewarp`** (E*_warp: masked squared warping error x1e3, as in STAR / SeedVR2, but with
  Farneback flow on the LR frames -> compare only inside this report, not with paper numbers), `tlpips_lq` (tLPIPS with the
  bicubic-upscaled input as reference), and pyiqa scores on every `--iqa-stride`-th frame (default 5):
  `niqe`, `ilniqe` (IL-NIQE -- what STAR lists as "LNIQE"), `clipiqa`, `musiq`; optional `brisque`, `dover`.
  Lower is better: niqe, ilniqe, brisque, ewarp, warp_err, tlpips_lq. Higher: clipiqa, musiq, dover, lr_psnr.
* DOVER: git clone https://github.com/VQAssessment/DOVER ; cd DOVER ; pip install -e . ; and download the pretrained weights as described in its README (pretrained_weights/DOVER.pth).
        `python eval_dover.py --dover-dir <DOVER repo> --dataset videolq`.
* These perceptual scores reward crisp texture and cannot detect hallucination: RealBasicVSR will usually win them. Read them
  together with `lr_psnr` / `ewarp` and the zoom figures; no FID on VideoLQ (needs ground truth).
* pyiqa downloads weights on first use (needs internet on the server); a metric that cannot be created is skipped with a message.

## Extra outputs
`videos/uncertainty/<clip>.mp4`, `frames/uncertainty/<clip>/*.png` (heat map, colour scale shared over the clip),
`frames/mask/<clip>/*.png` (white = generative); `*_edvr` equivalents for `hybrid_edvr`. `ms_per_frame` of a hybrid =
fidelity model + extra TTA passes + RealBasicVSR + fusion.

## Caveats / troubleshooting
* Written without access to PyTorch or your checkpoints: the numpy parts (fusion, masks, no-reference metrics, VideoLQ loader,
  chunking, figure script) were tested with synthetic data; the network code follows the official mmediting definition but was
  **not run against the real weights**. Loading is strict: on a mismatch you get a list of missing / unexpected keys -- send it
  to me (`python ../part2/inspect_ckpt.py <ckpt>` lists the names in the file).
* BasicVSR++ is trained on bicubic REDS: on real VideoLQ degradations it will be smooth / keep artefacts -- that is the point
  of the comparison, and also why its TTA uncertainty on VideoLQ is informative.
* If `RealBasicVSR_x4.pth` also holds `generator_ema.*`, `generator.*` is used; `--realbasicvsr-ema` switches.
