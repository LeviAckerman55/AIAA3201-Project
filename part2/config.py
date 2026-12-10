"""
config.py (Part 2) -- every path / constant used by the Part 2 scripts.

Expected location:  <PROJECT_ROOT>/code/part2/config.py   (Part 1 lives in <PROJECT_ROOT>/code/part1/)

This file re-uses the Part 1 configuration (dataset folders, frame rates, scale ...) so that there is a single
source of truth, adds the Part 2 checkpoint folders, and sends the results to outputs/part2/ instead of
outputs/part1/.  It also puts code/part1 on sys.path, so the Part 2 scripts can simply `import datasets`,
`import metrics`, `import methods` ... from Part 1.  (Part 2 modules have different names on purpose --
edvr.py, tecogan.py, vsr_methods.py ... -- so nothing in Part 1 is shadowed except `config` itself, which
Part 1 modules then pick up from here.)

You can override the project root with the environment variable VSR_ROOT, exactly as in Part 1.
"""
import importlib.util
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Re-export the Part 1 configuration
# --------------------------------------------------------------------------
PART1_DIR = Path(__file__).resolve().parents[1] / "part1"
if not (PART1_DIR / "config.py").exists():
    raise FileNotFoundError(f"Part 2 re-uses the Part 1 code, but {PART1_DIR / 'config.py'} does not exist. "
                            f"Keep the layout  code/part1/  and  code/part2/.")
if str(PART1_DIR) not in sys.path:
    sys.path.append(str(PART1_DIR))  # appended (not prepended): Part 2 files take precedence

_spec = importlib.util.spec_from_file_location("part1_config", PART1_DIR / "config.py")
_part1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_part1)
globals().update({k: v for k, v in vars(_part1).items() if k.isupper()})  # PROJECT_ROOT, DATA_ROOT, REDS_SPLITS ...

# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
OUT_ROOT = PROJECT_ROOT / "outputs" / "part2"  # noqa: F821  (PROJECT_ROOT comes from Part 1's config)

# --------------------------------------------------------------------------
# Pretrained checkpoints (the *.pth inside each folder is auto-detected)
# --------------------------------------------------------------------------
EDVR_REDS_CKPT_DIR = CKPT_ROOT / "EDVR_REDS_SR_L"          # noqa: F821  EDVR-L, 5 frames, trained on REDS
EDVR_VIMEO_CKPT_DIR = CKPT_ROOT / "EDVR_Vimeo90K_SR_L"     # noqa: F821  EDVR-L, 7 frames, trained on Vimeo-90K
TECOGAN_CKPT_DIR = CKPT_ROOT / "TecoGAN"                   # noqa: F821  official TensorFlow files (.data/.index/.meta)
# The official TecoGAN weights are TensorFlow checkpoints. convert_tecogan_tf.py turns them into a PyTorch file here
# (the official folder is never modified); tecogan.py looks in TECOGAN_CKPT_DIR first, then in this folder.
TECOGAN_CONVERTED_DIR = CKPT_ROOT / "TecoGAN_converted"     # noqa: F821

# Where train_edvr.py / train_tecogan.py save fine-tuned weights (the official folders are never touched)
EDVR_FINETUNED_DIR = CKPT_ROOT / "EDVR_Vimeo90K_finetuned_x4"  # noqa: F821
TECOGAN_FINETUNED_DIR = CKPT_ROOT / "TecoGAN_finetuned_x4"  # noqa: F821

# TecoGAN comes in two flavours: 'BI' (bicubic-downsampled LR, what REDS-bicubic / Vimeo-bicubic here are) and
# 'BD' (blur + decimation). It only changes how the generator up-samples the LR frame (see tecogan.py).
TECOGAN_DEGRADATION = "BI"