"""
config.py (Part 3) -- every path / constant used by the Part 3 scripts.

Expected location:  <PROJECT_ROOT>/code/part3/config.py
(Part 1 lives in <PROJECT_ROOT>/code/part1/, Part 2 in <PROJECT_ROOT>/code/part2/)

Like Part 2, this file re-uses the earlier configuration (dataset folders, frame rates, scale ...) so there is a
single source of truth, adds the Part 3 checkpoint / dataset folders, and sends results to outputs/part3/.
It also puts code/part2 and code/part1 on sys.path so the Part 3 scripts can simply `import datasets`,
`import metrics`, `import ckpt_utils` ... from the earlier parts. Part 3 modules have their own names on purpose
(basicvsr_pp.py, realbasicvsr.py, hybrid.py ...) so nothing earlier is shadowed except `config` itself.

Override the project root with the environment variable VSR_ROOT, exactly as in Parts 1 / 2.
"""
import importlib.util
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Re-export the Part 2 (and through it the Part 1) configuration
# --------------------------------------------------------------------------
PART2_DIR = Path(__file__).resolve().parents[1] / "part2"
if not (PART2_DIR / "config.py").exists():
    raise FileNotFoundError(f"Part 3 re-uses the Part 1/2 code, but {PART2_DIR / 'config.py'} does not exist. "
                            f"Keep the layout  code/part1/  code/part2/  code/part3/.")
if str(PART2_DIR) not in sys.path:
    sys.path.append(str(PART2_DIR))  # appended (not prepended): Part 3 files take precedence

_spec = importlib.util.spec_from_file_location("part2_config", PART2_DIR / "config.py")
_part2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_part2)  # this also appends code/part1 to sys.path
globals().update({k: v for k, v in vars(_part2).items() if k.isupper()})  # PROJECT_ROOT, DATA_ROOT, CKPT_ROOT, ...

# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
OUT_ROOT = PROJECT_ROOT / "outputs" / "part3"  # noqa: F821  (PROJECT_ROOT comes from Part 1's config)

# --------------------------------------------------------------------------
# Extra evaluation data: VideoLQ (real-world low-quality videos, NO ground truth)
#   <PROJECT_ROOT>/videoLQ/<clip>/00000000.png ... 00000099.png      (000 ... 049)
# --------------------------------------------------------------------------
VIDEOLQ_ROOT = PROJECT_ROOT / "videoLQ"  # noqa: F821
FPS = dict(FPS)  # noqa: F821  (copy of the Part 1 dict, then add our entry)
FPS["videolq"] = 25

# --------------------------------------------------------------------------
# Pretrained checkpoints (the *.pth inside each folder is auto-detected)
# --------------------------------------------------------------------------
# fidelity model: BasicVSR++ (mmediting release, trained on REDS with bicubic degradation)
BASICVSRPP_CKPT_DIR = CKPT_ROOT / "BasicVSR++"  # noqa: F821
# generative model: RealBasicVSR (mmediting release, trained on realistically degraded videos)
REALBASICVSR_CKPT_DIR = CKPT_ROOT / "RealBasicVSR_x4"  # noqa: F821
