"""
inspect_ckpt.py -- show what is inside the pretrained checkpoint folders (files, wrapper keys, parameter names and
shapes). Use it when a model fails to load, and send the output if you need help adapting the model definitions.

    python inspect_ckpt.py                       # list the three Part 2 folders and summarise every checkpoint file
    python inspect_ckpt.py path/to/model.pth     # one file
    python inspect_ckpt.py --all path/to/model.pth   # print every parameter name + shape (long)
"""
import argparse
from pathlib import Path

import config
from ckpt_utils import CKPT_EXTS, read_state_dict, torch_load


def describe(path: Path, show_all: bool, head: int = 12):
    print(f"\n=== {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    raw = torch_load(path)
    if isinstance(raw, dict):
        print("top-level keys:", [k for k in list(raw)[:10]], "..." if len(raw) > 10 else "")
    state = read_state_dict(path)
    n_params = sum(v.numel() for v in state.values())
    print(f"{len(state)} tensors, {n_params / 1e6:.2f} M parameters")
    keys = list(state)
    for k in (keys if show_all else keys[:head]):
        print(f"  {k:70s} {tuple(state[k].shape)}")
    if not show_all and len(keys) > head:
        print(f"  ... ({len(keys) - head} more; use --all)")
    if not show_all and len(keys) > head:
        print("  last:", keys[-1], tuple(state[keys[-1]].shape))
    # recognise the known layouts
    if "fusion.feat_fusion.weight" in state or "tsa_fusion.fea_fusion.weight" in state:
        print("-> looks like EDVR" + (" (original-repo parameter names)" if "tsa_fusion.fea_fusion.weight" in state else " (BasicSR names)"))
    elif any(k.startswith("srnet.") for k in keys):
        print("-> looks like the TecoGAN / FRVSR generator (fnet.* + srnet.*)")
    elif "conv_first.weight" in state and "conv_after_body.weight" in state:
        print("-> looks like EDSR (BasicSR names)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", help="checkpoint files or folders (default: the Part 2 checkpoint folders)")
    p.add_argument("--all", action="store_true", help="print every parameter")
    args = p.parse_args()

    targets = [Path(x) for x in args.paths] or [config.EDVR_REDS_CKPT_DIR, config.EDVR_VIMEO_CKPT_DIR, config.TECOGAN_CKPT_DIR]
    for t in targets:
        if t.is_dir():
            print(f"\n##### folder {t}: {sorted(x.name for x in t.iterdir()) if t.exists() else 'DOES NOT EXIST'}")
            files = sorted(x for x in t.iterdir() if x.is_file() and x.name.endswith(CKPT_EXTS))
            if t.exists() and any(x.name.endswith(".index") for x in t.iterdir()):
                print("   -> TensorFlow checkpoint (.index/.data/.meta): convert it once with `python convert_tecogan_tf.py` "
                      "(`--list` prints its variables)")
        else:
            files = [t]
        for f in files:
            try:
                describe(f, args.all)
            except Exception as e:  # keep going: a broken file should not hide the others
                print(f"   could not read {f}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()