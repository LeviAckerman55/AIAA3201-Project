"""
ckpt_utils.py -- small helpers shared by the Part 2 models: locating and reading checkpoint files.

Official checkpoints come in different wrappers ({'params': sd}, {'params_ema': sd}, {'state_dict': sd}, a raw
state dict, keys prefixed with 'module.' from DataParallel ...). `read_state_dict` hides all of that.
"""
from pathlib import Path
from typing import Dict, Sequence

import torch

CKPT_EXTS = (".pth", ".pt", ".pth.tar", ".ckpt", ".tar")


def find_checkpoint(ckpt_dir, exts: Sequence[str] = CKPT_EXTS) -> Path:
    """The single (or, if several, alphabetically last = usually highest iteration) checkpoint file in ckpt_dir."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint folder {ckpt_dir} does not exist")
    files = sorted(p for p in ckpt_dir.iterdir() if p.is_file() and p.name.endswith(tuple(exts)))
    if not files:
        found = sorted(p.name for p in ckpt_dir.iterdir())
        raise FileNotFoundError(
            f"No {'/'.join(exts)} file in {ckpt_dir} (found: {found}). TensorFlow checkpoint files "
            f"(.index/.data-*/.meta, e.g. the official TecoGAN) must first be converted to a PyTorch state dict: "
            f"`python convert_tecogan_tf.py`.")
    if len(files) > 1:
        print(f"[ckpt] several checkpoints in {ckpt_dir}: {[f.name for f in files]} -> using {files[-1].name} "
              f"(pass an explicit path with the --*-ckpt option to choose another)")
    return files[-1]


def torch_load(path):
    """torch.load that prefers the safe `weights_only=True` mode and falls back for older / unusual files."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:       # PyTorch < 1.13 has no weights_only argument
        return torch.load(str(path), map_location="cpu")
    except Exception as e:  # the file contains non-tensor Python objects
        print(f"[ckpt] weights_only load failed ({type(e).__name__}); retrying with full unpickling -- "
              f"only do this for files you trust")
        return torch.load(str(path), map_location="cpu", weights_only=False)


def read_state_dict(path) -> Dict[str, torch.Tensor]:
    """Load a checkpoint file and return a flat {parameter name: tensor} dict without the 'module.' prefix."""
    ckpt = torch_load(path)
    if isinstance(ckpt, dict):
        for key in ("params_ema", "params", "state_dict", "model", "net_G", "generator"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError(f"{path}: expected a state dict, got {type(ckpt).__name__}")
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in ckpt.items()
            if isinstance(v, torch.Tensor)}


def load_strict(model: torch.nn.Module, state: Dict[str, torch.Tensor], what: str, path) -> None:
    """load_state_dict(strict=True) with a readable report of missing / unexpected keys on failure."""
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"{what}: checkpoint {path} does not match the network defined in this code.\n"
            f"  missing keys    ({len(result.missing_keys)}): {result.missing_keys[:6]}\n"
            f"  unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:6]}\n"
            f"Run `python inspect_ckpt.py {path}` and compare the key names with the model definition.")