"""
mm_ckpt.py -- reading checkpoints released with mmediting / mmagic (BasicVSR++, RealBasicVSR).

These files are {'meta': {...}, 'state_dict': {'generator.<name>': tensor, ...}}. Two practical problems:
  1. the 'meta' entry may pickle classes of mmcv / mmedit; if those packages are not installed a normal torch.load
     fails -> `torch_load_lenient` replaces unknown classes by an empty placeholder (only tensors are needed);
  2. the parameter names carry a 'generator.' (or 'generator_ema.') prefix -> `read_generator_state` strips it.
"""
import pickle
from collections import OrderedDict
from typing import Dict

import torch

from ckpt_utils import torch_load  # Part 2


class _Placeholder:
    """Stands in for any class that cannot be imported while unpickling the (irrelevant) 'meta' entry."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _LenientUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return _Placeholder


class _LenientPickle:
    """Minimal `pickle_module` replacement for torch.load."""
    Unpickler = _LenientUnpickler
    load = staticmethod(pickle.load)
    dump = staticmethod(pickle.dump)
    HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL
    DEFAULT_PROTOCOL = pickle.DEFAULT_PROTOCOL
    PickleError = pickle.PickleError
    UnpicklingError = pickle.UnpicklingError


def torch_load_lenient(path):
    """torch_load (Part 2) and, if the file references packages that are not installed, a lenient fallback."""
    try:
        return torch_load(path)
    except (ModuleNotFoundError, AttributeError, ImportError, pickle.UnpicklingError) as e:
        print(f"[ckpt] normal load failed ({type(e).__name__}: {e}); retrying with placeholders for unknown classes "
              f"(only do this for files you trust)")
        return torch.load(str(path), map_location="cpu", pickle_module=_LenientPickle)


def read_generator_state(path, prefer_ema: bool = False) -> Dict[str, torch.Tensor]:
    """
    Return the generator's flat {name: tensor} dict without the 'generator.' / 'generator_ema.' prefix.
    Both prefixes present -> 'generator.' unless prefer_ema; no known prefix -> the dict as it is.
    """
    ckpt = torch_load_lenient(path)
    sd = ckpt
    if isinstance(ckpt, dict):
        for key in ("state_dict", "params_ema", "params", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                break
    if not isinstance(sd, dict):
        raise TypeError(f"{path}: expected a state dict, got {type(sd).__name__}")
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items() if isinstance(v, torch.Tensor)}

    prefixes = ["generator_ema.", "generator."] if prefer_ema else ["generator.", "generator_ema."]
    for p in prefixes:
        picked = OrderedDict((k[len(p):], v) for k, v in sd.items() if k.startswith(p))
        if picked:
            if any(k.startswith(q) for q in prefixes if q != p for k in sd):
                print(f"[ckpt] {path}: using the '{p}' weights")
            return picked
    return OrderedDict(sd)
