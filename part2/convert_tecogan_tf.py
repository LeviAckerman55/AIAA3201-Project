"""
convert_tecogan_tf.py -- one-off conversion of the OFFICIAL TecoGAN weights (a TensorFlow checkpoint:
TecoGAN.data-00000-of-00001, TecoGAN.index, TecoGAN.meta) into a PyTorch file for the generator in tecogan.py.

    pip install tensorflow-cpu        # only needed for this conversion (any TF 1.x / 2.x works); you can also run the
                                      # conversion on another machine and copy the .pth file over
    python convert_tecogan_tf.py                      # -> checkpoints/TecoGAN_converted/TecoGAN_converted.pth
    python convert_tecogan_tf.py --list               # only print the variables of the checkpoint (to debug)

How the mapping works (no variable *names* of the TF code are assumed)
    1. All variables of the checkpoint are listed in the order in which they were CREATED (read from the
       `variables` collection stored in the .meta file; falls back to a natural sort of the names).
    2. Everything that does not belong to the generator is dropped (discriminator, Adam slots, beta powers, global step).
    3. The variables are grouped by network (scope 'fnet' = flow network, the rest = SR network; the TF checkpoint creates
       the SR network first) and paired, in order, with the parameters of `FRNet` in tecogan.py: flow network (3 encoder
       blocks, 3 decoder blocks, output convs), then the SR network (input conv, residual blocks, two transposed convs,
       output conv); a conv always owns kernel then bias.
    4. EVERY pair is shape-checked, with the layout change TF [H, W, in, out] -> PyTorch [out, in, H, W] (for transposed
       convs TF [H, W, out, in] -> PyTorch [in, out, H, W], the same permutation). Any mismatch aborts with a table of the
       first differences instead of writing a wrong file.
The number of residual blocks is inferred from the number of variables (4 * blocks + 36 tensors in total).
"""
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

import config

EXCLUDE_TOKENS = ("discriminator", "adam", "beta1_power", "beta2_power", "global_step", "vgg", "lpips",
                  "exponentialmovingaverage", "momentum", "rmsprop")
Shape = Tuple[int, ...]


class MappingError(RuntimeError):
    pass


# ==========================================================================
# Pure-Python part (no TensorFlow / PyTorch needed): selecting and pairing variables
# ==========================================================================
def natural_key(name: str):
    """'res_10' sorts after 'res_2'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def select_generator_variables(ordered_names: Sequence[str], shapes: Dict[str, Shape]) -> List[str]:
    """Keep conv kernels (4-D) and biases (1-D) that are not discriminator / optimiser / bookkeeping variables."""
    keep = []
    for n in ordered_names:
        low = n.lower()
        if any(tok in low for tok in EXCLUDE_TOKENS) or len(shapes[n]) not in (1, 4):
            continue
        keep.append(n)
    return keep


def is_flow_net(name: str) -> bool:
    """Variables of the optical-flow network live under an 'fnet' scope (e.g. fnet/autoencode_unit/encoder_1/...)."""
    return re.search(r"(^|/)fnet(/|$)", name) is not None


def order_networks(gen_names: Sequence[str]) -> List[str]:
    """
    Flow network first, then SR network (the order of FRNet in tecogan.py), each keeping its creation order. The TF
    checkpoint lists the SR network ('generator/generator_unit/...') BEFORE 'fnet/...', so the variables must be grouped
    by network and not just taken in creation order.
    """
    flow = [n for n in gen_names if is_flow_net(n)]
    if not flow:  # unknown naming: keep the creation order and let the shape check judge
        return list(gen_names)
    return flow + [n for n in gen_names if not is_flow_net(n)]


def infer_num_resblocks(n_tensors: int) -> int:
    """FRNet has 4 * nb + 36 tensors: 14 flow-network convs (28), + SR network: 1 + 2 * nb + 2 + 1 convs (x2 tensors)."""
    nb, rest = divmod(n_tensors - 36, 4)
    if rest != 0 or nb < 1:
        raise MappingError(f"{n_tensors} generator tensors do not fit the expected 4 * blocks + 36 layout; "
                           f"run with --list and check which variables are selected (marked [G]).")
    return nb


def plan_mapping(tf_vars: Sequence[Tuple[str, Shape]], pt_shapes: Sequence[Tuple[str, Shape]]):
    """
    Pair TF variables with PyTorch parameters by position. Returns [(tf_name, pt_name, needs_transpose)].
    Raises MappingError listing the first mismatches if a single shape does not fit.
    """
    if len(tf_vars) != len(pt_shapes):
        raise MappingError(f"{len(tf_vars)} TF tensors vs {len(pt_shapes)} PyTorch parameters")
    plan, bad = [], []
    for i, ((tn, ts), (pn, ps)) in enumerate(zip(tf_vars, pt_shapes)):
        if len(ts) == 4 and tuple(ts[j] for j in (3, 2, 0, 1)) == tuple(ps):
            plan.append((tn, pn, True))
        elif len(ts) == 1 and tuple(ts) == tuple(ps):
            plan.append((tn, pn, False))
        else:
            bad.append(f"  #{i}: TF {tn} {tuple(ts)}   <->   PyTorch {pn} {tuple(ps)}")
            plan.append((tn, pn, False))
    if bad:
        raise MappingError("shape mismatch between the checkpoint and tecogan.py's FRNet "
                           f"({len(bad)} of {len(plan)} tensors), first ones:\n" + "\n".join(bad[:8]))
    return plan


# ==========================================================================
# TensorFlow part
# ==========================================================================
def find_prefix(folder: Path) -> Path:
    index = sorted(folder.glob("*.index"))
    if not index:
        raise FileNotFoundError(f"no *.index file in {folder}: this is not a TensorFlow checkpoint folder")
    return folder / index[0].name[:-len(".index")]


def creation_order(prefix: Path) -> List[str]:
    """Variable names in creation order, from the `variables` collection of the .meta file ([] if unavailable)."""
    meta = Path(str(prefix) + ".meta")
    if not meta.exists():
        return []
    try:
        from tensorflow.core.framework import variable_pb2
        from tensorflow.core.protobuf import meta_graph_pb2
        mg = meta_graph_pb2.MetaGraphDef()
        mg.ParseFromString(meta.read_bytes())
        for key in ("variables", "trainable_variables"):
            if key in mg.collection_def:
                names = []
                for raw in mg.collection_def[key].bytes_list.value:
                    vd = variable_pb2.VariableDef()
                    vd.ParseFromString(raw)
                    names.append(vd.variable_name.split(":")[0])
                if names:
                    return names
    except Exception as e:  # unusual / stripped meta file -> caller falls back to sorting the names
        print(f"[convert] could not read the variable order from {meta.name} ({type(e).__name__}: {e})")
    return []


def main():
    p = argparse.ArgumentParser(description="Convert the official TecoGAN TensorFlow checkpoint to PyTorch")
    p.add_argument("--ckpt-dir", default=str(config.TECOGAN_CKPT_DIR), help="folder with the .data/.index/.meta files")
    p.add_argument("--out", default=None, help="output .pth (default: checkpoints/TecoGAN_converted/TecoGAN_converted.pth)")
    p.add_argument("--list", action="store_true", help="only list the variables of the checkpoint and what is selected")
    p.add_argument("--num-resblock", type=int, default=None, help="override the inferred number of residual blocks")
    args = p.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow as tf
    except ImportError:
        sys.exit("TensorFlow is needed for this one-off conversion:  pip install tensorflow-cpu\n"
                 "(or run this script on any machine that has it, then copy the resulting .pth file to the server)")

    prefix = find_prefix(Path(args.ckpt_dir))
    reader = tf.train.load_checkpoint(str(prefix))
    shapes = {n: tuple(s) for n, s in reader.get_variable_to_shape_map().items()}
    order = [n for n in creation_order(prefix) if n in shapes]
    if order:
        order += sorted((n for n in shapes if n not in set(order)), key=natural_key)
        print(f"[convert] {len(shapes)} variables in {prefix.name}; creation order read from the .meta file")
    else:
        order = sorted(shapes, key=natural_key)
        print(f"[convert] {len(shapes)} variables in {prefix.name}; creation order NOT available -> natural sort of names "
              f"(the shape check below will catch a wrong order)")

    gen = order_networks(select_generator_variables(order, shapes))  # flow net first, then SR net
    if args.list:
        chosen = set(gen)
        for n in order:
            tag = "x" if n not in chosen else ("F" if is_flow_net(n) else "S")  # F = flow net, S = SR net
            print(f"  [{tag}] {n:90s} {shapes[n]}")
        print(f"{len(gen)} generator tensors selected -> {len(gen) - 36} / 4 = {(len(gen) - 36) / 4} residual blocks")
        return

    nb = args.num_resblock or infer_num_resblocks(len(gen))
    print(f"[convert] {len(gen)} generator tensors -> {nb} residual blocks")

    import torch
    from tecogan import FRNet  # imported late: torch is only needed from here on
    model = FRNet(nb=nb)
    pt_shapes = [(k, tuple(v.shape)) for k, v in model.state_dict().items()]
    try:
        plan = plan_mapping([(n, shapes[n]) for n in gen], pt_shapes)
    except MappingError as e:
        sys.exit(f"[convert] FAILED: {e}\nRun with --list and send the output if tecogan.py needs to be adapted.")

    state = {}
    for tf_name, pt_name, transpose in plan:
        arr = reader.get_tensor(tf_name)
        state[pt_name] = torch.from_numpy(np.ascontiguousarray(arr.transpose(3, 2, 0, 1) if transpose else arr)).float()
    model.load_state_dict(state, strict=True)  # final consistency check

    out = Path(args.out) if args.out else config.TECOGAN_CONVERTED_DIR / "TecoGAN_converted.pth"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": state, "num_resblock": nb, "source": prefix.name}, out)
    print(f"[convert] wrote {out}  ({sum(v.numel() for v in state.values()) / 1e6:.2f} M parameters)")
    print("[convert] first pairs (TF -> PyTorch):")
    for tf_name, pt_name, _ in plan[:4] + plan[-4:]:
        print(f"    {tf_name}  ->  {pt_name}")
    print("Next: python run_part2.py --dataset reds_val --max-clips 2 --max-frames 20 --methods bicubic tecogan")


if __name__ == "__main__":
    main()