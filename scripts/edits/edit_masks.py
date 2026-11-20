"""Parameter masks of the edit variants, built on scripts/edits_initial_masks.py (unchanged).

A mask set is {parameter name: bool tensor of the parameter's shape}; True = trainable entry. The E0 entry uses
the name E0_NAME (a buffer of the checkpoint; the training script turns it into a parameter).

Element-indexed parameter groups of a ScaleShiftMACE model, taken from `edits_initial_masks.yb_masks(model, "elem")`:
  emb        row of the node-embedding linear map
  int<i>     the element slice of every instruction of interactions.<i>.skip_tp
  prod<i>    the element slices of the symmetric-contraction weights of products.<i>
  other      element-indexed parameters that edits_initial_masks does not cover (found by a scan of every parameter and
             every e3nn module for the element dimension; empty for MACE-MP-0, MACE-MPA-0 and MACE-OMAT-0)
  E0         the element's atomic energy
The union emb + int* + prod* + other equals the "elem" level (checked in test_variants.py, together with a
gradient audit that no other parameter entry is specific to the element).

Not parameters, so not edit sites: element-indexed constants of MACE-MPA-0 and MACE-OMAT-0 (covalent radii of the
Agnesi distance transform and of the ZBL pair repulsion; buffers).
"""
import hashlib
import re

import numpy as np
import torch

import edits_initial_masks as tm

E0_NAME = "atomic_energies_fn.atomic_energies"


def n_true(masks):
    return int(sum(int(m.sum()) for m in masks.values()))


def element_groups(model, z=70):
    """{group: {parameter name: mask}} for element z; groups emb, int<i>, prod<i>, other (E0 is separate)."""
    emb = tm.yb_masks(model, "emb", z)
    elem = tm.yb_masks(model, "elem", z)
    groups = {"emb": dict(emb)}
    for name, m in elem.items():
        if name in emb:
            continue
        mi = re.match(r"interactions\.(\d+)\.", name)
        mp = re.match(r"products\.(\d+)\.", name)
        g = f"int{mi.group(1)}" if mi else f"prod{mp.group(1)}" if mp else "other"
        groups.setdefault(g, {})[name] = m
    groups.setdefault("other", {})
    groups["other"].update(uncovered_element_indexed(model, z, covered=set(elem)))
    return groups


def uncovered_element_indexed(model, z, covered):
    """Masks for element-indexed parameters outside `covered` (the names edits_initial_masks handles).

    Scan: (1) every e3nn module with `weight_views` whose input irreps hold a block of multiplicity n_el (the
    element one-hot): its weight is element-indexed along that input; (2) every other parameter with exactly one
    dimension of size n_el. A layout the scan cannot slice raises, so nothing element-indexed is skipped silently.
    """
    n_el = len(model.atomic_numbers)
    iz = tm.element_index(model, z)
    out, seen = {}, set()
    for mod_name, mod in model.named_modules():
        if not hasattr(mod, "weight_views") or not hasattr(mod, "weight") or mod.weight.numel() == 0:
            continue
        name = f"{mod_name}.weight"
        seen.add(name)
        if name in covered:
            continue
        ins = [getattr(mod, k) for k in ("irreps_in", "irreps_in1", "irreps_in2") if hasattr(mod, k)]
        if not any(mul == n_el for irr in ins for mul, _ in irr):
            continue
        m = torch.zeros_like(mod.weight, dtype=torch.bool)
        hit = False
        for item in mod.weight_views(weight=m, yield_instruction=True):
            view = item[-1]
            dims = [d for d, s in enumerate(view.shape) if s == n_el]
            if len(dims) == 1:
                view.select(dims[0], iz).fill_(True)
                hit = True
            elif len(dims) > 1:
                raise RuntimeError(f"{name}: path {tuple(view.shape)} has several dimensions of size {n_el}")
        if hit:
            out[name] = m
    for name, p in model.named_parameters():
        if name in covered or name in seen or name in out:
            continue
        dims = [d for d, s in enumerate(p.shape) if s == n_el]
        if len(dims) == 1:
            m = torch.zeros_like(p, dtype=torch.bool)
            m.select(dims[0], iz).fill_(True)
            out[name] = m
        elif len(dims) > 1:
            raise RuntimeError(f"{name}: shape {tuple(p.shape)} has several dimensions of size {n_el}")
    return out


def e0_mask(model, z=70):
    e0 = model.atomic_energies_fn.atomic_energies
    m = torch.zeros_like(e0, dtype=torch.bool)
    m[..., tm.element_index(model, z)] = True
    return {E0_NAME: m}


def full_masks(model):
    return {name: torch.ones_like(p, dtype=torch.bool) for name, p in model.named_parameters()}


def readout_masks(model):
    out = {name: torch.ones_like(p, dtype=torch.bool) for name, p in model.named_parameters()
           if name.startswith("readouts.")}
    if not out:
        raise RuntimeError("no readouts.* parameter")
    return out


def element_indexed_names(model, z=70):
    """Names of every parameter that carries an element index (all of their entries belong to some element)."""
    return {name for g in element_groups(model, z).values() for name in g}


def random_masks(model, n, seed, pool="nonyb", z=70):
    """n parameter entries drawn uniformly without replacement (numpy default_rng(seed)) from a pool.

    pool "nonyb":  every parameter entry that is not indexed by element z (entries of other elements included);
    pool "shared": only entries of parameters without any element index (species-independent weights).
    Returns (masks, picks) with picks = [[parameter name, flat index], ...] in drawing order.
    """
    if pool not in ("nonyb", "shared"):
        raise ValueError(pool)
    groups = element_groups(model, z)
    yb = {name: m for g in groups.values() for name, m in g.items()}
    avail = []  # (name, flat indices that may be drawn)
    for name, p in model.named_parameters():
        if pool == "shared" and name in yb:
            continue
        if name in yb:
            idx = torch.nonzero(~yb[name].reshape(-1), as_tuple=False).reshape(-1).cpu().numpy()
        else:
            idx = None  # all entries
        avail.append((name, p.numel() if idx is None else len(idx), idx))
    sizes = np.array([a[1] for a in avail])
    total = int(sizes.sum())
    draw = np.random.default_rng(seed).choice(total, size=n, replace=False)
    edges = np.concatenate([[0], np.cumsum(sizes)])
    masks, picks = {}, []
    params = dict(model.named_parameters())
    for g in draw:
        k = int(np.searchsorted(edges, g, side="right") - 1)
        name, _, idx = avail[k]
        local = int(g - edges[k])
        flat = local if idx is None else int(idx[local])
        if name not in masks:
            masks[name] = torch.zeros_like(params[name], dtype=torch.bool)
        masks[name].reshape(-1)[flat] = True
        picks.append([name, flat])
    assert n_true(masks) == n
    return masks, {"pool": pool, "pool_size": total, "seed": int(seed), "picks": picks}


def describe(masks):
    """JSON-able description: per parameter the shape, the number of True entries and a hash of the mask."""
    out = {}
    for name, m in masks.items():
        mm = m.detach().cpu().reshape(-1)
        d = {"shape": list(m.shape), "n": int(mm.sum()),
             "sha256": hashlib.sha256(mm.numpy().astype(np.uint8).tobytes()).hexdigest()}
        if d["n"] <= 256:
            d["flat_indices"] = torch.nonzero(mm, as_tuple=False).reshape(-1).tolist()
        out[name] = d
    return out


def check_outside_identical(edited, base, masks):
    """Compare two models (or state dicts). Every tensor entry outside the masks must be bit-identical.

    Returns {"ok", "n_tensors", "n_entries_changed_inside", "violations": [...]}; a tensor that is missing, has
    another shape or dtype, or differs outside its mask is a violation. NaN-safe (bit patterns are compared)."""
    sd_e = edited if isinstance(edited, dict) else edited.state_dict()
    sd_b = base if isinstance(base, dict) else base.state_dict()
    viol, changed = [], 0
    for name in sorted(set(sd_e) | set(sd_b)):
        if name not in sd_e or name not in sd_b:
            viol.append(f"{name}: missing in one model")
            continue
        a, b = sd_e[name].detach().cpu(), sd_b[name].detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            viol.append(f"{name}: shape or dtype differs ({tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype})")
            continue
        if a.is_floating_point():
            # Bit patterns, so that -0.0 vs 0.0 or NaN payloads cannot hide a change.
            same = (a.contiguous().view(torch.int64 if a.dtype == torch.float64 else torch.int32)
                    == b.contiguous().view(torch.int64 if b.dtype == torch.float64 else torch.int32))
        else:
            same = a == b
        m = masks.get(name)
        if m is None:
            if not bool(same.all()):
                viol.append(f"{name}: {int((~same).sum())} entries differ (parameter is not in the mask)")
        else:
            m = m.detach().cpu()
            bad = (~same) & (~m)
            if bool(bad.any()):
                viol.append(f"{name}: {int(bad.sum())} entries differ outside the mask")
            changed += int(((~same) & m).sum())
    return {"ok": not viol, "n_tensors": len(sd_b), "n_entries_changed_inside": changed, "violations": viol}
