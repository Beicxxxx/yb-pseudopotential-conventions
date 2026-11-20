"""Localisation of the Yb convention in MACE: Yb-indexed parameter masks of a ScaleShiftMACE model.

The Yb-indexed parameters of MACE (fixed before the edits) are: the Yb row of the node-embedding
linear map; the Yb slices of the element-dependent symmetric-contraction weights in each product block;
the Yb slices of the skip tensor-product weights in each interaction block (which take the one-hot as
input); Yb's E0.

Levels:
  "emb"  -> node_embedding.linear.weight, Yb row only            (E_emb, E_emb_F)
  "elem" -> "emb" + every symmetric-contraction tensor (weights_max and weights[*]) at dim 0 = Yb,
            + every skip_tp instruction at the node-attr dim = Yb  (E_elem; Yb's E0 handled separately)

e3nn stores both linear-map and tensor-product weights as flat 1-D tensors; the Yb slices are located
through `weight_views(weight=mask)` per instruction (never by reshaping the flat tensor), as a review
of the plan required.
"""
import torch


def element_index(model, z):
    return [int(x) for x in model.atomic_numbers.tolist()].index(z)


def yb_masks(model, level, z=70):
    """Return {parameter name: bool mask of the parameter's shape} for the Yb-indexed entries."""
    if level not in ("emb", "elem"):
        raise ValueError(level)
    iz = element_index(model, z)
    n_el = len(model.atomic_numbers)
    params = dict(model.named_parameters())
    masks = {}

    # Node embedding: o3.Linear(89x0e -> 128x0e); one instruction with view (mul_in = n_el, mul_out).
    lin = model.node_embedding.linear
    m = torch.zeros_like(lin.weight, dtype=torch.bool)
    views = list(lin.weight_views(weight=m))
    if len(views) != 1 or views[0].shape[0] != n_el:
        raise RuntimeError(f"unexpected node-embedding layout {[tuple(v.shape) for v in views]}")
    views[0][iz, :] = True
    masks["node_embedding.linear.weight"] = m
    if level == "emb":
        return masks

    for name, p in params.items():
        if ".symmetric_contractions.contractions." in name and (".weights_max" in name or ".weights." in name):
            if p.shape[0] != n_el:
                raise RuntimeError(f"{name}: dim 0 is {p.shape[0]}, expected {n_el} elements")
            mm = torch.zeros_like(p, dtype=torch.bool)
            mm[iz] = True
            masks[name] = mm
    for i, block in enumerate(model.interactions):
        tp = block.skip_tp
        name = f"interactions.{i}.skip_tp.weight"
        mm = torch.zeros_like(tp.weight, dtype=torch.bool)
        found = 0
        for _, ins, view in tp.weight_views(weight=mm, yield_instruction=True):
            # Input 2 of skip_tp is node_attrs (the element one-hot): dim 1 of a 'uvw' path is the element.
            if tp.irreps_in2[ins.i_in2].mul != n_el or view.shape[1] != n_el:
                raise RuntimeError(f"{name}: unexpected path shape {tuple(view.shape)}")
            view[:, iz, :] = True
            found += 1
        if found == 0:
            raise RuntimeError(f"{name}: no weighted path")
        masks[name] = mm
    return masks


def count(masks):
    return {k: int(v.sum()) for k, v in masks.items()}


def restore_unmasked(model, masks, initial):
    """Reset every entry outside the masks to its initial value (call after each optimiser step)."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in masks:
                p.data[~masks[name]] = initial[name][~masks[name]]
            else:
                p.data.copy_(initial[name])
