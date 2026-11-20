"""One training entry point for every variant of blocks A to F.

The training loop is the loop of scripts/edits_initial_train_masked.py (frozen initial-edit runs): the loss, the evaluation
and the E0 handling are imported from that script, and the steps run in the same order. With --variant E_emb or
E_elem and no data option, a run follows the frozen protocol; only --seed differs (it sets the shuffle order).
Variants (mask rule, base model, data): scripts/edits/variants.py.

Usage (MACE env):
  python -I scripts/edits/train_variant.py --variant NAME --seed S --out DIR [--device cuda] [--resume]
      data options:   [--bootstrap-parents [--bootstrap-seed B]]   parents resampled with replacement
                      [--n-parents N [--subset-seed B]]            nested parent subsets (data efficiency)
                      [--force-cap X]                              frames with max |F| <= X eV/A
      other:          [--lr 1e-3] [--rand-seed R] [--max-epochs 200] [--patience 20] [--max-hours 48]
      smoke tests:    [--smoke] [--limit N] [--max-steps K] [--limit-largest]   (--limit-largest: with --limit,
                      the N frames with the most atoms; probe of the peak GPU memory, see "peak_vram_gb")
      speed:          [--fused-updates]   one forward and backward pass per optimiser update on the frames of the
                      update (8) in place of one per micro-batch (2 frames). Same frames in the same order and the
                      same loss (mean over the micro-batches of each micro-batch's own loss), so the gradient is
                      the same up to float32 rounding (scripts/edits/test_fused.py); the peak GPU memory is the
                      memory of 8 frames, about 4 times the default. Output files and the resume state are the same.
  --seed sets torch and numpy RNG (shuffle order only; every run starts from the same weights).
  --bootstrap-seed sets which parents are drawn (data-sampling variance); it does not touch the order RNG.
  --subset-seed and --rand-seed (default: --seed) use their own numpy generators too.

Outputs in --out (label = variant + option suffixes, variants.label):
  <label>.model         float64 copy of the start checkpoint with ONLY the trained entries written in
  <label>_summary.json  seed, variant, mask sizes, epochs, validation curve, wall time, GPU, package versions,
                        every changed hyperparameter, the mask self-check
  <label>_log.jsonl     one record per epoch;  <label>_ckpt.pt  resume state (after every epoch)
  <label>_mask.json     mask description (random picks included);  <label>_data.json  parents and frames used
"""
import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402
import edit_masks as mk  # noqa: E402
import variants as vr  # noqa: E402
import edits_initial_masks as tm  # noqa: E402
import edits_initial_train_masked as t12  # noqa: E402  (batch_loss, evaluate, make_e0_trainable, HUBER_DELTA)

E0 = mk.E0_NAME
FUSED_CHANGE = ("--fused-updates: one forward and backward pass per optimiser update on the frames of the update; "
                "frames, order and loss as in the default loop (gradient equal up to float32 rounding)")


def make_loader(atoms, model, batch_size, shuffle):
    """Same conversion as edits_initial_train_masked.make_loader, from a list of frames instead of a file."""
    from mace import data as mdata
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.dataloader import DataLoader
    keyspec = mdata.KeySpecification.from_defaults()
    configs = mdata.config_from_atoms_list(atoms, key_specification=keyspec)
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    cutoff = float(model.r_max)
    ds = [mdata.AtomicData.from_config(c, z_table=z_table, cutoff=cutoff) for c in configs]
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# ---------------------------------------------------------------- fused updates (--fused-updates)
def index_loader(loader):
    """Index lists of the micro-batches of `loader` (a shuffled loader of make_loader): same sampler class, length
    and batch size, so for one state of the torch RNG it draws the permutation that `loader` draws and moves the
    RNG as `loader` does (checked in scripts/edits/test_fused.py)."""
    return torch.utils.data.DataLoader(range(len(loader.dataset)), batch_size=loader.batch_size, shuffle=True,
                                       drop_last=False, collate_fn=list)


def update_groups(index_batches, steps_per_update, min_updates):
    """The micro-batches of one epoch of the default loop, grouped by optimiser update. Yields (group, complete):
    group = the index lists of `steps_per_update` consecutive micro-batches (a group can span two passes, as the
    counter i of the default loop does); complete = False for the micro-batches left at the end of the epoch,
    which the default loop accumulates and applies in the step after its loop."""
    group, done = [], 0
    while True:  # one pass (frozen protocol), or repeated passes for the small-subset variants
        for idx in index_batches:
            group.append(idx)
            if len(group) == steps_per_update:
                yield group, True
                group, done = [], done + 1
        if done >= min_updates:
            break
    if group:
        yield group, False


def fused_loss(model, batch, sizes, w_e, w_f, loss_type="huber"):
    """Sum over the micro-batches of t12.batch_loss of the micro-batch, from one forward pass. `batch` holds the
    frames of the micro-batches in order; `sizes` = frames per micro-batch. Each micro-batch keeps its own mean
    reduction: over its frames (E/atom) and over its force components."""
    ptr = batch.ptr.tolist()
    out = model(batch.to_dict(), training=True, compute_force=True)
    n = (batch.ptr[1:] - batch.ptr[:-1]).to(out["energy"].dtype)
    e_pa, e_ref = out["energy"] / n, batch.energy / n
    if loss_type == "huber":
        fn = lambda x, y: torch.nn.functional.huber_loss(x, y, delta=t12.HUBER_DELTA)  # noqa: E731
    else:
        fn = torch.nn.functional.mse_loss
    total, a = 0.0, 0
    for k in sizes:
        b = a + k
        le = fn(e_pa[a:b], e_ref[a:b])
        lf = fn(out["forces"][ptr[a]:ptr[b]], batch.forces[ptr[a]:ptr[b]])
        total = total + w_e * le + w_f * lf
        a = b
    return total


# ---------------------------------------------------------------- masks
def build_masks(model, spec, rand_seed):
    """Masks on the CPU model (before E0 becomes a parameter). Returns (masks, extra description)."""
    rule, extra = spec["mask"], {}
    if rule in ("emb", "elem"):
        masks = tm.yb_masks(model, rule)
    elif rule == "all":
        masks = mk.full_masks(model)
    elif rule == "readout":
        masks = mk.readout_masks(model)
    elif rule.startswith("group:"):
        masks = mk.element_groups(model)[rule.split(":", 1)[1]]
        if not masks:
            raise SystemExit(f"parameter group {rule} is empty for this model: nothing to train")
    elif rule == "E0":
        masks = {}
    elif rule.startswith("row:"):
        masks = tm.yb_masks(model, "emb", z=int(rule.split(":")[1]))
    elif rule.startswith("rand:"):
        _, n, pool = rule.split(":")
        masks, extra = mk.random_masks(model, int(n), rand_seed, pool)
    else:
        raise ValueError(rule)
    return dict(masks), extra


# ---------------------------------------------------------------- data
def parent(a):
    return str(a.info["parent_id"])


def nested_parents(parents, n, seed):
    """First n parents of a seeded permutation of the sorted parent ids: nested in n for one seed."""
    par = sorted(set(parents))
    perm = np.random.default_rng(seed).permutation(len(par))
    return [par[i] for i in perm[:n]]


def bootstrap_draw(parents, seed):
    """len(parents) draws with replacement from the sorted parent ids."""
    par = sorted(set(parents))
    return [par[i] for i in np.random.default_rng(seed).integers(0, len(par), size=len(par))]


def max_force_norm(a):
    return float(np.linalg.norm(a.arrays["REF_forces"], axis=1).max())


def load_data(spec, args):
    from ase.io import read
    setup = vr.SETUPS[spec["setup"]]
    for k in ("train", "val", "start"):
        if not pathlib.Path(setup[k]).exists():
            hint = f" (run scripts/edits/prepare_alignment.py --setup {setup['prep']})" if setup["prep"] else ""
            raise SystemExit(f"missing input {setup[k]}{hint}")
    train, val = read(setup["train"], ":"), read(setup["val"], ":")
    info = {"train_file": tc.rel(setup["train"]), "train_file_sha256": tc.sha256(setup["train"]),
            "val_file": tc.rel(setup["val"]), "val_file_sha256": tc.sha256(setup["val"]),
            "n_train_file": len(train), "n_val_file": len(val),
            "n_train_parents_file": len({parent(a) for a in train})}
    el = spec.get("control_element")
    if el:
        # Frames without the control element give a zero gradient; the validation set needs the element too.
        fr = [a for a in train if el in a.get_chemical_symbols()]
        par = sorted({parent(a) for a in fr})
        if len(par) < 2:
            raise SystemExit(f"fewer than 2 parents with {el} in the training file")
        perm = np.random.default_rng(args.seed).permutation(len(par))
        held = {par[i] for i in perm[: max(1, int(round(0.2 * len(par))))]}
        train = [a for a in fr if parent(a) not in held]
        val = [a for a in fr if parent(a) in held]
        info["control"] = {"element": el, "frames_with_element": len(fr), "parents_with_element": par,
                           "validation_parents": sorted(held)}
    if args.force_cap:
        before = (len(train), len({parent(a) for a in train}))
        fmax = [max_force_norm(a) for a in train]
        train = [a for a, f in zip(train, fmax) if f <= args.force_cap]
        info["force_cap"] = {"cap_eV_A": args.force_cap, "rule": "max over atoms of |F_i| (norm) <= cap",
                             "frames_before": before[0], "parents_before": before[1], "frames_after": len(train),
                             "parents_after": len({parent(a) for a in train}),
                             "kept_sids": [str(a.info["sid"]) for a in train]}
    if args.n_parents:
        chosen = nested_parents([parent(a) for a in train], args.n_parents, args.subset_seed)
        if len(chosen) < args.n_parents:
            raise SystemExit(f"--n-parents {args.n_parents} exceeds the {len(chosen)} parents available")
        keep = set(chosen)
        train = [a for a in train if parent(a) in keep]
        info["n_parents"] = {"n": args.n_parents, "subset_seed": args.subset_seed, "parents": chosen,
                             "frames": len(train)}
    if args.bootstrap_parents:
        by = collections.defaultdict(list)
        for a in train:
            by[parent(a)].append(a)
        draw = bootstrap_draw(list(by), args.bootstrap_seed)
        train = [a for p in draw for a in by[p]]
        info["bootstrap"] = {"bootstrap_seed": args.bootstrap_seed, "n_draws": len(draw),
                             "n_distinct_parents": len(set(draw)), "draws": draw, "frames": len(train)}
    if args.limit and args.limit_largest:   # memory probe: the frames with the most atoms
        train = sorted(train, key=len, reverse=True)[: args.limit]
        val = sorted(val, key=len, reverse=True)[: args.limit]
        info["largest_frames_atoms"] = {"train": [len(a) for a in train], "val": [len(a) for a in val]}
    elif args.limit:
        train, val = train[: args.limit], val[: args.limit]
    info.update({"n_train": len(train), "n_val": len(val), "n_train_parents": len({parent(a) for a in train}),
                 "limit": args.limit})
    if not train or not val:
        raise SystemExit("empty training or validation set")
    return train, val, info


# ---------------------------------------------------------------- save
def save_edited_model(start_path, masks, state, out_path):
    """Save convention of the frozen edits (edits_initial_train_masked.py, "Save:"): a fresh float64 copy of the start
    checkpoint with ONLY the masked entries written in. Converting the whole float32 model back would move every
    weight by float32 rounding. `state` = {name: tensor of the parameter's shape}; `masks` on any device."""
    out = torch.load(start_path, map_location="cpu", weights_only=False)
    out_params = dict(out.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            m = masks[k].cpu()
            tgt = out.atomic_energies_fn.atomic_energies if k == E0 else out_params[k]
            tgt.data[m] = v.detach().cpu()[m].to(tgt.dtype)
    torch.save(out, out_path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(vr.VARIANTS))
    ap.add_argument("--seed", type=int, required=True, help="order seed (torch and numpy RNG: shuffle order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=8, help="frames per optimiser step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", default="huber", choices=["huber", "mse"])
    ap.add_argument("--resume", action="store_true", help="continue from <out>/<label>_ckpt.pt")
    ap.add_argument("--bootstrap-parents", action="store_true",
                    help="resample the training parents with replacement (data-sampling variance)")
    ap.add_argument("--bootstrap-seed", type=int, default=None, help="default: --seed")
    ap.add_argument("--n-parents", type=int, default=None, help="train on the first N parents of a seeded permutation")
    ap.add_argument("--subset-seed", type=int, default=None, help="default: --seed")
    ap.add_argument("--force-cap", type=float, default=None, help="keep training frames with max |F_i| <= cap (eV/A)")
    ap.add_argument("--min-updates-per-epoch", type=int, default=None,
                    help="repeat the training frames within an epoch until this many optimiser updates are done; "
                         f"default 0, or {vr.MIN_UPDATES_SUBSET} with --n-parents and for the Tm control")
    ap.add_argument("--rand-seed", type=int, default=None, help="seed of the random-entry controls; default: --seed")
    ap.add_argument("--smoke", action="store_true", help="smoke test: --limit 16 --max-epochs 1 unless given")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only: first N training and validation frames")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke tests only: stop after K optimiser updates")
    ap.add_argument("--limit-largest", action="store_true",
                    help="with --limit: take the N frames with the most atoms (peak-memory probe of a GPU)")
    ap.add_argument("--fused-updates", action="store_true",
                    help="one forward and backward pass per optimiser update (the --accumulate frames) in place of "
                         "one per micro-batch; same frames, order and loss; about 4 times the peak GPU memory")
    args = ap.parse_args()
    spec = vr.VARIANTS[args.variant]
    setup = vr.SETUPS[spec["setup"]]
    for k in ("bootstrap_seed", "subset_seed", "rand_seed"):
        if getattr(args, k) is None:
            setattr(args, k, args.seed)
    if args.smoke:
        args.limit = args.limit or 16
        args.max_epochs = 1
    subset_run = bool(args.n_parents or spec.get("control_element"))
    if args.min_updates_per_epoch is None:
        args.min_updates_per_epoch = vr.MIN_UPDATES_SUBSET if subset_run else 0
    label = vr.label(args.variant, args.bootstrap_parents, args.n_parents, args.force_cap, args.lr)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_default_dtype(torch.float32)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_e, w_f = 1.0, 100.0

    train_atoms, val_atoms, data_info = load_data(spec, args)
    model = torch.load(setup["start"], map_location="cpu", weights_only=False)
    model = model.float()
    masks, mask_extra = build_masks(model, spec, args.rand_seed)
    if spec["train_e0"] or spec["mask"] == "E0":
        e0m = mk.e0_mask(model)[E0]
        t12.make_e0_trainable(model)
        masks[E0] = e0m
    mask_desc = mk.describe(masks)
    n_mask = mk.n_true(masks)
    tc.write_json(out_dir / f"{label}_mask.json", {"variant": args.variant, "rule": spec["mask"],
                                                   "n_trainable_entries": n_mask, "parameters": mask_desc, **mask_extra})
    tc.write_json(out_dir / f"{label}_data.json", data_info)

    model = model.to(args.device)
    masks = {k: v.to(args.device) for k, v in masks.items()}
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.requires_grad_(name in masks)
    initial = {k: v.detach().clone() for k, v in params.items()}
    trainable = [params[k] for k in masks]
    for k in masks:
        params[k].register_hook(lambda g, m=masks[k]: g * m)
    opt = torch.optim.Adam(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)

    train = make_loader(train_atoms, model, args.micro_batch, True)
    val = make_loader(val_atoms, model, args.micro_batch, False)
    n_train, n_val = len(train_atoms), len(val_atoms)
    steps_per_update = max(1, args.accumulate // args.micro_batch)
    train_index = index_loader(train) if args.fused_updates else None
    log = out_dir / f"{label}_log.jsonl"
    ckpt = out_dir / f"{label}_ckpt.pt"
    best, best_epoch, best_state, bad = float("inf"), -1, None, 0
    n_updates, curve = 0, []
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    v0 = t12.evaluate(model, val, w_e, w_f, args.device, args.loss)
    print(f"{label}: start val loss {v0[0]:.5g} (E rmse {v0[1] * 1000:.1f} meV/atom, F rmse {v0[2]:.4f} eV/A); "
          f"train {n_train}, val {n_val}, trainable {n_mask}", flush=True)
    start_epoch, prior_hours = 1, 0.0
    if args.resume and ckpt.exists():
        # As in the frozen script: trained entries, optimiser, scheduler, early-stopping state, elapsed time and
        # the CPU RNG (loader shuffle), so the continuation matches an uninterrupted run.
        st = torch.load(ckpt, map_location=args.device, weights_only=False)
        with torch.no_grad():
            for k, v in st["params"].items():
                params[k].copy_(v)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        best, best_epoch, bad, v0 = st["best"], st["best_epoch"], st["bad"], st["v0"]
        best_state = {k: v.to(args.device) for k, v in st["best_state"].items()} if st["best_state"] else None
        torch.set_rng_state(st["rng_cpu"].cpu())
        np.random.set_state(st["rng_np"])
        start_epoch, prior_hours, n_updates, curve = st["epoch"] + 1, st["hours"], st["n_updates"], st["curve"]
        print(f"{label}: resumed after epoch {st['epoch']} (best epoch {best_epoch})", flush=True)
    elif log.exists():
        log.unlink()  # a fresh run starts a fresh log
    hours = lambda: prior_hours + (time.time() - t0) / 3600  # noqa: E731
    stop_reason = "max_epochs"
    for epoch in range(start_epoch, args.max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        i, capped = 0, False
        if args.fused_updates:  # one forward and backward pass per optimiser update: same frames, same loss
            for group, complete in update_groups(train_index, steps_per_update, args.min_updates_per_epoch):
                batch = train.collate_fn([train.dataset[j] for idx in group for j in idx]).to(args.device)
                loss = fused_loss(model, batch, [len(idx) for idx in group], w_e, w_f, args.loss)
                (loss / steps_per_update).backward()
                if complete:  # an incomplete group is the partial accumulation that the step below applies
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    tm.restore_unmasked(model, masks, initial)
                    n_updates += 1
                    if args.max_steps and n_updates >= args.max_steps:
                        capped = True
                        break
        else:
            while True:  # one pass (frozen protocol), or repeated passes for the small-subset variants
                for batch in train:
                    i += 1
                    batch = batch.to(args.device)
                    loss, _, _ = t12.batch_loss(model, batch, w_e, w_f, args.loss)
                    (loss / steps_per_update).backward()
                    if i % steps_per_update == 0:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        tm.restore_unmasked(model, masks, initial)
                        n_updates += 1
                        if args.max_steps and n_updates >= args.max_steps:
                            capped = True
                            break
                if capped or i // steps_per_update >= args.min_updates_per_epoch:
                    break
        opt.step()
        opt.zero_grad(set_to_none=True)
        tm.restore_unmasked(model, masks, initial)
        model.eval()
        v = t12.evaluate(model, val, w_e, w_f, args.device, args.loss)
        sched.step(v[0])
        rec = {"epoch": epoch, "val_loss": v[0], "val_E_rmse_meV_atom": v[1] * 1000, "val_F_rmse": v[2],
               "lr": opt.param_groups[0]["lr"], "hours": hours(), "n_updates": n_updates}
        curve.append(rec)
        tc.append_jsonl(log, rec)
        print(json.dumps(rec), flush=True)
        if v[0] < best:
            best, best_epoch, bad = v[0], epoch, 0
            best_state = {k: params[k].detach().clone() for k in masks}
        else:
            bad += 1
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"epoch": epoch, "params": {k: params[k].detach().clone() for k in masks},
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "best_epoch": best_epoch,
                    "bad": bad, "v0": v0, "best_state": best_state, "rng_cpu": torch.get_rng_state(),
                    "rng_np": np.random.get_state(), "hours": hours(), "n_updates": n_updates, "curve": curve}, tmp)
        for _try in range(120):  # Windows: an uploader may hold the old checkpoint open for a moment
            try:
                tmp.replace(ckpt)  # atomic: an interruption never leaves a half-written checkpoint
                break
            except PermissionError:
                if _try == 119:
                    raise
                __import__("time").sleep(1.0)
        if capped:
            stop_reason = "max_steps"
            break
        if not np.isfinite(v[0]):
            stop_reason = "non_finite_validation_loss"
            break
        if bad >= args.patience:
            stop_reason = "early_stopping"
            break
        if hours() > args.max_hours:
            stop_reason = "wall_clock_cap"
            break
    if best_state is None:  # no finite validation loss: the saved model equals the start checkpoint
        best_state = {k: initial[k].clone() for k in masks}

    model_path = out_dir / f"{label}.model"
    saved = save_edited_model(setup["start"], masks, best_state, model_path)
    base = torch.load(setup["start"], map_location="cpu", weights_only=False)
    check = mk.check_outside_identical(saved, base, {k: v.cpu() for k, v in masks.items()})
    delta = {k: float((best_state[k] - initial[k]).norm()) for k in best_state}
    summary = {
        "task": "edits", "block": spec["block"], "variant": args.variant, "label": label,
        "seed": args.seed, "bootstrap_parents": args.bootstrap_parents,
        "bootstrap_seed": args.bootstrap_seed if args.bootstrap_parents else None,
        "n_parents": args.n_parents, "subset_seed": args.subset_seed if args.n_parents else None,
        "force_cap_eV_A": args.force_cap,
        "rand_seed": args.rand_seed if spec["mask"].startswith("rand:") else None,
        "setup": spec["setup"], "setup_note": setup["note"],
        "start_checkpoint": tc.rel(setup["start"]), "start_checkpoint_sha256": tc.sha256(setup["start"]),
        "published_model": tc.rel(setup["published"]),
        "mask_rule": spec["mask"], "train_e0": bool(spec["train_e0"] or spec["mask"] == "E0"),
        "mask_size": n_mask, "mask_per_parameter": {k: d["n"] for k, d in mask_desc.items()},
        "relax_scope": spec["scope"],
        "hyperparameters": {"dtype": "float32", "optimiser": "Adam", "lr": args.lr, "weight_decay": 0.0,
                            "scheduler": "ReduceLROnPlateau(factor 0.5, patience 5)", "micro_batch": args.micro_batch,
                            "accumulate_frames": args.accumulate, "loss": args.loss, "huber_delta": t12.HUBER_DELTA,
                            "w_E": w_e, "w_F": w_f, "max_epochs": args.max_epochs, "patience": args.patience,
                            "max_hours": args.max_hours, "min_updates_per_epoch": args.min_updates_per_epoch,
                            **({"fused_updates": True} if args.fused_updates else {})},
        "changes_vs_frozen_runs": list(spec["changes"])
        + ([vr.OPTION_CHANGES["bootstrap"]] if args.bootstrap_parents else [])
        + ([vr.OPTION_CHANGES["n_parents"]] if args.n_parents else [])
        + ([vr.OPTION_CHANGES["force_cap"]] if args.force_cap else [])
        + ([vr.OPTION_CHANGES["lr"]] if abs(args.lr - 1e-3) > 1e-12 else [])
        + ([FUSED_CHANGE] if args.fused_updates else []),
        "data": {k: v for k, v in data_info.items() if not isinstance(v, dict)},
        "epochs_run": len(curve), "n_optimiser_updates": n_updates, "best_epoch": best_epoch,
        "best_val_loss": best, "start_val_loss": v0[0], "start_val_E_rmse_meV_atom": v0[1] * 1000,
        "start_val_F_rmse": v0[2], "stop_reason": stop_reason, "validation_curve": curve,
        "wall_time_hours": hours(), "update_norms": delta,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 2 ** 30) if args.device.startswith("cuda") else None,
        "gpu": tc.gpu_info(args.device), "versions": tc.package_versions(), **tc.host_info(),
        "git_commit": tc.git_commit(), "command": " ".join(sys.argv),
        "smoke": bool(args.smoke or args.limit or args.max_steps),
        "model_file": tc.rel(model_path), "model_sha256": tc.sha256(model_path),
        "mask_check": {"what": "every tensor entry of the saved model outside the mask is bit-identical to the "
                               "start checkpoint", **check},
    }
    if spec["mask"] in ("emb",) or spec["mask"].startswith("row:"):
        name = "node_embedding.linear.weight"
        row = best_state[name] - initial[name]
        summary["row_update"] = row[masks[name]].cpu().tolist()
        if spec["mask"] == "emb":
            summary["yb_row_update"] = summary["row_update"]  # key of the frozen summaries
    tc.write_json(out_dir / f"{label}_summary.json", summary)
    print(f"{label}: done, best epoch {best_epoch}, val loss {best:.5g}, stop {stop_reason}, "
          f"mask check {'PASS' if check['ok'] else 'FAIL'} ({check['n_entries_changed_inside']} entries changed)",
          flush=True)
    if not check["ok"]:
        print("\n".join(check["violations"][:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
