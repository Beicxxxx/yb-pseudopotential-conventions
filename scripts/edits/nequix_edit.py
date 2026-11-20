"""Edit-stage block E: the Yb species-embedding edit on a second architecture, nequix-mp-1 (torch backend).

Run in the Nequix env (envs/nequix: nequix 0.4.5, torch, torch-geometric). Design note:

Where Nequix holds the species. The input node feature is the element one-hot (89x0e). It enters two linear maps
of the first layer, and nothing else in the network takes the element as an input:
  layers.0.linear_1.weight   89x0e -> 89x0e, view (89, 89): row = element of the SENDING atom (the neighbour)
  layers.0.skip.weight       89x0e -> 256x0e, view (89, 256): row = element of the CENTRAL atom (self connection)
(`index_weights` is false in the published checkpoints, so no deeper layer has per-element weights; the other
tensors with a dimension of 89 in layer 0, e.g. linear_2, are indexed by channel, not by element.) The per-element
atomic energy is the buffer `atom_energies`.

The edit N_emb. Trainable = the Yb row of both maps: 89 + 256 = 345 entries. This is the whole image of the Yb
one-hot, i.e. Nequix's species embedding of Yb. MACE's node-embedding row plays both roles at once (it feeds the
messages a Yb atom sends and the Yb atom's own features), so N_emb is the counterpart of E_emb; because Nequix
has no other Yb-indexed weight, N_emb is also the counterpart of E_elem (without the E0). --part skip or nbr
trains one of the two rows alone (site sweep of this architecture).

Protocol, kept equal to the MACE edits (scripts/edits_initial_train_masked.py): start = nequix-mp-1 with Yb's atomic
energy += c_Yb (alignment of the OMat24 S_edit labels against nequix-mp-1, same least-squares procedure, fitted
with float32 nequix-mp-1 energies); float32; Adam lr 1e-3 without weight decay; ReduceLROnPlateau(0.5, 5);
micro-batch 2 accumulated to 8 frames; Huber (delta 0.01) on E/atom (weight 1) and force components (weight 100);
at most 200 epochs; early stopping on aligned S_edit-val (patience 20); best-validation checkpoint; after every
optimiser step every entry outside the mask is reset to its start value.
Differences from the MACE edits: Nequix's own training loss (MAE, weights 20/20/5, Muon, EMA) is not used; the
published weights and the inference are float32, so the saved model is a copy of the
start checkpoint in its native float32 with only the trained entries written in (bit-identical elsewhere).

Usage (Nequix env):
  python -I scripts/edits/nequix_edit.py prepare [--device cuda] [--limit N] [--out-dir DIR]
  python -I scripts/edits/nequix_edit.py train --seed S --out DIR [--part emb|skip|nbr] [--device cuda]
         [--resume] [--smoke] [--limit N] [--max-steps K] [--prep-dir DIR]
Outputs of prepare (default results/edits/prep/edit_nequix): S_edit_{train,val,test}_aligned.extxyz,
S_val_aligned.extxyz, alignment.json, nequix-mp-1-E_E0-edit_nequix.pt.
Outputs of train: <label>.pt (label N_emb, N_emb_skip or N_emb_nbr), <label>_summary.json, <label>_log.jsonl,
<label>_ckpt.pt, <label>_mask.json.
"""
import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402

BASE = tc.WEIGHTS / "nequix" / "nequix-mp-1.pt"
PREP_DIR = tc.PREP / "edit_nequix"
START_NAME = "nequix-mp-1-E_E0-edit_nequix.pt"
HUBER_DELTA = 0.01
ROWS = {"nbr": "layers.0.linear_1.weight", "skip": "layers.0.skip.weight"}
LABEL = {"emb": "N_emb", "skip": "N_emb_skip", "nbr": "N_emb_nbr"}


# ---------------------------------------------------------------- model, masks
def load(path):
    from nequix.torch_impl.model import load_model
    return load_model(str(path), False)   # (model, config); no OpenEquivariance kernel (as in fingerprint_relax.py)


def species_index(config, z=70):
    return sorted(config["atomic_numbers"]).index(z)


def yb_masks(model, config, z=70, part="emb"):
    """{parameter name: bool mask}: the row of element z in the two first-layer maps that read the one-hot."""
    n_sp, iz = len(config["atomic_numbers"]), species_index(config, z)
    if any(getattr(layer, "index_weights", False) for layer in model.layers):
        raise RuntimeError("index_weights is set: deeper layers have per-element weights; masks not implemented")
    out = {}
    for key, name in ROWS.items():
        if part not in ("emb", key):
            continue
        lin = model.layers[0].linear_1 if key == "nbr" else model.layers[0].skip
        if not any(mul == n_sp for mul, _ in lin.irreps_in):
            raise RuntimeError(f"{name}: the input is not the element one-hot")
        m = torch.zeros_like(lin.weight, dtype=torch.bool)
        views = list(lin.weight_views(weight=m))
        if len(views) != 1 or views[0].shape[0] != n_sp:
            raise RuntimeError(f"{name}: unexpected layout {[tuple(v.shape) for v in views]}")
        views[0][iz, :] = True
        out[name] = m
    return out


def n_true(masks):
    return int(sum(int(m.sum()) for m in masks.values()))


def restore_unmasked(model, masks, initial):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in masks:
                p.data[~masks[name]] = initial[name][~masks[name]]
            else:
                p.data.copy_(initial[name])


def check_outside_identical(sd_edit, sd_base, masks):
    """Every state-dict entry outside the masks must be bit-identical (float32 bit patterns)."""
    viol, changed = [], 0
    for name in sorted(set(sd_edit) | set(sd_base)):
        if name not in sd_edit or name not in sd_base:
            viol.append(f"{name}: missing in one model")
            continue
        a, b = sd_edit[name].detach().cpu(), sd_base[name].detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            viol.append(f"{name}: shape or dtype differs")
            continue
        same = (a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)) if a.dtype == torch.float32 \
            else (a.contiguous().view(torch.int64) == b.contiguous().view(torch.int64)) if a.dtype == torch.float64 \
            else a == b
        m = masks.get(name)
        bad = ~same if m is None else (~same) & (~m.cpu())
        if bool(bad.any()):
            viol.append(f"{name}: {int(bad.sum())} entries differ outside the mask")
        if m is not None:
            changed += int(((~same) & m.cpu()).sum())
    return {"ok": not viol, "n_tensors": len(sd_base), "n_entries_changed_inside": changed, "violations": viol}


def save_edited(start_path, masks, state, out_path):
    """A fresh copy of the start checkpoint (native float32) with ONLY the masked entries written in."""
    from nequix.torch_impl.model import save_model
    model, config = load(start_path)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            m = masks[k].cpu()
            params[k].data[m] = v.detach().cpu()[m].to(params[k].dtype)
    save_model(str(out_path), model, config)
    return model, config


# ---------------------------------------------------------------- data, loss
def to_data(atoms, atom_indices, cutoff):
    from nequix.data import dict_to_pytorch_geometric, preprocess_graph
    g = preprocess_graph(atoms, atom_indices, cutoff, False)
    if "REF_energy" in atoms.info:
        g["energy"] = np.array([atoms.info["REF_energy"]], dtype=np.float32)
        g["forces"] = np.asarray(atoms.arrays["REF_forces"], dtype=np.float32)
    return dict_to_pytorch_geometric(g)


def make_loader(frames, config, batch_size, shuffle):
    from nequix.data import atomic_numbers_to_indices
    from torch_geometric.loader import DataLoader
    idx = atomic_numbers_to_indices(config["atomic_numbers"])
    return DataLoader([to_data(a, idx, config["cutoff"]) for a in frames], batch_size=batch_size, shuffle=shuffle)


def predict(model, batch):
    """(energy per graph, forces); the forces carry a graph only in training mode (model.train())."""
    from nequix.torch_impl.model import scatter
    e_node, forces, _ = model(batch.x, batch.positions, batch.edge_attr, batch.edge_index,
                              getattr(batch, "cell", None), batch.n_node, batch.n_edge, batch.batch)
    return scatter(e_node, batch.batch, dim=0, dim_size=batch.n_node.size(0)), forces


def batch_loss(model, batch, w_e, w_f):
    """Same loss as edits_initial_train_masked.batch_loss: (weighted Huber loss, MSE of E/atom, MSE of force components)."""
    energy, forces = predict(model, batch)
    n = batch.n_node.to(energy.dtype)
    e_pa, e_ref = energy / n, batch.energy / n
    mse_e = torch.mean((e_pa - e_ref) ** 2)
    mse_f = torch.mean((forces - batch.forces) ** 2)
    le = torch.nn.functional.huber_loss(e_pa, e_ref, delta=HUBER_DELTA)
    lf = torch.nn.functional.huber_loss(forces, batch.forces, delta=HUBER_DELTA)
    return w_e * le + w_f * lf, float(mse_e), float(mse_f)


def evaluate(model, loader, w_e, w_f, device):
    tot, e_sum, f_sum, n = 0.0, 0.0, 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        loss, le, lf = batch_loss(model, batch, w_e, w_f)
        k = int(batch.num_graphs)
        tot += float(loss) * k
        e_sum += le * k
        f_sum += lf * k
        n += k
        del loss
    return tot / n, (e_sum / n) ** 0.5, (f_sum / n) ** 0.5


# ---------------------------------------------------------------- prepare
def prepare(args):
    """Alignment of the OMat24 S_edit labels against nequix-mp-1 and the E_E0 start checkpoint."""
    from ase.io import write
    from nequix.calculator import NequixCalculator
    from nequix.torch_impl.model import save_model

    import prepare_alignment as pa
    import edits_initial_prepare as t12p
    out = pathlib.Path(args.out_dir) if args.out_dir else PREP_DIR
    out.mkdir(parents=True, exist_ok=True)
    sets = tc.DATA / "omat24" / "sets"
    files = {k: sets / f"{k}.extxyz" for k in t12p.SHA}
    data = {k: t12p.read_checked(p, t12p.SHA[k]) for k, p in files.items()}
    if args.limit:
        data = {k: v[: args.limit] for k, v in data.items()}
    cache_path = out / "base_energies_train.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [a for a in data["S_edit_train"] if str(a.info["sid"]) not in cache]
    if todo:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("no GPU")
        calc = NequixCalculator(model_path=str(BASE), backend="torch", use_kernel=False)  # device: cuda if available
        for i, a in enumerate(todo, start=1):
            b = a.copy()
            b.calc = calc
            cache[str(a.info["sid"])] = float(b.get_potential_energy())
            if i % 500 == 0 or i == len(todo):
                tc.write_text(cache_path, json.dumps(cache))
                print(f"  nequix-mp-1 energies {i}/{len(todo)}", flush=True)
    train = data["S_edit_train"]
    const, info = pa.fit_constants(train, [cache[str(a.info["sid"])] for a in train])
    info.update({"setup": "edit_nequix", "base_model": tc.rel(BASE), "base_model_sha256": tc.sha256(BASE),
                 "base_energies": "nequix-mp-1 float32 (torch backend, no kernel)", "limit": args.limit,
                 "input_files": {k: {"path": tc.rel(p), "sha256": t12p.SHA[k]} for k, p in files.items()}})
    print(f"alignment[edit_nequix]: {len(info['elements'])} elements, rank {info['rank']}, cond "
          f"{info['condition_number']:.3g}, c_Yb {const['Yb']:.4f} eV, RMS residual "
          f"{info['rms_per_atom_residual_meV']:.1f} meV/atom", flush=True)
    written = {}
    for k, frames in data.items():
        al, skipped = pa.aligned_frames(frames, const)
        name = f"{k}_aligned.extxyz"
        with open(out / name, "w", encoding="utf-8", newline="\n") as fh:
            write(fh, al, format="extxyz")
        written[name] = tc.sha256(out / name)
        info[f"{k}_frames"], info[f"{k}_excluded"] = len(al), skipped
        print(f"  {k}: {len(al)} aligned, {len(skipped)} excluded (element outside the fit)", flush=True)
    model, config = load(BASE)
    iz = species_index(config)
    with torch.no_grad():
        model.atom_energies[iz] += const["Yb"]
    config = copy.deepcopy(config)
    config["atom_energies"]["70"] = float(model.atom_energies[iz])
    save_model(str(out / START_NAME), model, config)
    base_model, _ = load(BASE)
    chk = check_outside_identical(load(out / START_NAME)[0].state_dict(), base_model.state_dict(),
                                  {"atom_energies": torch.arange(len(config["atomic_numbers"])) == iz})
    info.update({"Yb_E0_after_eV": config["atom_energies"]["70"], "E_E0_checkpoint": tc.rel(out / START_NAME),
                 "E_E0_checkpoint_sha256": tc.sha256(out / START_NAME), "E_E0_only_Yb_energy_changed": chk["ok"],
                 "versions": tc.package_versions(), "gpu": tc.gpu_info(args.device)})
    tc.write_json(out / "alignment.json", info)
    tc.write_text(out / "SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(written.items()))
                  + f"{info['E_E0_checkpoint_sha256']}  {START_NAME}\n")
    print(f"done: {tc.rel(out)}; start checkpoint differs from nequix-mp-1 only in Yb's energy: {chk['ok']}")
    sys.exit(0 if chk["ok"] else 1)


# ---------------------------------------------------------------- train
def train(args):
    from ase.io import read
    label = LABEL[args.part]
    prep = pathlib.Path(args.prep_dir) if args.prep_dir else PREP_DIR
    start = prep / START_NAME
    files = {"train": prep / "S_edit_train_aligned.extxyz", "val": prep / "S_edit_val_aligned.extxyz"}
    for p in [start, *files.values()]:
        if not p.exists():
            raise SystemExit(f"missing input {p} (run: nequix_edit.py prepare)")
    if args.smoke:
        args.limit = args.limit or 16
        args.max_epochs = 1
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_default_dtype(torch.float32)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_e, w_f = 1.0, 100.0

    tr_atoms, va_atoms = read(files["train"], ":"), read(files["val"], ":")
    if args.limit:
        tr_atoms, va_atoms = tr_atoms[: args.limit], va_atoms[: args.limit]
    model, config = load(start)
    masks = yb_masks(model, config, part=args.part)
    tc.write_json(out_dir / f"{label}_mask.json", {"variant": label, "n_trainable_entries": n_true(masks),
                                                   "parameters": {k: {"shape": list(m.shape), "n": int(m.sum()),
                                                                      "flat_indices": torch.nonzero(m.reshape(-1)).reshape(-1).tolist()}
                                                                  for k, m in masks.items()}})
    model = model.to(args.device)
    masks = {k: v.to(args.device) for k, v in masks.items()}
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.requires_grad_(name in masks)
    initial = {k: v.detach().clone() for k, v in params.items()}
    for k in masks:
        params[k].register_hook(lambda g, m=masks[k]: g * m)
    opt = torch.optim.Adam([params[k] for k in masks], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    train_loader = make_loader(tr_atoms, config, args.micro_batch, True)
    val_loader = make_loader(va_atoms, config, args.micro_batch, False)
    steps_per_update = max(1, args.accumulate // args.micro_batch)
    log, ckpt = out_dir / f"{label}_log.jsonl", out_dir / f"{label}_ckpt.pt"
    best, best_epoch, best_state, bad, n_updates, curve = float("inf"), -1, None, 0, 0, []
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.eval()
    v0 = evaluate(model, val_loader, w_e, w_f, args.device)
    print(f"{label}: start val loss {v0[0]:.5g} (E rmse {v0[1] * 1000:.1f} meV/atom, F rmse {v0[2]:.4f} eV/A); "
          f"train {len(tr_atoms)}, val {len(va_atoms)}, trainable {n_true(masks)}", flush=True)
    start_epoch, prior_hours = 1, 0.0
    if args.resume and ckpt.exists():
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
        log.unlink()
    hours = lambda: prior_hours + (time.time() - t0) / 3600  # noqa: E731
    stop_reason = "max_epochs"
    for epoch in range(start_epoch, args.max_epochs + 1):
        model.train()   # the model builds the force graph only in training mode; it has no dropout or batch norm
        opt.zero_grad(set_to_none=True)
        capped = False
        for i, batch in enumerate(train_loader, start=1):
            batch = batch.to(args.device)
            loss, _, _ = batch_loss(model, batch, w_e, w_f)
            (loss / steps_per_update).backward()
            if i % steps_per_update == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                restore_unmasked(model, masks, initial)
                n_updates += 1
                if args.max_steps and n_updates >= args.max_steps:
                    capped = True
                    break
        opt.step()
        opt.zero_grad(set_to_none=True)
        restore_unmasked(model, masks, initial)
        model.eval()
        v = evaluate(model, val_loader, w_e, w_f, args.device)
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
        torch.save({"epoch": epoch, "params": {k: params[k].detach().clone() for k in masks}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "best_epoch": best_epoch, "bad": bad, "v0": v0,
                    "best_state": best_state, "rng_cpu": torch.get_rng_state(), "rng_np": np.random.get_state(),
                    "hours": hours(), "n_updates": n_updates, "curve": curve}, tmp)
        for _try in range(120):  # Windows: an uploader may hold the old checkpoint open for a moment
            try:
                tmp.replace(ckpt)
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
    if best_state is None:
        best_state = {k: initial[k].clone() for k in masks}
    model_path = out_dir / f"{label}.pt"
    save_edited(start, masks, best_state, model_path)
    cpu_masks = {k: v.cpu() for k, v in masks.items()}
    check = check_outside_identical(load(model_path)[0].state_dict(), load(start)[0].state_dict(), cpu_masks)
    summary = {
        "task": "edits", "block": "E", "variant": label, "label": label, "seed": args.seed, "model": "nequix-mp-1",
        "start_checkpoint": tc.rel(start), "start_checkpoint_sha256": tc.sha256(start),
        "published_model": tc.rel(BASE), "mask_rule": f"Yb row of {', '.join(sorted(cpu_masks))}",
        "mask_size": n_true(cpu_masks), "mask_per_parameter": {k: int(m.sum()) for k, m in cpu_masks.items()},
        "relax_scope": "yb",
        "hyperparameters": {"dtype": "float32", "optimiser": "Adam", "lr": args.lr, "weight_decay": 0.0,
                            "scheduler": "ReduceLROnPlateau(factor 0.5, patience 5)", "micro_batch": args.micro_batch,
                            "accumulate_frames": args.accumulate, "loss": "huber", "huber_delta": HUBER_DELTA,
                            "w_E": w_e, "w_F": w_f, "max_epochs": args.max_epochs, "patience": args.patience,
                            "max_hours": args.max_hours},
        "changes_vs_frozen_runs": ["second architecture (Nequix, torch backend without kernel); S_edit labels "
                                   "aligned against nequix-mp-1 (new c_el, new E_E0)",
                                   "trainable = the Yb row of the two first-layer maps that read the element one-hot",
                                   "saved model in the checkpoint's native float32 (Nequix inference is float32)"],
        "data": {"train_file": tc.rel(files["train"]), "train_file_sha256": tc.sha256(files["train"]),
                 "val_file": tc.rel(files["val"]), "val_file_sha256": tc.sha256(files["val"]),
                 "n_train": len(tr_atoms), "n_val": len(va_atoms), "limit": args.limit},
        "epochs_run": len(curve), "n_optimiser_updates": n_updates, "best_epoch": best_epoch, "best_val_loss": best,
        "start_val_loss": v0[0], "start_val_E_rmse_meV_atom": v0[1] * 1000, "start_val_F_rmse": v0[2],
        "stop_reason": stop_reason, "validation_curve": curve, "wall_time_hours": hours(),
        "update_norms": {k: float((best_state[k] - initial[k]).norm()) for k in best_state},
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 2 ** 30) if args.device.startswith("cuda") else None,
        "gpu": tc.gpu_info(args.device), "versions": tc.package_versions(), **tc.host_info(),
        "git_commit": tc.git_commit(), "command": " ".join(sys.argv),
        "smoke": bool(args.smoke or args.limit or args.max_steps),
        "model_file": tc.rel(model_path), "model_sha256": tc.sha256(model_path),
        "mask_check": {"what": "every state-dict entry of the saved model outside the mask is bit-identical to the "
                               "start checkpoint", **check},
    }
    tc.write_json(out_dir / f"{label}_summary.json", summary)
    print(f"{label}: done, best epoch {best_epoch}, val loss {best:.5g}, stop {stop_reason}, "
          f"mask check {'PASS' if check['ok'] else 'FAIL'} ({check['n_entries_changed_inside']} entries changed)",
          flush=True)
    sys.exit(0 if check["ok"] else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--limit", type=int, default=None, help="smoke tests only")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--part", default="emb", choices=sorted(LABEL))
    t.add_argument("--prep-dir", default=None)
    t.add_argument("--device", default="cuda")
    t.add_argument("--max-epochs", type=int, default=200)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--max-hours", type=float, default=48.0)
    t.add_argument("--micro-batch", type=int, default=2)
    t.add_argument("--accumulate", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    (prepare if args.cmd == "prepare" else train)(args)


if __name__ == "__main__":
    main()
