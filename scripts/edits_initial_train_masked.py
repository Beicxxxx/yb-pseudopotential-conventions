"""Masked training of the Yb-indexed edits E_emb, E_elem and E_emb_F.

All start from M_MP + E_E0 (weights/mace-mp-0-medium-E_E0.model). Only the Yb-indexed entries
(scripts/edits_initial_masks.py) change: gradients are masked, Adam has no weight decay, and after every
optimiser step every other entry is reset to its initial value. For E_elem, Yb's E0 is trainable.

Training in float32 (fixed before the runs). Loss = w_E * L(E/atom) + w_F * L(F components) with L =
Huber (delta 0.01, MACE default; robust to the few rattled frames with forces of hundreds of eV/A), w_E = 1,
w_F = 100 (E_emb_F: w_E = 0). Validation loss uses the same L; MSEs are logged. Adam lr 1e-3, ReduceLROnPlateau(0.5, patience 5), micro-batch 2
with gradient accumulation to 8 frames, at most 200 epochs, early stopping on the S_edit-val loss
(patience 20), best-val checkpoint kept, optional wall-clock cap.

Usage:
  python -I scripts/edits_initial_train_masked.py --edit E_emb|E_elem|E_emb_F --data-dir DIR --out-dir DIR
         [--device cuda] [--max-epochs 200] [--max-hours 48] [--limit N]   (--limit: smoke tests only)
Outputs in --out-dir: <edit>.model (best-val, float32), <edit>_log.jsonl (per epoch), <edit>_summary.json.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import edits_initial_masks as tm  # noqa: E402

SEED = 20261106
LEVEL = {"E_emb": "emb", "E_emb_F": "emb", "E_elem": "elem"}


def make_loader(path, model, batch_size, shuffle, limit=None):
    from ase.io import read
    from mace import data as mdata
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.dataloader import DataLoader
    atoms = read(path, ":")
    if limit:
        atoms = atoms[:limit]
    keyspec = mdata.KeySpecification.from_defaults()
    configs = mdata.config_from_atoms_list(atoms, key_specification=keyspec)
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    cutoff = float(model.r_max)
    ds = [mdata.AtomicData.from_config(c, z_table=z_table, cutoff=cutoff) for c in configs]
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False), len(atoms)


HUBER_DELTA = 0.01  # MACE's default huber_delta


def batch_loss(model, batch, w_e, w_f, loss_type="huber"):
    """Returns (weighted loss, MSE of E/atom, MSE of force components); the last two are for logging."""
    out = model(batch.to_dict(), training=True, compute_force=True)
    n = (batch.ptr[1:] - batch.ptr[:-1]).to(out["energy"].dtype)
    e_pa, e_ref = out["energy"] / n, batch.energy / n
    mse_e = torch.mean((e_pa - e_ref) ** 2)
    mse_f = torch.mean((out["forces"] - batch.forces) ** 2)
    if loss_type == "huber":
        le = torch.nn.functional.huber_loss(e_pa, e_ref, delta=HUBER_DELTA)
        lf = torch.nn.functional.huber_loss(out["forces"], batch.forces, delta=HUBER_DELTA)
    else:
        le, lf = mse_e, mse_f
    return w_e * le + w_f * lf, float(mse_e), float(mse_f)


def evaluate(model, loader, w_e, w_f, device, loss_type):
    tot, e_sum, f_sum, n = 0.0, 0.0, 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        loss, le, lf = batch_loss(model, batch, w_e, w_f, loss_type)
        k = int(batch.num_graphs)
        tot += float(loss) * k
        e_sum += le * k
        f_sum += lf * k
        n += k
        del loss
    return tot / n, (e_sum / n) ** 0.5, (f_sum / n) ** 0.5


def make_e0_trainable(model):
    blk = model.atomic_energies_fn
    e0 = blk.atomic_energies.detach().clone()
    del blk._buffers["atomic_energies"]
    blk.atomic_energies = torch.nn.Parameter(e0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", required=True, choices=sorted(LEVEL))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=8, help="frames per optimiser step")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--loss", default="huber", choices=["huber", "mse"])
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out-dir>/<edit>_ckpt.pt (written after every epoch)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="RNG seed; it sets the shuffle order only (every run starts from the same weights). "
                         "Frozen runs: 20261106; seed replicates (decided 2026-11-10): other values")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_default_dtype(torch.float32)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = pathlib.Path(args.data_dir)
    w_e, w_f = (0.0, 100.0) if args.edit == "E_emb_F" else (1.0, 100.0)

    model = torch.load(ROOT / "weights" / "mace-mp-0-medium-E_E0.model", map_location="cpu", weights_only=False)
    model = model.float()
    level = LEVEL[args.edit]
    masks = tm.yb_masks(model, level)
    iz = tm.element_index(model, 70)
    if level == "elem":
        make_e0_trainable(model)
        m = torch.zeros_like(model.atomic_energies_fn.atomic_energies, dtype=torch.bool)
        m[iz] = True
        masks["atomic_energies_fn.atomic_energies"] = m
    model = model.to(args.device)
    masks = {k: v.to(args.device) for k, v in masks.items()}
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.requires_grad_(name in masks)
    initial = {k: v.detach().clone() for k, v in params.items()}
    trainable = [params[k] for k in masks]
    for k in masks:
        params[k].register_hook(lambda g, mk=masks[k]: g * mk)
    opt = torch.optim.Adam(trainable, lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)

    train, n_train = make_loader(data_dir / "S_edit_train_aligned.extxyz", model, args.micro_batch, True, args.limit)
    val, n_val = make_loader(data_dir / "S_edit_val_aligned.extxyz", model, args.micro_batch, False, args.limit)
    steps_per_update = max(1, args.accumulate // args.micro_batch)
    log = out_dir / f"{args.edit}_log.jsonl"
    ckpt = out_dir / f"{args.edit}_ckpt.pt"
    best, best_epoch, best_state, bad = float("inf"), -1, None, 0
    t0 = time.time()
    v0 = evaluate(model, val, w_e, w_f, args.device, args.loss)
    print(f"{args.edit}: start val loss {v0[0]:.5g} (E rmse {v0[1] * 1000:.1f} meV/atom, F rmse {v0[2]:.4f} eV/A); "
          f"train {n_train}, val {n_val}, trainable {sum(int(m.sum()) for m in masks.values())}", flush=True)
    start_epoch, prior_hours = 1, 0.0
    if args.resume and ckpt.exists():
        # Restores the trained entries, optimiser, scheduler, early-stopping state, elapsed time and the CPU
        # RNG (which drives the loader shuffle), so the continuation matches an uninterrupted run.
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
        start_epoch, prior_hours = st["epoch"] + 1, st["hours"]
        print(f"{args.edit}: resumed after epoch {st['epoch']} (best epoch {best_epoch})", flush=True)
    elif log.exists():
        log.unlink()  # a fresh run starts a fresh log
    hours = lambda: prior_hours + (time.time() - t0) / 3600  # noqa: E731
    stop_reason = "max_epochs"
    for epoch in range(start_epoch, args.max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train, start=1):
            batch = batch.to(args.device)
            loss, _, _ = batch_loss(model, batch, w_e, w_f, args.loss)
            (loss / steps_per_update).backward()
            if i % steps_per_update == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                tm.restore_unmasked(model, {k: v for k, v in masks.items()}, initial)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tm.restore_unmasked(model, masks, initial)
        model.eval()
        v = evaluate(model, val, w_e, w_f, args.device, args.loss)
        sched.step(v[0])
        rec = {"epoch": epoch, "val_loss": v[0], "val_E_rmse_meV_atom": v[1] * 1000, "val_F_rmse": v[2],
               "lr": opt.param_groups[0]["lr"], "hours": hours()}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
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
                    "rng_np": np.random.get_state(), "hours": hours()}, tmp)
        tmp.replace(ckpt)  # atomic: an interruption never leaves a half-written checkpoint
        if bad >= args.patience:
            stop_reason = "early_stopping"
            break
        if hours() > args.max_hours:
            stop_reason = "wall_clock_cap"
            break
    # Save: a fresh float64 copy of M_MP + E_E0 with ONLY the trained Yb entries written in. Converting the
    # whole trained float32 model back would change every weight by float32 rounding (Yb-free forces move by
    # ~4e-7 eV/A), breaking "Yb-free predictions unchanged by construction".
    out = torch.load(ROOT / "weights" / "mace-mp-0-medium-E_E0.model", map_location="cpu", weights_only=False)
    out_params = dict(out.named_parameters())
    with torch.no_grad():
        for k, v in best_state.items():
            mk = masks[k].cpu()
            if k == "atomic_energies_fn.atomic_energies":
                out.atomic_energies_fn.atomic_energies[mk] = v.cpu()[mk].to(out.atomic_energies_fn.atomic_energies.dtype)
            else:
                tgt = out_params[k]
                tgt.data[mk] = v.cpu()[mk].to(tgt.dtype)
    torch.save(out, out_dir / f"{args.edit}.model")
    delta = {k: float((best_state[k] - initial[k]).norm()) for k in best_state}
    summary = {"edit": args.edit, "level": level, "loss": args.loss, "huber_delta": HUBER_DELTA, "w_E": w_e, "w_F": w_f, "best_epoch": best_epoch,
               "best_val_loss": best, "start_val_loss": v0[0], "stop_reason": stop_reason,
               "hours": hours(), "n_train": n_train, "n_val": n_val,
               "update_norms": delta, "seed": args.seed}
    if level == "emb":
        row = (best_state["node_embedding.linear.weight"] - initial["node_embedding.linear.weight"])
        summary["yb_row_update"] = row[masks["node_embedding.linear.weight"]].cpu().tolist()
    (out_dir / f"{args.edit}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{args.edit}: done, best epoch {best_epoch}, val loss {best:.5g}, stop {stop_reason}", flush=True)


if __name__ == "__main__":
    main()
