"""Proof that `train_variant.py --fused-updates` gives the gradient of the default loop.

Default loop (frozen protocol): micro-batches of 2 frames, loss per micro-batch = w_E * huber(E/atom) + w_F *
huber(forces) with mean reduction inside the micro-batch, (loss / steps_per_update).backward(), an optimiser step
every steps_per_update micro-batches, one more step after the loop on what is left. Fused loop: one forward and
backward pass on the frames of an update; loss = sum over the micro-batches of each micro-batch's own loss, divided
by steps_per_update.

Run (MACE env; data root: env EDITS_DATA or the default of scripts/edits/train_common.py):
  python -I scripts/edits/test_fused.py [--device cpu|cuda] [--skip-cli | --only-cli] [--cli-device cpu]
                                         [--only-p3] [--speed] [--speed-updates 50] [--vram] [--max-vram-gb 4]

  P0 order     (a) the index loader of the fused loop draws the frames of the default loader, in order, for two
               epochs, and leaves the torch RNG in the same state; whether the permutation depends on the batch
               size is printed. (b) update_groups gives the updates of the counters of the default loop (several
               sizes; repeated passes, partial last update, --max-steps), from index lists only.
  P1 gradient  E_emb and E_elem masks on M_MP + E_E0, 37 frames of the aligned S_edit training set (35 drawn at
               random and the 2 largest): 4 full updates and 1 partial update (5 frames in micro-batches of 2, 2,
               1). Per update and tensor: accumulated gradient of the default loop against the fused gradient, at
               the same weights. float32 (precision of the trainer) and, on the CPU, float64 (rounding 1e-16: shows
               that the two losses are the same function). Control: the plain mean over the frames of the update
               (t12.batch_loss on the fused batch) is NOT the same gradient.
  P2 short run (a) in this process: 3 optimiser steps (2 full updates and the partial one, 21 frames) with each
               loop from the same state; largest difference of the trained entries, float32 and (CPU) float64;
               rounding control: the default loop with the micro-batches of an update in reverse order.
               (b) the command line of train_variant.py with and without --fused-updates (--cli-device, default
               cpu): checkpoint entries, RNG states saved in the checkpoint, n_updates, log, saved model; cases:
               one pass with a partial update; repeated passes (--min-updates-per-epoch); --max-steps; --resume of
               a fused run after epoch 1 against an uninterrupted default run; a default epoch continued with
               --fused-updates. Also: the edited script without the flag against the committed script (git HEAD),
               on one CPU thread: bit-identical.
  P3 speed     --speed: optimiser updates per second of both loops, measured back to back, twice, on frames drawn
               at random from the training set; peak GPU memory of each. --vram: peak GPU memory of the fused
               pass on the 8 frames with the most edges of S_edit and of S_rev (results/edits/prep/rev/
               S_rev_train.extxyz with M_OMAT), against the 2 frames with the most edges in one micro-batch.
               --max-vram-gb caps this process (an attempt above the cap fails here and is reported; it does not
               take memory from another job).
Exit code 1 if a check fails. Nothing is written inside the repository (temporary folder for the command-line runs).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_common as tc  # noqa: E402
import edit_masks as mk  # noqa: E402
import variants as vr  # noqa: E402
import train_variant as tv  # noqa: E402
import edits_initial_masks as tm  # noqa: E402
import edits_initial_train_masked as t12  # noqa: E402

E0 = mk.E0_NAME
SEED = 20261112
W_E, W_F = 1.0, 100.0
MICRO, SPU = 2, 4
RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


# ---------------------------------------------------------------- set-up as in train_variant.main
def train_frames():
    args = types.SimpleNamespace(seed=SEED, force_cap=None, n_parents=None, bootstrap_parents=False, limit=None,
                                 limit_largest=False, subset_seed=SEED, bootstrap_seed=SEED)
    train, _, _ = tv.load_data(vr.VARIANTS["E_emb"], args)
    return train


def pick(frames, n_random, n_largest, seed=0):
    order = sorted(range(len(frames)), key=lambda i: -len(frames[i]))
    big = order[:n_largest]
    rest = [i for i in np.random.default_rng(seed).permutation(len(frames)) if i not in big][:n_random]
    return [frames[i] for i in list(rest) + big]


class Setup:
    """Model, masks, hooks, optimiser and loader built with the statements of train_variant.main."""

    def __init__(self, variant, frames, device, dtype=torch.float32, start=None):
        spec = vr.VARIANTS[variant]
        torch.set_default_dtype(dtype)
        model = torch.load(start or vr.SETUPS[spec["setup"]]["start"], map_location="cpu", weights_only=False)
        model = model.float() if dtype == torch.float32 else model.double()
        masks, _ = tv.build_masks(model, spec, tc.FROZEN_SEED)
        if spec["train_e0"] or spec["mask"] == "E0":
            e0m = mk.e0_mask(model)[E0]
            t12.make_e0_trainable(model)
            masks[E0] = e0m
        model = model.to(device)
        masks = {k: v.to(device) for k, v in masks.items()}
        params = dict(model.named_parameters())
        for name, p in params.items():
            p.requires_grad_(name in masks)
        self.initial = {k: v.detach().clone() for k, v in params.items()}
        for k in masks:
            params[k].register_hook(lambda g, m=masks[k]: g * m)
        self.opt = torch.optim.Adam([params[k] for k in masks], lr=1e-3, weight_decay=0.0)
        self.train = tv.make_loader(frames, model, MICRO, True)
        self.model, self.masks, self.params, self.device = model, masks, params, device
        model.train()

    def grads(self):
        return {k: self.params[k].grad.detach().clone() for k in self.masks if self.params[k].grad is not None}

    def trained(self):
        return {k: self.params[k].detach()[self.masks[k]].clone() for k in self.masks}


def run_default(s, seed, step, loss_type="huber"):
    """The default loop of train_variant.main (one pass). Returns per optimiser step: (gradients, frames of the
    step as (positions, energies))."""
    torch.manual_seed(seed)
    s.opt.zero_grad(set_to_none=True)
    out, seen, i = [], [], 0
    for batch in s.train:
        i += 1
        seen.append((batch.positions.clone(), batch.energy.clone()))
        batch = batch.to(s.device)
        loss, _, _ = t12.batch_loss(s.model, batch, W_E, W_F, loss_type)
        (loss / SPU).backward()
        if i % SPU == 0:
            out.append((s.grads(), seen))
            seen = []
            if step:
                s.opt.step()
            s.opt.zero_grad(set_to_none=True)
            if step:
                tm.restore_unmasked(s.model, s.masks, s.initial)
    if seen:
        out.append((s.grads(), seen))
    if step:
        s.opt.step()
    s.opt.zero_grad(set_to_none=True)
    if step:
        tm.restore_unmasked(s.model, s.masks, s.initial)
    return out


def run_default_reversed(s, seed, step, loss_type="huber"):
    """Rounding control: the default loop with the micro-batches of every update taken in reverse order. The sum
    of the gradients is the same; only the float rounding of the sum differs."""
    torch.manual_seed(seed)
    s.opt.zero_grad(set_to_none=True)
    batches = list(s.train)
    out = []
    for a in range(0, len(batches), SPU):
        for batch in reversed(batches[a:a + SPU]):
            loss, _, _ = t12.batch_loss(s.model, batch.to(s.device), W_E, W_F, loss_type)
            (loss / SPU).backward()
        out.append((s.grads(), None))
        if step:
            s.opt.step()
        s.opt.zero_grad(set_to_none=True)
        if step:
            tm.restore_unmasked(s.model, s.masks, s.initial)
    return out


def run_fused(s, seed, step, loss_type="huber", plain_mean=False):
    """The fused loop of train_variant.main (one pass), with the functions of train_variant.
    plain_mean (control): t12.batch_loss on the fused batch, i.e. the mean over all frames of the update."""
    torch.manual_seed(seed)
    s.opt.zero_grad(set_to_none=True)
    out = []
    for group, complete in tv.update_groups(tv.index_loader(s.train), SPU, 0):
        batch = s.train.collate_fn([s.train.dataset[j] for idx in group for j in idx])
        seen = (batch.positions.clone(), batch.energy.clone())
        batch = batch.to(s.device)
        if plain_mean:
            loss = t12.batch_loss(s.model, batch, W_E, W_F, loss_type)[0] * SPU
        else:
            loss = tv.fused_loss(s.model, batch, [len(idx) for idx in group], W_E, W_F, loss_type)
        (loss / SPU).backward()
        out.append((s.grads(), seen))
        if complete:
            if step:
                s.opt.step()
            s.opt.zero_grad(set_to_none=True)
            if step:
                tm.restore_unmasked(s.model, s.masks, s.initial)
    if step:
        s.opt.step()
    s.opt.zero_grad(set_to_none=True)
    if step:
        tm.restore_unmasked(s.model, s.masks, s.initial)
    return out


# ---------------------------------------------------------------- P0
def test_order(frames):
    s = Setup("E_emb", frames, "cpu")
    ds = s.train.dataset
    same, n_batches = True, 0
    torch.manual_seed(SEED)
    ref = [(b.positions.clone(), b.energy.clone(), b.ptr.clone()) for _ in range(2) for b in s.train]
    state_ref = torch.get_rng_state()
    torch.manual_seed(SEED)
    il = tv.index_loader(s.train)
    idx = [i for _ in range(2) for i in il]
    state_idx = torch.get_rng_state()
    for (pos, e, ptr), i in zip(ref, idx):
        b = s.train.collate_fn([ds[j] for j in i])
        same &= torch.equal(pos, b.positions) and torch.equal(e, b.energy) and torch.equal(ptr, b.ptr)
        n_batches += 1
    report("P0a index loader = default loader", same and len(ref) == len(idx) and torch.equal(state_ref, state_idx),
           f"{n_batches} micro-batches in 2 epochs identical (positions, energies, ptr); torch RNG state after the "
           f"2 epochs identical: {torch.equal(state_ref, state_idx)}")
    torch.manual_seed(SEED)
    big = torch.utils.data.DataLoader(range(len(ds)), batch_size=MICRO * SPU, shuffle=True, collate_fn=list)
    flat8 = [j for _ in range(2) for i in big for j in i]
    print(f"       permutation with batch size {MICRO * SPU} = permutation with batch size {MICRO}: "
          f"{flat8 == [j for i in idx for j in i]} (information; the fused loop uses the micro-batch size)")

    def default_updates(n, micro, spu, min_updates, max_steps):
        """Counters of the default loop of train_variant.main, on index lists."""
        loader = torch.utils.data.DataLoader(range(n), batch_size=micro, shuffle=True, collate_fn=list)
        ups, acc, i, n_up, capped = [], [], 0, 0, False
        while True:
            for b in loader:
                i += 1
                acc.append(b)
                if i % spu == 0:
                    ups.append((acc, True))
                    acc, n_up = [], n_up + 1
                    if max_steps and n_up >= max_steps:
                        capped = True
                        break
            if capped or i // spu >= min_updates:
                break
        if acc:
            ups.append((acc, False))
        return ups

    def fused_updates(n, micro, spu, min_updates, max_steps):
        loader = torch.utils.data.DataLoader(range(n), batch_size=micro, shuffle=True, collate_fn=list)
        ups, n_up = [], 0
        for group, complete in tv.update_groups(loader, spu, min_updates):
            ups.append((group, complete))
            if complete:
                n_up += 1
                if max_steps and n_up >= max_steps:
                    break
        return ups

    cases, bad = 0, []
    for n in (1, 2, 5, 8, 13, 16, 21, 37, 64, 95):
        for micro, spu in ((2, 4), (2, 1), (3, 2), (1, 8)):
            for min_updates in (0, 5, 64):
                for max_steps in (None, 3):
                    out = []
                    for fn in (default_updates, fused_updates):
                        torch.manual_seed(n * 1000 + cases)
                        out.append((fn(n, micro, spu, min_updates, max_steps), torch.get_rng_state()))
                    cases += 1
                    if out[0][0] != out[1][0] or not torch.equal(out[0][1], out[1][1]):
                        bad.append((n, micro, spu, min_updates, max_steps))
    report("P0b update_groups = counters of the default loop", not bad,
           f"{cases} cases (frames 1 to 95, repeated passes, partial last update, --max-steps): same updates, same "
           f"complete flag, same torch RNG state after the epoch" + (f"; FAILED {bad[:5]}" if bad else ""))


# ---------------------------------------------------------------- P1
def compare(ga, gb):
    """Per tensor: (max |a - b|, max |a|, max |a - b| / max |a|, ||a - b|| / ||a||)."""
    out = {}
    for k in ga:
        d = (ga[k] - gb[k]).abs()
        ref = float(ga[k].abs().max())
        out[k] = (float(d.max()), ref, float(d.max()) / ref if ref else float("nan"),
                  float(d.norm() / ga[k].norm()) if ref else float("nan"))
    return out


def test_gradient(frames, device, dtype, tol):
    name = "float32" if dtype == torch.float32 else "float64"
    for variant in ("E_emb", "E_elem"):
        s = Setup(variant, frames, device, dtype)
        d = run_default(s, SEED, step=False)
        f = run_fused(s, SEED, step=False)
        c = run_fused(s, SEED, step=False, plain_mean=True)
        ok = len(d) == len(f)
        sizes, same_frames, worst, worst_ctrl, per_tensor = [], True, 0.0, 0.0, {}
        for u, ((gd, seen_d), (gf, seen_f), (gc, _)) in enumerate(zip(d, f, c), start=1):
            same_frames &= torch.equal(torch.cat([p for p, _ in seen_d]), seen_f[0]) \
                and torch.equal(torch.cat([e for _, e in seen_d]), seen_f[1])
            sizes.append([int(e.numel()) for _, e in seen_d])
            ok &= set(gd) == set(gf) == set(s.masks)
            cmp, ctrl = compare(gd, gf), compare(gd, gc)
            for k, v in cmp.items():
                p = per_tensor.setdefault(k, [0.0, 0.0, 0.0, 0.0])
                p[0], p[1], p[2], p[3] = max(p[0], v[0]), max(p[1], v[1]), max(p[2], v[2]), max(p[3], v[3])
            wu = max(v[2] for v in cmp.values())
            worst, worst_ctrl = max(worst, wu), max(worst_ctrl, max(v[2] for v in ctrl.values()))
            print(f"       {variant} {name} update {u}: micro-batch frames {sizes[-1]}, atoms "
                  f"{int(seen_f[0].shape[0])}; max |diff| / max |grad| over tensors {wu:.2e}; control (plain mean) "
                  f"{max(v[2] for v in ctrl.values()):.2e}", flush=True)
        for k, p in per_tensor.items():
            print(f"         {k:55s} max |diff| {p[0]:.3e}  max |grad| {p[1]:.3e}  max |diff|/max |grad| {p[2]:.2e}"
                  f"  ||diff||/||grad|| {p[3]:.2e}")
        partial = [x for x in sizes if len(x) < SPU]
        report(f"P1 gradient {variant} {name} ({device})", ok and same_frames and worst < tol and len(d) == 5
               and len(partial) == 1,
               f"{len(d)} updates ({len(partial)} partial: {partial}), frames of every update identical: "
               f"{same_frames}; largest max |diff| / max |grad| {worst:.2e} (limit {tol:.0e}); control with the "
               f"plain mean over the update: {worst_ctrl:.2e}")
        del s


# ---------------------------------------------------------------- P2a
def test_short_run(frames, device, dtype):
    name = "float32" if dtype == torch.float32 else "float64"
    for variant in ("E_emb", "E_elem"):
        runs = []
        for fn in (run_default, run_fused, run_default_reversed):
            s = Setup(variant, frames, device, dtype)
            steps = fn(s, SEED, step=True)
            runs.append((s.trained(), {k: s.initial[k][s.masks[k]] for k in s.masks}, len(steps)))
            del s
        (a, init, na), (b, _, nb), (c, _, _) = runs
        diff = max(float((a[k] - b[k]).abs().max()) for k in a)
        floor = max(float((a[k] - c[k]).abs().max()) for k in a)
        moved = max(float((a[k] - init[k]).abs().max()) for k in a)
        n_far = sum(int(((a[k] - b[k]).abs() > 1e-5).sum()) for k in a)
        n_far_c = sum(int(((a[k] - c[k]).abs() > 1e-5).sum()) for k in a)
        n_all = sum(int(v.numel()) for v in a.values())
        # Adam divides the step of an entry by the root of its squared gradients: where the gradient of an entry
        # is small against the largest gradient of its tensor, float32 rounding of the gradient is a visible
        # fraction of the step. The control (default loop, micro-batches of an update in reverse order) shows the
        # size of this effect for the default loop alone. float64: the limit is strict.
        limit = 0.05 * moved if dtype == torch.float32 else 1e-9
        report(f"P2a short run {variant} {name} ({device})", na == nb == 3 and diff < limit,
               f"{na} optimiser steps (2 full, 1 partial) with each loop from the same state: max |difference| of "
               f"the trained entries {diff:.3e} (limit {limit:.1e}); largest change of an entry {moved:.3e}; "
               f"entries that differ by more than 1e-5: {n_far} of {n_all}. Rounding control (default loop against "
               f"the default loop with the micro-batches of an update reversed): {floor:.3e}, {n_far_c} entries "
               f"above 1e-5")


# ---------------------------------------------------------------- P2b
def cli(out, variant, extra, device, head=False, one_thread=False):
    script = str(HERE / "train_variant.py")
    argv = ["--variant", variant, "--seed", str(SEED), "--out", str(out), "--device", device] + extra
    if head:   # the committed script, run under the path of the working copy (it imports its neighbours)
        code = ("import subprocess, sys; "
                "src = subprocess.check_output(['git', 'show', 'HEAD:scripts/edits/train_variant.py']); "
                f"sys.argv = [{script!r}] + {argv!r}; "
                f"exec(compile(src, {script!r}, 'exec'), {{'__name__': '__main__', '__file__': {script!r}}})")
        cmd = [sys.executable, "-I", "-W", "ignore", "-c", code]
    else:
        cmd = [sys.executable, "-I", "-W", "ignore", script] + argv
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1") if one_thread else None
    r = subprocess.run(cmd, cwd=tc.ROOT, capture_output=True, text=True, env=env)
    if r.returncode:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")


def outputs(out, label):
    out = pathlib.Path(out)
    ck = torch.load(out / f"{label}_ckpt.pt", map_location="cpu", weights_only=False)
    summary = json.loads((out / f"{label}_summary.json").read_text(encoding="utf-8"))
    log = [json.loads(x) for x in (out / f"{label}_log.jsonl").read_text(encoding="utf-8").splitlines()]
    model = torch.load(out / f"{label}.model", map_location="cpu", weights_only=False)
    return ck, summary, log, model


def cli_compare(name, a, b, label, bitwise=False, same_rng=True):
    (ca, sa, la, ma), (cb, sb, lb, mb) = outputs(a, label), outputs(b, label)
    diff = max(float((ca["params"][k] - cb["params"][k]).abs().max()) for k in ca["params"])
    pa, pb = dict(ma.named_parameters()), dict(mb.named_parameters())
    mdiff = max(float((pa[k] - pb[k]).abs().max()) for k in pa)
    e0 = float((ma.atomic_energies_fn.atomic_energies - mb.atomic_energies_fn.atomic_energies).abs().max())
    rng = torch.equal(ca["rng_cpu"], cb["rng_cpu"]) and all(
        np.array_equal(x, y) for x, y in zip(ca["rng_np"], cb["rng_np"]))
    counts = (ca["epoch"], ca["n_updates"], sa["n_optimiser_updates"], sa["epochs_run"], sa["stop_reason"],
              len(la), [r["n_updates"] for r in la])
    counts_b = (cb["epoch"], cb["n_updates"], sb["n_optimiser_updates"], sb["epochs_run"], sb["stop_reason"],
                len(lb), [r["n_updates"] for r in lb])
    val = max(abs(x["val_loss"] - y["val_loss"]) / abs(x["val_loss"]) for x, y in zip(la, lb))
    moved = max(sa["update_norms"].values())
    keys = set(sa) == set(sb) and set(ca) == set(cb) and all(set(x) == set(y) for x, y in zip(la, lb))
    ok = counts == counts_b and keys and (rng or not same_rng) and sa["mask_check"]["ok"] and sb["mask_check"]["ok"]
    ok &= (diff == 0.0 and mdiff == 0.0 and e0 == 0.0 and val == 0.0) if bitwise else (diff < 0.01 * moved)
    report(name, ok,
           f"epochs {counts[0]}, n_updates {counts[1]} (both runs: {counts == counts_b}); checkpoint entries max "
           f"|diff| {diff:.3e} (norm of the change of the run {moved:.3e}); saved model max |diff| "
           f"{max(mdiff, e0):.3e}; validation loss max relative diff {val:.2e}; torch and numpy RNG states in the "
           f"checkpoint identical: {rng}; same keys in checkpoint, summary and log: {keys}")


def test_cli(device):
    with tempfile.TemporaryDirectory(prefix="test_fused_") as tmp:
        tmp = pathlib.Path(tmp)
        one = ["--limit", "21", "--max-epochs", "1"]              # 2 full updates and a partial one (2, 2, 1 frames)
        head_src = subprocess.run(["git", "show", "HEAD:scripts/edits/train_variant.py"], cwd=tc.ROOT,
                                  capture_output=True, text=True).stdout
        for variant in ("E_emb", "E_elem"):
            cli(tmp / f"{variant}_d", variant, one, device)
            cli(tmp / f"{variant}_f", variant, one + ["--fused-updates"], device)
            cli_compare(f"P2b command line {variant}: one pass, partial update ({device})", tmp / f"{variant}_d",
                        tmp / f"{variant}_f", variant)
        if head_src and "--fused-updates" not in head_src:
            # One CPU thread: with several threads two runs of ONE script differ in the last bit of float32 sums.
            cli(tmp / "E_emb_head", "E_emb", one, device, head=True, one_thread=True)
            cli(tmp / "E_emb_d1", "E_emb", one, device, one_thread=True)
            cli_compare(f"P2b default path of the edited script = committed script, bit for bit ({device})",
                        tmp / "E_emb_head", tmp / "E_emb_d1", "E_emb", bitwise=device == "cpu")
        else:
            print("       (git HEAD already has --fused-updates: comparison with the committed script skipped)")
        many = ["--limit", "13", "--max-epochs", "2", "--min-updates-per-epoch", "5"]   # 3 passes; groups span passes
        cli(tmp / "many_d", "E_emb", many, device)
        cli(tmp / "many_f", "E_emb", many + ["--fused-updates"], device)
        cli_compare(f"P2b command line E_emb: repeated passes, 2 epochs ({device})", tmp / "many_d", tmp / "many_f",
                    "E_emb")
        cap = ["--limit", "21", "--max-steps", "1"]
        cli(tmp / "cap_d", "E_emb", cap, device)
        cli(tmp / "cap_f", "E_emb", cap + ["--fused-updates"], device)
        cli_compare(f"P2b command line E_emb: --max-steps 1 ({device})", tmp / "cap_d", tmp / "cap_f", "E_emb",
                    same_rng=True)
        two = ["--limit", "21", "--max-epochs", "2"]
        cli(tmp / "two_d", "E_emb", two, device)
        cli(tmp / "res_f", "E_emb", one + ["--fused-updates"], device)
        cli(tmp / "res_f", "E_emb", two + ["--fused-updates", "--resume"], device)
        cli_compare(f"P2b command line E_emb: fused run resumed after epoch 1 = default run of 2 epochs ({device})",
                    tmp / "two_d", tmp / "res_f", "E_emb")
        cli(tmp / "mix", "E_emb", one, device)
        cli(tmp / "mix", "E_emb", two + ["--fused-updates", "--resume"], device)
        cli_compare(f"P2b command line E_emb: default epoch 1, then --resume --fused-updates ({device})",
                    tmp / "two_d", tmp / "mix", "E_emb")


# ---------------------------------------------------------------- P3
def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def peak(device):
    return torch.cuda.max_memory_allocated() / 2 ** 30 if device.startswith("cuda") else float("nan")


def test_speed(frames, device, n_updates):
    sample = pick(frames, 8 * n_updates, 0, seed=1)
    atoms = sum(len(a) for a in sample)
    print(f"P3 speed on {device} ({tc.gpu_info(device)['torch_device_name']}): {len(sample)} frames drawn at random "
          f"from the {len(frames)} training frames ({atoms} atoms, {atoms / len(sample):.1f} per frame), "
          f"{n_updates} optimiser updates per measurement, E_emb mask, float32", flush=True)
    s = Setup("E_emb", sample, device)
    warm = Setup("E_emb", sample[:16], device)
    run_default(warm, SEED, step=True)
    run_fused(warm, SEED, step=True)
    del warm
    rates = {"default": [], "fused": []}
    for rep in (1, 2):
        for name, fn in (("default", run_default), ("fused", run_fused)):
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            t0 = time.perf_counter()
            n = len(fn(s, SEED, step=True))
            sync(device)
            dt = time.perf_counter() - t0
            rates[name].append(n / dt)
            print(f"       measurement {rep} {name:7s}: {n} updates in {dt:6.2f} s = {n / dt:6.2f} updates/s "
                  f"({1000 * dt / n:6.1f} ms per update); peak GPU memory {peak(device):.2f} GB", flush=True)
    for rep in (0, 1):
        print(f"       speed-up of the fused loop, measurement {rep + 1}: "
              f"{rates['fused'][rep] / rates['default'][rep]:.2f}")


def test_vram(device, cap_gb):
    from ase.io import read
    sets = [("S_edit", vr.SETUPS["edit_mp"]["train"], None, "E_emb"),
            ("S_rev", tc.PREP / "rev" / "S_rev_train.extxyz", tc.WEIGHTS / "mace-omat-0-medium.model", "R_emb")]
    for name, path, start, variant in sets:
        if not pathlib.Path(path).exists() or (start and not start.exists()):
            print(f"P3 memory {name}: {path} or the model is missing; skipped")
            continue
        from matscipy.neighbours import neighbour_list
        frames = read(path, ":")
        n_nb = [len(neighbour_list("i", a, 6.0)) for a in frames]   # r_max of the three medium MACE models
        frames = [frames[i] for i in sorted(range(len(frames)), key=lambda i: -n_nb[i])[:8]]
        for a in frames:   # the memory does not depend on the labels
            a.info.setdefault("REF_energy", 0.0)
            if "REF_forces" not in a.arrays:
                a.arrays["REF_forces"] = np.zeros((len(a), 3))
        for label, k in (("the 2 frames with the most edges in one micro-batch (default loop)", 2),
                         ("the 8 frames with the most edges in one fused update", 8)):
            try:
                s = Setup(variant, frames[:k], device, start=start)
                batch = s.train.collate_fn(list(s.train.dataset))
                n_edges = int(batch.edge_index.shape[1])
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                loss = tv.fused_loss(s.model, batch.to(device), [MICRO] * (k // MICRO), W_E, W_F)
                (loss / SPU).backward()
                sync(device)
                print(f"P3 memory {name}: {label}: atoms {[len(a) for a in frames[:k]]} (sum "
                      f"{sum(len(a) for a in frames[:k])}), {n_edges} edges: peak GPU memory {peak(device):.2f} GB",
                      flush=True)
            except torch.OutOfMemoryError:
                print(f"P3 memory {name}: {label}: atoms sum {sum(len(a) for a in frames[:k])}: more than the cap "
                      f"of {cap_gb} GB of this process (--max-vram-gb)", flush=True)
            s = batch = loss = None
            if device.startswith("cuda"):
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-cli", action="store_true", help="skip P2b (10 short runs of train_variant.py)")
    ap.add_argument("--cli-device", default="cpu", help="device of the command-line runs of P2b")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--speed-updates", type=int, default=50)
    ap.add_argument("--vram", action="store_true")
    ap.add_argument("--only-p3", action="store_true", help="skip P0 to P2")
    ap.add_argument("--only-cli", action="store_true", help="P2b only")
    ap.add_argument("--max-vram-gb", type=float, default=4.0, help="cap of the GPU memory of this process")
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb * 2 ** 30 / total))
        free, _ = torch.cuda.mem_get_info()
        print(f"GPU memory free {free / 2 ** 30:.2f} GB of {total / 2 ** 30:.2f} GB; cap of this process "
              f"{args.max_vram_gb} GB", flush=True)
        if free < min(args.max_vram_gb, 1.5) * 2 ** 30:
            raise SystemExit("not enough free GPU memory for this test (another job holds it); nothing was run")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if args.only_cli:
        test_cli(args.cli_device)
        args.only_p3 = True
    frames = train_frames() if not args.only_cli else None
    if not args.only_p3:
        test_order(pick(frames, 35, 2))
        test_gradient(pick(frames, 35, 2), args.device, torch.float32, 1e-4)
        if args.device == "cpu":
            test_gradient(pick(frames, 35, 2), "cpu", torch.float64, 1e-10)
            torch.set_default_dtype(torch.float32)
        test_short_run(pick(frames, 19, 2), args.device, torch.float32)
        if args.device == "cpu":
            test_short_run(pick(frames, 19, 2), "cpu", torch.float64)
            torch.set_default_dtype(torch.float32)
        if not args.skip_cli:
            test_cli(args.cli_device)
    if args.speed:
        test_speed(frames, args.device, args.speed_updates)
    if args.vram:
        test_vram(args.device, args.max_vram_gb)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"{len(RESULTS) - n_fail} of {len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
