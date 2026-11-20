"""Edit-stage block G: continue the non-converged S_coord relaxations of the fingerprint stage to 10,000 further steps.

The exploratory sensitivity run of the fingerprint stage (scripts/fingerprint_sensitivity.py; 2026-11-08)
continued every non-converged S_held and S_MOF run but stopped after 10 of the 52 non-converged
S_coord runs; the rest was deferred. This script does the rest with the same protocol and the same
record format: start from the saved final structure of results/fingerprint/relax/<model>/<key>.extxyz,
FIRE (zero start velocity), FrechetCellFilter, FixSymmetry symprec 0.01, fmax 0.01 eV/A, at most
EXTRA_STEPS = 10,000 further steps (the constant of fingerprint_sensitivity.py).

Nothing under results/fingerprint/ is written. A run already present in
results/fingerprint/sensitivity/<model>.jsonl is not repeated. Output (--out-dir, default
results/edits/eval/coord_continue/): <model>.jsonl and <model>/<key>.extxyz.

Resumable at two levels: a key already in <model>.jsonl is skipped; a run that was interrupted
continues from <model>/<key>.partial.extxyz, written every CHECKPOINT steps with the number of steps
done, for the steps that are left. FIRE then restarts with zero velocity, as at the start of the
continuation; the record holds the number of such restarts (0 for an uninterrupted run).

Usage: <env python> -I scripts/edits/eval_coord_continue.py --model mace_mp [--keys k1,k2] [--list]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import R28, ROOT, abs_path, append_jsonl, done_keys, host_info, write_json  # noqa: E402
from fingerprint_relax import FMAX, SYMPREC, make_calc  # noqa: E402
from fingerprint_sensitivity import EXTRA_STEPS, d_of  # noqa: E402

REL = ROOT / "results" / "fingerprint" / "relax"
SENS = ROOT / "results" / "fingerprint" / "sensitivity"
OUT = R28 / "coord_continue"
MODELS = ("mace_mp", "mace_mpa", "mace_omat")
CHECKPOINT = 250


def todo_records(model, shells):
    """Non-converged S_coord runs of the fingerprint stage (no crash) that the fingerprint stage did not continue."""
    recs = [json.loads(l) for l in (REL / f"{model}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if not r["converged"] and not r.get("error") and "S_coord" in shells[r["key"]]["sets"]]
    continued = done_keys(SENS / f"{model}.jsonl")
    return [r for r in recs if r["key"] not in continued]


def main():
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import FIRE

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--keys", default="", help="comma list; default: every run left")
    ap.add_argument("--list", action="store_true", help="print the runs left and exit (no model is loaded)")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out = abs_path(args.out_dir)
    shells = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    todo = todo_records(args.model, shells)
    if args.keys:
        todo = [r for r in todo if r["key"] in set(args.keys.split(","))]
    if args.list:
        for r in todo:
            print(args.model, r["key"], shells[r["key"]]["formula"], "n_atoms", r["n_atoms"],
                  "primary_steps", r["steps"], "primary_fmax", round(r["fmax_final"], 4))
        print("runs left", len(todo))
        return
    out_log = out / f"{args.model}.jsonl"
    done = done_keys(out_log)
    (out / args.model).mkdir(parents=True, exist_ok=True)
    calc, dtype = make_calc(args.model)
    host = host_info()
    for r in sorted(todo, key=lambda r: r["n_atoms"]):
        key = r["key"]
        if key in done:
            continue
        sh = shells[key]
        start = read(REL / args.model / f"{key}.extxyz")
        d_start = d_of(start, sh)
        partial, state_path = out / args.model / f"{key}.partial.extxyz", out / args.model / f"{key}.partial.json"
        state = {"steps_done": 0, "restarts": 0, "seconds": 0.0}
        atoms = start
        if partial.exists() and state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["restarts"] += 1
            atoms = read(partial)
        atoms.calc = calc
        atoms.set_constraint(FixSymmetry(atoms, symprec=SYMPREC))
        filt = FrechetCellFilter(atoms)
        opt = FIRE(filt, logfile=None)
        t0 = time.time()
        base = dict(state)

        def checkpoint():
            if opt.nsteps == 0:
                return
            snap = atoms.copy()
            snap.set_constraint()
            write(partial, snap, format="extxyz")
            write_json(state_path, {"steps_done": base["steps_done"] + int(opt.nsteps), "restarts": base["restarts"],
                                    "seconds": base["seconds"] + time.time() - t0})

        opt.attach(checkpoint, interval=CHECKPOINT)
        error = None
        try:
            conv = bool(opt.run(fmax=FMAX, steps=EXTRA_STEPS - base["steps_done"]))
        except Exception as e:  # recorded, never dropped
            conv, error = False, f"{type(e).__name__}: {e}"[:300]
        try:
            fmax_final = float(np.sqrt((filt.get_forces() ** 2).sum(axis=1).max()))
        except Exception as e:
            fmax_final = float("nan")
            error = error or f"{type(e).__name__}: {e}"[:300]
        d_end = d_of(atoms, sh)
        atoms.set_constraint()
        atoms.calc = None
        write(out / args.model / f"{key}.extxyz", atoms, format="extxyz")
        extra = base["steps_done"] + int(opt.nsteps)
        seconds = round(base["seconds"] + time.time() - t0, 1)
        append_jsonl(out_log, {"key": key, "model": args.model, "dtype": dtype, **host, "formula": sh["formula"],
                               "sets": sh["sets"], "n_atoms": r["n_atoms"], "primary_steps": r["steps"],
                               "primary_fmax": r["fmax_final"], "extra_steps": extra, "converged": conv,
                               "restarts": base["restarts"], "fmax_final": fmax_final, "d_primary": d_start,
                               "d_continued": d_end, "delta_d": d_end - d_start,
                               "vol_rel_change": float(atoms.get_volume() / r["volume"] - 1),
                               "seconds": seconds, "error": error})
        for tmp in (partial, state_path):
            if tmp.exists():
                tmp.unlink()
        print(f"{args.model} {key:10s} {sh['formula']:20s} extra={extra} conv={conv} "
              f"fmax={fmax_final:.4f} restarts={base['restarts']} t={seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
