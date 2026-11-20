"""Fingerprint-stage exploratory sensitivity (not fixed before the runs; approved by the author 2026-11-07).

For every relaxation recorded as not converged in results/fingerprint/relax/<model>.jsonl, continue from
its saved final structure with the same protocol (FIRE, FrechetCellFilter, FixSymmetry symprec 0.01,
fmax 0.01 eV/A) for up to 10,000 further steps, and report the change of d (mean first-shell
centre-X distance, same pairs as the analysis). FIRE restarts with zero velocity. The primary results
are never replaced: output goes to results/fingerprint/sensitivity/.

Usage: <env python> -I scripts/fingerprint_sensitivity.py --models mace_mp,mace_mpa,mace_omat
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_inputs import pair_distances  # noqa: E402
from fingerprint_relax import FMAX, SYMPREC, make_calc  # noqa: E402

REL = ROOT / "results" / "fingerprint" / "relax"
OUT = ROOT / "results" / "fingerprint" / "sensitivity"
EXTRA_STEPS = 10000


def d_of(atoms, sh):
    d, _ = pair_distances(atoms.get_scaled_positions(wrap=False), np.asarray(atoms.cell), sh["pairs"],
                          np.asarray(sh["ref_vectors"]))
    return float(d.mean())


def main():
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import FIRE

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--sets", default="", help="comma list; only structures in these sets (empty = all)")
    args = ap.parse_args()
    only = set(args.sets.split(",")) if args.sets else None
    shells = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for model in args.models.split(","):
        log = REL / f"{model}.jsonl"
        if not log.exists():
            continue
        todo = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Crashed runs (error set) produced no relaxation; they were retried by a cloud launch script (not in this repository).
        todo = [r for r in todo if not r["converged"] and not r.get("error")]
        if only is not None:
            todo = [r for r in todo if only & set(shells[r["key"]]["sets"])]
        if not todo:
            continue
        out_log = OUT / f"{model}.jsonl"
        done = set()
        if out_log.exists():
            done = {json.loads(l)["key"] for l in out_log.read_text(encoding="utf-8").splitlines() if l.strip()}
        (OUT / model).mkdir(exist_ok=True)
        calc, dtype = make_calc(model)
        for r in todo:
            key = r["key"]
            if key in done:
                continue
            sh = shells[key]
            atoms = read(REL / model / f"{key}.extxyz")
            d_start = d_of(atoms, sh)
            atoms.calc = calc
            atoms.set_constraint(FixSymmetry(atoms, symprec=SYMPREC))
            filt = FrechetCellFilter(atoms)
            opt = FIRE(filt, logfile=None)
            t0 = time.time()
            error = None
            try:
                conv = bool(opt.run(fmax=FMAX, steps=EXTRA_STEPS))
            except Exception as e:
                conv, error = False, f"{type(e).__name__}: {e}"[:300]
            fmax_final = float(np.sqrt((filt.get_forces() ** 2).sum(axis=1).max()))
            d_end = d_of(atoms, sh)
            atoms.set_constraint()
            write(OUT / model / f"{key}.extxyz", atoms, format="extxyz")
            rec = {"key": key, "model": model, "formula": sh["formula"], "sets": sh["sets"],
                   "primary_steps": r["steps"], "primary_fmax": r["fmax_final"], "extra_steps": int(opt.nsteps),
                   "converged": conv, "fmax_final": fmax_final, "d_primary": d_start, "d_continued": d_end,
                   "delta_d": d_end - d_start, "vol_rel_change": float(atoms.get_volume() / r["volume"] - 1),
                   "seconds": round(time.time() - t0, 1), "error": error}
            with open(out_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"{model} {key:10s} {sh['formula']:20s} extra={rec['extra_steps']} conv={conv} "
                  f"fmax={fmax_final:.4f} d {d_start:.5f} -> {d_end:.5f} (delta {d_end - d_start:+.5f})", flush=True)


if __name__ == "__main__":
    main()
