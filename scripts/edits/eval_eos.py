"""Edit-stage block G, property (a): equation of state of the evaluation structures with one model.

Usage:
  <env python> -I scripts/edits/eval_eos.py --model mace_mp --sets S28_series
  <env python> -I scripts/edits/eval_eos.py --model weights/edits_initial/E_emb.model --tag E_emb --keys k1,k2

Start: the model's own relaxed structure (results/edits/eval/relax/<tag>/<key>.extxyz).
Scan: N_POINTS volumes from -6 % to +6 % of the relaxed volume (isotropic scaling of the cell,
fractional coordinates kept). At every volume two energies are recorded:
  frozen   single point at the scaled structure;
  relaxed  atom positions and cell shape relaxed at that fixed volume (FIRE, FrechetCellFilter with
           constant_volume, FixSymmetry symprec 0.01, fmax 0.01 eV/A, at most EOS_STEPS steps).
Fit: third-order Birch-Murnaghan E(V) on energy and volume per atom, least squares, for both curves.
Reported per curve: V0 (A^3/atom), E0 (eV/atom), B0 (GPa), B0', rms residual (meV/atom), whether V0
lies inside the scanned range, and whether every point relaxation converged.
Output: results/edits/eval/eos/<tag>.jsonl (one line per structure; resumable).
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import (R28, abs_path, add_model_args, append_jsonl, done_keys, host_info, make_calc,  # noqa: E402
                         model_tag, start_structures)
from fingerprint_relax import FMAX, SYMPREC  # noqa: E402

RANGE, N_POINTS, EOS_STEPS = 0.06, 11, 500
EV_A3_TO_GPA = 160.21766208


def birch_murnaghan(v, e0, v0, b0, bp):
    x = (v0 / v) ** (2.0 / 3.0)
    return e0 + 9.0 * v0 * b0 / 16.0 * ((x - 1.0) ** 3 * bp + (x - 1.0) ** 2 * (6.0 - 4.0 * x))


def fit_bm(v, e):
    """Third-order Birch-Murnaghan fit; v, e per atom. Returns a dict (fit_ok false if it fails)."""
    from scipy.optimize import least_squares
    v, e = np.asarray(v, float), np.asarray(e, float)
    a, b, c = np.polyfit(v, e, 2)
    if a <= 0:
        return {"fit_ok": False, "reason": "no minimum (parabola opens downward)"}
    v0 = -b / (2 * a)
    p0 = [np.polyval([a, b, c], v0), v0, 2 * a * v0, 4.0]
    try:
        res = least_squares(lambda p: birch_murnaghan(v, *p) - e, p0, x_scale=[1.0, v0, abs(p0[2]), 4.0],
                            bounds=([-np.inf, 0.5 * v.min(), 1e-6, -20.0], [np.inf, 2.0 * v.max(), np.inf, 40.0]))
    except Exception as ex:
        return {"fit_ok": False, "reason": f"{type(ex).__name__}: {ex}"[:200]}
    e0, v0, b0, bp = res.x
    return {"fit_ok": bool(res.success), "E0": float(e0), "V0": float(v0), "B0_GPa": float(b0 * EV_A3_TO_GPA),
            "B0_prime": float(bp), "rms_meV": float(1000 * np.sqrt(np.mean(res.fun ** 2))),
            "V0_in_range": bool(v.min() <= v0 <= v.max())}


def scan(atoms, calc, relax_internal=True):
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    n = len(atoms)
    v_ref = atoms.get_volume()
    points = []
    for s in np.linspace(1 - RANGE, 1 + RANGE, N_POINTS):
        a = atoms.copy()
        a.set_cell(np.asarray(atoms.cell) * s ** (1.0 / 3.0), scale_atoms=True)
        a.calc = calc
        p = {"scale": float(s), "V": a.get_volume() / n, "E_frozen": float(a.get_potential_energy()) / n}
        if relax_internal:
            a.set_constraint(FixSymmetry(a, symprec=SYMPREC))
            opt = FIRE(FrechetCellFilter(a, constant_volume=True), logfile=None)
            try:
                conv = bool(opt.run(fmax=FMAX, steps=EOS_STEPS))
                p.update({"E_relaxed": float(a.get_potential_energy()) / n, "converged": conv,
                          "steps": int(opt.nsteps), "V_after": a.get_volume() / n})
            except Exception as ex:
                p.update({"E_relaxed": None, "converged": False, "steps": int(opt.nsteps),
                          "error": f"{type(ex).__name__}: {ex}"[:200]})
        points.append(p)
    out = {"V_relaxed_start": v_ref / n, "points": points,
           "frozen": fit_bm([p["V"] for p in points], [p["E_frozen"] for p in points])}
    if relax_internal:
        good = [p for p in points if p.get("E_relaxed") is not None]
        out["relaxed"] = (fit_bm([p["V"] for p in good], [p["E_relaxed"] for p in good]) if len(good) >= 5
                          else {"fit_ok": False, "reason": "fewer than 5 points"})
        out["relaxed"]["all_points_converged"] = all(p["converged"] for p in points)
        out["relaxed"]["n_points"] = len(good)
    return out


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--frozen-only", action="store_true", help="skip the fixed-volume relaxations")
    ap.add_argument("--out-dir", default=str(R28 / "eos"))
    args = ap.parse_args()
    tag = args.tag or model_tag(args.model)
    out = abs_path(args.out_dir) / f"{tag}.jsonl"
    todo, shells = start_structures(args, tag)
    done = done_keys(out)
    calc, dtype = make_calc(args.model, args.device, args.head)
    host = host_info()
    for key, atoms, rrec in todo:
        if key in done:
            continue
        t0 = time.time()
        res = scan(atoms, calc, relax_internal=not args.frozen_only)
        append_jsonl(out, {"key": key, "model": tag, "model_arg": args.model, "dtype": dtype, **host,
                           "formula": shells[key]["formula"], "n_atoms": len(atoms),
                           "start_converged": bool(rrec["converged"]), "range": RANGE, "n_points": N_POINTS,
                           **res, "seconds": round(time.time() - t0, 1)})
        fr = res["frozen"]
        print(f"{tag} {key:10s} {shells[key]['formula']:22s} n={len(atoms):4d} fit_ok={fr.get('fit_ok')} "
              f"V0_in_range={fr.get('V0_in_range')} t={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
