"""Relax the fingerprint-stage inputs with one model.

Protocol (frozen): ASE FIRE, FrechetCellFilter, FixSymmetry(symprec=0.01), fmax 0.01 eV/A,
at most 2,000 steps. A non-converged run is recorded (converged = false), never dropped.

Usage (each model runs in its own env; this script needs only ASE, numpy and the model package):
  <env python> -I scripts/fingerprint_relax.py --model mace_mp [--sets S_exp,S_pair] [--keys k1,k2]

Outputs (results/fingerprint/relax/): <model>.jsonl (one line per structure, appended; a key already in
the file is skipped, so a run can resume) and <model>/<key>.extxyz (relaxed structure, same atom
order as the input).
"""
import argparse
import json
import pathlib
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
INP = ROOT / "results" / "fingerprint" / "inputs"
OUT = ROOT / "results" / "fingerprint" / "relax"
W = ROOT / "weights"

FMAX, MAX_STEPS, SYMPREC = 0.01, 2000, 0.01


def make_calc(model):
    """Calculator per model. MACE in float64 (section 1); the others in their native precision."""
    if model.startswith("mace_"):
        from mace.calculators import MACECalculator
        path = {"mace_mp": "mace-mp-0-medium.model", "mace_mpa": "mace-mpa-0-medium.model",
                "mace_omat": "mace-omat-0-medium.model"}[model]
        return MACECalculator(model_paths=str(W / path), device="cuda", default_dtype="float64"), "float64"
    if model.startswith("eqv2_"):
        from fairchem.core import OCPCalculator
        # eqv2_oms: exploratory mixed-convention analogue (added 2026-11-10)
        path = {"eqv2_mp": "eqV2_31M_mp.pt", "eqv2_omat": "eqV2_31M_omat.pt",
                "eqv2_oms": "eqV2_31M_omat_mp_salex.pt"}[model]
        return OCPCalculator(checkpoint_path=str(W / "fairchem" / path), cpu=False, seed=20261106), "float32"
    if model.startswith("nequix_"):
        from nequix.calculator import NequixCalculator
        # nequix_oam: exploratory mixed-convention analogue (added 2026-11-10)
        path = {"nequix_mp": "nequix-mp-1.pt", "nequix_omat": "nequix-omat-1.pt", "nequix_oam": "nequix-oam-1.pt"}[model]
        return NequixCalculator(model_path=str(W / "nequix" / path), backend="torch", use_kernel=False), "float32"
    if model.startswith("sevennet_mf_"):
        # SevenNet-MF-ompa, one network; the modal input selects MPtrj+sAlex ("mpa") or OMat24 ("omat24") task
        # weights (exploratory, added 2026-11-10).
        from sevenn.calculator import SevenNetCalculator
        modal = {"sevennet_mf_mpa": "mpa", "sevennet_mf_omat": "omat24"}[model]
        return SevenNetCalculator(model="7net-mf-ompa", modal=modal, device="cuda"), "float32"
    if model.startswith("sevennet_"):
        from sevenn.calculator import SevenNetCalculator
        name = {"sevennet_l3i5": "7net-l3i5", "sevennet_omat": "7net-omat"}[model]
        return SevenNetCalculator(model=name, device="cuda"), "float32"
    raise ValueError(model)


def relax(atoms, calc):
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    atoms = atoms.copy()
    atoms.calc = calc
    atoms.set_constraint(FixSymmetry(atoms, symprec=SYMPREC))
    filt = FrechetCellFilter(atoms)
    opt = FIRE(filt, logfile=None)
    t0 = time.time()
    error = None
    try:
        converged = bool(opt.run(fmax=FMAX, steps=MAX_STEPS))
    except Exception as e:  # recorded, never dropped
        converged, error = False, f"{type(e).__name__}: {e}"[:300]
    steps = int(opt.nsteps)
    try:
        fmax_final = float(np.sqrt((filt.get_forces() ** 2).sum(axis=1).max()))
        energy = float(atoms.get_potential_energy())
    except Exception as e:
        fmax_final, energy = float("nan"), float("nan")
        error = error or f"{type(e).__name__}: {e}"[:300]
    return atoms, {"converged": converged, "steps": steps, "fmax_final": fmax_final,
                   "energy": energy, "seconds": round(time.time() - t0, 1), "error": error}


def main():
    from ase.io import read, write

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", default="", help="comma list; empty = every set")
    ap.add_argument("--keys", default="", help="comma list of keys; overrides --sets")
    ap.add_argument("--out-dir", default=str(OUT), help="output directory (default results/fingerprint/relax)")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)

    shells = json.loads((INP / "shells.json").read_text(encoding="utf-8"))
    frames = read(INP / "inputs.extxyz", ":")
    for a in frames:
        a.info["key"] = str(a.info["key"])  # extxyz reads a numeric key back as an integer
    if args.keys:
        wanted = set(args.keys.split(","))
    else:
        sets = set(args.sets.split(",")) if args.sets else None
        wanted = {k for k, v in shells.items() if sets is None or sets & set(v["sets"])}
    # Small structures first.
    todo = sorted((a for a in frames if a.info["key"] in wanted), key=len)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / args.model).mkdir(exist_ok=True)
    log = out_dir / f"{args.model}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["key"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()}
    calc, dtype = make_calc(args.model)
    import platform
    import torch
    host = {"host": platform.node(), "os": platform.system(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for a in todo:
        key = a.info["key"]
        if key in done:
            continue
        relaxed, info = relax(a, calc)
        relaxed.info = {"key": key, "model": args.model}
        relaxed.set_constraint()
        write(out_dir / args.model / f"{key}.extxyz", relaxed, format="extxyz")
        rec = {"key": key, "model": args.model, "dtype": dtype, "n_atoms": len(a), **host,
               "formula": shells[key]["formula"], **info,
               "volume": float(relaxed.get_volume()),
               "cell": np.asarray(relaxed.cell).round(8).tolist()}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{args.model} {key:10s} {rec['formula']:22s} n={len(a):4d} conv={info['converged']} "
              f"steps={info['steps']} fmax={info['fmax_final']:.4f} t={info['seconds']}s"
              + (f" ERROR {info['error']}" if info["error"] else ""), flush=True)


if __name__ == "__main__":
    main()
