"""Relax the read-out structures with an edited model.

Same frozen protocol as the fingerprint stage (`fingerprint_relax.relax`: FIRE, FrechetCellFilter, FixSymmetry 0.01,
fmax 0.01 eV/A, at most 2,000 steps), MACE in float64.

Models (weights/edits_initial/<edit>.model, copied back from the cloud training run):
  E_emb, E_elem, E_emb_F  masked edits: only Yb entries differ from M_MP + E_E0, so every Yb-free structure
                          has bit-identical forces and stress and relaxes exactly as M_MP (unit test
                          scripts/test_edits_initial_masks.py; spot check in edits_initial_forces.py). Only structures
                          that contain Yb are relaxed; the analysis takes M_MP's fingerprint-stage run for the rest.
  E_ref                   all weights changed: every read-out structure is relaxed; head "Default".
E_E0 changes only Yb's atomic energy (no force, no stress), so its geometry is M_MP's: never relaxed.

Read-out sets: S_exp, S_pair, S_II, S_held, S_valence, S_MOF (S_coord is SI-only and deferred).

Usage:
  <mace env python> -I scripts/edits_initial_relax.py --edit E_emb [--device cuda] [--keys k1,k2] [--limit N]
Outputs (results/edits_initial/relax/): mace_<edit>.jsonl (fingerprint-stage record format; resumable) and
mace_<edit>/<key>.extxyz.
"""
import argparse
import json
import os
import pathlib
import platform
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_relax import relax  # noqa: E402

INP = ROOT / "results" / "fingerprint" / "inputs"
# EDITS_INITIAL_RESULTS / EDITS_INITIAL_WEIGHTS override the folders (smoke tests only).
OUT = pathlib.Path(os.environ.get("EDITS_INITIAL_RESULTS", ROOT / "results" / "edits_initial")) / "relax"
W12 = pathlib.Path(os.environ.get("EDITS_INITIAL_WEIGHTS", ROOT / "weights" / "edits_initial"))
READOUT = {"S_exp", "S_pair", "S_II", "S_held", "S_valence", "S_MOF"}
EDITS = ("E_emb", "E_elem", "E_emb_F", "E_ref")


def make_calc(edit, device):
    from mace.calculators import MACECalculator
    kw = {"head": "Default"} if edit == "E_ref" else {}
    return MACECalculator(model_paths=str(W12 / f"{edit}.model"), device=device, default_dtype="float64", **kw)


def todo_keys(edit, shells, frames):
    keys = {k for k, v in shells.items() if READOUT & set(v["sets"])}
    if edit != "E_ref":
        keys = {k for k in keys if "Yb" in frames[k].get_chemical_symbols()}
    return keys


def main():
    from ase.io import read, write

    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", required=True, choices=EDITS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keys", default="", help="comma list; overrides the read-out selection")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    model = f"mace_{args.edit}"

    shells = json.loads((INP / "shells.json").read_text(encoding="utf-8"))
    frames = {}
    for a in read(INP / "inputs.extxyz", ":"):
        a.info["key"] = str(a.info["key"])
        frames[a.info["key"]] = a
    wanted = set(args.keys.split(",")) if args.keys else todo_keys(args.edit, shells, frames)
    todo = sorted((frames[k] for k in wanted), key=len)[: args.limit]

    (out_dir / model).mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{model}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["key"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    calc = make_calc(args.edit, args.device)
    import torch
    host = {"host": platform.node(), "os": platform.system(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device == "cuda" else "cpu"}
    print(f"{model}: {len(todo)} structures, {len(done)} already done", flush=True)
    for a in todo:
        key = a.info["key"]
        if key in done:
            continue
        relaxed, info = relax(a, calc)
        relaxed.info = {"key": key, "model": model}
        relaxed.set_constraint()
        write(out_dir / model / f"{key}.extxyz", relaxed, format="extxyz")
        rec = {"key": key, "model": model, "dtype": "float64", "n_atoms": len(a), **host,
               "formula": shells[key]["formula"], **info, "volume": float(relaxed.get_volume()),
               "cell": np.asarray(relaxed.cell).round(8).tolist()}
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{model} {key:10s} {rec['formula']:22s} n={len(a):4d} conv={info['converged']} "
              f"steps={info['steps']} fmax={info['fmax_final']:.4f} t={info['seconds']}s"
              + (f" ERROR {info['error']}" if info["error"] else ""), flush=True)


if __name__ == "__main__":
    main()
