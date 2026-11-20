"""Single-point predictions on fixed frames, float64.

Sets (each frame as stored, no relaxation):
  S_edit_test, S_val  original OMat24 files (SHA-pinned; alignment changes no force), for HYPOTHESIS-4
                      (force RMSE vs DFT on non-Yb atoms) and the energy read-out on the aligned labels
  S_probe             MPtrj frames: E_ref collateral (Yb-free subset) and the HYPOTHESIS-5 audit
  S_MOF               the 8 experimental Ln-MOF structures (no DFT): E_ref vs M_MP force difference

Models: mace_mp, mace_omat, E_E0 (weights/), E_emb, E_elem, E_emb_F, E_ref (weights/edits_initial/; E_ref with
head "Default"), or any model file via --model-file (planted audit copies).

Usage:
  <mace env python> -I scripts/edits_initial_forces.py --model E_emb [--sets S_edit_test,S_val,S_probe,S_MOF]
Outputs: results/edits_initial/sp/<model>/<set>.npz with
  energy (n_frames), forces (n_atoms_total, 3), offsets (n_frames + 1), Z (n_atoms_total), ids (n_frames)
The DFT labels are written once per set to results/edits_initial/sp/labels/<set>.npz (same layout; S_MOF has none).
"""
import argparse
import os
import pathlib
import platform
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
# EDITS_INITIAL_DATA overrides the large-data folder (used by the cloud evaluation run, 2026-11-09).
G = pathlib.Path(os.environ.get("EDITS_INITIAL_DATA", "external_data"))
SETS = {
    "S_edit_test": G / "omat24" / "sets" / "S_edit_test.extxyz",
    "S_val": G / "omat24" / "sets" / "S_val.extxyz",
    "S_probe": G / "mptrj" / "S_probe.extxyz",
    "S_MOF": ROOT / "results" / "fingerprint" / "inputs" / "inputs.extxyz",
}
W = ROOT / "weights"
# EDITS_INITIAL_RESULTS / EDITS_INITIAL_WEIGHTS override the folders (smoke tests only).
W12 = pathlib.Path(os.environ.get("EDITS_INITIAL_WEIGHTS", W / "edits_initial"))
MODEL_FILES = {
    "mace_mp": W / "mace-mp-0-medium.model",
    "mace_omat": W / "mace-omat-0-medium.model",
    "E_E0": W / "mace-mp-0-medium-E_E0.model",
    "E_emb": W12 / "E_emb.model",
    "E_elem": W12 / "E_elem.model",
    "E_emb_F": W12 / "E_emb_F.model",
    "E_ref": W12 / "E_ref.model",
}
OUT = pathlib.Path(os.environ.get("EDITS_INITIAL_RESULTS", ROOT / "results" / "edits_initial")) / "sp"


def frame_id(a, set_name):
    if set_name == "S_MOF":
        return str(a.info["key"])
    if set_name == "S_probe":
        return str(a.info.get("frame_id", a.info.get("mp_id", "")))
    return str(a.info["sid"])


def load_set(set_name):
    from ase.io import read
    frames = read(SETS[set_name], ":")
    if set_name == "S_MOF":
        frames = [a for a in frames if str(a.info["key"]).startswith("MOF_")]
    return frames


def pack(frames, energies, forces, set_name):
    offsets = np.concatenate([[0], np.cumsum([len(a) for a in frames])])
    return {"energy": np.asarray(energies, float), "forces": np.concatenate(forces).astype(float),
            "offsets": offsets, "Z": np.concatenate([a.numbers for a in frames]),
            "ids": np.array([frame_id(a, set_name) for a in frames])}


def write_labels(set_name, frames):
    """Labels are written once from the full set; a file with a different frame count is rewritten."""
    p = OUT / "labels" / f"{set_name}.npz"
    if set_name == "S_MOF":
        return
    if p.exists() and len(np.load(p)["ids"]) == len(frames):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    e = [a.get_potential_energy() for a in frames]
    f = [a.get_forces() for a in frames]
    np.savez_compressed(p, **pack(frames, e, f, set_name))


def make_calc(name, model_file, device):
    from mace.calculators import MACECalculator
    path = pathlib.Path(model_file) if model_file else MODEL_FILES[name]
    kw = {"head": "Default"} if name == "E_ref" else {}
    return MACECalculator(model_paths=str(path), device=device, default_dtype="float64", **kw)


def predict(calc, frames):
    energies, forces = [], []
    for a in frames:
        b = a.copy()
        b.calc = calc
        energies.append(b.get_potential_energy())
        forces.append(b.get_forces())
    return energies, forces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name (output folder); see MODEL_FILES")
    ap.add_argument("--model-file", default=None, help="explicit model file (planted copies)")
    ap.add_argument("--sets", default="S_edit_test,S_val,S_probe,S_MOF")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    calc = make_calc(args.model, args.model_file, args.device)
    out = OUT / args.model
    out.mkdir(parents=True, exist_ok=True)
    for s in args.sets.split(","):
        frames = load_set(s)[: args.limit]
        if args.limit is None:
            write_labels(s, frames)
        t0 = time.time()
        e, f = predict(calc, frames)
        np.savez_compressed(out / f"{s}.npz", **pack(frames, e, f, s), host=platform.node())
        print(f"{args.model} {s}: {len(frames)} frames, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
