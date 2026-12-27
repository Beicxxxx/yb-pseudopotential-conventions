"""Relax the replacement reference structures with one published MACE model on the CPU.

Run (MACE env): <python> -I scripts/refs_v2/relax_mace.py --model mace_mp --out-dir results/refs_v2/<version>/relax
The protocol is fingerprint_relax.relax, unchanged (FIRE, FrechetCellFilter, FixSymmetry 0.01, fmax 0.01 eV/A, at most
2,000 steps, float64). Only the device and the input differ. The structures of CONTROL (first-version entries) are
relaxed as well: their distances must reproduce results/fingerprint/relax and results/edits (made on a GPU).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_relax as t10r  # noqa: E402

V2 = ROOT / "data" / "processed" / "refs_v2"
CONTROL = {"1527818": "results/fingerprint/inputs", "1527819": "results/fingerprint/inputs", "9013518": "results/fingerprint/inputs",
           "4341676": "results/fingerprint/inputs", "1525187": "data/processed/edits"}
WEIGHTS = {"mace_mp": "mace-mp-0-medium.model", "mace_mpa": "mace-mpa-0-medium.model",
           "mace_omat": "mace-omat-0-medium.model"}


def main():
    import torch
    from ase.io import read, write
    from mace.calculators import MACECalculator

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(WEIGHTS))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    (out / args.model).mkdir(parents=True, exist_ok=True)

    shells = json.loads((V2 / "shells.json").read_text(encoding="utf-8"))
    frames = read(V2 / "inputs.extxyz", ":")
    for folder in sorted(set(CONTROL.values())):
        sh = json.loads((ROOT / folder / "shells.json").read_text(encoding="utf-8"))
        for a in read(ROOT / folder / "inputs.extxyz", ":"):
            key = str(a.info["key"])
            if CONTROL.get(key) == folder:
                shells[key] = sh[key]
                frames.append(a)
    calc = MACECalculator(model_paths=str(ROOT / "weights" / WEIGHTS[args.model]), device="cpu",
                          default_dtype="float64")
    log = out / f"{args.model}.jsonl"
    done = {json.loads(x)["key"] for x in log.read_text().splitlines()} if log.exists() else set()
    for a in frames:
        key = str(a.info["key"])
        if key in done:
            continue
        rel, info = t10r.relax(a, calc)
        rel.info = {"key": key, "model": args.model}
        rel.set_constraint()
        write(out / args.model / f"{key}.extxyz", rel, format="extxyz")
        p = np.asarray(shells[key]["pairs"], dtype=int)
        f = rel.get_scaled_positions(wrap=False)
        v = f[p[:, 1]] + p[:, 2:5] - f[p[:, 0]]
        v = v + np.round(np.asarray(shells[key]["ref_vectors"]) - v)
        d = float(np.linalg.norm(v @ np.asarray(rel.cell), axis=1).mean())
        rec = {"key": key, "model": args.model, "formula": shells[key]["formula"], "control": key in CONTROL,
               "device": "cpu", "torch": torch.__version__, "d": d, "d_exp": shells[key]["d_exp"],
               "volume": float(rel.get_volume()), **info}
        with open(log, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{args.model} {key:28s} d={d:.4f} err={d - shells[key]['d_exp']:+.4f} conv={info['converged']} "
              f"steps={info['steps']} t={info['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
