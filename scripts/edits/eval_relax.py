"""Edit-stage block G: relax the edit-stage evaluation structures with one model.

Protocol: the function `relax` of scripts/fingerprint_relax.py, unchanged (ASE FIRE, FrechetCellFilter,
FixSymmetry symprec 0.01, fmax 0.01 eV/A, at most 2,000 steps; a non-converged run is recorded, never
dropped). MACE runs in float64.

Usage:
  <env python> -I scripts/edits/eval_relax.py --model mace_mp [--sets S28_series] [--keys k1,k2]
  <env python> -I scripts/edits/eval_relax.py --model weights/edits_initial/E_emb.model --tag E_emb
--model is a model name of scripts/fingerprint_relax.py (mace_mp, mace_mpa, mace_omat, eqv2_mp, eqv2_omat,
nequix_mp, nequix_omat, sevennet_l3i5, sevennet_omat) or the path of a MACE .model file (an edited
model). --only-with Yb relaxes only the structures that contain Yb (masked edits leave every Yb-free
structure bit-identical to the parent model; the read-out then takes the parent's run for the rest).

Inputs: data/processed/edits/{inputs.extxyz,shells.json} (scripts/edits/eval_inputs.py).
Outputs (results/edits/eval/relax/): <tag>.jsonl (one line per structure, appended; a key already in
the file is skipped, so a run can resume) and <tag>/<key>.extxyz (relaxed structure, input atom order).
The record format is that of results/fingerprint/relax/<model>.jsonl. No distance is computed or printed
here; the read-out is made by scripts/edits/eval_readout.py on complete data.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import R28, ROOT, host_info, load_inputs, make_calc, model_tag  # noqa: E402
from fingerprint_relax import relax  # noqa: E402


def main():
    from ase.io import write

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="", help="output name; default: the model name or the file stem")
    ap.add_argument("--sets", default="", help="comma list; empty = every set")
    ap.add_argument("--keys", default="", help="comma list of keys; overrides --sets")
    ap.add_argument("--only-with", default="", help="element symbol: skip structures without it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--head", default="", help="head of a multihead MACE file (E_ref of the initial edit stage: Default)")
    ap.add_argument("--out-dir", default=str(R28 / "relax"))
    args = ap.parse_args()
    tag = args.tag or model_tag(args.model)
    out_dir = pathlib.Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    frames, shells = load_inputs(keys=args.keys.split(",") if args.keys else None,
                                 sets=args.sets.split(",") if args.sets else None)
    if args.only_with:
        frames = [a for a in frames if args.only_with in a.get_chemical_symbols()]
    todo = sorted(frames, key=len)  # small structures first

    (out_dir / tag).mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{tag}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["key"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()}
    calc, dtype = make_calc(args.model, args.device, args.head)
    host = host_info()
    for a in todo:
        key = a.info["key"]
        if key in done:
            continue
        relaxed, info = relax(a, calc)
        relaxed.info = {"key": key, "model": tag}
        relaxed.set_constraint()
        write(out_dir / tag / f"{key}.extxyz", relaxed, format="extxyz")
        rec = {"key": key, "model": tag, "model_arg": args.model, "dtype": dtype, "n_atoms": len(a), **host,
               "formula": shells[key]["formula"], **info,
               "volume": float(relaxed.get_volume()),
               "cell": np.asarray(relaxed.cell).round(8).tolist()}
        with open(log, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{tag} {key:10s} {rec['formula']:22s} n={len(a):4d} conv={info['converged']} "
              f"steps={info['steps']} fmax={info['fmax_final']:.4f} t={info['seconds']}s"
              + (f" ERROR {info['error']}" if info["error"] else ""), flush=True)


if __name__ == "__main__":
    main()
