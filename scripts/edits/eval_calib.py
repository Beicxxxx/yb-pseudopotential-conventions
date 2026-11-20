"""Edit-stage block G: 8-structure calibration of a float32 model on one platform.

"Float32 inference models (eqV2, Nequix, SevenNet) pass an 8-structure calibration (tolerance 0.002 A)
on a platform before that platform runs them."

Usage: <env python> -I scripts/edits/eval_calib.py --model nequix_mp --out-dir results/edits/eval/calib/nequix_mp

Relaxes the eight calibration structures of the fingerprint stage (the keys of results/fingerprint/calib_ovh/mace_mp.jsonl:
YbO, YbS, YbSe, Yb2S3, Tm2O3, Yb2O3, Lu2O3, Yb2Se3) with the frozen fingerprint-stage protocol
(fingerprint_relax.relax) and compares d (mean first-shell distance, same pairs) and the convergence flag
with the reference run results/fingerprint/relax/<model> (read-only). Exit code 1 if any |d - d_ref| is
0.002 A or more or a convergence flag differs (the rule of scripts/fingerprint_calib_compare.py).
Outputs: <out-dir>/<model>.jsonl, <out-dir>/<model>/<key>.extxyz, <out-dir>/calib.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import ROOT, append_jsonl, done_keys, host_info, write_json  # noqa: E402
from fingerprint_calib_compare import TOL, load  # noqa: E402
from fingerprint_relax import make_calc, relax  # noqa: E402

CALIB_KEYS = ["9008772", "1538573", "1539487", "2009444", "1520870", "2300542", "1537844", "9007953"]
INP = ROOT / "results" / "fingerprint" / "inputs"
REF = ROOT / "results" / "fingerprint" / "relax"


def main():
    from ase.io import read, write

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    shells = json.loads((INP / "shells.json").read_text(encoding="utf-8"))
    frames = {str(a.info["key"]): a for a in read(INP / "inputs.extxyz", ":")}
    (out_dir / args.model).mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{args.model}.jsonl"
    done = done_keys(log)
    calc, dtype = make_calc(args.model)
    host = host_info()
    for key in CALIB_KEYS:
        if key in done:
            continue
        relaxed, info = relax(frames[key], calc)
        relaxed.info = {"key": key, "model": args.model}
        relaxed.set_constraint()
        write(out_dir / args.model / f"{key}.extxyz", relaxed, format="extxyz")
        append_jsonl(log, {"key": key, "model": args.model, "dtype": dtype, "n_atoms": len(relaxed), **host,
                           "formula": shells[key]["formula"], **info, "volume": float(relaxed.get_volume()),
                           "cell": np.asarray(relaxed.cell).round(8).tolist()})
    new, ref = load(out_dir, args.model, shells), load(REF, args.model, shells)
    rows, bad = [], []
    for key in CALIB_KEYS:
        if key not in ref or key not in new:
            bad.append(key)
            rows.append({"key": key, "status": "missing in the reference" if key not in ref else "missing"})
            continue
        diff = new[key][0] - ref[key][0]
        flag = abs(diff) >= TOL or new[key][1] != ref[key][1]
        if flag:
            bad.append(key)
        rows.append({"key": key, "formula": shells[key]["formula"], "d": new[key][0], "d_ref": ref[key][0],
                     "diff": diff, "converged": new[key][1], "converged_ref": ref[key][1],
                     "steps": new[key][2], "steps_ref": ref[key][2], "flag": flag})
    write_json(out_dir / "calib.json", {"model": args.model, "dtype": dtype, **host, "tolerance_A": TOL,
                                        "passed": not bad, "flagged": bad, "rows": rows})
    print(f"calibration {args.model} on {host['gpu']}: {'passed' if not bad else 'FAILED ' + str(bad)}; "
          f"max |diff| = {max((abs(r['diff']) for r in rows if 'diff' in r), default=float('nan')):.6f} A")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
