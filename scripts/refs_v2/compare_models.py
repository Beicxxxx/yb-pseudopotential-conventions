"""Compare the relaxations of relax_models.py with the first version, model by model.

Run: python -I scripts/refs_v2/compare_models.py --run-dir results/refs_v2/<version> [--control-only]
Control: the five first-version entries must give the first-version distance within TOL (the calibration tolerance) and the same convergence flag; exit code 1 otherwise. A control without a first-version
relaxation of the same model is listed, not counted. Writes compare_control.json or compare.json.
Needs ASE and numpy.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
from compare import dist  # noqa: E402

TOL = 0.002  # A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--control-only", action="store_true")
    args = ap.parse_args()
    run = pathlib.Path(args.run_dir)
    s1 = {**json.loads((ROOT / "data/processed/edits/shells.json").read_text(encoding="utf-8")),
          **json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))}
    v2 = json.loads((ROOT / "data/processed/refs_v2/shells.json").read_text(encoding="utf-8"))

    def first(m, key):
        for folder in m["first_version"]:
            folder = ROOT / folder
            if (folder / f"{key}.extxyz").exists():
                log = folder.with_name(folder.name + ".jsonl")
                recs = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
                conv = next((r["converged"] for r in recs if str(r["key"]) == key), None)
                return dist(folder / f"{key}.extxyz", s1[key]), conv
        return None, None

    control, rows, bad = [], [], 0
    for m in json.loads((run / "models.json").read_text(encoding="utf-8"))["models"]:
        log = run / "relax" / f"{m['tag']}.jsonl"
        for r in map(json.loads, log.read_text().splitlines()) if log.exists() else ():
            key = r["key"]
            if r["control"]:
                o, conv = first(m, key)
                diff = None if o is None else r["d"] - o
                ok = None if o is None else bool(abs(diff) < TOL and conv in (None, r["converged"]))
                bad += ok is False
                control.append({"model": m["tag"], "key": key, "d_first": o, "d": r["d"], "diff": diff,
                                "converged_first": conv, "converged": r["converged"], "ok": ok})
            elif not args.control_only:
                k0 = v2[key]["replaces"] or v2[key]["sensitivity_for"]
                o, conv = first(m, k0)
                e0 = s1[k0]["d_exp"]
                rows.append({"model": m["tag"], "variant": m["variant"], "seed": m["seed"], "key": key, "old_key": k0,
                             "sensitivity_only": v2[key]["replaces"] is None, "converged": r["converged"],
                             "converged_first": conv, "d_exp_old": e0, "d_exp_new": r["d_exp"], "d_old": o,
                             "d_new": r["d"], "d_change": None if o is None else r["d"] - o,
                             "err_old": None if o is None else o - e0, "err_new": r["d"] - r["d_exp"]})
    out = {"tolerance_A": TOL, "control": control} | ({} if args.control_only else {"rows": rows})
    name = "compare_control.json" if args.control_only else "compare.json"
    (run / name).write_bytes((json.dumps(out, indent=1) + "\n").encode())
    known = [c for c in control if c["ok"] is not None]
    print(f"control: {len(known)} compared, {bad} outside {TOL} A or with another convergence flag, "
          f"{len(control) - len(known)} without a first-version value")
    if known:
        print(f"largest |difference| {max(abs(c['diff']) for c in known):.5f} A")
    for c in control:
        if c["ok"] is False:
            print("FAIL", c)
    moved = [r for r in rows if r["d_change"] is not None]
    for r in sorted(moved, key=lambda r: -abs(r["d_change"]))[:25]:
        print(f"{r['model']:38s} {r['key']:28s} change {r['d_change']:+.4f} err {r['err_old']:+.4f} -> "
              f"{r['err_new']:+.4f} conv {r['converged_first']} -> {r['converged']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
