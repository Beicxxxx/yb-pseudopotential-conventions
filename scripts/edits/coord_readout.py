"""Yb-O/N bond lengths of the 20 Yb coordination compounds of S_coord (selection stage) in MACE-MP-0, MACE-MPA-0 and
MACE-OMAT-0, against experiment, after the continued relaxations.

A compound enters for a model when its relaxation converged: at the first 2,000 steps (results/fingerprint/relax/<model>,
d from the relaxed structure with the shells of results/fingerprint/inputs/shells.json), or in a continuation of up to
10,000 further steps (results/fingerprint/sensitivity/<model>.jsonl, results/edits/eval/coord_continue/<model>/<key>/
<model>.jsonl; d = d_continued). The same quantity d (mean first-shell Yb-X distance over the tracked pairs) as in
every read-out of this project. No model is run.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/coord_readout.py
Output: results/edits/coord_readout.json
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_inputs import pair_distances  # noqa: E402

MODELS = ("mace_mp", "mace_mpa", "mace_omat")


def records(path):
    if not path.exists():
        return {}
    return {str(json.loads(l)["key"]): json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main():
    from ase.io import read
    shells = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    keys = sorted(k for k, s in shells.items() if "S_coord" in s.get("sets", []))
    d, source = {m: {} for m in MODELS}, {m: {} for m in MODELS}
    for m in MODELS:
        prim = records(ROOT / "results/fingerprint/relax" / f"{m}.jsonl")
        sens = records(ROOT / "results/fingerprint/sensitivity" / f"{m}.jsonl")
        for k in keys:
            r = prim.get(k)
            if r and r.get("converged"):
                a, sh = read(ROOT / "results/fingerprint/relax" / m / f"{k}.extxyz"), shells[k]
                dd, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                                       np.asarray(sh["ref_vectors"]))
                d[m][k], source[m][k] = float(dd.mean()), "2,000 steps"
                continue
            for c in (sens.get(k), records(ROOT / "results/edits/eval/coord_continue" / m / k / f"{m}.jsonl").get(k)):
                if c and c.get("converged") and c.get("d_continued") is not None:
                    d[m][k], source[m][k] = float(c["d_continued"]), "continued"
    rows = [{"key": k, "formula": shells[k]["formula"], "x": shells[k]["x"], "cn_mean": shells[k].get("cn_mean"),
             "d_exp": shells[k]["d_exp"], "d": {m: d[m].get(k) for m in MODELS}, "source": {m: source[m].get(k) for m in MODELS}}
            for k in keys]

    def group(models):
        sel = [r for r in rows if all(r["d"][m] is not None for m in models)]
        g = {"n": len(sel), "keys": [r["key"] for r in sel]}
        for m in models:
            e = [r["d"][m] - r["d_exp"] for r in sel]
            g[m] = {"mean_error": float(np.mean(e)), "mae": float(np.mean(np.abs(e)))}
        if "mace_mp" in models and "mace_omat" in models:
            diff = [r["d"]["mace_mp"] - r["d"]["mace_omat"] for r in sel]
            g["mp_minus_omat"] = {"mean": float(np.mean(diff)), "min": float(min(diff)), "max": float(max(diff)),
                                  "n_positive": int(sum(x > 0 for x in diff))}
            g["n_omat_closer"] = int(sum(abs(r["d"]["mace_omat"] - r["d_exp"]) < abs(r["d"]["mace_mp"] - r["d_exp"]) for r in sel))
        return g
    out = {"n_compounds": len(keys), "n_converged": {m: len(d[m]) for m in MODELS},
           "mp_and_omat": group(("mace_mp", "mace_omat")), "all_three": group(MODELS), "rows": rows}
    (ROOT / "results/edits/coord_readout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("converged:", out["n_converged"])
    for g in ("mp_and_omat", "all_three"):
        x = out[g]
        print(g, "n", x["n"], {m: (round(x[m]["mean_error"], 3), round(x[m]["mae"], 3)) for m in MODELS if m in x},
              "MP-OMAT", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.get("mp_minus_omat", {}).items()},
              "OMAT closer", x.get("n_omat_closer"))


if __name__ == "__main__":
    main()
