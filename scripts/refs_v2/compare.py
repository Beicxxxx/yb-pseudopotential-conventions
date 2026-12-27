"""Compare the relaxations of the replacement reference structures with the first version (three MACE models).

Run: python3 -I scripts/refs_v2/compare.py --relax results/refs_v2/<version>/relax --out results/refs_v2/<version>
Needs ASE and numpy. Writes compare.json and SHA256SUMS. Excess: difference between the two models of a pair of the
mean Ln-O distance of Yb minus the linear interpolation in atomic number between Tm and Lu (primary read-out, zircon series).
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np
from ase.io import read

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ("mace_mp", "mace_mpa", "mace_omat")


def dist(path, sh):
    a = read(path)
    p = np.asarray(sh["pairs"], dtype=int)
    f = a.get_scaled_positions(wrap=False)
    v = f[p[:, 1]] + p[:, 2:5] - f[p[:, 0]]
    v = v + np.round(np.asarray(sh["ref_vectors"]) - v)
    return float(np.linalg.norm(v @ a.cell[:], axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relax", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rel, out = pathlib.Path(args.relax), pathlib.Path(args.out)
    s10 = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text())
    s28 = json.loads((ROOT / "data/processed/edits/shells.json").read_text())
    v2 = json.loads((ROOT / "data/processed/refs_v2/shells.json").read_text())
    new = {m: {r["key"]: r for r in map(json.loads, (rel / f"{m}.jsonl").read_text().splitlines())} for m in MODELS}

    def old(m, key):
        if key in s10:
            return dist(ROOT / f"results/fingerprint/relax/{m}/{key}.extxyz", s10[key])
        hits = sorted((ROOT / "results/edits/eval/relax").rglob(f"{m}/{key}.extxyz"))
        return dist(hits[0], s28[key]) if hits else None

    rows, control = [], []
    for key, sh in v2.items():
        k0 = sh["replaces"] or sh["sensitivity_for"]
        e0 = (s10.get(k0) or s28.get(k0))["d_exp"]
        for m in MODELS:
            r, o = new[m][key], old(m, k0)
            rows.append({"key": key, "old_key": k0, "sensitivity_only": sh["replaces"] is None, "model": m,
                         "converged": r["converged"], "d_exp_old": e0, "d_exp_new": sh["d_exp"], "d_old": o,
                         "d_new": r["d"], "d_change": None if o is None else r["d"] - o,
                         "err_old": None if o is None else o - e0, "err_new": r["d"] - sh["d_exp"]})
    for m in MODELS:
        for key, r in new[m].items():
            if r["control"]:
                o = old(m, key)
                control.append({"key": key, "model": m, "d_gpu": o, "d_cpu": r["d"],
                                "diff": None if o is None else r["d"] - o})

    def d_new(m, ln):
        if ln == "Lu":
            return new[m]["9013518"]["d"]
        return next(r["d"] for k, r in new[m].items() if k.startswith(f"{ln}VO4"))

    def d_old(m, ln):
        key = next(k for k, s in s10.items() if f"S_exp|LnVO4_zircon:{ln}" in s["labels"])
        return old(m, key)

    excess = {}
    for pair in (("mace_mp", "mace_omat"), ("mace_mpa", "mace_omat")):
        for name, f in (("old", d_old), ("new", d_new)):
            dl = {ln: f(pair[0], ln) - f(pair[1], ln) for ln in ("Ce", "Eu", "Gd", "Tm", "Yb", "Lu")}
            excess["-".join(pair) + "/" + name] = {"delta": dl, "excess_Yb": dl["Yb"] - (dl["Tm"] + dl["Lu"]) / 2}
    res = {"rows": rows, "control": control, "LnVO4": excess}
    (out / "compare.json").write_bytes((json.dumps(res, indent=1) + "\n").encode())
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_bytes("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n" for p in files).encode())
    f = lambda x: "   --  " if x is None else f"{x:+.4f}"  # noqa: E731
    for r in rows:
        print(f"{r['key']:27s} {r['model']:9s} change {f(r['d_change'])} err {f(r['err_old'])} -> {f(r['err_new'])}")
    for c in control:
        print("control", c["key"], c["model"], f(c["diff"]))
    for k, e in excess.items():
        print(k, f"excess {e['excess_Yb']:.4f}", {a: round(b, 4) for a, b in e["delta"].items()})


if __name__ == "__main__":
    main()
