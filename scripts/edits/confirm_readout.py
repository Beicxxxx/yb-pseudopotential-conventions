"""The read-out per compound of scripts/edits/compound_readout.py on the confirmatory set S28_YbII
(nine Yb(II) compounds that no earlier read-out of an edited model used; data/processed/edits/shells.json).

Same quantities, same criteria (fixed before these relaxations) and the same functions
(compound_row, summarise: imported, not copied). Records:
  published models  results/edits/eval/relax/<model>/S28_YbII/<model>.jsonl with <model>/<key>.extxyz beside it
  edited models     results/edits/confirm/relax/<variant>__<seed>[__<name>].jsonl and the folder of the same name
                    (scripts/edits/eval_relax.py --sets S28_YbII)
A compound enters a run only when the parent and the edit both converged. The common set of a parent model is
the set of compounds usable in every run of that parent.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/confirm_readout.py [--out results/edits/confirm_readout.json]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "edits"))
import analyse_variants as av  # noqa: E402
import compound_readout as cr  # noqa: E402
import edits_initial_analyse as t12  # noqa: E402
from fingerprint_inputs import pair_distances  # noqa: E402

SET = "S28_YbII"
# Two compounds have frames of the same composition, cell size and space group in the edit training data
# (S_edit_train: YbZn2P2 19 frames, YbMo6S8 5 frames; scripts/build_edit_sets.py filters the earlier sets only),
# so the set is unused by any earlier read-out but not held out from the edit data for these two.
IN_EDIT_DATA = {"8103564", "1530563"}
# Yb4Cl6O: the cell comes apart under several edits (c axis 6.7 -> 11.7 A under E_emb_mpa). Listed apart after
# the fact; the counts with it stay the primary ones.
BROKEN = {"1530721"}
SUBSETS = {"not_in_edit_data": IN_EDIT_DATA, "without_Yb4Cl6O": BROKEN, "neither": IN_EDIT_DATA | BROKEN}
PUBLISHED = (av.MP, av.MPA, av.OM, av.NQ_MP, av.NQ_OM)


def load_tag(log, shells, keys):
    """Records of one <tag>.jsonl for the keys of the set, with d, d_short and vol_per_atom from the relaxed file."""
    from ase.io import read
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = str(r["key"])
        xyz = log.parent / log.stem / f"{k}.extxyz"
        if k not in keys or not xyz.exists():
            continue
        a = read(xyz)
        sh = shells[k]
        d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"], np.asarray(sh["ref_vectors"]))
        out[k] = {**r, "d": float(d.mean()), "d_short": av.shortest_d(a, sh), "vol_per_atom": a.get_volume() / len(a)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(av.R28 / "confirm_readout.json"))
    args = ap.parse_args()
    shells = json.loads((ROOT / "data/processed/edits/shells.json").read_text(encoding="utf-8"))
    keys = [k for k, s in shells.items() if SET in s["sets"]]
    res = {}
    for m in PUBLISHED:
        res[m] = {}
        res[m] = load_tag(av.R28 / "eval" / "relax" / m / SET / f"{m}.jsonl", shells, set(keys))
    runs = []
    for log in sorted((av.R28 / "confirm" / "relax").glob("*.jsonl")):
        parts = log.stem.split("__")
        variant, seed, name = parts[0], parts[1], (parts[2] if len(parts) > 2 else parts[0])
        parent = av.parent_of(variant)
        ref = cr.REF_OF[parent]
        res[log.stem] = load_tag(log, shells, set(keys))
        rows = {k: cr.compound_row(shells, res, k, log.stem, parent, ref) for k in keys}
        used = [r for r in rows.values() if "excluded" not in r]
        runs.append({"variant": variant, "seed": seed, "name": name, "tag": log.stem, "parent": parent, "ref": ref,
                     "compounds": rows, "summary": {"n_total": len(keys), **cr.summarise(used)}})
        del res[log.stem]
    good = [r for r in runs if r["seed"][1:].isdigit()]                 # s<seed>_hw2: the same seed on a second host
    common = {p: sorted(k for k in keys if all("excluded" not in r["compounds"][k] for r in good if r["parent"] == p))
              for p in sorted({r["parent"] for r in good})}
    for r in good:
        r["summary_common"] = cr.summarise([r["compounds"][k] for k in common[r["parent"]]])
        r["summary_subsets"] = {n: cr.summarise([r["compounds"][k] for k in common[r["parent"]] if k not in drop])
                                for n, drop in SUBSETS.items()}
    by = {}
    for r in good:
        by.setdefault(r["variant"] if r["name"] == r["variant"] else f"{r['variant']}/{r['name']}", []).append(r)
    summary = {}
    for v, rs in by.items():
        g = {"parent": rs[0]["parent"], "ref": rs[0]["ref"], "seeds": [r["seed"] for r in rs],
             "class": cr.class_over_runs([r["summary"] for r in rs]),
             "class_common": cr.class_over_runs([r["summary_common"] for r in rs]),
             "class_subsets": {n: cr.class_over_runs([r["summary_subsets"][n] for r in rs]) for n in SUBSETS},
             "compounds": {}}
        for k in keys:
            per = [r["compounds"][k] for r in rs]
            g["compounds"][k] = {"formula": shells[k]["formula"], "chemical_class": shells[k].get("class"),
                                 **{key: cr.over_runs([p.get(key) for p in per])
                                    for key in ("displacement", "gap", "T", "err_parent", "err_edit", "abs_err_change",
                                                "vol_change_pct", "displacement_short", "gap_short", "T_short")},
                                 "T_unstable": any(p.get("T_unstable") for p in per),
                                 "shell_reorganised": any(p.get("shell_reorganised") for p in per),
                                 "excluded_in": [r["seed"] for r, p in zip(rs, per) if "excluded" in p]}
        summary[v] = g
    out = {"set": SET, "keys": keys, "criteria": {"TOL_A": cr.TOL_A, "T_TRANSFER": cr.T_TRANSFER, "T_OVERSHOOT": cr.T_OVERSHOOT,
                                                   "TOL_SENS": cr.TOL_SENS, "T_SENS": cr.T_SENS},
           "published": {m: {k: ({"d": res[m][k]["d"], "d_short": res[m][k]["d_short"], "converged": res[m][k].get("converged")}
                                 if k in res[m] else None) for k in keys} for m in PUBLISHED},
           "in_edit_data": sorted(IN_EDIT_DATA), "listed_apart": sorted(BROKEN),
           "common_sets": common, "runs": runs, "by_variant": summary}
    pathlib.Path(args.out).write_text(json.dumps(t12.no_nan(out), indent=1, default=float), encoding="utf-8")

    def f(x):
        return "     - " if x is None else f"{x['mean']:+7.3f}"

    def c(x):
        return "-" if x is None else f"{x['mean']:.3g}"
    print("gap d_ref - d_parent (A) of the published models:")
    for p in (av.MP, av.MPA, av.NQ_MP):
        rf = cr.REF_OF[p]
        print(f"  {p:10s} " + " ".join(f"{shells[k]['formula']}:{res[rf][k]['d'] - res[p][k]['d']:+.3f}" if k in res[p] and k in res[rf]
                                        else f"{shells[k]['formula']}:x" for k in keys))
    print("common sets:", {p: len(ks) for p, ks in common.items()})
    print("displacement in A, mean over seeds (T in brackets; * = |gap| < TOL_A; x = no ref; ! = shell reorganised)")
    print(f"{'variant':26s} {'n':>2s} " + " ".join(f"{shells[k]['formula'][:11]:>17s}" for k in keys)
          + "   MAE par->edit (common)   in place, transferred/stable, overshoot")
    for v, g in summary.items():
        cells = []
        for k in keys:
            cc = g["compounds"][k]
            t = "x" if cc["T"] is None else f"{cc['T']['mean']:+.2f}" + ("*" if cc["T_unstable"] else "")
            cells.append(f"{f(cc['displacement'])} [{t:>6s}]" + ("!" if cc["shell_reorganised"] else " "))
        cl = g["class_common"]
        print(f"{v:26s} {len(g['seeds']):2d} " + " ".join(f"{x:>17s}" for x in cells)
              + f"   {f(cl['mae_parent'])}->{f(cl['mae_edit'])}   {c(cl['n_in_place'])}/{c(cl['n'])}, "
              + f"{c(cl['n_transferred'])}/{c(cl['n_T_stable'])}, {c(cl['n_overshoot'])}")
    print("subsets: in place / n, transferred with T in [T_TRANSFER, T_OVERSHOOT], MAE parent->edit")
    for v, g in summary.items():
        print(f"{v:26s} " + "   ".join(
            f"{n}: {c(s['n_in_place'])}/{c(s['n'])}, {c(s['n_transferred_in_band'])}, {f(s['mae_parent'])}->{f(s['mae_edit'])}"
            for n, s in (("all", g["class_common"]), *g["class_subsets"].items())))


if __name__ == "__main__":
    main()
