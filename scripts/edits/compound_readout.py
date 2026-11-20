"""Read-out per compound of every edited model, for the Yb members of S_exp, the held-out Yb(III)
compounds and the Yb(II) compounds (classes of scripts/edits_initial_analyse.py: yb_classes).

Distances. d is the frozen fingerprint-stage quantity: the mean length of the tracked Yb-X pairs of the experimental first
shell in the relaxed structure. d_short is the mean of the same number of shortest Yb-X distances per Yb atom in
the relaxed structure. The two are equal unless the shell reorganised; `shell_reorganised` marks a compound where
they differ by more than TOL_A for the parent, the edit or the ref. Every quantity below exists for both (suffix
`_short`); the tables use d and show the flag.

Per run and compound (A):
  displacement  d_edit - d_parent
  gap           d_ref - d_parent, ref = the published model of the same architecture trained on the other
                label convention (M_OMAT for parents trained on MPtrj; M_MP for the reverse edits)
  T             displacement / gap: how far the edit moves the compound across the gap between the two
                published models. T = 1 is agreement with another model, not with experiment or DFT.
                `T_unstable` marks |gap| < TOL_A; the value is kept, never dropped.
  err_*         d - d_exp for parent, edit and ref; `abs_err_change` = |err_edit| - |err_parent|
  vol_change_pct  relaxed volume per atom, edit against parent
A compound enters a run only when the parent and the edit both have a converged record of their own. The edit's
record is never taken from the parent, except for a control that edits another element: its model is identical
to the parent on these compounds, and its rows carry `from_parent`. Compounds left out are listed with the reason.

Summaries. `summary` of a run uses the compounds usable in that run (parent and edit on the same set).
`summary_common` uses one set per parent model and class for all runs of that parent: the compounds usable in
every run, without the keys of BAD_KEYS. Only `summary_common` may be compared between variants or seeds.
Each summary: n, mean, median, min and max of the displacement; MAE against experiment of parent and edit; the
same two with the ref on the compounds that have a ref record; counts by the criteria below and by the
neighbouring thresholds (sensitivity), each with the number of compounds it is counted over. Yb(II) compounds
are also grouped by their anions. Summaries over seeds are means and ranges of the values per run: an error is
never computed from a geometry averaged over seeds.

Criteria (fixed before the edited models were relaxed on the further Yb(II) compounds of S28_YbII):
  in place      |displacement| < TOL_A = 0.02 A
  transferred   T >= T_TRANSFER = 0.75, counted only where T is stable
`n_overshoot` (T > T_OVERSHOOT = 1.5, a subset of transferred) is shown beside it: a large T is a move past the
ref, not a better transfer. YbCl2 (gap of the opposite sign, shell reorganised) and YbH2 are always shown by
themselves beside any class summary.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/compound_readout.py [--out results/edits/compound_readout.json]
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
import fingerprint_analyse as t10  # noqa: E402
import edits_initial_analyse as t12  # noqa: E402

TOL_A = 0.02
T_TRANSFER = 0.75
T_OVERSHOOT = 1.5
TOL_SENS = (0.01, 0.02, 0.03)
T_SENS = (0.5, 0.75, 0.9)
REF_OF = {av.MP: av.OM, av.MPA: av.OM, av.NQ_MP: av.NQ_OM, av.OM: av.MP}
# COD 2002883 BaYb2(MoO4)4: broken coordinates in the CIF (d_exp 1.74 A, one neighbour); scripts/fingerprint_analyse.py
# reports its rows with and without it. It never enters a common set.
BAD_KEYS = {"2002883"}
R10_RELAX = ROOT / "results" / "fingerprint" / "relax"
_short_cache = {}


def d_short(shells, m, k, r):
    """d_short of a record; the published-model records of the fingerprint stage carry no d_short, so it is read from the file."""
    if "d_short" in r:
        return r["d_short"]
    if (m, k) not in _short_cache:
        from ase.io import read
        p = R10_RELAX / m / f"{k}.extxyz"
        _short_cache[(m, k)] = av.shortest_d(read(p), shells[k]) if p.exists() else None
    return _short_cache[(m, k)]


def rec(res, m, k, own_only=True):
    """The converged record of model m for structure k, or the reason why there is none."""
    r = res.get(m, {}).get(k)
    if r is None:
        return None, "no record"
    if r.get("from_parent") and own_only:
        return None, "record taken from the parent"
    if not t10.ok(res, m, k):
        return None, "not converged or not usable"
    return r, None


def compound_row(shells, res, k, edit, parent, ref, own_only=True):
    sh = shells[k]
    out = {"formula": sh["formula"], "anions": "+".join(sorted(sh["x"])), "d_exp": sh["d_exp"]}
    rp, why_p = rec(res, parent, k)
    re_, why_e = rec(res, edit, k, own_only)
    if rp is None or re_ is None:
        out["excluded"] = f"parent: {why_p}" if rp is None else f"edit: {why_e}"
        return out
    if re_.get("from_parent"):
        out["from_parent"] = True
    rr, why_r = rec(res, ref, k)
    sp = d_short(shells, parent, k, rp)
    se = sp if re_.get("from_parent") else d_short(shells, edit, k, re_)
    disp = re_["d"] - rp["d"]
    out.update({"d_parent": rp["d"], "d_edit": re_["d"], "displacement": disp,
                "err_parent": rp["d"] - sh["d_exp"], "err_edit": re_["d"] - sh["d_exp"],
                "abs_err_change": abs(re_["d"] - sh["d_exp"]) - abs(rp["d"] - sh["d_exp"]),
                "vol_change_pct": 100 * (re_["vol_per_atom"] / rp["vol_per_atom"] - 1),
                "d_parent_short": sp, "d_edit_short": se})
    reorg = [x is None or abs(x - y) > TOL_A for x, y in ((sp, rp["d"]), (se, re_["d"]))]
    if sp is not None and se is not None:
        out.update({"displacement_short": se - sp, "err_parent_short": sp - sh["d_exp"], "err_edit_short": se - sh["d_exp"],
                    "abs_err_change_short": abs(se - sh["d_exp"]) - abs(sp - sh["d_exp"])})
    if rr is None:
        out["ref_missing"] = why_r
    else:
        gap = rr["d"] - rp["d"]
        sr = d_short(shells, ref, k, rr)
        reorg.append(sr is None or abs(sr - rr["d"]) > TOL_A)
        out.update({"d_ref": rr["d"], "gap": gap, "err_ref": rr["d"] - sh["d_exp"],
                    "T": disp / gap if gap != 0 else None, "T_unstable": bool(abs(gap) < TOL_A), "d_ref_short": sr})
        if sp is not None and se is not None and sr is not None:
            gs = sr - sp
            out.update({"gap_short": gs, "err_ref_short": sr - sh["d_exp"],
                        "T_short": (se - sp) / gs if gs != 0 else None, "T_short_unstable": bool(abs(gs) < TOL_A)})
    out["shell_reorganised"] = bool(any(reorg))
    return out


def summarise(rows):
    """Summary of one set of compound rows (none excluded)."""
    if not rows:
        return {"n": 0}
    d = np.array([r["displacement"] for r in rows])
    out = {"n": len(rows), "displacement_mean": float(d.mean()), "displacement_median": float(np.median(d)),
           "displacement_min": float(d.min()), "displacement_max": float(d.max()),
           "mae_parent": float(np.mean([abs(r["err_parent"]) for r in rows])),
           "mae_edit": float(np.mean([abs(r["err_edit"]) for r in rows])),
           "n_error_larger_by_tol": int(sum(r["abs_err_change"] > TOL_A for r in rows)),
           "n_error_smaller_by_tol": int(sum(r["abs_err_change"] < -TOL_A for r in rows)),
           "n_in_place_by_tol": {f"{t:g}": int((np.abs(d) < t).sum()) for t in TOL_SENS},
           "n_shell_reorganised": int(sum(r["shell_reorganised"] for r in rows))}
    sh = [r for r in rows if "displacement_short" in r]
    if len(sh) == len(rows):
        out["mae_parent_short"] = float(np.mean([abs(r["err_parent_short"]) for r in sh]))
        out["mae_edit_short"] = float(np.mean([abs(r["err_edit_short"]) for r in sh]))
    wr = [r for r in rows if "d_ref" in r]
    out["n_with_ref"] = len(wr)
    st = [r["T"] for r in wr if not r["T_unstable"]]
    out["n_T_stable"] = len(st)
    out["n_transferred_by_T"] = {f"{t:g}": int(sum(x >= t for x in st)) for t in T_SENS}
    out["n_overshoot"] = int(sum(x > T_OVERSHOOT for x in st))
    # T_OVERSHOOT is a descriptive mark added after the criteria were fixed; n_transferred_by_T includes the overshoots
    out["n_transferred_in_band"] = int(sum(T_TRANSFER <= x <= T_OVERSHOOT for x in st))
    if wr:
        out["with_ref"] = {"mae_parent": float(np.mean([abs(r["err_parent"]) for r in wr])),
                           "mae_edit": float(np.mean([abs(r["err_edit"]) for r in wr])),
                           "mae_ref": float(np.mean([abs(r["err_ref"]) for r in wr]))}
    if st:
        out["T_median"], out["T_min"], out["T_max"] = float(np.median(st)), float(min(st)), float(max(st))
    return out


def over_runs(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n_runs": len(vals), "mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals))}


SUMMARY_KEYS = ("n", "n_with_ref", "n_T_stable", "displacement_mean", "displacement_median", "displacement_min",
                "displacement_max", "mae_parent", "mae_edit", "mae_parent_short", "mae_edit_short", "T_median",
                "n_error_larger_by_tol", "n_error_smaller_by_tol", "n_overshoot", "n_transferred_in_band",
                "n_shell_reorganised")


def class_over_runs(summaries):
    g = {key: over_runs([s.get(key) for s in summaries]) for key in SUMMARY_KEYS}
    g["n_in_place"] = over_runs([(s.get("n_in_place_by_tol") or {}).get(f"{TOL_A:g}") for s in summaries])
    g["n_transferred"] = over_runs([(s.get("n_transferred_by_T") or {}).get(f"{T_TRANSFER:g}") for s in summaries])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(av.R28 / "compound_readout.json"))
    args = ap.parse_args()
    shells, res = t10.load()
    for m, folder, name in ((av.NQ_MP, av.R28 / "prep" / "edit_nequix" / "parent_relax", "nequix_mp_E0"),
                            (av.NQ_OM, av.R28 / "prep" / "ref_nequix_omat", "nequix_omat"),
                            # nequix-omat-1 relaxations of S_exp, S_pair and S_valence (fingerprint-stage protocol, float32),
                            # made for the exploratory pairs; they give T for the held-out Yb(III) compounds
                            (av.NQ_OM, ROOT / "results" / "explore" / "relax", "nequix_omat")):
        extra = av.load_extra_parent(folder, name, shells)
        if m in res and extra:
            res[m] = {**extra, **res[m]}          # the fingerprint-stage record is kept where both exist
    exp_yb, held_iii, yb_ii = t12.yb_classes(shells)
    classes = {"S_exp": exp_yb, "III": held_iii, "II": yb_ii}
    runs = []
    for variant, seed, name, base in av.runs():
        parent = av.parent_of(variant)
        ref = REF_OF[parent]
        if parent not in res:
            runs.append({"variant": variant, "seed": seed, "name": name, "status": f"no parent records ({parent})"})
            continue
        res[name], n_own, missing_yb = av.load_run(base, name, shells, res, parent, variant)
        row = {"variant": variant, "seed": seed, "name": name, "parent": parent, "ref": ref,
               "yb_structures_without_record": missing_yb, "compounds": {}, "summary": {}}
        for cls, keys in classes.items():
            rows = {k: compound_row(shells, res, k, name, parent, ref, own_only=variant not in av.EDITED_ELEMENT) for k in keys}
            row["compounds"][cls] = rows
            used = [r for r in rows.values() if "excluded" not in r]
            row["summary"][cls] = {"n_total": len(keys), **summarise(used)}
            if cls == "II":
                groups = sorted({r["anions"] for r in used})
                row["summary"]["II_by_anions"] = {g: summarise([r for r in used if r["anions"] == g]) for g in groups}
        runs.append(row)
        del res[name]

    good = [r for r in runs if "compounds" in r and r["seed"][1:].isdigit()]     # s<seed>_hw2: the same seed on a second host
    common = {}
    for parent in sorted({r["parent"] for r in good}):
        common[parent] = {cls: sorted(k for k in keys if k not in BAD_KEYS and all(
            "excluded" not in r["compounds"][cls][k] for r in good if r["parent"] == parent)) for cls, keys in classes.items()}
    for r in good:
        r["summary_common"] = {cls: summarise([r["compounds"][cls][k] for k in common[r["parent"]][cls]]) for cls in classes}

    by_variant = {}
    for r in good:
        short = r["name"].split("_", 1)[1]
        by_variant.setdefault(r["variant"] if short == r["variant"] else f"{r['variant']}/{short}", []).append(r)
    summary = {}
    for v, rs in by_variant.items():
        g = {"parent": rs[0]["parent"], "ref": rs[0]["ref"], "seeds": [r["seed"] for r in rs],
             "classes": {cls: class_over_runs([r["summary"][cls] for r in rs]) for cls in classes},
             "classes_common": {cls: class_over_runs([r["summary_common"][cls] for r in rs]) for cls in classes},
             "compounds": {}}
        for cls in classes:
            g["compounds"][cls] = {}
            for k in classes[cls]:
                per = [r["compounds"][cls][k] for r in rs]
                g["compounds"][cls][k] = {"formula": shells[k]["formula"],
                                          **{key: over_runs([p.get(key) for p in per])
                                             for key in ("displacement", "gap", "T", "err_parent", "err_edit",
                                                         "abs_err_change", "vol_change_pct", "displacement_short",
                                                         "gap_short", "T_short", "abs_err_change_short")},
                                          "T_unstable": any(p.get("T_unstable") for p in per),
                                          "shell_reorganised": any(p.get("shell_reorganised") for p in per),
                                          "from_parent": any(p.get("from_parent") for p in per),
                                          "excluded_in": [r["seed"] for r, p in zip(rs, per) if "excluded" in p]}
        summary[v] = g
    out = {"criteria": {"TOL_A": TOL_A, "T_TRANSFER": T_TRANSFER, "T_OVERSHOOT": T_OVERSHOOT, "TOL_SENS": TOL_SENS,
                        "T_SENS": T_SENS, "BAD_KEYS": sorted(BAD_KEYS)},
           "classes": classes, "common_sets": common, "runs": runs, "by_variant": summary}
    pathlib.Path(args.out).write_text(json.dumps(t12.no_nan(out), indent=1, default=float), encoding="utf-8")

    def f(x, n=3):
        return "     - " if x is None else f"{x['mean']:+7.{n}f}"

    def c(x):
        return " -" if x is None else f"{x['mean']:.3g}"
    print("common sets (n per class):", {p: {cls: len(ks) for cls, ks in d.items()} for p, d in common.items()})
    print("Yb(II) displacement in A, mean over seeds (T in brackets; * = |gap| < TOL_A; x = no ref; ! = shell reorganised)")
    names = [shells[k]["formula"] for k in yb_ii]
    print(f"{'variant':24s} {'n':>2s} " + " ".join(f"{n:>17s}" for n in names)
          + "   MAE II par->edit   MAE III par->edit (common sets)   II: in place, transferred/stable, overshoot")
    for v, g in summary.items():
        cells = []
        for k in yb_ii:
            cc = g["compounds"]["II"][k]
            t = "x" if cc["T"] is None else f"{cc['T']['mean']:+.2f}" + ("*" if cc["T_unstable"] else "")
            cells.append(f"{f(cc['displacement'])} [{t:>6s}]" + ("!" if cc["shell_reorganised"] else " "))
        cII, cIII = g["classes_common"]["II"], g["classes_common"]["III"]
        print(f"{v:24s} {len(g['seeds']):2d} " + " ".join(f"{x:>17s}" for x in cells)
              + f"   {f(cII['mae_parent'])}->{f(cII['mae_edit'])}  {f(cIII['mae_parent'])}->{f(cIII['mae_edit'])}"
              + f"   {c(cII['n_in_place'])}/{c(cII['n'])}, {c(cII['n_transferred'])}/{c(cII['n_T_stable'])}, {c(cII['n_overshoot'])}")
    used = set(exp_yb) | set(held_iii) | set(yb_ii)
    bad = [(r["variant"], r["seed"], sorted(set(r["yb_structures_without_record"]) & used)) for r in runs
           if set(r.get("yb_structures_without_record") or []) & used]
    print("runs in which a compound of the three classes has no record of its own:", len(bad))
    for b in bad:
        print("  ", b[0], b[1], b[2])


if __name__ == "__main__":
    main()
