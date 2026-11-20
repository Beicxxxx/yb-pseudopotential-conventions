"""Edit-stage blocks A to F: the three read-outs per finished (variant, seed), from the relaxations and single points
that the runs wrote below results/edits/<variant>/s<seed>/ (dose-response: .../dose_E_emb/s<seed>/<name>/).

Uses whatever is on disk and writes one JSON: {"runs": one entry per run, "by_variant": mean and range over runs}.
Intervals: efficacy by the paired family bootstrap of scripts/edits_initial_analyse.py; r_III and r_II from a bootstrap
of the class mean over compounds with S resampled independently over its three S_exp members; rise from a paired
bootstrap over frames. 10,000 resamples each.
r_III and r_II are descriptive class means of s/S: opposite shifts of single compounds cancel in them, so they
do not show that a class stays in place or moves as a whole. The read-out per compound is
scripts/edits/compound_readout.py.
Definitions are those of scripts/edits_initial_analyse.py (imported, not copied):
  rho    efficacy: 1 - mean Delta(Yb)[edit vs M_OMAT] / mean Delta(Yb)[parent vs M_OMAT] over the S_exp families
  S, r_III, r_II  step 4: relative Yb shift on S_exp, and the ratios on held-out Yb(III) and on Yb(II) compounds
  rise   non-Yb force RMSE on S_edit_test and S_val minus the parent's (meV/A)
A structure without Yb that the variant did not relax (scope of the relaxation job) takes the parent's record.
A structure with Yb never does: one without a record of its own is listed in `yb_structures_without_record`.
(For a control that edits another element, EDITED_ELEMENT, that element takes the place of Yb in this rule: the
model is identical to its parent on every structure without the edited element.)
Parent: M_OMAT for the reverse edits R_*, M_MPA for *_mpa, M_MP otherwise. For R_* the efficacy is reported as
`injected` = mean Delta(Yb)[edit vs M_OMAT] / mean Delta(Yb)[M_MP vs M_OMAT]; step 4 is not computed for them.

Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/analyse_variants.py [--out results/edits/analysis.json]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_analyse as t10  # noqa: E402
import edits_initial_analyse as t12  # noqa: E402
from fingerprint_inputs import pair_distances  # noqa: E402

R28 = ROOT / "results" / "edits"
SP12 = ROOT / "results" / "edits_initial" / "sp"
MP, OM, MPA = "mace_mp", "mace_omat", "mace_mpa"
NQ_MP, NQ_OM = "nequix_mp", "nequix_omat"


EDITED_ELEMENT = {"ctrl_Tm_emb": "Tm"}      # every other variant edits Yb


def has_element(formula, el):
    import re
    return el in re.findall(r"[A-Z][a-z]?", formula)


def shortest_d(atoms, sh):
    """Mean of the n shortest centre-X distances per centre atom of the shell record, n = its number of tracked
    pairs (the experimental first shell). Equal to the tracked-pair mean unless the shell reorganised."""
    import collections
    from ase.neighborlist import neighbor_list
    sym = np.array(atoms.get_chemical_symbols())
    cn = collections.Counter(p[0] for p in sh["pairs"])
    i, j, d = neighbor_list("ijd", atoms, 6.0)
    isx = np.isin(sym[j], sh["x"])
    vals = []
    for c, n in cn.items():
        dd = np.sort(d[(i == c) & isx])
        if len(dd) < n:
            return None
        vals.extend(dd[:n])
    return float(np.mean(vals))


def parent_of(variant):
    if variant.startswith("N_"):
        return NQ_MP
    if variant.startswith("R_"):
        return OM
    if variant.endswith("_mpa") or "_mpa_" in variant:      # E_emb_mpa, E_emb_mpa_ext
        return MPA
    return MP


def runs():
    """(variant, seed, name, folder) for every folder that holds a relaxation log."""
    out = []
    for log in (sorted(R28.glob("*/s*/relax/mace_*.jsonl")) + sorted(R28.glob("*/s*/*/relax/mace_*.jsonl"))
                + sorted(R28.glob("*/s*/relax/nequix_*.jsonl"))):
        base = log.parent.parent
        rel = base.relative_to(R28).parts
        if rel[0] in ("eval", "smoke", "confirm", "transplant"):   # block G and the later sets have their own read-outs
            continue
        out.append((rel[0], rel[1], log.stem, base))
    # the three initial-edit runs of E_emb and E_elem (seed 20261106 frozen, 20261110, 20261111), read-only, same layout
    # (relax/mace_<variant>.jsonl, sp/<variant>/), so that every read-out covers the five runs of these two edits
    r12 = ROOT / "results" / "edits_initial"
    for seed, base in (("s20261106", r12), ("s20261110", r12 / "seeds" / "s20261110"),
                       ("s20261111", r12 / "seeds" / "s20261111")):
        for variant in ("E_emb", "E_elem"):
            if (base / "relax" / f"mace_{variant}.jsonl").exists():
                out.append((variant, seed, f"mace_{variant}", base))
    return out


def load_run(base, name, shells, res, parent, variant=None):
    from ase.io import read
    m = name
    out = {}
    for line in (base / "relax" / f"{m}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = r["key"]
        p = base / "relax" / m / f"{k}.extxyz"
        if k not in shells or not p.exists():
            continue
        a = read(p)
        sh = shells[k]
        d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                              np.asarray(sh["ref_vectors"]))
        r["d"] = float(d.mean())
        r["d_short"] = shortest_d(a, sh)
        r["vol_per_atom"] = a.get_volume() / len(a)
        out[k] = r
    n_own = len(out)
    missing_yb = []
    for k, r in res[parent].items():
        if k in out:
            continue
        if k in shells and has_element(shells[k]["formula"], EDITED_ELEMENT.get(variant, "Yb")):
            missing_yb.append(k)          # never filled from the parent: that would read as "did not move"
            continue
        out[k] = {**r, "model": m, "from_parent": True}
    return out, n_own, sorted(missing_yb)


def mean_delta(shells, res, a, counts, ref=OM):
    h = t10.hypothesis1(shells, res, a, ref, counts)
    if "mean_Delta_Yb" not in h:
        return None, None
    return h, t12.family_delta_yb(h)


def efficacy(shells, res, m, parent, counts):
    pr = t12.paired(res, m, parent)
    ref = NQ_OM if parent == NQ_MP else OM
    he, de = mean_delta(shells, pr, m, counts, ref)
    hp, dp = mean_delta(shells, pr, MP if parent == OM else parent, counts, ref)
    if he is None or hp is None:
        return {"status": "not computable", "edit": (he or {}).get("verdict") if he else "no mean", "ref": "ok" if hp else "no mean"}
    fams = sorted(set(de) & set(dp))
    me, mp = float(np.mean([de[f] for f in fams])), float(np.mean([dp[f] for f in fams]))
    key = "injected" if parent == OM else "rho"
    val = me / mp if parent == OM else 1 - me / mp
    out = {key: val, "mean_Delta_Yb_edit_A": me, "mean_Delta_Yb_ref_A": mp, "families": fams,
           "per_family": {f: (de[f] / dp[f] if parent == OM else 1 - de[f] / dp[f]) for f in fams}}
    # Bootstrap over the clean members of each S_exp family: the draws and the recomputation of
    # scripts/edits_initial_analyse.py (same seed, 10,000 resamples), so that every variant is paired.
    dl = t12.draws(shells)
    be, bp = t12.boot_mean_delta(he, dl, fams), t12.boot_mean_delta(hp, dl, fams)
    boot = t12.boot_rho(be, bp, fams)          # 1 - mean edit / mean reference
    if parent == OM:
        boot = 1 - boot
    good = np.isfinite(boot)
    # In about two thirds of the draws a family drops (Lu is the only clean neighbour above Yb), so this interval
    # mostly shows the spread between the families. `ci95_all_families` uses the draws that keep every family.
    out["ci95"] = [float(np.percentile(boot[good], 2.5)), float(np.percentile(boot[good], 97.5))] if good.any() else None
    full = np.array([all(e[f] is not None and p_[f] is not None for f in fams) for e, p_ in zip(be, bp)]) & good
    out["ci95_all_families"] = ([float(np.percentile(boot[full], 2.5)), float(np.percentile(boot[full], 97.5))]
                                if full.any() else None)
    out["boot_fraction_all_families"] = float(full.mean())
    out["per_family_range"] = [min(out["per_family"].values()), max(out["per_family"].values())]
    out["boot_discarded_fraction"] = float(1 - good.mean())
    return out


def step4_parent(shells, res, m, parent):
    """Step 4 of scripts/edits_initial_analyse.py with `parent` in the place of M_MP. The function there names M_MP;
    for another parent it gets a view of the records in which the M_MP entry is the parent's."""
    view = res if parent == MP else {**res, MP: res[parent]}
    s4 = t12.step4(shells, view, m)
    out = {k: s4.get(k) for k in ("S", "r_III", "r_II", "guard_passes", "guard_mean_abs_shift_A")}
    for name in ("III", "II"):
        h = s4.get(f"held_{name}") or {}
        out[f"n_{name}"], out[f"mean_s_{name}"], out[f"mean_s_{name}_ci95"] = h.get("n"), h.get("mean_s"), h.get("mean_s_ci95")
        out[f"n_total_{name}"] = h.get("n_total")
        out[f"per_compound_{name}"] = h.get("per_compound")
        v = np.array(list((h.get("per_compound") or {}).values()), float)
        se = np.array([x for x in (s4.get("s_exp") or {}).values() if x is not None], float)
        if len(v) and len(se) and s4.get("guard_passes"):
            # ratio of two resampled means: the class compounds and the S_exp Yb members, independently
            rng = np.random.default_rng(t12.SEED)
            num = v[rng.integers(0, len(v), size=(t12.N_BOOT, len(v)))].mean(axis=1)
            den = se[rng.integers(0, len(se), size=(t12.N_BOOT, len(se)))].mean(axis=1)
            r = num / den
            out[f"r_{name}_ci95"] = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
        else:
            out[f"r_{name}_ci95"] = None
    out["s_exp"] = s4.get("s_exp")
    se_all = [x for x in (s4.get("s_exp") or {}).values() if x is not None]
    # the guard of edits_initial_analyse.step4 is |mean of the signed shifts|; these two show whether signs cancel in it
    out["s_exp_same_sign"] = bool(se_all) and (all(x > 0 for x in se_all) or all(x < 0 for x in se_all))
    out["s_exp_mean_abs"] = float(np.mean(np.abs(se_all))) if se_all else None
    if s4.get("S") is not None and abs(s4["S"]) < 1e-9:
        out["note"] = "no Yb structure moved: an efficacy other than 0 comes from the interpolation neighbours"
    return out


def load_extra_parent(folder, name, shells):
    """Relaxation records of a parent model made for this read-out (same format as a variant's relax folder)."""
    from ase.io import read
    out = {}
    log = folder / f"{name}.jsonl"
    if not log.exists():
        return out
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = r["key"]
        xyz = folder / name / f"{k}.extxyz"
        if k not in shells or not xyz.exists():
            continue
        a = read(xyz)
        sh = shells[k]
        d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                              np.asarray(sh["ref_vectors"]))
        out[k] = {**r, "d": float(d.mean()), "d_short": shortest_d(a, sh), "vol_per_atom": a.get_volume() / len(a)}
    return out


def yb_free_rise(base, name, parent):
    """Collateral on frames without Yb (S_probe; only the variants whose single points include it):
    force RMSE over all atoms of the Yb-free frames minus the parent's, with a paired frame bootstrap."""
    ref_dir = SP12 / parent
    lab_p = base / "sp" / "labels" / "S_probe.npz"
    pred_p, ref_p = base / "sp" / name.split("_", 1)[1] / "S_probe.npz", ref_dir / "S_probe.npz"
    if not lab_p.exists():
        lab_p = SP12 / "labels" / "S_probe.npz"
    if not (lab_p.exists() and pred_p.exists() and ref_p.exists()):
        return None
    lab, pred, ref = (dict(np.load(q, allow_pickle=False)) for q in (lab_p, pred_p, ref_p))
    if not (np.array_equal(pred["ids"], lab["ids"]) and np.array_equal(ref["ids"], lab["ids"])
            and np.array_equal(pred["Z"], lab["Z"]) and np.array_equal(ref["Z"], lab["Z"])):
        return {"status": "frames or atoms differ from the reference single points"}
    free = ~t12.frame_has_yb(lab)
    atoms = free[np.repeat(np.arange(len(lab["offsets"]) - 1), np.diff(lab["offsets"]))]
    e, b = t12.force_rmse(pred, lab, atoms)[0], t12.force_rmse(ref, lab, atoms)[0]
    return {"n_frames": int(free.sum()), "F_rmse_meV_A": e, "parent_meV_A": b, "rise_meV_A": e - b,
            "rise_ci95": boot_rise(pred, ref, lab, atoms)}


def frame_sq(pred, lab, mask):
    """Per frame: sum of squared force-component errors over the masked atoms, and the number of components."""
    d2 = ((pred["forces"] - lab["forces"]) ** 2).sum(axis=1) * mask
    off = lab["offsets"][:-1]
    return np.add.reduceat(d2, off), 3 * np.add.reduceat(mask.astype(float), off)


def boot_rise(pred, ref, lab, mask, n_boot=t12.N_BOOT, seed=t12.SEED):
    """95 % interval of RMSE[pred] - RMSE[ref] (meV/A) from a paired bootstrap over frames."""
    (se, n), (sr, _) = frame_sq(pred, lab, mask), frame_sq(ref, lab, mask)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    nn = n[idx].sum(axis=1)
    v = (np.sqrt(se[idx].sum(axis=1) / nn) - np.sqrt(sr[idx].sum(axis=1) / nn)) * 1000
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def rise(base, name, parent):
    """Force RMSE on the non-Yb atoms of S_edit_test and S_val minus the parent's (the quantity of
    edits_initial_analyse.collateral). Every frame of both sets contains Yb and the labels are OMat24 DFT: this is the
    fit to the OMat24 forces on the neighbours of Yb, not damage outside the edit target. For that see
    yb_free_rise. For the reverse edits (labels of the convention they leave) it is not a damage measure."""
    out = {}
    ref_dir = SP12 / ("E_E0" if parent == MP and (SP12 / "E_E0").exists() else parent)
    if parent == NQ_MP:   # energy-aligned Nequix parent, single points of forces_model.py on the laptop
        ref_dir = R28 / "prep" / "edit_nequix" / "parent_sp" / "sp" / "nequix_mp_E0"
    if parent == MPA:     # energy-aligned MACE-MPA-0 parent (E_E0 start checkpoint), single points on the laptop
        ref_dir = R28 / "prep" / "edit_mpa" / "parent_sp" / "sp" / "mace_mpa_E0"
    for s in ("S_edit_test", "S_val"):
        lab_p, pred_p, ref_p = base / "sp" / "labels" / f"{s}.npz", base / "sp" / name.split("_", 1)[1] / f"{s}.npz", ref_dir / f"{s}.npz"
        if not (lab_p.exists() and pred_p.exists() and ref_p.exists()):
            continue
        lab, pred, ref = (dict(np.load(p, allow_pickle=False)) for p in (lab_p, pred_p, ref_p))
        if not (np.array_equal(pred["ids"], lab["ids"]) and np.array_equal(ref["ids"], lab["ids"])
                and np.array_equal(pred["Z"], lab["Z"]) and np.array_equal(ref["Z"], lab["Z"])):
            out[s] = {"status": "frames or atoms differ from the reference single points"}
            continue
        non_yb = lab["Z"] != 70
        e, b = t12.force_rmse(pred, lab, non_yb)[0], t12.force_rmse(ref, lab, non_yb)[0]
        out[s] = {"F_rmse_nonYb_meV_A": e, "parent_meV_A": b, "rise_nonYb_meV_A": e - b,
                  "rise_nonYb_ci95": boot_rise(pred, ref, lab, non_yb),
                  "F_rmse_Yb_meV_A": t12.force_rmse(pred, lab, ~non_yb)[0],
                  "parent_Yb_meV_A": t12.force_rmse(ref, lab, ~non_yb)[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R28 / "analysis.json"))
    args = ap.parse_args()
    shells, res = t10.load()
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]
    extra = load_extra_parent(R28 / "prep" / "edit_nequix" / "parent_relax", "nequix_mp_E0", shells)
    if NQ_MP in res and extra:
        both = [k for k in extra if k in res[NQ_MP] and res[NQ_MP][k].get("converged") and extra[k].get("converged")]
        nq_check = {"n_in_both": len(both),
                    "max_abs_d_difference_A": max((abs(extra[k]["d"] - res[NQ_MP][k]["d"]) for k in both), default=None)}
        res[NQ_MP] = {**extra, **res[NQ_MP]}      # the fingerprint-stage record is kept where both exist
    else:
        nq_check = None
    rows = []
    for variant, seed, name, base in runs():
        parent = parent_of(variant)
        if parent not in res:
            rows.append({"variant": variant, "seed": seed, "name": name, "status": f"no parent records ({parent})"})
            continue
        m = name
        res[m], n_own, missing_yb = load_run(base, name, shells, res, parent, variant)
        own = [r for r in res[m].values() if not r.get("from_parent")]
        row = {"variant": variant, "seed": seed, "name": name, "parent": parent, "n_relaxed": n_own,
               "yb_structures_without_record": missing_yb,
               "n_not_converged": sum(1 for r in own if not r.get("converged")),
               "efficacy": efficacy(shells, res, m, parent, counts)}
        if parent != OM:
            row["step4"] = step4_parent(shells, res, m, parent)
        row["collateral"] = rise(base, name, parent)
        row["yb_free"] = yb_free_rise(base, name, parent)
        rows.append(row)
        del res[m]
    summary = {}
    for r in rows:
        if "efficacy" not in r or not r["seed"][1:].isdigit():   # s<seed>_hw2: the same seed on a second host
            continue
        short = r["name"].split("_", 1)[1]
        g = summary.setdefault(r["variant"] if short == r["variant"] else f"{r['variant']}/{short}", {})
        e, s4, c = r["efficacy"], r.get("step4") or {}, r["collateral"]
        for key, val in (("efficacy", e.get("rho", e.get("injected"))), ("r_III", s4.get("r_III")),
                         ("r_II", s4.get("r_II")), ("n_III", s4.get("n_III")), ("n_II", s4.get("n_II")),
                         ("yb_free_rise", (r.get("yb_free") or {}).get("rise_meV_A")),
                         ("rise_test", (c.get("S_edit_test") or {}).get("rise_nonYb_meV_A")),
                         ("rise_val", (c.get("S_val") or {}).get("rise_nonYb_meV_A"))):
            if val is not None:
                g.setdefault(key, []).append(float(val))
    summary = {v: {k: {"n_runs": len(x), "mean": float(np.mean(x)), "min": min(x), "max": max(x)} for k, x in g.items()}
               for v, g in summary.items()}
    pathlib.Path(args.out).write_text(json.dumps(t12.no_nan({"runs": rows, "by_variant": summary, "nequix_parent_check": nq_check}), indent=1,
                                                 default=float), encoding="utf-8")

    def f(x, n=3):
        return "   -  " if x is None else f"{x:6.{n}f}"

    def ci(x, n=3):
        return "-" if not x else f"[{x[0]:.{n}f},{x[1]:.{n}f}]"
    print(f"{'variant':22s} {'seed/name':22s} {'n':>3s} {'nc':>3s} {'rho/inj':>7s} {'fam range':>15s} {'ci all fam':>15s} {'S%':>6s} "
          f"{'r_III':>6s} {'ci95':>13s} {'nIII':>4s} {'r_II':>6s} {'ci95':>13s} {'nII':>3s} {'dF_edit':>8s} {'YbFree':>7s} {'dF_val':>8s}")
    # dF_edit, dF_val: change of the force RMSE on the non-Yb atoms of S_edit_test and S_val against the parent,
    # meV/A. Every frame of both sets contains Yb, so neither is a measure on Yb-free structures; YbFree is S_probe.
    for r in rows:
        if "efficacy" not in r:
            print(f"{r['variant']:22s} {r['seed']:22s} {r['status']}")
            continue
        e, s4, c = r["efficacy"], r.get("step4") or {}, r["collateral"]
        eff = e.get("rho", e.get("injected"))
        S = s4.get("S")
        short = r["name"].split("_", 1)[1]
        tag = r["seed"] if short == r["variant"] else f"{r['seed']}/{short}"
        print(f"{r['variant']:22s} {tag:22s} {r['n_relaxed']:3d} {r['n_not_converged']:3d} {f(eff)} {ci(e.get('per_family_range')):>15s} "
              f"{ci(e.get('ci95_all_families')):>15s} {f(None if S is None else 100 * S)} "
              f"{f(s4.get('r_III'))} {ci(s4.get('r_III_ci95'), 2):>13s} {str(s4.get('n_III') or '-'):>4s} "
              f"{f(s4.get('r_II'))} {ci(s4.get('r_II_ci95'), 2):>13s} {str(s4.get('n_II') or '-'):>3s} "
              f"{f((c.get('S_edit_test') or {}).get('rise_nonYb_meV_A'), 1):>8s} "
              f"{f((r.get('yb_free') or {}).get('rise_meV_A'), 1):>7s} "
              f"{f((c.get('S_val') or {}).get('rise_nonYb_meV_A'), 1):>8s}")


if __name__ == "__main__":
    main()
