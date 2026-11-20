"""Geometry metrics and the decision rules fixed before the runs.

Run in the MACE env after fingerprint_relax.py:
  envs/mace/.venv/Scripts/python.exe -I scripts/fingerprint_analyse.py

Reads results/fingerprint/inputs/{shells,anchors}.json and results/fingerprint/relax/<model>.{jsonl,/}.
Writes results/fingerprint/metrics.csv (one row per structure and model), results/fingerprint/analysis.json
(every rule input and outcome) and prints a summary. No threshold here is chosen after seeing data:
all were fixed before the runs (SESOI 0.02 A, p <= 0.02, 80 %, factor 2).
"""
import csv
import itertools
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fingerprint_inputs import pair_distances  # noqa: E402

INP = ROOT / "results" / "fingerprint" / "inputs"
REL = ROOT / "results" / "fingerprint" / "relax"
OUT = ROOT / "results" / "fingerprint"

SESOI = 0.02          # A, section 3
P_MAX = 0.02          # rank test, section 4
FRAC = 0.80           # HYPOTHESIS-7
Z = {"La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65,
     "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71}
CLEAN = {"La", "Pr", "Nd", "Pm", "Sm", "Tb", "Dy", "Ho", "Er", "Tm", "Lu"}
FAMILIES = ["Ln2O3_C-type", "LnPO4_xenotime", "LnVO4_zircon"]
# (MPtrj-only model, OMat24-only model) per pair; MACE is the primary pair.
PAIRS = {"MACE": ("mace_mp", "mace_omat"), "eqV2-S": ("eqv2_mp", "eqv2_omat"),
         "Nequix": ("nequix_mp", "nequix_omat"), "SevenNet": ("sevennet_l3i5", "sevennet_omat")}
MODELS = ["mace_mp", "mace_mpa", "mace_omat", "eqv2_mp", "eqv2_omat", "nequix_mp", "nequix_omat",
          "sevennet_l3i5", "sevennet_omat"]


def load():
    from ase.io import read
    shells = json.loads((INP / "shells.json").read_text(encoding="utf-8"))
    res = {}  # model -> key -> record with d, vol_per_atom
    for m in MODELS:
        log = REL / f"{m}.jsonl"
        if not log.exists():
            continue
        res[m] = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = r["key"]
            sh = shells[k]
            a = read(REL / m / f"{k}.extxyz")
            d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                                  np.asarray(sh["ref_vectors"]))
            r["d"] = float(d.mean())
            r["vol_per_atom"] = a.get_volume() / len(a)
            res[m][k] = r
    return shells, res


def exp_family_index(shells):
    """family -> Ln -> COD key, from the S_exp labels 'family:Ln'."""
    fam = {f: {} for f in FAMILIES}
    for k, s in shells.items():
        for lab in s["labels"]:
            set_name, label = lab.split("|", 1)
            if set_name == "S_exp":
                f, ln = label.split(":")
                fam[f][ln] = k
    return fam


def ok(res, m, k):
    r = res.get(m, {}).get(k)
    return r is not None and r["converged"] and r["error"] is None and math.isfinite(r["d"])


def missing(res, models, keys):
    """Keys with no run record for some model. A missing run is not a failed run: rules that need it
    report 'incomplete' instead of dropping the structure."""
    return sorted({f"{m}:{k}" for m in models for k in keys if k not in res.get(m, {})})


def excess(delta, ln):
    """Delta(Ln) = delta(Ln) - linear interpolation in Z between the nearest clean lanthanides present
    on each side (never Yb, never Ln itself). Returns (value, left, right) or (None, left, right)."""
    left = [l for l in delta if l in CLEAN and l != ln and Z[l] < Z[ln]]
    right = [l for l in delta if l in CLEAN and l != ln and Z[l] > Z[ln]]
    lo = max(left, key=Z.get) if left else None
    hi = min(right, key=Z.get) if right else None
    if lo is None or hi is None:
        return None, lo, hi
    t = (Z[ln] - Z[lo]) / (Z[hi] - Z[lo])
    return delta[ln] - (delta[lo] + t * (delta[hi] - delta[lo])), lo, hi


def rank_p(ranks, sizes):
    """Exact P(prod r_f <= T_obs) under exchangeable ranks (uniform, independent across families)."""
    t_obs = math.prod(ranks)
    total = math.prod(sizes)
    hits = sum(1 for combo in itertools.product(*[range(1, n + 1) for n in sizes]) if math.prod(combo) <= t_obs)
    return t_obs, hits, total, hits / total


def hypothesis1(shells, res, a, b, counts):
    fam = exp_family_index(shells)
    out = {"families": {}, "dropped_families": [], "excluded": []}
    miss = missing(res, (a, b), [k for f in FAMILIES for k in fam[f].values()])
    if miss:
        return {**out, "missing": miss, "verdict": "incomplete (runs missing)"}
    for f in FAMILIES:
        members = fam[f]
        bad = [ln for ln, k in members.items() if not (ok(res, a, k) and ok(res, b, k))]
        if any(ln in bad for ln in ("Yb", "Tm", "Lu")):
            out["dropped_families"].append({"family": f, "not_converged": bad})
            continue
        for ln in bad:
            out["excluded"].append({"family": f, "ln": ln})
        delta = {ln: res[a][k]["d"] - res[b][k]["d"] for ln, k in members.items() if ln not in bad}
        exc = {}
        for ln in delta:
            v, lo, hi = excess(delta, ln)
            exc[ln] = {"delta": delta[ln], "Delta": v, "left": lo, "right": hi}
        # Secondary metric (section 3), reported only: cell volume difference in % of the experimental
        # volume, with the same interpolation (SESOI 2.7 %).
        dvol = {ln: 100 * (res[a][k]["vol_per_atom"] - res[b][k]["vol_per_atom"]) / shells[k]["vol_per_atom_exp"]
                for ln, k in members.items() if ln not in bad}
        for ln in dvol:
            exc[ln]["delta_vol_pct"] = dvol[ln]
            exc[ln]["Delta_vol_pct"] = excess(dvol, ln)[0]
        ranked = ["Yb"] + [ln for ln in delta if ln in CLEAN and exc[ln]["Delta"] is not None]
        if exc["Yb"]["Delta"] is None:
            out["dropped_families"].append({"family": f, "reason": "Delta(Yb) not computable"})
            continue
        dyb = exc["Yb"]["Delta"]
        # Ties take the worst rank for Yb (conservative).
        r = 1 + sum(1 for ln in ranked if ln != "Yb" and exc[ln]["Delta"] >= dyb)
        ties = sum(1 for ln in ranked if ln != "Yb" and exc[ln]["Delta"] == dyb)
        out["families"][f] = {"members": exc, "ranked_set": ranked, "size": len(ranked), "rank_Yb": r,
                              "ties_with_Yb": ties}
    fams = out["families"]
    if not fams:
        out["verdict"] = "inconclusive (every family dropped)"
        return out
    mean_yb = float(np.mean([v["members"]["Yb"]["Delta"] for v in fams.values()]))
    t_obs, hits, total, p = rank_p([v["rank_Yb"] for v in fams.values()], [v["size"] for v in fams.values()])
    # Condition 3 over every kept family whose S_exp series contains Gd. A Gd that failed or has no
    # computable Delta makes condition 3 not evaluable (None), never a narrower test.
    gd_fams = [f for f in fams if "Gd" in fam[f]]
    cond3_detail, not_evaluable = {}, []
    for f in gd_fams:
        g = fams[f]["members"].get("Gd", {}).get("Delta")
        if g is None:
            not_evaluable.append(f)
            continue
        dyb = fams[f]["members"]["Yb"]["Delta"]
        cond3_detail[f] = {"Delta_Gd": g, "Delta_Yb": dyb, "holds": g < dyb - SESOI}
    cond1 = mean_yb >= SESOI
    cond2 = p <= P_MAX
    if not gd_fams or not_evaluable:
        cond3 = None
    else:
        cond3 = all(v["holds"] for v in cond3_detail.values())
    out["mean_Delta_vol_pct_Yb"] = float(np.mean([v["members"]["Yb"]["Delta_vol_pct"] for v in fams.values()]))
    out.update({"mean_Delta_Yb": mean_yb, "T": t_obs, "p_hits": hits, "p_total": total, "p": p,
                "cond1": cond1, "cond2": cond2, "cond3": cond3, "cond3_detail": cond3_detail,
                "cond3_not_evaluable_families": not_evaluable,
                "Delta_Ce_Eu": {f: {ln: v["members"][ln]["Delta"] for ln in ("Ce", "Eu") if ln in v["members"]}
                                for f, v in fams.items()}})
    if not cond1:
        out["verdict"] = "refuted"
    elif cond1 and cond2 and cond3 is True:
        out["verdict"] = "supported"
    elif cond1 and cond2 and cond3 is False:
        out["verdict"] = "inconclusive (a Yb anomaly without attribution to the PAW change)"
    elif cond1 and cond2:
        out["verdict"] = "inconclusive (condition 3 not evaluable)"
    else:
        out["verdict"] = "inconclusive"
    # Secondary (reported, not a rule): Delta after regression on log(MPtrj frames containing Ln),
    # fitted on the clean members of the ranked sets pooled over families.
    xs, ys = [], []
    for v in fams.values():
        for ln in v["ranked_set"]:
            if ln != "Yb":
                xs.append(math.log(counts[ln]))
                ys.append(v["members"][ln]["Delta"])
    if len(xs) >= 3:
        slope, icpt = np.polyfit(xs, ys, 1)
        resid = {}
        for f, v in fams.items():
            rr = {ln: v["members"][ln]["Delta"] - (icpt + slope * math.log(counts[ln])) for ln in v["ranked_set"]}
            resid[f] = {"resid": rr, "rank_Yb": 1 + sum(1 for ln, x in rr.items() if ln != "Yb" and x > rr["Yb"])}
        out["count_regression"] = {"slope": float(slope), "intercept": float(icpt), "families": resid}
    return out


def pair_errors(shells, res, models):
    rows = {}
    for k, s in shells.items():
        for lab in s["labels"]:
            set_name, label = lab.split("|", 1)
            if set_name == "S_pair":
                anion, val = label.split(":")
                rows[label] = {"key": k, "anion": anion, "valence": "II" if "(II)" in val else "III",
                               "d_exp": s["d_exp"]}
    for r in rows.values():
        for m in models:
            r[f"d_{m}"] = res[m][r["key"]]["d"] if ok(res, m, r["key"]) else None
            r[f"a_{m}"] = abs(r[f"d_{m}"] - r["d_exp"]) if r[f"d_{m}"] is not None else None
    return rows


def hypothesis6(shells, res, a, b):
    rows = pair_errors(shells, res, [a, b])
    miss = missing(res, (a, b), [r["key"] for r in rows.values()])
    failed = [lab for lab, r in rows.items() if r[f"a_{a}"] is None or r[f"a_{b}"] is None]
    out = {"rows": rows, "missing": miss, "not_converged": failed}
    if miss:
        out["verdict"] = "incomplete (runs missing)"
        return out
    if failed:
        out["verdict"] = "inconclusive (non-converged S_pair member)"
        return out
    iii = [r for r in rows.values() if r["valence"] == "III"]
    ii = [r for r in rows.values() if r["valence"] == "II"]
    all_iii = all(r[f"a_{b}"] < r[f"a_{a}"] for r in iii)
    all_ii = all(r[f"a_{a}"] < r[f"a_{b}"] for r in ii)
    m_iii = float(np.mean([r[f"a_{a}"] - r[f"a_{b}"] for r in iii]))
    m_ii = float(np.mean([r[f"a_{b}"] - r[f"a_{a}"] for r in ii]))
    same = 0
    for anion in ("O", "S", "Se"):
        r2 = rows[f"{anion}:Yb(II)"]
        r3 = rows[f"{anion}:Yb(III)"]
        w2 = a if r2[f"a_{a}"] < r2[f"a_{b}"] else b
        w3 = a if r3[f"a_{a}"] < r3[f"a_{b}"] else b
        same += w2 == w3
    out.update({"all_III_OMAT_closer": all_iii, "all_II_MP_closer": all_ii, "margin_III": m_iii,
                "margin_II": m_ii, "pairs_same_model_closer": same,
                "null_independent": 1 / 64, "null_shared_offset": 0.25})
    if all_iii and all_ii and m_iii >= SESOI and m_ii >= SESOI:
        out["verdict"] = "supported"
    elif same >= 2:
        out["verdict"] = "refuted"
    else:
        out["verdict"] = "inconclusive"
    return out


def hypothesis7(shells, res, anchors, exclude=()):
    """exclude: keys left out for a sensitivity row only (never for the primary verdict)."""
    mp, mpa, om = "mace_mp", "mace_mpa", "mace_omat"
    keys = [k for k, s in shells.items() if "S_valence" in s["sets"] and k not in exclude]
    miss = missing(res, (mp, mpa, om), keys)
    if miss:
        return {"missing": miss, "verdict": "incomplete (runs missing)"}
    comp = []
    for k, s in shells.items():
        if "S_valence" not in s["sets"] or k in exclude:
            continue
        c = {"key": k, "formula": s["formula"], "valence": s["valence"], "d_exp": s["d_exp"],
             "converged_all": all(ok(res, m, k) for m in (mp, mpa, om))}
        for m in (mp, mpa, om):
            c[f"d_{m}"] = res[m][k]["d"] if k in res.get(m, {}) else None
            c[f"a_{m}"] = abs(c[f"d_{m}"] - s["d_exp"]) if c[f"d_{m}"] is not None else None
        comp.append(c)
    used = [c for c in comp if c["converged_all"]]
    out = {"n_total": len(comp), "n_used": len(used),
           "not_converged": [c["key"] for c in comp if not c["converged_all"]], "compounds": comp}
    better, track = {}, {}
    for cls in ("II", "III"):
        cs = [c for c in used if c["valence"] == cls]
        n_mp = sum(c[f"a_{mp}"] < c[f"a_{om}"] for c in cs)
        n_om = sum(c[f"a_{om}"] < c[f"a_{mp}"] for c in cs)
        better[cls] = mp if n_mp > len(cs) / 2 else om if n_om > len(cs) / 2 else None
        track[cls] = float(np.mean([c[f"a_{mpa}"] <= min(c[f"a_{mp}"], c[f"a_{om}"]) + SESOI for c in cs])) if cs else None
        out[f"class_{cls}"] = {"n": len(cs), "n_MP_closer": int(n_mp), "n_OMAT_closer": int(n_om),
                               "better": better[cls], "frac_MPA_tracks_better": track[cls]}
    crossing = better["II"] is not None and better["III"] is not None and better["II"] != better["III"]
    near = {m: float(np.mean([abs(c[f"d_{mpa}"] - c[f"d_{m}"]) <= SESOI for c in used])) for m in (mp, om)}
    out.update({"crossing": crossing, "frac_MPA_within_0.02_of": near})
    supported = (crossing and track["II"] is not None and track["II"] >= FRAC
                 and track["III"] is not None and track["III"] >= FRAC)
    refuted_by = [m for m in (mp, om) if near[m] >= FRAC and crossing]
    if not crossing:
        out["verdict"] = "inconclusive (no crossing: identifiable only if a crossing exists)"
    elif supported and refuted_by:
        # Possible only when M_MP and M_OMAT lie within 0.02 A of each other on most compounds.
        out["verdict"] = "inconclusive (supported and refuted criteria both met)"
    elif supported:
        out["verdict"] = "supported"
    elif refuted_by:
        out["verdict"] = f"refuted (M_MPA follows {refuted_by[0]})"
    else:
        out["verdict"] = "inconclusive"
    # Inherit or learn: Alexandria plain-Yb anchors on S_valence compounds.
    alex = {a["cod_id"]: a.get("d_dft") for a in anchors if a["source"] == "Alexandria" and a.get("status") == "ok"}
    inh = [{"key": c["key"], "formula": c["formula"], "d_alex": alex[c["key"]], "d_mpa": c[f"d_{mpa}"],
            "within": abs(c[f"d_{mpa}"] - alex[c["key"]]) <= SESOI}
           for c in used if c["key"] in alex]
    out["inherit_or_learn"] = {"compounds": inh,
                               "frac_within": float(np.mean([x["within"] for x in inh])) if inh else None}
    if inh and out["verdict"] == "supported":
        out["inherit_or_learn"]["reading"] = ("inherited from the f-in-valence labels"
                                              if out["inherit_or_learn"]["frac_within"] >= FRAC
                                              else "beyond any single label source")
    return out


def replication(h1, h6):
    out = {}
    for name in ("eqV2-S", "Nequix", "SevenNet"):
        if name not in h1:
            out[name] = {"status": "not run"}
            continue
        r1, r6 = h1[name], h6[name]
        # Three-valued: a pair whose inputs are incomplete or not evaluable is
        # "inconclusive", never counted as "not replicated".
        if (r1["verdict"].startswith("incomplete") or r6["verdict"].startswith("incomplete")
                or "mean_Delta_Yb" not in r1 or r1.get("cond3") is None
                or r6["verdict"].startswith("inconclusive (non-converged")):
            rep = "inconclusive"
        else:
            rep = bool(r1["cond1"] and r1["cond3"] and r1["cond2"] and r6["verdict"] == "supported")
        ratio = (r1.get("mean_Delta_Yb") / h1["MACE"]["mean_Delta_Yb"]
                 if "mean_Delta_Yb" in r1 and h1["MACE"].get("mean_Delta_Yb") else None)
        out[name] = {"replicated": rep, "ratio_to_MACE": ratio,
                     "within_factor_2": ratio is not None and 0.5 <= ratio <= 2.0}
    pairs = [p for p in ("eqV2-S", "Nequix") if out[p].get("status") != "not run"]
    if any(out[p]["replicated"] == "inconclusive" for p in pairs):
        out["outcome"] = "incomplete (a replication pair is inconclusive)"
    elif len(pairs) == 2:
        n_rep = sum(out[p]["replicated"] is True for p in pairs)
        if n_rep == 2 and all(out[p]["within_factor_2"] for p in pairs):
            out["outcome"] = "a property of the labels"
        elif n_rep >= 1:
            out["outcome"] = "label-driven, architecture-modulated"
        else:
            out["outcome"] = "architecture-specific"
    else:
        out["outcome"] = "incomplete (a replication pair has not been run)"
    return out


def main():
    shells, res = load()
    anchors = json.loads((INP / "anchors.json").read_text(encoding="utf-8"))
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]

    with open(OUT / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "formula", "sets", "centre", "valence", "model", "converged", "steps", "fmax_final",
                    "error", "d_exp", "d_model", "d_minus_exp", "vol_per_atom_exp", "vol_per_atom_model", "vol_rel"])
        for m, rr in res.items():
            for k, r in sorted(rr.items()):
                s = shells[k]
                w.writerow([k, s["formula"], "+".join(s["sets"]), s["centre"], s["valence"] or "", m, r["converged"],
                            r["steps"], f"{r['fmax_final']:.5f}", r["error"] or "", f"{s['d_exp']:.5f}",
                            f"{r['d']:.5f}", f"{r['d'] - s['d_exp']:.5f}", f"{s['vol_per_atom_exp']:.5f}",
                            f"{r['vol_per_atom']:.5f}", f"{r['vol_per_atom'] / s['vol_per_atom_exp'] - 1:.5f}"])

    analysis = {"H1": {}, "H6": {}}
    for name, (a, b) in PAIRS.items():
        if a in res and b in res:
            analysis["H1"][name] = hypothesis1(shells, res, a, b, counts)
            analysis["H6"][name] = hypothesis6(shells, res, a, b)
    if "MACE" in analysis["H1"] and "mace_mpa" in res:
        analysis["H7"] = hypothesis7(shells, res, anchors)
        # Sensitivity only: without COD 2002883 (BaYb2(MoO4)4), whose CIF has an O-O contact of 0.675 A
        # and a Yb-O of 1.74 A (broken coordinates); the primary verdict keeps it (frozen set).
        analysis["H7_without_2002883"] = hypothesis7(shells, res, anchors, exclude=("2002883",))
        # Secondary: three-model ordering on Yb per family; exploratory M_MP - M_MPA on clean Ln.
        fam = exp_family_index(shells)
        mm = ("mace_mp", "mace_mpa", "mace_omat")
        analysis["ordering_Yb"] = {f: {m: (res[m][fam[f]["Yb"]]["d"] if ok(res, m, fam[f]["Yb"]) else None)
                                       for m in mm} for f in FAMILIES}
        for f, v in analysis["ordering_Yb"].items():
            v["MP>=MPA>=OMAT"] = (None if any(v[m] is None for m in mm)
                                  else v["mace_mp"] >= v["mace_mpa"] >= v["mace_omat"])
        analysis["delta_MP_MPA_clean"] = {f: {ln: res["mace_mp"][k]["d"] - res["mace_mpa"][k]["d"]
                                              for ln, k in fam[f].items() if ln in CLEAN
                                              and ok(res, "mace_mp", k) and ok(res, "mace_mpa", k)}
                                          for f in FAMILIES}
    analysis["replication"] = replication(analysis["H1"], analysis["H6"]) if "MACE" in analysis["H1"] else None
    analysis["anchors"] = anchors
    analysis["convergence"] = {m: {"n": len(rr), "not_converged": [k for k, r in rr.items() if not r["converged"]],
                                   "errors": {k: r["error"] for k, r in rr.items() if r["error"]}}
                               for m, rr in res.items()}
    (OUT / "analysis.json").write_text(json.dumps(analysis, indent=1, default=float), encoding="utf-8")

    for name, r in analysis["H1"].items():
        print(f"H1 [{name}] verdict={r['verdict']} meanDelta(Yb)={r.get('mean_Delta_Yb')} T={r.get('T')} "
              f"p={r.get('p')} c1={r.get('cond1')} c2={r.get('cond2')} c3={r.get('cond3')} "
              f"dropped={r['dropped_families']} excluded={r['excluded']}")
        for f, v in r["families"].items():
            print(f"   {f}: rank(Yb)={v['rank_Yb']}/{v['size']} Delta(Yb)={v['members']['Yb']['Delta']:.4f}")
    for name, r in analysis["H6"].items():
        print(f"H6 [{name}] verdict={r['verdict']} margins III={r.get('margin_III')} II={r.get('margin_II')}")
    if "H7" in analysis:
        for name in ("H7", "H7_without_2002883"):
            h7 = analysis[name]
            if "n_used" not in h7:
                print(f"{name} verdict={h7['verdict']} missing={len(h7.get('missing', []))}")
                continue
            print(f"{name} verdict={h7['verdict']} n_used={h7['n_used']}/{h7['n_total']} II={h7['class_II']} "
                  f"III={h7['class_III']} near={h7['frac_MPA_within_0.02_of']} "
                  f"inherit={h7['inherit_or_learn'].get('frac_within')}")
    print("replication", json.dumps(analysis["replication"]))
    print("convergence", {m: (v["n"], len(v["not_converged"])) for m, v in analysis["convergence"].items()})


if __name__ == "__main__":
    main()
