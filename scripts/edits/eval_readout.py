"""Edit-stage block G: read-outs of the evaluation runs (run on complete data only).

Usage:
  <env python> -I scripts/edits/eval_readout.py [--a mace_mp] [--b mace_omat] [--edits E_emb,E_elem]
      [--parent mace_mp] [--fingerprint] [--eos-curve relaxed] [--out results/edits/eval/readout.json]

Reads data/processed/edits/shells.json and, per model tag, every file <tag>.jsonl below
results/edits/eval/relax/ (any depth: one folder per run) with <tag>/<key>.extxyz beside it,
and every <tag>.jsonl below eos/, fc/ and energy/. Writes one JSON.
--fingerprint adds the three oxide series of S_exp (selection stage), read-only: shells from
results/fingerprint/inputs/shells.json, relaxations from results/fingerprint/relax/<tag> and, for an edit, from
results/edits_initial/relax/mace_<tag>; their property files are looked up below results/edits/eval/ like
the others. They enter as Yb(III) series named "S_exp:<family>".

Definitions (the same form for every property P; identical to the bond-length read-out of
scripts/fingerprint_analyse.py, whose function `excess` is imported):
  delta_P(Ln)  = P[model a](Ln member) - P[model b](Ln member)                 (a = M_MP, b = M_OMAT)
  Delta_P(Yb)  = delta_P(Yb) - linear interpolation in Z of delta_P between the nearest clean
                 lanthanides present on each side (Tm and Lu when both are in the series)
  mean over the series of one group = Yb valence class and tier ("III|strict", "III|minimal",
                 "II|strict", ...); classes and tiers are never pooled
  rho_P[edit]  = 1 - mean Delta_P(Yb)[edit vs b] / mean Delta_P(Yb)[a vs b]     (efficacy for P)
Properties P: d (mean first-shell centre-X distance, A), vol (relaxed volume per atom, % of the
experimental one), V0 (Birch-Murnaghan V0, % of the experimental volume per atom), B0 (GPa), lnB0,
k_on (on-site force constant of the centre atom, eV/A^2), lnk_on, nu_min (lowest non-translational
Gamma frequency of the relaxed cell, cm^-1).
Energy (no single-series excess, see scripts/edits/eval_energy.py): G_m(s) = excess of the energy
per centre atom at Yb in series s and model m. Series with the same two neighbours form a group;
Gamma_ab(s) = [G_a(s) - G_b(s)] - mean over the group. The spread of Gamma over the group (rms, eV
per Yb) is the structure-dependent part of the Yb energy difference between the two models;
rho_E[edit] = 1 - rms Gamma[edit vs b] / rms Gamma[a vs b].
Compounds (the Yb(II) list and the Yb members of the series): d_exp, d per model, d_a - d_b, and for
an edit the relative shift s(c) = (d_edit(c) - d_a(c)) / d_a(c) with its mean per valence class.

A structure enters only where the relaxation of every model in the comparison converged (fingerprint-stage
choice 10). A series whose Yb member or interpolation neighbour is missing or not converged is
reported as dropped. A masked edit relaxes only Yb structures: with --parent, a Yb-free structure
without a record of the edit takes the parent model's record (bit-identical model there).
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import P28, R28, ROOT, write_json  # noqa: E402
from fingerprint_analyse import CLEAN, excess  # noqa: E402
from fingerprint_inputs import pair_distances  # noqa: E402

PROPS = ["d", "vol", "V0", "B0", "lnB0", "k_on", "lnk_on", "nu_min"]


def jsonl(path):
    if not pathlib.Path(path).exists():
        return {}
    return {r["key"]: r for r in (json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
                                  if l.strip())}


def relax_sources(root, tag, fingerprint):
    """(log, folder of the relaxed structures) of every relaxation log of the tag."""
    out = [(p, p.parent / tag) for p in sorted((root / "relax").rglob(f"{tag}.jsonl"))]
    if fingerprint:
        for folder, name in ((ROOT / "results/fingerprint/relax", tag), (ROOT / "results/edits_initial/relax", f"mace_{tag}")):
            if (folder / f"{name}.jsonl").exists():
                out.append((folder / f"{name}.jsonl", folder / name))
    return out


def merged(root, sub, tag):
    recs = {}
    for p in sorted((root / sub).rglob(f"{tag}.jsonl")):
        for key, r in jsonl(p).items():
            recs.setdefault(key, r)
    return recs


def collect(tag, shells, root, curve, fingerprint=False):
    """key -> {property: value or None, 'ok': relaxation converged without error}."""
    from ase.io import read
    out = {}
    eos, fc, en = merged(root, "eos", tag), merged(root, "fc", tag), merged(root, "energy", tag)
    relax = {}
    for log, folder in relax_sources(root, tag, fingerprint):
        for key, r in jsonl(log).items():
            relax.setdefault(key, (r, folder))  # the first log that holds a key is used
    for key, (r, folder) in relax.items():
        if key not in shells:
            continue
        sh = shells[key]
        v = {p: None for p in PROPS}
        v["ok"] = bool(r["converged"]) and not r.get("error")
        path = folder / f"{key}.extxyz"
        if path.exists():
            a = read(path)
            d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                                  np.asarray(sh["ref_vectors"]))
            v["d"] = float(d.mean())
            v["vol"] = 100 * a.get_volume() / len(a) / sh["vol_per_atom_exp"]
        e = eos.get(key, {}).get(curve, {})
        if e.get("fit_ok") and e.get("V0_in_range"):
            v["V0"] = 100 * e["V0"] / sh["vol_per_atom_exp"]
            v["B0"] = e["B0_GPa"]
            v["lnB0"] = math.log(e["B0_GPa"]) if e["B0_GPa"] > 0 else None
        f = fc.get(key)
        if f:
            k = f["onsite"]["k_on_mean"]
            v["k_on"] = k
            v["lnk_on"] = math.log(k) if k > 0 else None
            v["nu_min"] = f["gamma"].get("nu_min")
            v["stable_at_gamma"] = f["gamma"].get("stable_at_gamma")
        v["e_centre"] = en[key]["energy_per_centre"] if key in en else None
        if v["e_centre"] is None and r.get("energy") is not None and math.isfinite(r["energy"]):
            v["e_centre"] = r["energy"] / sh["n_centre"]  # energy of the relaxation record (same structure)
        out[key] = v
    return out


def with_parent(vals, parent_vals, shells):
    """Masked edit: Yb-free structures without a record take the parent's record."""
    out = dict(vals)
    for key, v in parent_vals.items():
        if key not in out and shells[key]["centre"] != "Yb" and "Yb" not in shells[key]["formula"]:
            out[key] = v
    return out


def fingerprint_series(shells):
    """Add the S_exp members of the fingerprint stage to shells as series 'S_exp:<family>' (Yb(III), oxide)."""
    t10 = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))
    for key, s in t10.items():
        for lab in s["labels"]:
            set_name, label = lab.split("|", 1)
            if set_name == "S_exp" and key not in shells:
                family, ln = label.split(":")
                shells[key] = {**s, "family": f"S_exp:{family}", "ln": ln, "tier": "S_exp", "anion": "O",
                               "series_yb_valence": "III"}
                if ln == "Yb":
                    shells[key]["valence"] = "III"


def series_index(shells):
    """family -> {'class': Yb valence class of the series, 'members': {Ln: key}}."""
    fam = {}
    for key, s in shells.items():
        if "family" in s:
            f = fam.setdefault(s["family"], {"class": s["series_yb_valence"], "anion": s.get("anion"),
                                             "tier": s.get("tier"), "members": {}})
            f["members"][s["ln"]] = key
    return fam


def series_readout(fam, va, vb, prop):
    """Delta_P(Yb) per series for the model pair (a, b)."""
    out = {}
    for name, f in fam.items():
        delta, bad = {}, []
        for ln, key in f["members"].items():
            x, y = va.get(key), vb.get(key)
            if x is None or y is None or not x["ok"] or not y["ok"] or x[prop] is None or y[prop] is None:
                bad.append(ln)
            else:
                delta[ln] = x[prop] - y[prop]
        row = {"class": f["class"], "tier": f["tier"], "anion": f["anion"], "not_usable": bad}
        if "Yb" not in delta:
            row["dropped"] = "Yb member missing, not converged or without this property"
            out[name] = row
            continue
        val, lo, hi = excess(delta, "Yb")
        if val is None:
            row["dropped"] = f"no clean neighbour on one side (left {lo}, right {hi})"
            out[name] = row
            continue
        exc = {ln: excess(delta, ln)[0] for ln in delta}
        ranked = [ln for ln in delta if ln in CLEAN and exc[ln] is not None]
        row.update({"delta": delta, "Delta": exc, "Delta_Yb": val, "left": lo, "right": hi,
                    "neighbours_are_Tm_Lu": (lo, hi) == ("Tm", "Lu"),
                    "rank_Yb": 1 + sum(exc[ln] >= val for ln in ranked), "ranked_size": 1 + len(ranked)})
        out[name] = row
    return out


def group_of(row):
    """Read-out group of a series: Yb valence class and tier. The tiers "minimal" (Tm, Yb, Lu only) and
    "relaxed" (no Tm; the interpolation uses a more distant neighbour) are never pooled with the series
    that meet the S_exp rule ("strict", and S_exp itself)."""
    t = row.get("tier")
    return f"{row['class']}|{t if t in ('minimal', 'relaxed') else 'strict'}"


def class_means(table):
    out = {}
    for g in sorted({group_of(r) for r in table.values()}):
        vals = {n: r["Delta_Yb"] for n, r in table.items() if group_of(r) == g and "Delta_Yb" in r}
        out[g] = {"n_series": len(vals), "mean_Delta_Yb": float(np.mean(list(vals.values()))) if vals else None,
                  "series": vals}
    return out


def rho(t_edit, t_a):
    """Efficacy per group (valence class and tier) over the series computable for both comparisons."""
    out = {}
    for cls in sorted({group_of(r) for r in t_a.values()}):
        common = [n for n, r in t_a.items() if group_of(r) == cls and "Delta_Yb" in r and "Delta_Yb" in t_edit.get(n, {})]
        if not common:
            out[cls] = None
            continue
        me = float(np.mean([t_edit[n]["Delta_Yb"] for n in common]))
        ma = float(np.mean([t_a[n]["Delta_Yb"] for n in common]))
        out[cls] = {"series": common, "mean_Delta_Yb_edit": me, "mean_Delta_Yb_a": ma,
                    "rho": 1 - me / ma if ma != 0 else None,
                    "per_series": {n: 1 - t_edit[n]["Delta_Yb"] / t_a[n]["Delta_Yb"] for n in common
                                   if t_a[n]["Delta_Yb"] != 0}}
    return out


def energy_readout(fam, va, vb):
    """Gamma_ab(s): model difference of the Yb excess of the energy per centre atom, centred within the
    group of series that share the Yb valence class and the two interpolation neighbours."""
    g = {}
    for name, f in fam.items():
        ea, eb = {}, {}
        for ln, key in f["members"].items():
            x, y = va.get(key), vb.get(key)
            if x and y and x["ok"] and y["ok"] and x["e_centre"] is not None and y["e_centre"] is not None:
                ea[ln], eb[ln] = x["e_centre"], y["e_centre"]
        if "Yb" not in ea:
            continue
        ga, lo, hi = excess(ea, "Yb")
        gb = excess(eb, "Yb")[0]
        if ga is None:
            continue
        g[name] = {"class": f["class"], "left": lo, "right": hi, "G_a": ga, "G_b": gb, "G_a_minus_G_b": ga - gb}
    groups = {}
    for name, r in g.items():
        groups.setdefault(f"{r['class']}|{r['left']}-{r['right']}", []).append(name)
    out = {"series": g, "groups": {}}
    for gname, names in groups.items():
        if len(names) < 2:
            out["groups"][gname] = {"series": names, "note": "one series only: the constant cannot be removed"}
            continue
        mean = float(np.mean([g[n]["G_a_minus_G_b"] for n in names]))
        gam = {n: g[n]["G_a_minus_G_b"] - mean for n in names}
        out["groups"][gname] = {"series": names, "Gamma": gam,
                                "rms_Gamma": float(np.sqrt(np.mean(np.square(list(gam.values()))))),
                                "range_Gamma": float(max(gam.values()) - min(gam.values()))}
    return out


def compounds(shells, vals, a, b, edits):
    rows = []
    for key, s in shells.items():
        if s["centre"] != "Yb":
            continue
        row = {"key": key, "formula": s["formula"], "sets": s["sets"], "valence": s.get("valence"),
               "d_exp": s["d_exp"]}
        for m, v in vals.items():
            x = v.get(key)
            row[f"d_{m}"] = x["d"] if x and x["ok"] else None
        if row.get(f"d_{a}") is not None and row.get(f"d_{b}") is not None:
            row["d_a_minus_d_b"] = row[f"d_{a}"] - row[f"d_{b}"]
        for e in edits:
            if row.get(f"d_{e}") is not None and row.get(f"d_{a}") is not None:
                row[f"s_{e}"] = (row[f"d_{e}"] - row[f"d_{a}"]) / row[f"d_{a}"]
        rows.append(row)
    summary = {}
    for cls in sorted({r["valence"] for r in rows if r["valence"]}):
        rr = [r for r in rows if r["valence"] == cls]
        dd = [r["d_a_minus_d_b"] for r in rr if "d_a_minus_d_b" in r]
        summary[cls] = {"n": len(rr), "n_used": len(dd), "mean_d_a_minus_d_b": float(np.mean(dd)) if dd else None}
        for e in edits:
            ss = [r[f"s_{e}"] for r in rr if f"s_{e}" in r]
            summary[cls][f"mean_s_{e}"] = float(np.mean(ss)) if ss else None
            summary[cls][f"n_s_{e}"] = len(ss)
    return {"rows": rows, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="mace_mp")
    ap.add_argument("--b", default="mace_omat")
    ap.add_argument("--edits", default="", help="comma list of edited-model tags")
    ap.add_argument("--parent", default="", help="parent tag for Yb-free structures of masked edits")
    ap.add_argument("--fingerprint", action="store_true", help="add the oxide series of S_exp (read-only)")
    ap.add_argument("--eos-curve", default="relaxed", choices=["relaxed", "frozen"])
    ap.add_argument("--root", default=str(R28))
    ap.add_argument("--shells", default=str(P28 / "shells.json"))
    ap.add_argument("--out", default=str(R28 / "readout.json"))
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    shells = json.loads(pathlib.Path(args.shells).read_text(encoding="utf-8"))
    edits = [e for e in args.edits.split(",") if e]
    if args.fingerprint:
        fingerprint_series(shells)
    vals = {m: collect(m, shells, root, args.eos_curve, args.fingerprint) for m in [args.a, args.b] + edits}
    if args.parent:
        pv = vals[args.parent] if args.parent in vals else collect(args.parent, shells, root, args.eos_curve,
                                                                   args.fingerprint)
        for e in edits:
            vals[e] = with_parent(vals[e], pv, shells)
    fam = series_index(shells)
    out = {"a": args.a, "b": args.b, "edits": edits, "eos_curve": args.eos_curve, "task10_series": args.fingerprint,
           "n_records": {m: len(v) for m, v in vals.items()},
           "not_converged": {m: sorted(k for k, v in vv.items() if not v["ok"]) for m, vv in vals.items()},
           "properties": {}, "energy": {}, "compounds": compounds(shells, vals, args.a, args.b, edits)}
    for p in PROPS:
        t_a = series_readout(fam, vals[args.a], vals[args.b], p)
        block = {"a_vs_b": {"series": t_a, "by_class": class_means(t_a)}, "edits": {}}
        for e in edits:
            t_e = series_readout(fam, vals[e], vals[args.b], p)
            block["edits"][e] = {"series": t_e, "by_class": class_means(t_e), "rho": rho(t_e, t_a)}
        out["properties"][p] = block
    e_a = energy_readout(fam, vals[args.a], vals[args.b])
    out["energy"]["a_vs_b"] = e_a
    for e in edits:
        e_e = energy_readout(fam, vals[e], vals[args.b])
        rr = {}
        for gname, ga in e_a["groups"].items():
            ge = e_e["groups"].get(gname, {})
            if "rms_Gamma" in ga and "rms_Gamma" in ge and ga["rms_Gamma"] > 0 and ga["series"] == ge["series"]:
                rr[gname] = 1 - ge["rms_Gamma"] / ga["rms_Gamma"]
        out["energy"][e] = {**e_e, "rho_E": rr}
    write_json(args.out, out)
    print("wrote", args.out, "| models", {m: len(v) for m, v in vals.items()}, "| series", len(fam))


if __name__ == "__main__":
    main()
