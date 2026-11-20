"""Independent recompute of fingerprint-stage headline numbers from raw relaxation records.

Does NOT import or read scripts/fingerprint_analyse.py. Distance measurement is reimplemented
from the rule fixed before the runs and the pair/ref_vector convention of shells.json.
"""
import json
import sys
import itertools
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

ROOT = Path(r"<repo>")
RES = ROOT / "results" / "fingerprint"
SHELLS = json.loads((RES / "inputs" / "shells.json").read_text(encoding="utf-8"))
ANAL = json.loads((RES / "analysis.json").read_text(encoding="utf-8"))

MODELS = ["mace_mp", "mace_mpa", "mace_omat", "eqv2_mp", "eqv2_omat",
          "nequix_mp", "nequix_omat", "sevennet_l3i5", "sevennet_omat"]
PAIRS = {"MACE": ("mace_mp", "mace_omat"), "eqV2-S": ("eqv2_mp", "eqv2_omat"),
         "Nequix": ("nequix_mp", "nequix_omat"), "SevenNet": ("sevennet_l3i5", "sevennet_omat")}
Z = {"La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65,
     "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71}
CLEAN = {"La", "Pr", "Nd", "Pm", "Sm", "Tb", "Dy", "Ho", "Er", "Tm", "Lu"}
SESOI = 0.02
FRAGILE = 0.002

issues = []


def flag(msg):
    issues.append(msg)
    print("  !! " + msg)


def cmp(name, mine, ref, tol=1e-4, fmt="{:.4f}"):
    """Print mine vs ref; flag if |diff| > tol (numbers) or unequal (others)."""
    if isinstance(mine, (bool, str, list)) or mine is None or ref is None or isinstance(ref, (bool, str, list)):
        ok = (mine == ref)
        print(f"  {name:48s} mine={mine!s:>12}  ref={ref!s:>12}  {'ok' if ok else 'DIFF'}")
        if not ok:
            flag(f"{name}: mine={mine} ref={ref}")
        return
    d = abs(float(mine) - float(ref))
    ok = d <= tol
    print(f"  {name:48s} mine={fmt.format(mine):>12}  ref={fmt.format(ref):>12}  {'ok' if ok else f'DIFF {d:.2e}'}")
    if not ok:
        flag(f"{name}: mine={mine} ref={ref} diff={d:.3e}")


# ---------------------------------------------------------------- 1. distances
def pair_dist(frac, cell, pairs, ref_vectors):
    p = np.asarray(pairs, dtype=int)
    v = frac[p[:, 1]] + p[:, 2:5] - frac[p[:, 0]]
    v = v + np.round(np.asarray(ref_vectors) - v)
    return np.linalg.norm(v @ np.asarray(cell), axis=1)


records = {}   # model -> key -> jsonl record
dist = {}      # model -> key -> d (only converged)
vol = {}
for m in MODELS:
    records[m] = {}
    for line in (RES / "relax" / f"{m}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[m][r["key"]] = r
    dist[m] = {}
    vol[m] = {}
    for key, r in records[m].items():
        if r.get("error") or not r.get("converged"):
            continue
        f = RES / "relax" / m / f"{key}.extxyz"
        atoms = ase_read(str(f), format="extxyz")
        sh = SHELLS[key]
        if len(atoms) != sh["n_atoms"]:
            flag(f"{m}/{key}: n_atoms {len(atoms)} != shells {sh['n_atoms']}")
            continue
        syms = atoms.get_chemical_symbols()
        centres = {syms[p[0]] for p in sh["pairs"]}
        if centres != {sh["centre"]}:
            flag(f"{m}/{key}: pair centres {centres} != {sh['centre']}")
        if str(atoms.info.get("key", key)) != key or str(atoms.info.get("model", m)) != m:
            flag(f"{m}/{key}: extxyz header key/model mismatch {atoms.info.get('key')}/{atoms.info.get('model')}")
        frac = atoms.get_scaled_positions(wrap=False)
        d = pair_dist(frac, atoms.cell.array, sh["pairs"], sh["ref_vectors"])
        dist[m][key] = float(d.mean())
        vol[m][key] = float(atoms.get_volume())
        # consistency: jsonl volume vs extxyz volume
        if abs(vol[m][key] - r["volume"]) > 1e-6 * max(1.0, r["volume"]):
            flag(f"{m}/{key}: volume extxyz {vol[m][key]:.6f} vs jsonl {r['volume']:.6f}")

# S_exp family membership
fam = {}  # family -> {Ln: key}
for key, sh in SHELLS.items():
    for lab in sh["labels"]:
        s, rest = lab.split("|", 1)
        if s == "S_exp":
            f, ln = rest.split(":")
            fam.setdefault(f, {})[ln] = key
FAMS = sorted(fam)
print("Families:", {f: sorted(v, key=lambda x: Z[x]) for f, v in fam.items()})

# ---------------------------------------------------------------- 2. HYPOTHESIS-1
def excess(deltas):
    """deltas: {Ln: delta}. Returns {Ln: (Delta or None, left, right)} per the frozen rule."""
    out = {}
    for ln in deltas:
        z = Z[ln]
        lefts = [x for x in deltas if x in CLEAN and x != "Yb" and Z[x] < z]
        rights = [x for x in deltas if x in CLEAN and x != "Yb" and Z[x] > z]
        if not lefts or not rights:
            out[ln] = (None, None, None)
            continue
        L = max(lefts, key=lambda x: Z[x])
        R = min(rights, key=lambda x: Z[x])
        interp = deltas[L] + (deltas[R] - deltas[L]) * (z - Z[L]) / (Z[R] - Z[L])
        out[ln] = (deltas[ln] - interp, L, R)
    return out


def exact_p(ranks, sizes):
    T = int(np.prod(ranks))
    total = int(np.prod(sizes))
    hits = sum(1 for combo in itertools.product(*[range(1, s + 1) for s in sizes]) if int(np.prod(combo)) <= T)
    return T, hits, total, hits / total


h1_mine = {}
print("\n=== HYPOTHESIS-1 per pair ===")
for pname, (mp, om) in PAIRS.items():
    ref = ANAL["H1"][pname]
    print(f"\n--- {pname} ({mp} vs {om}) ---")
    ranks, sizes, DYb, cond3_ok, dropped = [], [], [], True, []
    fam_out = {}
    for f in FAMS:
        members = fam[f]
        deltas = {}
        for ln, key in members.items():
            if key in dist[mp] and key in dist[om]:
                deltas[ln] = dist[mp][key] - dist[om][key]
            else:
                print(f"  note: {f}:{ln} ({key}) not converged in {mp} or {om}")
        if any(x not in deltas for x in ("Yb", "Tm", "Lu") if x in members):
            dropped.append(f)
            continue
        ex = excess(deltas)
        ranked = [ln for ln in deltas if ln == "Yb" or (ln in CLEAN and ex[ln][0] is not None)]
        vals = {ln: ex[ln][0] for ln in ranked}
        rank_yb = 1 + sum(1 for ln in ranked if ln != "Yb" and vals[ln] > vals["Yb"])
        ties = sum(1 for ln in ranked if ln != "Yb" and vals[ln] == vals["Yb"])
        ranks.append(rank_yb)
        sizes.append(len(ranked))
        DYb.append(vals["Yb"])
        fam_out[f] = dict(deltas=deltas, ex=ex, ranked=ranked, rank_yb=rank_yb)
        # compare to analysis.json
        rf = ref["families"][f]
        for ln in deltas:
            cmp(f"{f}:{ln} delta", deltas[ln], rf["members"][ln]["delta"])
            cmp(f"{f}:{ln} Delta", ex[ln][0], rf["members"][ln]["Delta"]) if ex[ln][0] is not None or rf["members"][ln]["Delta"] is not None else None
            if ex[ln][0] is not None and (ex[ln][1] != rf["members"][ln]["left"] or ex[ln][2] != rf["members"][ln]["right"]):
                flag(f"{pname} {f}:{ln} neighbours mine=({ex[ln][1]},{ex[ln][2]}) ref=({rf['members'][ln]['left']},{rf['members'][ln]['right']})")
        cmp(f"{f} ranked-set size", len(ranked), rf["size"], tol=0)
        cmp(f"{f} rank_Yb", rank_yb, rf["rank_Yb"], tol=0)
        cmp(f"{f} ties", ties, rf["ties_with_Yb"], tol=0)
        if sorted(ranked) != sorted(rf["ranked_set"]):
            flag(f"{pname} {f} ranked set mine={sorted(ranked)} ref={sorted(rf['ranked_set'])}")
        # 2nd-ranked Delta: fragility of rank
        others = sorted((vals[ln] for ln in ranked if ln != "Yb"), reverse=True)
        if others and abs(vals["Yb"] - others[0]) < FRAGILE:
            flag(f"FRAGILE rank: {pname} {f} Delta(Yb)={vals['Yb']:.4f} vs next {others[0]:.4f}")
        # cond3
        if "Gd" in ex and ex["Gd"][0] is not None:
            holds = ex["Gd"][0] < vals["Yb"] - SESOI
            cond3_ok &= holds
            cmp(f"{f} cond3 Delta_Gd", ex["Gd"][0], ref["cond3_detail"][f]["Delta_Gd"])
            cmp(f"{f} cond3 holds", holds, ref["cond3_detail"][f]["holds"])
            if abs((vals["Yb"] - SESOI) - ex["Gd"][0]) < FRAGILE:
                flag(f"FRAGILE cond3: {pname} {f} Delta_Gd={ex['Gd'][0]:.4f} vs Delta_Yb-0.02={vals['Yb']-SESOI:.4f}")
    meanD = float(np.mean(DYb))
    T, hits, total, p = exact_p(ranks, sizes)
    cond1 = meanD >= SESOI
    cond2 = p <= 0.02
    verdict = "supported" if (cond1 and cond2 and cond3_ok) else ("refuted" if not cond1 else "inconclusive")
    cmp("dropped families", dropped, ref["dropped_families"])
    cmp("mean Delta(Yb)", meanD, ref["mean_Delta_Yb"])
    cmp("T", T, ref["T"], tol=0)
    cmp("p_hits", hits, ref["p_hits"], tol=0)
    cmp("p_total", total, ref["p_total"], tol=0)
    cmp("p", p, ref["p"], tol=1e-9, fmt="{:.6f}")
    cmp("cond1", cond1, ref["cond1"])
    cmp("cond2", cond2, ref["cond2"])
    cmp("cond3", cond3_ok, ref["cond3"])
    cmp("verdict", verdict, ref["verdict"])
    if abs(meanD - SESOI) < FRAGILE:
        flag(f"FRAGILE cond1: {pname} mean Delta(Yb)={meanD:.4f}")
    h1_mine[pname] = dict(meanD=meanD, p=p, verdict=verdict, fams=fam_out, ranks=ranks, sizes=sizes)

# ---------------------------------------------------------------- 3. HYPOTHESIS-6
print("\n=== HYPOTHESIS-6 per pair (S_pair) ===")
spair = {}
for key, sh in SHELLS.items():
    for lab in sh["labels"]:
        if lab.startswith("S_pair|"):
            spair[lab.split("|", 1)[1]] = key
h6_mine = {}
for pname, (mp, om) in PAIRS.items():
    ref = ANAL["H6"][pname]
    print(f"\n--- {pname} ---")
    rows = {}
    for lab, key in spair.items():
        sh = SHELLS[key]
        if key not in dist[mp] or key not in dist[om]:
            flag(f"{pname} H6 member {lab} ({key}) not converged")
            continue
        a_mp = abs(dist[mp][key] - sh["d_exp"])
        a_om = abs(dist[om][key] - sh["d_exp"])
        rows[lab] = dict(val=sh["valence"], anion=lab.split(":")[0], a_mp=a_mp, a_om=a_om, key=key)
        rr = ref["rows"][lab]
        cmp(f"{lab} d_exp", sh["d_exp"], rr["d_exp"], tol=1e-9, fmt="{:.6f}")
        cmp(f"{lab} d_{mp}", dist[mp][key], rr[f"d_{mp}"])
        cmp(f"{lab} d_{om}", dist[om][key], rr[f"d_{om}"])
        cmp(f"{lab} a_{mp}", a_mp, rr[f"a_{mp}"])
        cmp(f"{lab} a_{om}", a_om, rr[f"a_{om}"])
        if abs(a_mp - a_om) < FRAGILE:
            flag(f"FRAGILE H6 sign: {pname} {lab} a_mp={a_mp:.4f} a_om={a_om:.4f}")
        if rr["key"] != key:
            flag(f"{pname} {lab} key mine={key} ref={rr['key']}")
    III = [r for r in rows.values() if r["val"] == "III"]
    II = [r for r in rows.values() if r["val"] == "II"]
    all_III = all(r["a_om"] < r["a_mp"] for r in III)
    all_II = all(r["a_mp"] < r["a_om"] for r in II)
    m_III = float(np.mean([r["a_mp"] - r["a_om"] for r in III]))
    m_II = float(np.mean([r["a_om"] - r["a_mp"] for r in II]))
    same = 0
    for an in ("O", "S", "Se"):
        pr = [r for r in rows.values() if r["anion"] == an]
        if len(pr) == 2:
            closer = [("mp" if r["a_mp"] < r["a_om"] else "om") for r in pr]
            if closer[0] == closer[1]:
                same += 1
    if all_III and all_II and m_III >= SESOI and m_II >= SESOI:
        verdict = "supported"
    elif same >= 2:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    cmp("all_III_OMAT_closer", all_III, ref["all_III_OMAT_closer"])
    cmp("all_II_MP_closer", all_II, ref["all_II_MP_closer"])
    cmp("margin_III", m_III, ref["margin_III"])
    cmp("margin_II", m_II, ref["margin_II"])
    cmp("pairs_same_model_closer", same, ref["pairs_same_model_closer"], tol=0)
    cmp("verdict", verdict, ref["verdict"])
    for nm, mg in (("margin_III", m_III), ("margin_II", m_II)):
        if abs(mg - SESOI) < FRAGILE:
            flag(f"FRAGILE H6 {pname} {nm}={mg:.4f}")
    h6_mine[pname] = verdict

# ---------------------------------------------------------------- 4. HYPOTHESIS-7 (MACE on S_valence)
print("\n=== HYPOTHESIS-7 (MACE, S_valence) ===")
ref = ANAL["H7"]
sval = [k for k, sh in SHELLS.items() if "S_valence" in sh["sets"]]
print(f"  S_valence compounds in shells.json: {len(sval)}")
cmp("n_total", len(sval), ref["n_total"], tol=0)
used, notconv = [], []
for k in sval:
    if all(k in dist[m] for m in ("mace_mp", "mace_mpa", "mace_omat")):
        used.append(k)
    else:
        notconv.append(k)
cmp("n_used", len(used), ref["n_used"], tol=0)
cmp("not_converged", sorted(notconv), sorted(ref["not_converged"]))
refc = {c["key"]: c for c in ref["compounds"]}
rows = {}
near_cut_mp, near_cut_om = [], []
for k in used:
    sh = SHELLS[k]
    d_mp, d_mpa, d_om = dist["mace_mp"][k], dist["mace_mpa"][k], dist["mace_omat"][k]
    a = {m: abs(d - sh["d_exp"]) for m, d in (("mp", d_mp), ("mpa", d_mpa), ("om", d_om))}
    rows[k] = dict(val=sh["valence"], a=a, d_mp=d_mp, d_mpa=d_mpa, d_om=d_om)
    rc = refc[k]
    for nm, mine, rv in (("d_mace_mp", d_mp, rc["d_mace_mp"]), ("d_mace_mpa", d_mpa, rc["d_mace_mpa"]),
                         ("d_mace_omat", d_om, rc["d_mace_omat"]), ("a_mace_mp", a["mp"], rc["a_mace_mp"]),
                         ("a_mace_mpa", a["mpa"], rc["a_mace_mpa"]), ("a_mace_omat", a["om"], rc["a_mace_omat"])):
        if abs(mine - rv) > 1e-4:
            flag(f"H7 {k} {nm}: mine={mine:.6f} ref={rv:.6f}")
    if rc["valence"] != sh["valence"]:
        flag(f"H7 {k} valence mine={sh['valence']} ref={rc['valence']}")
    # fragility of the 0.02 cuts
    g = abs(d_mpa - d_mp)
    if abs(g - SESOI) <= FRAGILE:
        near_cut_mp.append((k, sh["formula"], g))
    g2 = abs(d_mpa - d_om)
    if abs(g2 - SESOI) <= FRAGILE:
        near_cut_om.append((k, sh["formula"], g2))
    t = a["mpa"] - (min(a["mp"], a["om"]) + SESOI)
    if abs(t) <= FRAGILE:
        flag(f"FRAGILE H7 tracks-better cut: {k} {sh['formula']} a_mpa-min-0.02={t:+.4f}")
print(f"  compounds compared one by one against analysis.json: {len(rows)} (all within 1e-4 unless flagged above)")
for cls in ("II", "III"):
    sub = {k: r for k, r in rows.items() if r["val"] == cls}
    n_mp = sum(1 for r in sub.values() if r["a"]["mp"] < r["a"]["om"])
    n_om = sum(1 for r in sub.values() if r["a"]["om"] < r["a"]["mp"])
    better = "mace_mp" if n_mp > n_om else ("mace_omat" if n_om > n_mp else "tie")
    bk = "mp" if better == "mace_mp" else "om"
    frac = sum(1 for r in sub.values() if r["a"]["mpa"] <= min(r["a"]["mp"], r["a"]["om"]) + SESOI) / len(sub)
    rc = ref[f"class_{cls}"]
    cmp(f"class_{cls} n", len(sub), rc["n"], tol=0)
    cmp(f"class_{cls} n_MP_closer", n_mp, rc["n_MP_closer"], tol=0)
    cmp(f"class_{cls} n_OMAT_closer", n_om, rc["n_OMAT_closer"], tol=0)
    cmp(f"class_{cls} better", better, rc["better"])
    cmp(f"class_{cls} frac_MPA_tracks_better", frac, rc["frac_MPA_tracks_better"], tol=1e-9, fmt="{:.6f}")
    if cls == "II":
        better_II = better
    else:
        better_III = better
crossing = better_II != better_III
cmp("crossing", crossing, ref["crossing"])
frac_mp = sum(1 for r in rows.values() if abs(r["d_mpa"] - r["d_mp"]) <= SESOI) / len(rows)
frac_om = sum(1 for r in rows.values() if abs(r["d_mpa"] - r["d_om"]) <= SESOI) / len(rows)
cmp("frac |d_MPA-d_MP|<=0.02", frac_mp, ref["frac_MPA_within_0.02_of"]["mace_mp"], tol=1e-9, fmt="{:.6f}")
cmp("frac |d_MPA-d_OMAT|<=0.02", frac_om, ref["frac_MPA_within_0.02_of"]["mace_omat"], tol=1e-9, fmt="{:.6f}")
n_in = sum(1 for r in rows.values() if abs(r["d_mpa"] - r["d_mp"]) <= SESOI)
print(f"  count |d_MPA-d_MP|<=0.02: {n_in}/{len(rows)} = {n_in/len(rows):.4f}  (80 % threshold = {0.8*len(rows):.1f} compounds)")
print(f"  S_valence compounds with |d_MPA-d_MP| within +-0.002 of the 0.02 cut: {len(near_cut_mp)}")
for k, fml, g in sorted(near_cut_mp, key=lambda x: x[2]):
    print(f"     {k} {fml}: |d_MPA-d_MP| = {g:.4f}  ({'inside' if g <= SESOI else 'outside'})")
print(f"  S_valence compounds with |d_MPA-d_OMAT| within +-0.002 of the 0.02 cut: {len(near_cut_om)}")
for k, fml, g in sorted(near_cut_om, key=lambda x: x[2]):
    print(f"     {k} {fml}: |d_MPA-d_OMAT| = {g:.4f}")
# nearest misses just beyond the +-0.002 band, for context
gaps = sorted((abs(r["d_mpa"] - r["d_mp"]), k, SHELLS[k]["formula"]) for k, r in rows.items())
print("  |d_MPA-d_MP| values nearest the 0.02 cut (sorted):")
for g, k, fml in gaps:
    if 0.01 <= g <= 0.03:
        print(f"     {k} {fml}: {g:.4f}")
# verdict per frozen rule
cls_fr = {cls: ref[f"class_{cls}"]["frac_MPA_tracks_better"] for cls in ("II", "III")}
supported = crossing and all(
    (sum(1 for r in rows.values() if r["val"] == cls and r["a"]["mpa"] <= min(r["a"]["mp"], r["a"]["om"]) + SESOI)
     / sum(1 for r in rows.values() if r["val"] == cls)) >= 0.8 for cls in ("II", "III"))
refuted_mp = frac_mp >= 0.8 and ("mace_mp" != better_III)   # MP is not the better model in class III
refuted_om = frac_om >= 0.8 and ("mace_omat" != better_II)
my_verdict = "supported" if supported else ("refuted (M_MPA follows mace_mp)" if refuted_mp else
                                            ("refuted (M_MPA follows mace_omat)" if refuted_om else "inconclusive"))
cmp("verdict", my_verdict, ref["verdict"])
if abs(frac_mp - 0.8) < 1e-9:
    flag(f"FRAGILE H7 refutation: frac |d_MPA-d_MP|<=0.02 is exactly {frac_mp:.4f} = threshold (one compound flips it)")

# ---------------------------------------------------------------- 5. replication ratios
print("\n=== Replication ratios ===")
for pname in ("eqV2-S", "Nequix", "SevenNet"):
    ratio = h1_mine[pname]["meanD"] / h1_mine["MACE"]["meanD"]
    rr = ANAL["replication"][pname]
    cmp(f"{pname} ratio_to_MACE", ratio, rr["ratio_to_MACE"], tol=1e-6, fmt="{:.6f}")
    within2 = 0.5 <= ratio <= 2.0
    cmp(f"{pname} within_factor_2", within2, rr["within_factor_2"])
    replicated = (h1_mine[pname]["verdict"] == "supported") and (h6_mine[pname] == "supported")
    cmp(f"{pname} replicated", replicated, rr["replicated"])

print("\n=== Summary of flags ===")
if not issues:
    print("  none")
for i in issues:
    print("  - " + i)
