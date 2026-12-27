"""Read-outs that change with the replaced reference structures, from the relaxations started from the new structures.

Imported by scripts/si_gen/common.py; run alone it prints old and new values side by side:
  python3 -I scripts/refs_v2/new_readouts.py
Sources: compare.json of results/refs_v2/20261226_v1 (published MACE models) and 20261226_v2_models (all others) for the
new distances; the stored read-outs of results/edits_initial and results/edits for everything that did not change.
Excess shift: Delta(Ln) = delta(Ln) minus the linear interpolation in Z between the nearest clean lanthanides, as in
scripts/fingerprint_analyse.py. An edit of Yb entries alone leaves Tm and Lu at the values of its parent. A model with changed
shared weights, and the Tm control, use their own TmVO4 relaxation; LuVO4 was not replaced.
"""
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
R28 = ROOT / "results" / "edits"
R12 = ROOT / "results" / "edits_initial"
TOL_A = 0.02
YBVO4, YBMNSB = "1527818", "1525187"
VAN = "S_exp:LnVO4_zircon"
FAMS = {"Ln2O3_C-type": "S_exp:Ln2O3_C-type", "LnPO4_xenotime": "S_exp:LnPO4_xenotime", "LnVO4_zircon": VAN}
CLEAN = {"La", "Pr", "Nd", "Pm", "Sm", "Tb", "Dy", "Ho", "Er", "Tm", "Lu"}
Z = {s: 57 + i for i, s in enumerate("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split())}
PAIRS = {("mace_mp", "mace_omat"): "mp_omat", ("mace_mpa", "mace_omat"): "mpa_omat",
         ("eqv2_mp", "eqv2_omat"): "eqv2_mp_eqv2_omat", ("nequix_mp", "nequix_omat"): "nequix_mp_nequix_omat",
         ("sevennet_l3i5", "sevennet_omat"): "sevennet_l3i5_sevennet_omat"}
SHARED = ("FT_", "ctrl_", "E_ref")     # models whose non-Yb structures also move


def jload(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


NEW = {}        # (model tag, old COD ID) -> row of compare.json
for folder in ("20261226_v1", "20261226_v2_models"):
    for _r in jload(ROOT / "results" / "refs_v2" / folder / "compare.json")["rows"]:
        if not _r["sensitivity_only"]:
            NEW[(_r["model"], _r["old_key"])] = _r
TMVO4 = "1527819"


def excess(delta, ln):
    left = [x for x in delta if x in CLEAN and x != ln and Z[x] < Z[ln]]
    right = [x for x in delta if x in CLEAN and x != ln and Z[x] > Z[ln]]
    if not left or not right:
        return None
    lo, hi = max(left, key=Z.get), min(right, key=Z.get)
    t = (Z[ln] - Z[lo]) / (Z[hi] - Z[lo])
    return delta[ln] - (delta[lo] + t * (delta[hi] - delta[lo]))


def new_by_ln(model):
    """{lanthanide: row} of the replaced LnVO4 members."""
    return {r["key"][:2]: r for (m, _), r in NEW.items() if m == model and "VO4_" in r["key"]}


def vanadate(pair):
    """(old series read-out, new delta, new Delta, new rank of Yb) of one published pair."""
    old = jload(R28 / "eval" / f"readout_{PAIRS[pair]}.json")["properties"]["d"]["a_vs_b"]["series"][VAN]
    a, b = new_by_ln(pair[0]), new_by_ln(pair[1])
    if set(a) != set(b):
        raise SystemExit(f"{pair}: different replaced members")
    delta = {ln: (a[ln]["d_new"] - b[ln]["d_new"] if ln in a else v) for ln, v in old["delta"].items()}
    for ln in a:   # the stored series must be the one the old distances give
        if a[ln]["d_old"] is not None and abs(a[ln]["d_old"] - b[ln]["d_old"] - old["delta"][ln]) > 1e-5:
            raise SystemExit(f"{pair} {ln}: stored delta differs from the first-version distances")
    exc = {ln: excess(delta, ln) for ln in delta}
    ranked = sorted((ln for ln in exc if (ln in CLEAN or ln == "Yb") and exc[ln] is not None), key=lambda x: -exc[x])
    return old, delta, exc, ranked.index("Yb") + 1


VANADATE = {p: vanadate(p) for p in PAIRS}


def volume(pair, old):
    """(delta, Delta) of the relaxed volume of the LnVO4 series, % of the experimental volume; old: first-version delta."""
    shells = jload(ROOT / "data" / "processed" / "refs_v2" / "shells.json")
    vol = {}
    for m in pair:
        folder = "20261226_v1" if m in ("mace_mp", "mace_mpa", "mace_omat") else "20261226_v2_models"
        for line in (ROOT / "results" / "refs_v2" / folder / "relax" / f"{m}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            vol[(m, r["key"])] = r["volume"] if r["converged"] else None
    delta = dict(old)
    for key, x in shells.items():
        if x["replaces"] and "VO4_" in key:
            a, b = vol[(pair[0], key)], vol[(pair[1], key)]
            delta[key[:2]] = 100 * (a - b) / x["n_atoms"] / x["vol_per_atom_exp"]
    return delta, {ln: excess(delta, ln) for ln in delta}


def lines(p):
    return {r["key"]: r for r in (json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if x.strip())}


def props_new(model):
    """{lanthanide: {property: value}} of the replaced LnVO4 members, from the equations of state and the force constants;
    the definitions of scripts/edits/eval_readout.py, with the experimental volume of the new structure."""
    shells = jload(ROOT / "data" / "processed" / "refs_v2" / "shells.json")
    folder = ROOT / "results" / "refs_v2" / "20261226_v2_models"
    eos, fc = lines(folder / "eos" / f"{model}.jsonl"), lines(folder / "fc" / f"{model}.jsonl")
    out = {}
    for key, x in shells.items():
        if x["replaces"] and "VO4_" in key:
            e, k = eos[key]["relaxed"], fc[key]["onsite"]["k_on_mean"]
            if not (e["fit_ok"] and e["V0_in_range"]):
                raise SystemExit(f"{model} {key}: no valid equation of state")
            out[key[:2]] = {"V0": 100 * e["V0"] / x["vol_per_atom_exp"], "B0": e["B0_GPa"], "lnB0": math.log(e["B0_GPa"]),
                            "k_on": k, "lnk_on": math.log(k), "nu_min": fc[key]["gamma"]["nu_min"]}
    return out


def renew_gamma(energy, pair):
    """Energy read-out Gamma with the new YbVO4 and TmVO4 relaxation energies (LuVO4 was not replaced)."""
    part = energy["a_vs_b"]
    s, change = part["series"][VAN], []
    if (s["left"], s["right"]) != ("Tm", "Lu"):
        raise SystemExit(f"{pair}: other neighbours")
    for m in pair:
        folder = "20261226_v1" if m in ("mace_mp", "mace_mpa", "mace_omat") else "20261226_v2_models"
        new = lines(ROOT / "results" / "refs_v2" / folder / "relax" / f"{m}.jsonl")
        old = lines(ROOT / "results" / "fingerprint" / "relax" / f"{m}.jsonl")
        d = {ln: (new[f"{ln}VO4_chakoumakos1994"]["energy"] - old[k]["energy"]) / 4 for ln, k in (("Yb", YBVO4), ("Tm", TMVO4))}
        change.append(d["Yb"] - d["Tm"] / 2)       # four formula units in the cell
    s["G_a"], s["G_b"] = s["G_a"] + change[0], s["G_b"] + change[1]
    s["G_a_minus_G_b"] = s["G_a"] - s["G_b"]
    g = part["groups"]["III|Tm-Lu"]
    v = {n: part["series"][n]["G_a_minus_G_b"] for n in g["series"]}
    mean = sum(v.values()) / len(v)
    g["Gamma"] = {n: x - mean for n, x in v.items()}
    g["rms_Gamma"] = math.sqrt(sum(x * x for x in g["Gamma"].values()) / len(v))
    g["range_Gamma"] = max(v.values()) - min(v.values())


def parent_ref(variant):
    if variant.startswith("N_"):
        return "nequix_mp", "nequix_omat"
    if variant.startswith("R_"):
        return "mace_omat", "mace_omat"
    if variant.endswith("_mpa") or "_mpa_" in variant:
        return "mace_mpa", "mace_omat"
    return "mace_mp", "mace_omat"


def tag_of(variant, seed, name=None):
    if variant == "dose_E_emb":
        t = name.split("dose_t")[-1].replace("_", "")
        return f"E_emb__{seed}" if t == "100" else f"dose_E_emb__{seed}__dose_t{t}"
    return f"{variant}__{seed}"


def new_efficacy(variant, seed, per_family, name=None):
    """(rho, per family) with the replaced LnVO4 series; per_family: first-version removed (R_*: injected) fractions."""
    parent, ref = parent_ref(variant)
    pair = ("mace_mp", "mace_omat") if parent == ref else (parent, ref)
    ser = jload(R28 / "eval" / f"readout_{PAIRS[pair]}.json")["properties"]["d"]["a_vs_b"]["series"]
    dp = {f: ser[s]["Delta_Yb"] for f, s in FAMS.items()}
    inject = parent == ref
    de = {f: dp[f] * (v if inject else 1 - v) for f, v in per_family.items()}
    tag = tag_of(variant, seed, name)
    if variant.startswith(SHARED):
        # excess = delta(Yb) - (delta(Tm) + delta(Lu)) / 2; only the Yb and Tm members have new relaxations
        def change(ln_key):
            e = NEW.get((tag, ln_key)) or (NEW[(parent, ln_key)] if variant == "ctrl_Tm_emb" else None)
            if e is None:
                raise SystemExit(f"{tag}: no relaxation of {ln_key} from the new structure")
            return e["d_change"] - NEW[(ref, ln_key)]["d_change"]

        de["LnVO4_zircon"] += change(YBVO4) - change(TMVO4) / 2
        dp["LnVO4_zircon"] = VANADATE[pair][2]["Yb"]
    else:
        row = NEW[(tag, YBVO4)]
        # check: the same formula with the first-version distances gives the stored fraction
        old, delta, exc, _ = VANADATE[pair]
        base_old = 0.0 if inject else (old["delta"]["Tm"] + old["delta"]["Lu"]) / 2
        chk = row["d_old"] - NEW[(ref, YBVO4)]["d_old"] - base_old
        if abs(chk - de["LnVO4_zircon"]) > 1e-5:
            raise SystemExit(f"{variant} {seed}: first-version excess not reproduced ({chk} against {de['LnVO4_zircon']})")
        base = 0.0 if inject else (delta["Tm"] + delta["Lu"]) / 2
        de["LnVO4_zircon"] = row["d_new"] - NEW[(ref, YBVO4)]["d_new"] - base
        dp["LnVO4_zircon"] = exc["Yb"]
    pf = {f: (de[f] / dp[f] if inject else 1 - de[f] / dp[f]) for f in de}
    q = sum(de.values()) / sum(dp.values())
    return (q if inject else 1 - q), pf


def eref_efficacy():
    """(rho, per family) of E_ref (results/edits_initial/analysis.json) with the replaced LnVO4 series."""
    e = jload(R12 / "analysis.json")["rho"]["E_ref"]
    return new_efficacy("E_ref", "s20261106", {f: x["rho"] for f, x in e["per_family"].items()})


def other_lanthanides(tags):
    """Mean absolute and mean signed error (old, new) over the ten replaced LnVO4 members other than YbVO4, mean over runs."""
    out = []
    for key in ("err_old", "err_new"):
        rows = [[r[key] for ln, r in new_by_ln(t).items() if ln != "Yb"] for t in tags]
        if any(len(x) != 10 for x in rows):
            raise SystemExit(f"{tags}: not ten lanthanides")
        out.append((sum(sum(map(abs, x)) / 10 for x in rows) / len(rows), sum(sum(x) / 10 for x in rows) / len(rows)))
    return out


def new_S(variant, seed, S, name=None):
    """Mean relative Yb shift on the three S_exp members with the new YbVO4 relaxation."""
    row, par = NEW.get((tag_of(variant, seed, name), YBVO4)), NEW[(parent_ref(variant)[0], YBVO4)]
    if row is None:
        return S
    return S + (row["d_new"] / par["d_new"] - row["d_old"] / par["d_old"]) / 3


def update_compound(x, tag, parent, ref, key):
    """Per-compound record of a run, computed again from the new relaxations (definitions of compound_readout.py)."""
    e, p, r = NEW[(tag, key)], NEW[(parent, key)], NEW[(ref, key)]
    d, dp, dr, dx = e["d_new"], p["d_new"], r["d_new"], e["d_exp_new"]
    gap = dr - dp
    x.update({"d_exp": dx, "d_parent": dp, "d_edit": d, "d_ref": dr, "displacement": d - dp, "gap": gap,
              "err_parent": dp - dx, "err_edit": d - dx, "err_ref": dr - dx,
              "abs_err_change": abs(d - dx) - abs(dp - dx), "T": (d - dp) / gap, "T_unstable": abs(gap) < TOL_A})


def renew_transplants(data):
    """results/edits/transplant_readout.json: efficacy and mean absolute errors on S_exp with the new YbVO4 relaxations."""
    for k, m in data["models"].items():
        tag, parent, ref = "transplant__" + k, m["parent"], m["ref"]
        old, delta, exc, _ = VANADATE[(parent, ref)]
        ser = jload(R28 / "eval" / f"readout_{PAIRS[(parent, ref)]}.json")["properties"]["d"]["a_vs_b"]["series"]
        e, row = m["efficacy"], NEW[(tag, YBVO4)]
        dp = {f: ser[s]["Delta_Yb"] for f, s in FAMS.items()}
        de = {f: dp[f] * (1 - e["per_family"][f]) for f in FAMS}
        chk = row["d_old"] - NEW[(ref, YBVO4)]["d_old"] - (old["delta"]["Tm"] + old["delta"]["Lu"]) / 2
        if abs(chk - de["LnVO4_zircon"]) > 1e-4:
            raise SystemExit(f"{tag}: first-version excess not reproduced ({chk} against {de['LnVO4_zircon']})")
        de["LnVO4_zircon"] = row["d_new"] - NEW[(ref, YBVO4)]["d_new"] - (delta["Tm"] + delta["Lu"]) / 2
        dp["LnVO4_zircon"] = exc["Yb"]
        e["rho"] = 1 - sum(de.values()) / sum(dp.values())
        e["per_family"] = {f: 1 - de[f] / dp[f] for f in FAMS}
        e["per_family_range"] = [min(e["per_family"].values()), max(e["per_family"].values())]
        c = m["compounds"]["S_exp"]
        update_compound(c[YBVO4], tag, parent, ref, YBVO4)
        s = data["common"]["all_models"]["S_exp"][k]
        if s["n"] != len(c):
            raise SystemExit(f"{tag}: common set of S_exp is not the full set")
        s["mae_parent"] = sum(abs(x["d_parent"] - x["d_exp"]) for x in c.values()) / len(c)
        s["mae_edit"] = sum(abs(x["d_edit"] - x["d_exp"]) for x in c.values()) / len(c)
    return data


def renew_further(run):
    """The Yb(MnSb)2 record of one run of confirm_readout.json, from the relaxations started from the new structure.
    The path point t = 0 is the published parent, and the Tm control equals the parent on a structure without Tm."""
    tag = run["tag"].replace("dose_t0_", "dose_t0").replace("dose_t1_", "dose_t1")
    if tag.endswith("dose_t000") or tag.startswith("ctrl_Tm_emb"):
        tag = "mace_mp"
    elif tag.endswith("dose_t100"):
        tag = "E_emb__" + run["seed"]
    update_compound(run["compounds"][YBMNSB], tag, run["parent"], run["ref"], YBMNSB)


def renew_efficacy(run):
    """Removed fraction and class ratios of one run of analysis.json with the replaced LnVO4 members."""
    e = run["efficacy"]
    q, pf = new_efficacy(run["variant"], run["seed"], e["per_family"], run["name"])
    e["rho" if "rho" in e else "injected"], e["per_family"] = q, pf
    s4 = run.get("step4") or {}
    if s4.get("S"):   # 0 for the Tm control: no Yb structure moves
        f = s4["S"] / new_S(run["variant"], run["seed"], s4["S"], run["name"])
        for c in ("r_III", "r_II"):
            if s4.get(c) is not None:
                s4[c] *= f


def renew_readout(data, pair):
    """LnVO4 series and class means of every property, and the energy read-out, of one results/edits/eval/readout_<pair>.json."""
    for prop in ("V0", "B0", "lnB0", "k_on", "lnk_on", "nu_min"):
        v = data["properties"][prop]["a_vs_b"]
        s = v["series"][VAN]
        if "delta" not in s:
            continue        # property not computed for this pair
        a, b = props_new(pair[0]), props_new(pair[1])
        s["delta"].update({ln: a[ln][prop] - b[ln][prop] for ln in a})
        s["Delta"] = {ln: excess(s["delta"], ln) for ln in s["delta"]}
        s["Delta_Yb"] = s["Delta"]["Yb"]
        s["rank_Yb"] = 1 + sum(s["Delta"][ln] >= s["Delta_Yb"] for ln in s["delta"] if ln in CLEAN and s["Delta"][ln] is not None)
        c = v["by_class"]["III|strict"]
        c["series"][VAN] = s["Delta_Yb"]
        c["mean_Delta_Yb"] = sum(c["series"].values()) / len(c["series"])
    renew_gamma(data["energy"], pair)
    if "delta" in data["properties"].get("vol", {}).get("a_vs_b", {}).get("series", {}).get(VAN, {}):
        v = data["properties"]["vol"]["a_vs_b"]
        s = v["series"][VAN]
        s["delta"], s["Delta"] = volume(pair, s["delta"])
        s["Delta_Yb"] = s["Delta"]["Yb"]
        c = v["by_class"]["III|strict"]
        c["series"][VAN] = s["Delta_Yb"]
        c["mean_Delta_Yb"] = sum(c["series"].values()) / len(c["series"])
    part = data["properties"]["d"]["a_vs_b"]
    s, (_, delta, exc, rank) = part["series"][VAN], VANADATE[pair]
    s["delta"], s["Delta"], s["Delta_Yb"], s["rank_Yb"] = dict(delta), dict(exc), exc["Yb"], rank
    c = part["by_class"]["III|strict"]
    c["series"][VAN] = exc["Yb"]
    c["mean_Delta_Yb"] = sum(c["series"].values()) / len(c["series"])
    return data


def renew_task10(a):
    """Bond lengths and volumes of results/fingerprint/analysis.json that the figures of scripts/make_figures.py use."""
    for name, pair in (("MACE", ("mace_mp", "mace_omat")), ("eqV2-S", ("eqv2_mp", "eqv2_omat")),
                       ("Nequix", ("nequix_mp", "nequix_omat")), ("SevenNet", ("sevennet_l3i5", "sevennet_omat"))):
        mem = a["H1"][name]["families"]["LnVO4_zircon"]["members"]
        for ln, v in mem.items():
            v["delta"], v["Delta"] = VANADATE[pair][1][ln], VANADATE[pair][2][ln]
        delta, exc = volume(pair, {ln: v["delta_vol_pct"] for ln, v in mem.items()})
        for ln, v in mem.items():
            v["delta_vol_pct"], v["Delta_vol_pct"] = delta[ln], exc[ln]
        fams = a["H1"][name]["families"].values()
        for mean, key in (("mean_Delta_Yb", "Delta"), ("mean_Delta_vol_pct_Yb", "Delta_vol_pct")):
            a["H1"][name][mean] = sum(f["members"]["Yb"][key] for f in fams) / len(a["H1"][name]["families"])
    for c in a["H7"]["compounds"]:
        for k in [k for k in c if k.startswith("d_") and (k[2:], c["key"]) in NEW]:
            r = NEW[(k[2:], c["key"])]
            c[k], c["d_exp"], c["a_" + k[2:]] = r["d_new"], r["d_exp_new"], abs(r["err_new"])
    return a


def mixed_models():
    """Read-outs of the three further mixed-data models (results/explore) with the replaced references; old -> new."""
    for item, v in jload(ROOT / "results" / "explore" / "analysis.json")["items"].items():
        h7, h1 = v["H7"], v["H1"]
        mp, omat = h7["class_II"]["better"], h7["class_III"]["better"]
        mix = next(k[2:] for k in h7["compounds"][0] if k.startswith("a_") and k[2:] not in (mp, omat))
        print(f"{item}: {mix} between {mp} and {omat}")
        for when in ("old", "new"):
            rows = []
            for c in h7["compounds"]:
                if not c["converged_all"]:
                    continue
                d, dx = {m: c["d_" + m] for m in (mix, mp, omat)}, c["d_exp"]
                if when == "new" and (mix, c["key"]) in NEW:
                    d, dx = {m: NEW[(m, c["key"])]["d_new"] for m in d}, NEW[(mix, c["key"])]["d_exp_new"]
                a = {m: abs(x - dx) for m, x in d.items()}
                rows.append((c["valence"], a[omat] < a[mp], a[mix] <= min(a[mp], a[omat]) + TOL_A,
                             abs(d[mix] - d[mp]) <= TOL_A, abs(d[mix] - d[omat]) <= TOL_A))
            out = [f"near MP {sum(r[3] for r in rows)}/{len(rows)}, near OMat {sum(r[4] for r in rows)}/{len(rows)}"]
            for cl in ("II", "III"):
                q = [r for r in rows if r[0] == cl]
                out.append(f"{cl}: OMat closer {sum(r[1] for r in q)}/{len(q)}, tracks {sum(r[2] for r in q)}/{len(q)}")
            print("  ", when, "; ".join(out))
        a, b = (mix, omat)
        old = {ln: m["delta"] for ln, m in h1["families"]["LnVO4_zircon"]["members"].items()}
        na, nb = new_by_ln(a), new_by_ln(b)
        for ln in na:
            if na[ln]["d_old"] is not None and abs(na[ln]["d_old"] - nb[ln]["d_old"] - old[ln]) > 1e-5:
                raise SystemExit(f"{item} {ln}: stored delta differs from the first-version distances")
        delta = {ln: (na[ln]["d_new"] - nb[ln]["d_new"] if ln in na else x) for ln, x in old.items()}
        exc = {ln: excess(delta, ln) for ln in delta}
        eo = {f: h1["families"][f]["members"]["Yb"]["Delta"] for f in FAMS}
        rest = sum(x for f, x in eo.items() if f != "LnVO4_zircon")
        ranked = sorted((k for k in exc if (k in CLEAN or k == "Yb") and exc[k] is not None), key=lambda k: -exc[k])
        g = h1["families"]["LnVO4_zircon"]["members"]["Gd"]["Delta"]
        print(f"   LnVO4 Delta(Yb) {eo['LnVO4_zircon']:.4f} -> {exc['Yb']:.4f}, rank {ranked.index('Yb') + 1}; three series "
              f"{sum(eo.values()) / 3:.4f} -> {(rest + exc['Yb']) / 3:.4f}; Delta(Gd) {g:+.4f} -> {exc['Gd']:+.4f}")


def main():
    print("LnVO4: Delta(Yb), Delta(Gd), Delta(Eu), delta(Ce), rank, runner-up; old -> new; mean of the three oxide series")
    for p, (old, delta, exc, rank) in VANADATE.items():
        ser = jload(R28 / "eval" / f"readout_{PAIRS[p]}.json")["properties"]["d"]["a_vs_b"]["series"]
        rest = [ser[s]["Delta_Yb"] for f, s in FAMS.items() if s != VAN]
        nxt = max(v for k, v in exc.items() if k in CLEAN and v is not None)
        f = lambda k: f"{k} {old['Delta'][k]:+.4f} -> {exc[k]:+.4f}"  # noqa: E731
        strict = [k for k, s in ser.items() if s["class"] == "III" and s["ranked_size"] >= 3 and s["neighbours_are_Tm_Lu"]]
        nine = [ser[k]["Delta_Yb"] if k != VAN else exc["Yb"] for k in strict]
        print(p[0], f("Yb"), f("Gd"), f("Eu"), f"dEu {delta['Eu']:+.4f} dCe {delta['Ce']:+.4f} rank {rank} next {nxt:.4f}",
              f"mean {(sum(rest) + old['Delta_Yb']) / 3:.4f} -> {(sum(rest) + exc['Yb']) / 3:.4f}",
              f"{len(nine)} series {sum(nine) / len(nine):.4f}")
    out = {}
    s12 = jload(R12 / "seeds" / "summary.json")["per_seed"]
    for k, v in s12.items():
        for e in ("E_emb", "E_elem"):
            if e in v:
                out.setdefault(e, []).append((v[e]["rho"], *new_efficacy(e, "s" + k.split(" ")[0], v[e]["rho_per_family"])))
    for r in jload(R28 / "analysis.json")["runs"]:
        v, e = r["variant"], r["efficacy"]
        if r["seed"].endswith("_hw2") or (v in ("E_emb", "E_elem") and r["seed"] in ("s20261106", "s20261110", "s20261111")):
            continue
        lab = v if v != "dose_E_emb" else r["name"]
        out.setdefault(lab, []).append((e.get("rho", e.get("injected")), *new_efficacy(v, r["seed"], e["per_family"], r["name"])))
    for v, x in out.items():
        a, b = [i[0] for i in x], [i[1] for i in x]
        pf = [q for i in x for q in i[2].values()]
        ab = [1 - sum(abs(1 - q) for q in i[2].values()) / 3 for i in x]
        fm = lambda y: f"{sum(y) / len(y):.4f} [{min(y):.4f}, {max(y):.4f}]"  # noqa: E731
        print(f"{v:22s} {len(x)} rho {fm(a)} -> {fm(b)}; per family {min(pf):.3f} to {max(pf):.3f}; {len(ab)}")
    mixed_models()


if __name__ == "__main__":
    main()
