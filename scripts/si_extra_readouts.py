"""SI extra read-outs: post hoc, descriptive, enter no verdict. No model is loaded or run.

Run:  envs/mace/.venv/Scripts/python.exe -I scripts/si_extra_readouts.py
Writes results/si/extra_readouts.json (deterministic: no timestamps, no host names) and prints a summary.
Reads only stored outputs (results/fingerprint, results/edits_initial, data/processed/selections) and reuses the
frozen functions of scripts/fingerprint_analyse.py (load, ok, excess constants) and
scripts/fingerprint_h2_residual.py (fit_rms). Nothing else is written.

Items
 1 ce_eu_deltas            delta and Delta of Ce, Eu, Gd in every HYPOTHESIS-1 model pair and family
 2 eu_ii_negative_control  EuO, EuS, EuF2 first-shell distance per MACE model, Eu POTCAR convention
 3 audit_chance_baseline   Appendix-A hit rate of the HYPOTHESIS-5 audit against a hypergeometric null
 4 collateral_by_anion     non-Yb force RMSE (S_edit_test, S_val) split by anion class of the frame
 5 h2_force_filtered       HYPOTHESIS-2 residual RMS ratio without frames of large DFT force
"""
import ast
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_analyse as t10  # noqa: E402
import fingerprint_h2_residual as h2  # noqa: E402

OUT_DIR = ROOT / "results" / "si"
OUT_FILE = OUT_DIR / "extra_readouts.json"
SP = ROOT / "results" / "edits_initial" / "sp"
LABEL = "post hoc, descriptive, enters no verdict"
SYM = None


def symbols():
    global SYM
    if SYM is None:
        from ase.data import chemical_symbols
        SYM = chemical_symbols
    return SYM


def jload(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ item 1
def item1(h1_all):
    out = {"label": LABEL,
           "source": "results/fingerprint/analysis.json, H1 (MACE = M_MP vs M_OMAT; eqV2-S, Nequix = replication pairs; "
                     "SevenNet = supporting pair, outside the verdict)",
           "definitions": {"delta": "d(model a) - d(model b) in A, a = MPtrj-only model, b = OMat24-only model",
                           "Delta": "delta(Ln) minus linear interpolation in Z between the nearest clean lanthanides "
                                    "present on each side (frozen function t10.excess); null if one side has none",
                           "clean_lanthanides": sorted(t10.CLEAN, key=t10.Z.get),
                           "clean_max_abs_Delta": "max |Delta| over clean members of the family with a computable Delta"},
           "pairs": {}}
    for pair, h in h1_all.items():
        po = {"verdict_of_pair_for_reference": h["verdict"], "families": {}}
        for fam in t10.FAMILIES:
            v = h["families"].get(fam)
            if v is None:
                po["families"][fam] = {"status": "family dropped in this pair"}
                continue
            mem = v["members"]
            clean = [ln for ln in mem if ln in t10.CLEAN]
            clean_D = {ln: mem[ln]["Delta"] for ln in clean if mem[ln]["Delta"] is not None}
            argmax = max(clean_D, key=lambda ln: abs(clean_D[ln])) if clean_D else None
            fo = {"members_in_series": list(mem),
                  "Yb": {"delta": mem["Yb"]["delta"], "Delta": mem["Yb"]["Delta"], "rank_Yb": v["rank_Yb"],
                         "ranked_set_size": v["size"]},
                  "clean_max_abs_Delta": (abs(clean_D[argmax]) if argmax else None),
                  "clean_max_abs_Delta_at": argmax,
                  "n_clean_with_Delta": len(clean_D),
                  "clean_delta_min_max": [min(mem[ln]["delta"] for ln in clean), max(mem[ln]["delta"] for ln in clean)],
                  "ln": {}}
            for ln in ("Ce", "Eu", "Gd"):
                if ln not in mem:
                    fo["ln"][ln] = {"status": "not in this family's S_exp series (no COD entry or run), nothing to report"}
                    continue
                m = mem[ln]
                rec = {"delta": m["delta"], "Delta": m["Delta"], "delta_vol_pct": m.get("delta_vol_pct"),
                       "Delta_vol_pct": m.get("Delta_vol_pct"), "left_neighbour": m["left"], "right_neighbour": m["right"],
                       "ratio_Delta_to_Delta_Yb": (m["Delta"] / mem["Yb"]["Delta"] if m["Delta"] is not None else None)}
                if m["Delta"] is None:
                    miss = [s for s, nb in (("lower-Z", m["left"]), ("higher-Z", m["right"])) if nb is None]
                    present = sorted((x for x in mem if x in t10.CLEAN), key=t10.Z.get)
                    rec["why_Delta_null"] = (f"no clean lanthanide on the {' and '.join(miss)} side of {ln} in this family; "
                                             f"clean members present: {present}. Delta needs a clean neighbour on each side.")
                rec["abs_delta_over_clean_max_abs_Delta"] = (abs(m["delta"]) / fo["clean_max_abs_Delta"]
                                                             if fo["clean_max_abs_Delta"] else None)
                fo["ln"][ln] = rec
            po["families"][fam] = fo
        out["pairs"][pair] = po
    mace_ce = out["pairs"]["MACE"]["families"]["LnVO4_zircon"]["ln"]["Ce"]
    out["reviewer_note_check"] = {"MACE_LnVO4_delta_Ce_A": mace_ce["delta"], "Delta_Ce": mace_ce["Delta"],
                                  "why": mace_ce.get("why_Delta_null")}
    return out


# ------------------------------------------------------------------ item 2
def item2(shells, res):
    macem = ("mace_mp", "mace_mpa", "mace_omat")

    def rows_for(keys):
        rows = {}
        for k in sorted(keys):
            s = shells[k]
            r = {"formula": s["formula"], "sets": s["sets"], "labels": s["labels"], "centre": s["centre"],
                 "anion": s["x"], "n_pairs": len(s["pairs"]), "n_atoms": s["n_atoms"], "n_centre": s["n_centre"],
                 "cn_mean": s["cn_mean"], "d_exp_A": s["d_exp"], "models": {}}
            for m in res:
                if k in res[m]:
                    rr = res[m][k]
                    r["models"][m] = {"d_A": rr["d"], "d_minus_exp_A": rr["d"] - s["d_exp"], "converged": rr["converged"],
                                      "steps": rr["steps"], "fmax_final": rr["fmax_final"], "error": rr["error"]}
            if all(m in r["models"] for m in macem):
                d = {m: r["models"][m]["d_A"] for m in macem}
                r["pairwise_A"] = {"mace_mp_minus_mace_omat": d["mace_mp"] - d["mace_omat"],
                                   "mace_mpa_minus_mace_omat": d["mace_mpa"] - d["mace_omat"],
                                   "mace_mp_minus_mace_mpa": d["mace_mp"] - d["mace_mpa"]}
                r["abs_err_A"] = {m: abs(r["models"][m]["d_minus_exp_A"]) for m in macem}
                r["closest_to_experiment"] = min(macem, key=lambda m: r["abs_err_A"][m])
            rows[k] = r
        return rows

    ii = [k for k, s in shells.items() if s["centre"] == "Eu" and "S_II" in s["sets"]]
    iii = [k for k, s in shells.items() if s["centre"] == "Eu" and "S_exp" in s["sets"]]
    return {
        "label": LABEL,
        "selection_rule": "all compounds with centre Eu in set S_II of results/fingerprint/inputs/shells.json "
                          "(Eu(II): EuO, EuS, EuF2). MOF_Eu (S_MOF) and the S_exp Eu rows are Eu(III) and are not in this list.",
        "method": "d = mean over fixed (Eu, X) pair vectors of the relaxed cell, as in fingerprint_analyse.load / "
                  "fingerprint_inputs.pair_distances (frozen function, reused through t10.load)",
        "models_with_records": sorted({m for k in ii for m in res if k in res[m]}),
        "eu_ii": rows_for(ii),
        "eu_iii_reference_S_exp": rows_for(iii),
        "eu_potcar_convention": {
            "MPtrj (MP, VASP PBE 52)": "Eu, POTCAR date 08Apr2002",
            "sAlex (Alexandria PBE)": "Eu, POTCAR date 08Apr2002 (data/raw/alexandria_potcar_pbe.dat line 23)",
            "OMat24 (VASP PBE 54)": "Eu, POTCAR date 23Dec2003",
            "same_symbol_in_MP_and_OMat24": True,
            "identical_POTCAR_file": False,
            "listed_in_OMat24_Appendix_A_as_changed": True,
            "valence_treatment": "Both datasets use the plain `Eu` symbol, not an integer-suffix variant (Eu_2, Eu_3). "
                                 "An earlier project note reads this as 4f in valence (a judgement); "
                                 "no project file gives the valence electron count of the POTCAR, so that reading is not "
                                 "verified from a POTCAR header.",
            "sources": ["OMat24 paper (arXiv 2410.12771), Appendix A: the POTCARs that differ between MP and OMat24",
                        "data/raw/alexandria_potcar_pbe.dat line 23"],
            "statement": "Eu has the same VASP symbol (same valence treatment by name) in MP and OMat24 but a different POTCAR "
                         "date, and Appendix A of the OMat24 paper lists it as changed. It is therefore a minor-change element, "
                         "not an identical-POTCAR element; this differs from the wording 'same pseudopotential' if that implies "
                         "an identical file.",
        },
    }


# ------------------------------------------------------------------ item 3
def appendix_a_from_audit_script():
    tree = ast.parse((ROOT / "scripts" / "edits_initial_audit.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "APPENDIX_A" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise RuntimeError("APPENDIX_A not found in edits_initial_audit.py")


def hyper_tail(N, K, n, k_obs):
    pmf = lambda x: math.comb(K, x) * math.comb(N - K, n - x) / math.comb(N, n)  # noqa: E731
    return {"expected": n * K / N, "observed": k_obs, "P_X_ge_observed": sum(pmf(x) for x in range(k_obs, min(K, n) + 1)),
            "P_X_eq_observed": pmf(k_obs), "pmf": {str(x): pmf(x) for x in range(0, min(K, n) + 1)}}


def item3(lab_probe):
    audit = jload("results/edits_initial/audit.json")["unperturbed"]
    counts = jload("data/processed/selections/mptrj_element_counts.json")["frames_per_element"]
    app_a = appendix_a_from_audit_script()
    audited = sorted(audit["D_el"])
    N = len(audited)
    assert N == audit["n_elements"] == 88
    app_in = sorted(app_a & set(audited))
    K = len(app_in)
    top5, top15 = audit["top5"], audit["top15"]
    obs5 = sum(e in app_a for e in top5)
    obs15 = sum(e in app_a for e in top15)
    assert obs5 == audit["appendix_A_in_top5"] and obs15 == audit["appendix_A_in_top15"]
    sym = symbols()
    paf = np.repeat(np.arange(len(lab_probe["offsets"]) - 1), np.diff(lab_probe["offsets"]))
    probe_frames = {sym[z]: int(len(np.unique(paf[lab_probe["Z"] == z]))) for z in np.unique(lab_probe["Z"])}
    probe_atoms = {sym[z]: int((lab_probe["Z"] == z).sum()) for z in np.unique(lab_probe["Z"])}
    primary = audit["primary"] if "primary" in audit else None
    rows = []
    for i, e in enumerate(top5):
        rows.append({"primary_rank": i + 1, "element": e, "in_appendix_A": e in app_a,
                     "mptrj_frames_containing_element": counts[e], "S_probe_frames_containing_element": probe_frames.get(e),
                     "S_probe_atoms": probe_atoms.get(e), "D_el_meV_A": audit["D_el"][e] * 1000,
                     "log_D_residual": audit["resid"][e]})
    return {
        "label": LABEL,
        "source": "results/edits_initial/audit.json (unperturbed ranking) and the Appendix-A list "
                  "(OMat24 paper, Appendix A; set parsed from scripts/edits_initial_audit.py APPENDIX_A)",
        "N_elements_ranked": N,
        "appendix_A_elements_total": len(app_a),
        "appendix_A_elements_in_ranked_set": K,
        "appendix_A_elements_not_ranked": sorted(app_a - set(audited)),
        "appendix_A_in_ranked_set": app_in,
        "null": "hypergeometric: the top n drawn without replacement from the N ranked elements, K of which are Appendix-A "
                "(an element-agnostic null; it ignores that the ranking is already corrected for MPtrj frame count)",
        "top5": {**hyper_tail(N, K, 5, obs5), "elements": top5, "appendix_A_members": [e for e in top5 if e in app_a]},
        "top15": {**hyper_tail(N, K, 15, obs15), "elements": top15, "appendix_A_members": [e for e in top15 if e in app_a]},
        "top5_table": rows,
        "S_probe_n_frames": int(len(lab_probe["offsets"]) - 1),
        "frame_count_note": "mptrj_frames_containing_element = frames_per_element of "
                            "data/processed/selections/mptrj_element_counts.json (the regression covariate); "
                            "S_probe_frames_containing_element = frames of S_probe with at least one atom of the element",
    }


# ------------------------------------------------------------------ item 4
ANION_RULE = [
    ("fluoride", ["F"]),
    ("oxide", ["O"]),
    ("chloride/bromide/iodide", ["Cl", "Br", "I"]),
    ("sulfide/selenide/telluride", ["S", "Se", "Te"]),
    ("pnictide", ["N", "P", "As", "Sb", "Bi"]),
    ("hydride", ["H"]),
]
CLASSES = [c for c, _ in ANION_RULE] + ["intermetallic/other"]


def anion_class(elements):
    for name, els in ANION_RULE:
        if any(e in elements for e in els):
            return name
    return "intermetallic/other"


def item4():
    sym = symbols()
    analysis = jload("results/edits_initial/analysis.json")["collateral"]
    models = ["E_E0", "E_emb", "E_elem", "E_emb_F", "E_ref"]
    out = {"label": LABEL,
           "rule": {"description": "The frame composition (all atoms of the frame) is classed by the first rule that matches, "
                                   "in this order; the class is the anion family by element presence only (no oxidation-state "
                                   "analysis), so an antimonide such as NiSbYb is a 'pnictide' and a hydroxide is an 'oxide'. "
                                   "No match gives 'intermetallic/other'.",
                    "order": [{"class": c, "any_of": e} for c, e in ANION_RULE] + [{"class": "intermetallic/other", "any_of": "none of the above"}]},
           "atom_selection": "non-Yb atoms (Z != 70) of all frames, as in scripts/edits_initial_analyse.py collateral(); "
                             "every frame of both sets contains Yb",
           "baseline": "E_E0 (identical forces to M_MP; scripts/edits_initial_analyse.py line 218)",
           "rmse": "sqrt(mean over force components of the non-Yb atoms of the class) in meV/A; rise = edit - E_E0",
           "sets": {}}
    for s in ("S_edit_test", "S_val"):
        lab = dict(np.load(SP / "labels" / f"{s}.npz"))
        nf = len(lab["offsets"]) - 1
        paf = np.repeat(np.arange(nf), np.diff(lab["offsets"]))
        cls = np.array([anion_class({sym[z] for z in np.unique(lab["Z"][lab["offsets"][i]:lab["offsets"][i + 1]])})
                        for i in range(nf)])
        non_yb = lab["Z"] != 70
        atom_cls = cls[paf]
        pred = {}
        for m in models:
            p = dict(np.load(SP / m / f"{s}.npz"))
            assert np.array_equal(p["ids"], lab["ids"]) and np.array_equal(p["Z"], lab["Z"])
            pred[m] = ((p["forces"] - lab["forces"]) ** 2).sum(axis=1)  # per-atom summed squared error (eV/A)^2
        mp = dict(np.load(SP / "mace_mp" / f"{s}.npz"))
        identity = float(np.abs(mp["forces"] - dict(np.load(SP / "E_E0" / f"{s}.npz"))["forces"]).max())
        rec = {"n_frames": nf, "n_non_Yb_atoms": int(non_yb.sum()), "max_abs_force_diff_M_MP_vs_E_E0_eV_A": identity,
               "classes": {}}
        tot_sse = {m: 0.0 for m in models}
        tot_n = 0
        for c in CLASSES:
            fm = cls == c
            am = non_yb & (atom_cls == c)
            n = int(am.sum())
            ent = {"n_frames": int(fm.sum()), "n_non_Yb_atoms": n}
            tot_n += n
            if n == 0:
                ent["note"] = "no frames or no non-Yb atoms in this class"
                rec["classes"][c] = ent
                continue
            base_sse = float(pred["E_E0"][am].sum())
            for m in models:
                sse = float(pred[m][am].sum())
                tot_sse[m] += sse
                ent[m] = {"F_rmse_nonYb_meV_A": math.sqrt(sse / (3 * n)) * 1000, "sse_eV2_A2": sse}
                ent[m]["rise_meV_A"] = ent[m]["F_rmse_nonYb_meV_A"] - ent["E_E0"]["F_rmse_nonYb_meV_A"] if m != "E_E0" else 0.0
                ent[m]["delta_sse_vs_E_E0_eV2_A2"] = sse - base_sse
            rec["classes"][c] = ent
        # share of the net SSE change carried by each class (E_emb is the model of the HYPOTHESIS-4 rule)
        for m in models[1:]:
            net = tot_sse[m] - tot_sse["E_E0"]
            for c, ent in rec["classes"].items():
                if m in ent:
                    ent[m]["share_of_net_sse_change"] = (ent[m]["delta_sse_vs_E_E0_eV2_A2"] / net) if net != 0 else None
        # reproduction of the all-frame numbers of results/edits_initial/analysis.json
        chk = {"tolerance_meV_A": 1e-6, "per_model": {}}
        worst = 0.0
        ref_base = analysis[s]["E_E0"]["F_rmse_nonYb_meV_A"]
        for m in models:
            tot = math.sqrt(tot_sse[m] / (3 * tot_n)) * 1000
            ref = analysis[s][m]["F_rmse_nonYb_meV_A"]
            rise_t = tot - math.sqrt(tot_sse["E_E0"] / (3 * tot_n)) * 1000
            rise_r = analysis[s][m]["rise_nonYb_meV_A"]
            d1, d2 = abs(tot - ref), abs(rise_t - rise_r)
            worst = max(worst, d1, d2)
            chk["per_model"][m] = {"pooled_F_rmse_nonYb_meV_A": tot, "analysis_json_F_rmse_nonYb_meV_A": ref,
                                   "pooled_rise_meV_A": rise_t, "analysis_json_rise_meV_A": rise_r,
                                   "abs_diff_rmse": d1, "abs_diff_rise": d2}
        chk["n_non_Yb_atoms_sum_over_classes"] = tot_n
        chk["n_non_Yb_atoms_analysis_json"] = analysis[s]["E_E0"]["n_atoms"]
        chk["max_abs_diff_meV_A"] = worst
        chk["reproduced"] = bool(worst < 1e-6 and tot_n == analysis[s]["E_E0"]["n_atoms"])
        rec["reproduction_of_all_frame_numbers"] = chk
        out["sets"][s] = rec
    return out


# ------------------------------------------------------------------ item 5
def item5():
    import csv
    sym = symbols()
    lab = dict(np.load(SP / "labels" / "S_edit_test.npz"))
    nf = len(lab["offsets"]) - 1
    paf = np.repeat(np.arange(nf), np.diff(lab["offsets"]))
    maxf = np.array([np.abs(lab["forces"][paf == i]).max() for i in range(nf)])
    sid_idx = {str(s): i for i, s in enumerate(lab["ids"])}
    frame_counts = []
    for i in range(nf):
        z = lab["Z"][lab["offsets"][i]:lab["offsets"][i + 1]]
        frame_counts.append({sym[x]: int((z == x).sum()) for x in np.unique(z)})
    with open(ROOT / "results" / "fingerprint" / "h2" / "energies.csv", encoding="utf-8") as fh:
        cache = {(r["sid"], r["variant"]): r for r in csv.DictReader(fh)}
    ref = jload("results/fingerprint/h2/h2.json")
    elements = ref["elements"]
    rows = []
    for sid in lab["ids"]:
        sid = str(sid)
        i = sid_idx[sid]
        for var in ("Yb", "Lu"):
            r = cache[(sid, var)]
            cnt = dict(frame_counts[i])
            if var == "Lu":
                cnt["Lu"] = cnt.get("Lu", 0) + cnt.pop("Yb", 0)
            n = int(r["n_atoms"])
            assert n == sum(cnt.values())
            rows.append({"sid": sid, "var": var, "parent": r["parent_id"], "dE": float(r["E_mp"]) - float(r["E_omat"]),
                         "n": n, "counts": [cnt.get(el, 0) for el in elements], "frame": i})
    assert len(rows) == 2 * nf
    dE = np.array([r["dE"] for r in rows])
    counts = np.array([r["counts"] for r in rows], dtype=float)
    n_atoms = np.array([r["n"] for r in rows], dtype=float)
    is_yb = np.array([r["var"] == "Yb" for r in rows])
    fr = np.array([r["frame"] for r in rows])
    parent = np.array([r["parent"] for r in rows])

    ry, rl, c_full = h2.fit_rms(dE, counts, n_atoms, is_yb)
    full_check = {"rms_yb_meV_atom": ry, "rms_lu_meV_atom": rl, "ratio": ry / rl,
                  "frozen_h2_json": {"rms_yb_meV_atom": ref["rms_yb_meV_atom"], "rms_lu_meV_atom": ref["rms_lu_meV_atom"],
                                     "ratio": ref["ratio"]},
                  "max_abs_diff": max(abs(ry - ref["rms_yb_meV_atom"]), abs(rl - ref["rms_lu_meV_atom"]),
                                      abs(ry / rl - ref["ratio"]))}
    full_check["reproduced_1e-9"] = bool(full_check["max_abs_diff"] < 1e-9)
    # residuals with the constants of the full fit (second variant)
    resid_full_fit = (dE - counts @ c_full) / n_atoms * 1000.0

    out = {"label": LABEL,
           "source": "frames and DFT forces: results/edits_initial/sp/labels/S_edit_test.npz; energies: results/fingerprint/h2/energies.csv "
                     "(cached M_MP and M_OMAT single points of results/fingerprint/h2); fit: scripts/fingerprint_h2_residual.fit_rms (unchanged)",
           "cut_rule": "a frame (and its Yb->Lu copy) is kept if the largest absolute component of its DFT force over all atoms "
                       "is <= the cut; the copy carries the label of its original frame (the Lu copies have no DFT forces)",
           "full_set_reproduction": full_check,
           "n_frames_full": nf, "n_parents_full": int(len(set(parent))),
           "max_force_component_eV_A": {"min": float(maxf.min()), "median": float(np.median(maxf)), "max": float(maxf.max())},
           "cuts": {},
           "bootstrap_ci": None,
           "bootstrap_ci_reason": "not computed: the parent bootstrap of scripts/fingerprint_h2_residual.py is inline code in main(), "
                                  "not a function; only fit_rms is reusable unchanged, so only point values are reported",
           "missing_data": "none: per-frame DFT forces, M_MP and M_OMAT energies of the originals and the copies are all stored"}
    for name, cut in (("none", None), ("cut_50_eV_A", 50.0), ("cut_20_eV_A", 20.0)):
        keep_frame = np.ones(nf, bool) if cut is None else maxf <= cut
        km = keep_frame[fr]
        d = {"cut_eV_A": cut, "n_frames_kept": int(keep_frame.sum()), "n_frames_removed": int((~keep_frame).sum()),
             "n_parents_kept": int(len(set(parent[km]))), "n_rows_kept": int(km.sum())}
        by, bl, c = h2.fit_rms(dE[km], counts[km], n_atoms[km], is_yb[km])
        d["refit_on_kept_frames"] = {"rms_yb_meV_atom": by, "rms_lu_meV_atom": bl, "ratio": by / bl,
                                     "ratio_below_1.5": bool(by / bl < 1.5)}
        ky, kl = resid_full_fit[km & is_yb], resid_full_fit[km & ~is_yb]
        a, b = math.sqrt(float(np.mean(ky ** 2))), math.sqrt(float(np.mean(kl ** 2)))
        d["constants_of_full_fit_kept_frames_only"] = {"rms_yb_meV_atom": a, "rms_lu_meV_atom": b, "ratio": a / b}
        rm = ~km
        if rm.any():
            ry_, rl_ = (math.sqrt(float(np.mean(resid_full_fit[rm & is_yb] ** 2))),
                        math.sqrt(float(np.mean(resid_full_fit[rm & ~is_yb] ** 2))))
            d["removed_frames_with_full_fit_constants"] = {"rms_yb_meV_atom": ry_, "rms_lu_meV_atom": rl_, "ratio": ry_ / rl_}
        out["cuts"][name] = d
    return out


# ------------------------------------------------------------------ main
def sanitize(x):
    if isinstance(x, dict):
        return {str(k): sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def main():
    analysis10 = jload("results/fingerprint/analysis.json")
    shells, res = t10.load()
    lab_probe = dict(np.load(SP / "labels" / "S_probe.npz"))
    result = {"_meta": {"label": LABEL, "script": "scripts/si_extra_readouts.py",
                        "note": "No model is loaded or run. Every item enters no verdict and no frozen rule."},
              "ce_eu_deltas": item1(analysis10["H1"]),
              "eu_ii_negative_control": item2(shells, res),
              "audit_chance_baseline": item3(lab_probe),
              "collateral_by_anion": item4(),
              "h2_force_filtered": item5()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(sanitize(result), indent=1, allow_nan=False) + "\n")

    # ---- summary
    print("== item 1 ce_eu_deltas (MACE)")
    for fam, fo in result["ce_eu_deltas"]["pairs"]["MACE"]["families"].items():
        s = "  " + fam + f": Yb Delta={fo['Yb']['Delta']:.4f} cleanmax|D|={fo['clean_max_abs_Delta']:.4f}"
        for ln, r in fo["ln"].items():
            if "delta" in r:
                s += f" | {ln} d={r['delta']:.4f} D={'null' if r['Delta'] is None else format(r['Delta'], '.4f')}"
        print(s)
    print("== item 2 Eu(II)")
    for k, r in result["eu_ii_negative_control"]["eu_ii"].items():
        print(" ", r["formula"], f"d_exp={r['d_exp_A']:.4f}",
              {m: round(v["d_A"], 4) for m, v in r["models"].items()}, r.get("pairwise_A"))
    print("== item 3", {k: result["audit_chance_baseline"][k] for k in ("N_elements_ranked", "appendix_A_elements_in_ranked_set")},
          {t: (result["audit_chance_baseline"][t]["observed"], round(result["audit_chance_baseline"][t]["expected"], 3),
               round(result["audit_chance_baseline"][t]["P_X_ge_observed"], 4)) for t in ("top5", "top15")})
    for r in result["audit_chance_baseline"]["top5_table"]:
        print("  ", r["primary_rank"], r["element"], r["mptrj_frames_containing_element"], r["S_probe_frames_containing_element"])
    print("== item 4")
    for s, rec in result["collateral_by_anion"]["sets"].items():
        print(" ", s, "reproduced:", rec["reproduction_of_all_frame_numbers"]["reproduced"],
              "max diff", rec["reproduction_of_all_frame_numbers"]["max_abs_diff_meV_A"])
        for c, e in rec["classes"].items():
            if "E_emb" in e:
                print(f"    {c}: frames={e['n_frames']} atoms={e['n_non_Yb_atoms']} MP={e['E_E0']['F_rmse_nonYb_meV_A']:.1f} "
                      f"rise emb={e['E_emb']['rise_meV_A']:.1f} elem={e['E_elem']['rise_meV_A']:.1f} "
                      f"emb_F={e['E_emb_F']['rise_meV_A']:.1f} ref={e['E_ref']['rise_meV_A']:.1f}")
            else:
                print(f"    {c}: frames={e['n_frames']} atoms={e['n_non_Yb_atoms']}")
    print("== item 5", result["h2_force_filtered"]["full_set_reproduction"]["reproduced_1e-9"])
    for k, d in result["h2_force_filtered"]["cuts"].items():
        print(" ", k, d["n_frames_kept"], d["n_parents_kept"], d["refit_on_kept_frames"],
              d["constants_of_full_fit_kept_frames_only"]["ratio"])
    print("wrote", OUT_FILE)


if __name__ == "__main__":
    main()
