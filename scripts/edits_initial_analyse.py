"""Read-out of the edit ladder (rules fixed before the runs).

Run in the MACE env after edits_initial_relax.py and edits_initial_forces.py:
  envs/mace/.venv/Scripts/python.exe -I scripts/edits_initial_analyse.py [--edits E_emb,E_elem,E_emb_F,E_ref]

Inputs: fingerprint-stage runs (results/fingerprint/relax: mace_mp, mace_mpa, mace_omat), edited runs
(results/edits_initial/relax/mace_<edit>), single points (results/edits_initial/sp), shells/anchors (fingerprint-stage inputs),
alignment (results/edits_initial/alignment.json), training summaries (results/edits_initial/train/*_summary.json).
Output: results/edits_initial/analysis.json and a printed summary. Every threshold is the frozen one.

Rules used:
- rho[edit] = 1 - mean Delta(Yb)[edit vs M_OMAT] / mean Delta(Yb)[M_MP vs M_OMAT]. Both means are taken over
  the same families and members: a structure enters only if the edited and the original M_MP relaxations
  both converged (fingerprint-stage choice 10 applied to both). E_E0 changes no force or stress: rho[E_E0] = 0.
- Masked edits (E_emb, E_elem, E_emb_F) change no Yb-free prediction (unit test; spot check below), so
  their Yb-free structures take M_MP's fingerprint-stage run. E_ref is relaxed everywhere.
- HYPOTHESIS-9: conditional on condition 1 of HYPOTHESIS-1 (mean Delta(Yb) >= 0.02 A) and rho[E_elem] >= 0.5;
  supported if rho[E_emb] >= 0.7 rho[E_elem]; refuted if rho[E_emb] < 0.3 rho[E_elem].
- HYPOTHESIS-4: conditional on condition 1; supported if rho[E_emb] >= 0.7 and the non-Yb force RMSE vs DFT
  rises by <= 10 meV/A on both S_edit-test and S_val; refuted if rho[E_emb] < 0.3 or a rise > 30 meV/A.
- E_ref collateral (reported): force RMSE change vs DFT on Yb-free S_probe frames; RMS force difference
  E_ref vs M_MP on S_MOF (no DFT; an upper bound on any DFT-RMSE rise); thresholds 10 and 30 meV/A.
- Step 4 (descriptive): relative shifts s = (d_edit - d_MP) / d_MP.
"""
import argparse
import json
import math
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_analyse as t10  # noqa: E402
from fingerprint_inputs import pair_distances  # noqa: E402

# EDITS_INITIAL_RESULTS overrides the folder (smoke tests only).
OUT = pathlib.Path(os.environ.get("EDITS_INITIAL_RESULTS", ROOT / "results" / "edits_initial"))
REL12 = OUT / "relax"
SP = OUT / "sp"
G = pathlib.Path("external_data")
SEED = 20261106
N_BOOT = 10_000
SESOI = t10.SESOI
MASKED = ("E_emb", "E_elem", "E_emb_F")
MP, OM, MPA = "mace_mp", "mace_omat", "mace_mpa"


# ---------------------------------------------------------------- relaxation results
def load_edit(edit, shells, res, frames_have_yb):
    """Records for mace_<edit>; masked edits take M_MP's record for Yb-free structures."""
    from ase.io import read
    m = f"mace_{edit}"
    out = {}
    log = REL12 / f"{m}.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = r["key"]
            sh = shells[k]
            a = read(REL12 / m / f"{k}.extxyz")
            d, _ = pair_distances(a.get_scaled_positions(wrap=False), np.asarray(a.cell), sh["pairs"],
                                  np.asarray(sh["ref_vectors"]))
            r["d"] = float(d.mean())
            r["vol_per_atom"] = a.get_volume() / len(a)
            out[k] = r
    if edit in MASKED:
        for k, r in res[MP].items():
            if not frames_have_yb[k] and k not in out:
                out[k] = {**r, "model": m, "from_M_MP": True}
    return out


def paired(res, a, b):
    """Copy of res where a structure counts as converged for a (and b) only if it converged for both."""
    out = {m: dict(v) for m, v in res.items()}
    for k in set(res.get(a, {})) | set(res.get(b, {})):
        if not (t10.ok(res, a, k) and t10.ok(res, b, k)):
            for m in (a, b):
                if k in out.get(m, {}):
                    out[m][k] = {**out[m][k], "converged": False}
    return out


def family_delta_yb(h1):
    return {f: v["members"]["Yb"]["Delta"] for f, v in h1["families"].items()}


_DRAWS = None


def draws(shells):
    """Bootstrap draws over structures, shared by every edit so that rho values
    and the HYPOTHESIS-9 ratio are paired. [choice] Unit = an S_exp compound: within each family the Yb
    member is kept and the clean members (the possible interpolation neighbours) are resampled with
    replacement; Delta(Yb) is recomputed from the nearest drawn clean neighbour on each side. A family with
    no drawn neighbour on one side drops from that resample; a resample with no family left is discarded."""
    global _DRAWS
    if _DRAWS is None:
        fam = t10.exp_family_index(shells)
        rng = np.random.default_rng(SEED)
        cands = {f: sorted(ln for ln in fam[f] if ln in t10.CLEAN) for f in t10.FAMILIES}
        _DRAWS = [{f: {cands[f][i] for i in rng.integers(0, len(cands[f]), size=len(cands[f]))}
                   for f in t10.FAMILIES} for _ in range(N_BOOT)]
    return _DRAWS


def boot_mean_delta(h1, draw_list, fams):
    """Per resample: {family: Delta(Yb)} recomputed on the drawn clean members (None if not computable)."""
    out = []
    for dr in draw_list:
        row = {}
        for f in fams:
            mem = h1["families"][f]["members"]
            delta = {ln: v["delta"] for ln, v in mem.items() if ln == "Yb" or ln in dr[f] or ln not in t10.CLEAN}
            row[f] = t10.excess(delta, "Yb")[0]
        out.append(row)
    return out


def boot_rho(b_edit, b_mp, fams):
    vals = []
    for e, m in zip(b_edit, b_mp):
        ok_f = [f for f in fams if e[f] is not None and m[f] is not None]
        vals.append(1 - np.mean([e[f] for f in ok_f]) / np.mean([m[f] for f in ok_f]) if ok_f else np.nan)
    return np.array(vals)


def rho(shells, res, edit_model, counts):
    pr = paired(res, edit_model, MP)
    h_edit = t10.hypothesis1(shells, pr, edit_model, OM, counts)
    h_mp = t10.hypothesis1(shells, pr, MP, OM, counts)
    if "mean_Delta_Yb" not in h_edit or "mean_Delta_Yb" not in h_mp:
        return {"verdict": "not computable", "edit": h_edit.get("verdict"), "mp": h_mp.get("verdict")}
    de, dm = family_delta_yb(h_edit), family_delta_yb(h_mp)
    fams = sorted(set(de) & set(dm))
    me, mm = float(np.mean([de[f] for f in fams])), float(np.mean([dm[f] for f in fams]))
    out = {"rho": 1 - me / mm, "mean_Delta_Yb_edit": me, "mean_Delta_Yb_MP": mm, "families": fams,
           "per_family": {f: {"Delta_Yb_edit": de[f], "Delta_Yb_MP": dm[f], "rho": 1 - de[f] / dm[f]} for f in fams},
           "dropped_families_edit": h_edit["dropped_families"], "excluded_edit": h_edit["excluded"],
           "rank_Yb_edit": {f: v["rank_Yb"] for f, v in h_edit["families"].items()}, "p_edit": h_edit.get("p")}
    out["per_family_rho_range"] = [min(v["rho"] for v in out["per_family"].values()),
                                   max(v["rho"] for v in out["per_family"].values())]
    dl = draws(shells)
    be, bm = boot_mean_delta(h_edit, dl, fams), boot_mean_delta(h_mp, dl, fams)
    boot = boot_rho(be, bm, fams)
    good = np.isfinite(boot)
    out["rho_ci95"] = [float(np.percentile(boot[good], 2.5)), float(np.percentile(boot[good], 97.5))] if good.any() else None
    out["boot_discarded_fraction"] = float(1 - good.mean())
    out["boot_distinct_values"] = int(len(np.unique(np.round(boot[good], 12))))
    out["_boot"], out["_boot_edit"], out["_boot_mp"] = boot, be, bm
    return out


# ---------------------------------------------------------------- single points
def load_sp(model, set_name):
    p = SP / model / f"{set_name}.npz"
    return dict(np.load(p, allow_pickle=False)) if p.exists() else None


def force_rmse(pred, lab, atom_mask, frame_mask=None):
    """RMS over force components of the selected atoms, in meV/A."""
    sel = atom_mask.copy()
    if frame_mask is not None:
        per_atom_frame = np.repeat(np.arange(len(lab["offsets"]) - 1), np.diff(lab["offsets"]))
        sel &= frame_mask[per_atom_frame]
    diff = pred["forces"][sel] - lab["forces"][sel]
    return float(np.sqrt(np.mean(diff ** 2)) * 1000), int(sel.sum())


def frame_has_yb(d):
    per_atom_frame = np.repeat(np.arange(len(d["offsets"]) - 1), np.diff(d["offsets"]))
    has = np.zeros(len(d["offsets"]) - 1, bool)
    has[per_atom_frame[d["Z"] == 70]] = True
    return has


def parent_disjoint_mask(lab_ids):
    """S_val frames whose OMat24 parent is in none of S_edit-train/val/test."""
    from ase.io import read
    parents = set()
    for s in ("S_edit_train", "S_edit_val", "S_edit_test"):
        parents |= {str(a.info["parent_id"]) for a in read(G / "omat24" / "sets" / f"{s}.extxyz", ":")}
    sval = {str(a.info["sid"]): str(a.info["parent_id"]) for a in read(G / "omat24" / "sets" / "S_val.extxyz", ":")}
    return np.array([sval[i] not in parents for i in lab_ids])


def collateral(models):
    """Non-Yb force RMSE vs DFT on S_edit-test and S_val (+ parent-disjoint subset), per model."""
    out = {}
    pd_mask = None
    for s in ("S_edit_test", "S_val"):
        lab = load_sp("labels", s)
        if lab is None:
            out[s] = {"status": "labels missing"}
            continue
        non_yb = lab["Z"] != 70
        if s == "S_val":
            pd_mask = parent_disjoint_mask(lab["ids"])
        out[s] = {"n_frames": int(len(lab["ids"]))}
        for m in models:
            pred = load_sp(m, s)
            if pred is None:
                continue
            assert np.array_equal(pred["ids"], lab["ids"]) and np.array_equal(pred["Z"], lab["Z"]), \
                f"{m} {s}: frames or atoms differ from labels"
            r, n = force_rmse(pred, lab, non_yb)
            out[s][m] = {"F_rmse_nonYb_meV_A": r, "n_atoms": n,
                         "F_rmse_Yb_meV_A": force_rmse(pred, lab, ~non_yb)[0]}
            if s == "S_val":
                out[s][m]["F_rmse_nonYb_parent_disjoint_meV_A"] = force_rmse(pred, lab, non_yb, pd_mask)[0]
        if s == "S_val":
            out[s]["n_parent_disjoint_frames"] = int(pd_mask.sum())
        base = out[s].get("E_E0") or out[s].get(MP)
        for m in models:
            if m in out[s] and base is not None:
                out[s][m]["rise_nonYb_meV_A"] = out[s][m]["F_rmse_nonYb_meV_A"] - base["F_rmse_nonYb_meV_A"]
                if s == "S_val":
                    out[s][m]["rise_nonYb_parent_disjoint_meV_A"] = (
                        out[s][m]["F_rmse_nonYb_parent_disjoint_meV_A"] - base["F_rmse_nonYb_parent_disjoint_meV_A"])
    return out


def energy_readout(models):
    """Per-atom energy RMSE (meV/atom) vs the aligned labels of S_edit-test and S_val (matched by sid)."""
    from ase.io import read
    out = {}
    for s, f in (("S_edit_test", "S_edit_test_aligned.extxyz"), ("S_val", "S_val_aligned.extxyz")):
        p = G / "edits_initial" / f
        if not p.exists():
            continue
        al = {str(a.info["sid"]): (a.info["REF_energy"], len(a)) for a in read(p, ":")}
        out[s] = {"n_aligned_frames": len(al)}
        for m in models:
            pred = load_sp(m, s)
            if pred is None:
                continue
            err = [(e - al[i][0]) / al[i][1] for i, e in zip(pred["ids"], pred["energy"]) if i in al]
            out[s][m] = float(np.sqrt(np.mean(np.square(err))) * 1000)
    return out


def probe_and_mof(models):
    """S_probe: force RMSE vs DFT (Yb-free / Yb frames); masked-edit identity spot check; S_MOF vs M_MP."""
    out = {"S_probe": {}, "S_MOF": {}, "identity_check": {}}
    lab = load_sp("labels", "S_probe")
    mp_probe, mp_mof = load_sp(MP, "S_probe"), load_sp(MP, "S_MOF")
    if lab is not None:
        has = frame_has_yb(lab)
        allat = np.ones(len(lab["Z"]), bool)
        for m in models:
            pred = load_sp(m, "S_probe")
            if pred is None:
                continue
            out["S_probe"][m] = {"F_rmse_Ybfree_frames_meV_A": force_rmse(pred, lab, allat, ~has)[0],
                                 "F_rmse_Yb_frames_meV_A": force_rmse(pred, lab, allat, has)[0],
                                 "n_Ybfree_frames": int((~has).sum())}
        base = out["S_probe"].get(MP)
        for m, v in out["S_probe"].items():
            if base:
                v["rise_Ybfree_meV_A"] = v["F_rmse_Ybfree_frames_meV_A"] - base["F_rmse_Ybfree_frames_meV_A"]
        if mp_probe is not None:
            per_atom_frame = np.repeat(np.arange(len(lab["offsets"]) - 1), np.diff(lab["offsets"]))
            free_atoms = ~has[per_atom_frame]
            for m in MASKED + ("E_E0",):
                pred = load_sp(m, "S_probe")
                if pred is not None:
                    out["identity_check"][m] = float(np.abs(pred["forces"][free_atoms] - mp_probe["forces"][free_atoms]).max())
    for m in models:
        pred = load_sp(m, "S_MOF")
        if pred is not None and mp_mof is not None and m != MP:
            out["S_MOF"][m] = {"F_rms_diff_vs_MP_meV_A": float(np.sqrt(np.mean((pred["forces"] - mp_mof["forces"]) ** 2)) * 1000)}
    return out


def band(x, lo=10.0, hi=30.0):
    return None if x is None else ("<= 10" if x <= lo else "> 30" if x > hi else "10-30")


# ---------------------------------------------------------------- step 4
def yb_classes(shells):
    exp_yb = [k for k, s in shells.items() if "S_exp" in s["sets"] and s["centre"] == "Yb"]
    held_iii = sorted({k for k, s in shells.items() if s["centre"] == "Yb" and s["valence"] == "III"
                       and k not in exp_yb and ({"S_pair", "S_II", "S_held"} & set(s["sets"]))})
    yb_ii = sorted({k for k, s in shells.items() if s["centre"] == "Yb" and s["valence"] == "II"
                    and ({"S_pair", "S_II"} & set(s["sets"]))})
    return exp_yb, held_iii, yb_ii


def boot_mean(x, rng):
    x = np.asarray(x)
    if len(x) == 0:
        return None
    b = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def step4(shells, res, m):
    exp_yb, held_iii, yb_ii = yb_classes(shells)
    both = lambda k: t10.ok(res, m, k) and t10.ok(res, MP, k)  # noqa: E731
    s = {k: (res[m][k]["d"] - res[MP][k]["d"]) / res[MP][k]["d"] for k in set(exp_yb + held_iii + yb_ii) if both(k)}
    shift_A = {k: res[m][k]["d"] - res[MP][k]["d"] for k in s}
    out = {"s_exp": {shells[k]["formula"]: s.get(k) for k in exp_yb}}
    se = [s[k] for k in exp_yb if k in s]
    if len(se) < len(exp_yb):
        out["note"] = "an S_exp Yb member did not converge for the edit or M_MP"
    if not se:
        return {**out, "verdict": "not computable"}
    S = float(np.mean(se))
    out["S"] = S
    out["S_leave_one_out"] = [float(np.mean([x for j, x in enumerate(se) if j != i])) for i in range(len(se))] if len(se) > 1 else None
    guard_A = abs(float(np.mean([shift_A[k] for k in exp_yb if k in shift_A])))
    out["guard_mean_abs_shift_A"] = guard_A
    out["guard_passes"] = guard_A >= SESOI
    rng = np.random.default_rng(SEED)
    for name, keys in (("III", held_iii), ("II", yb_ii)):
        v = [s[k] for k in keys if k in s]
        mean = float(np.mean(v)) if v else None
        out[f"held_{name}"] = {
            "n": len(v), "n_total": len(keys), "not_used": [k for k in keys if k not in s],
            "mean_s": mean, "mean_s_ci95": boot_mean(v, rng),
            "frac_sign_of_S": float(np.mean([np.sign(x) == np.sign(S) for x in v])) if v else None,
            "ratio": (mean / S) if (v and out["guard_passes"]) else None,
            "per_compound": {shells[k]["formula"] + f" [{k}]": s[k] for k in keys if k in s}}
    out["r_III"], out["r_II"] = out["held_III"]["ratio"], out["held_II"]["ratio"]
    pairs = {}
    rows = t10.pair_errors(shells, res, [m, MP])
    for anion in ("O", "S", "Se"):
        k2, k3 = rows[f"{anion}:Yb(II)"]["key"], rows[f"{anion}:Yb(III)"]["key"]
        pairs[anion] = (s[k2] / s[k3]) if (k2 in s and k3 in s and s[k3] != 0) else None
    out["per_pair_ratio_II_over_III"] = pairs
    ci = out["held_II"]["mean_s_ci95"]
    out["framing_flag_two_block"] = bool(out["guard_passes"] and out["held_II"]["mean_s"] is not None and (
        np.sign(out["held_II"]["mean_s"]) != np.sign(S) or (ci is not None and ci[0] <= 0 <= ci[1])))
    return out


def crossing(shells, res, m):
    """Edited vs original M_MP against experiment, per valence class.
    S_pair: the HYPOTHESIS-6 pattern (every Yb(III) member closer for the edit, every Yb(II) member closer for
    M_MP, margins); S_valence (all 52 Yb compounds, S_pair included): majority per class (HYPOTHESIS-7 form)."""
    # Roles: M_MP takes the "MP" slot and the edit the "OMAT" slot, so "all_III_OMAT_closer" means the edit is
    # closer on every Yb(III) member and "all_II_MP_closer" means M_MP stays closer on every Yb(II) member.
    out = {"S_pair": t10.hypothesis6(shells, res, MP, m)}
    out["S_pair"].pop("rows", None)
    out["S_pair"]["rows_abs_err"] = {lab: {"edit": v[f"a_{m}"], "M_MP": v[f"a_{MP}"]}
                                     for lab, v in t10.pair_errors(shells, res, [m, MP]).items()}
    keys = [k for k, s in shells.items() if "S_valence" in s["sets"] and s["centre"] == "Yb"]
    for cls in ("II", "III"):
        cs = [k for k in keys if shells[k]["valence"] == cls and t10.ok(res, m, k) and t10.ok(res, MP, k)]
        a_e = {k: abs(res[m][k]["d"] - shells[k]["d_exp"]) for k in cs}
        a_m = {k: abs(res[MP][k]["d"] - shells[k]["d_exp"]) for k in cs}
        n_e = sum(a_e[k] < a_m[k] for k in cs)
        n_m = sum(a_m[k] < a_e[k] for k in cs)
        out[cls] = {"n": len(cs), "n_edit_closer": int(n_e), "n_MP_closer": int(n_m),
                    "better": "edit" if n_e > len(cs) / 2 else "M_MP" if n_m > len(cs) / 2 else None,
                    "mean_signed_err_edit": float(np.mean([res[m][k]["d"] - shells[k]["d_exp"] for k in cs])) if cs else None,
                    "mean_signed_err_MP": float(np.mean([res[MP][k]["d"] - shells[k]["d_exp"] for k in cs])) if cs else None}
    return out


def central_table(shells, res, anchors, models):
    """Signed d - d_exp (A) for the Yb members of S_exp, the six S_pair members and the Yb compounds of S_II;
    DFT anchors by source."""
    keys = [k for k, s in shells.items() if s["centre"] == "Yb" and ({"S_exp", "S_pair", "S_II"} & set(s["sets"]))]
    table = {}
    for k in keys:
        s = shells[k]
        row = {}
        for m in models:
            row[m] = (res[m][k]["d"] - s["d_exp"]) if t10.ok(res, m, k) else None
        for a in anchors:
            if a.get("cod_id") == k and a.get("status") == "ok" and a.get("d_dft") is not None:
                row[f"DFT_{a['source']}"] = a["d_dft"] - s["d_exp"]
        table[f"{s['formula']} [{k}]"] = row
    return table


def no_nan(x):
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    if isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
        return None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


# ---------------------------------------------------------------- main
def main():
    from ase.io import read
    ap = argparse.ArgumentParser()
    ap.add_argument("--edits", default="E_emb,E_elem,E_emb_F,E_ref")
    args = ap.parse_args()
    edits = [e for e in args.edits.split(",") if e]

    shells, res = t10.load()
    anchors = json.loads((t10.INP / "anchors.json").read_text(encoding="utf-8"))
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]
    has_yb = {str(a.info["key"]): "Yb" in a.get_chemical_symbols() for a in read(t10.INP / "inputs.extxyz", ":")}
    for e in edits:
        res[f"mace_{e}"] = load_edit(e, shells, res, has_yb)

    h1_mp = t10.hypothesis1(shells, res, MP, OM, counts)
    cond1 = bool(h1_mp.get("cond1"))
    analysis = {"cond1_HYPOTHESIS_1": cond1, "mean_Delta_Yb_MP": h1_mp.get("mean_Delta_Yb"),
                "rho": {"E_E0": {"rho": 0.0, "note": "by construction: E_E0 changes no force or stress"}}}
    for e in edits:
        analysis["rho"][e] = rho(shells, res, f"mace_{e}", counts)
    r = {e: analysis["rho"][e].get("rho") for e in edits}

    # HYPOTHESIS-9
    h9 = {"rho_E_emb": r.get("E_emb"), "rho_E_elem": r.get("E_elem")}
    if r.get("E_emb") is None or r.get("E_elem") is None:
        h9["verdict"] = "incomplete"
    else:
        ratio = r["E_emb"] / r["E_elem"]
        h9["ratio"] = ratio
        # Paired bootstrap on the families kept for both edits (same draws for both).
        re_, rl_ = analysis["rho"]["E_emb"], analysis["rho"]["E_elem"]
        fams = sorted(set(re_["families"]) & set(rl_["families"]))
        h9["families"] = fams
        b_emb = boot_rho(re_["_boot_edit"], re_["_boot_mp"], fams)
        b_elem = boot_rho(rl_["_boot_edit"], rl_["_boot_mp"], fams)
        b = b_emb / b_elem
        b = b[np.isfinite(b)]
        h9["ratio_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None
        v = "supported" if ratio >= 0.7 else "refuted" if ratio < 0.3 else "inconclusive"
        if r["E_elem"] < 0.5:
            # [choice] The frozen condition rho[E_elem] >= 0.5 gates the rule; below it the ratio is reported only.
            h9["verdict"] = f"not evaluable (rho[E_elem] < 0.5); ratio reported ({v} by the thresholds alone)"
        elif not cond1:
            h9["verdict"] = f"exploratory ({v}; condition 1 of HYPOTHESIS-1 not met)"
        else:
            h9["verdict"] = v
    analysis["HYPOTHESIS_9"] = h9

    # Single points
    sp_models = [MP, "E_E0"] + edits
    analysis["collateral"] = collateral(sp_models)
    analysis["energy_readout_meV_atom"] = energy_readout(sp_models)
    analysis.update(probe_and_mof(sp_models))

    # HYPOTHESIS-4
    h4 = {"rho_E_emb": r.get("E_emb")}
    rises = [analysis["collateral"].get(s, {}).get("E_emb", {}).get("rise_nonYb_meV_A") for s in ("S_edit_test", "S_val")]
    h4["rise_S_edit_test"], h4["rise_S_val"] = rises
    if r.get("E_emb") is None or any(x is None for x in rises):
        h4["verdict"] = "incomplete"
    else:
        sup = r["E_emb"] >= 0.7 and all(x <= 10 for x in rises)
        ref = r["E_emb"] < 0.3 or any(x > 30 for x in rises)
        v = "supported" if sup else "refuted" if ref else "inconclusive"
        h4["verdict"] = v if cond1 else f"exploratory ({v}; condition 1 of HYPOTHESIS-1 not met)"
    analysis["HYPOTHESIS_4"] = h4

    # E_ref collateral bands
    if "E_ref" in edits:
        analysis["E_ref_collateral"] = {
            "S_probe_Ybfree_rise_meV_A": analysis["S_probe"].get("E_ref", {}).get("rise_Ybfree_meV_A"),
            "S_MOF_rms_diff_meV_A": analysis["S_MOF"].get("E_ref", {}).get("F_rms_diff_vs_MP_meV_A")}
        for k in list(analysis["E_ref_collateral"]):
            analysis["E_ref_collateral"][k + "_band"] = band(analysis["E_ref_collateral"][k])

    # Step 4 and crossing (the conditioning is applied in the text; reported here)
    analysis["step4_conditioned_on"] = {"cond1": cond1, "rho_E_emb_or_E_elem_positive":
                                        any((r.get(e) or 0) > 0 for e in ("E_emb", "E_elem"))}
    analysis["step4"] = {e: step4(shells, res, f"mace_{e}") for e in edits}
    analysis["crossing_edit_vs_MP"] = {e: crossing(shells, res, f"mace_{e}") for e in edits}
    analysis["central_table_signed_d_minus_exp"] = central_table(
        shells, res, anchors, [MP, MPA, OM] + [f"mace_{e}" for e in edits if e != "E_emb_F"])

    # E_emb_F: cosine between the full and the force-only Yb row updates
    tr = OUT / "train"
    try:
        u = np.array(json.loads((tr / "E_emb_summary.json").read_text(encoding="utf-8"))["yb_row_update"])
        v = np.array(json.loads((tr / "E_emb_F_summary.json").read_text(encoding="utf-8"))["yb_row_update"])
        analysis["E_emb_F_cosine_row_update"] = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    except (FileNotFoundError, KeyError):
        analysis["E_emb_F_cosine_row_update"] = None
    analysis["training"] = {}
    for e in edits:
        p = tr / f"{e}_summary.json"
        if p.exists():
            sm = json.loads(p.read_text(encoding="utf-8"))
            analysis["training"][e] = {k: sm.get(k) for k in ("best_epoch", "best_val_loss", "start_val_loss",
                                                                "stop_reason", "hours")}
    ec = OUT / "exit_codes.json"
    analysis["exit_codes"] = json.loads(ec.read_text(encoding="utf-8")) if ec.exists() else None
    code = (analysis["exit_codes"] or {}).get("E_ref")
    analysis["E_ref_status"] = (None if code is None else "finished" if code == 0 else
                                "missing (48 h cap); frozen fallback: ladder reference = E_elem" if code == 124
                                else f"failed (exit {code})")
    analysis["convergence"] = {f"mace_{e}": {
        "n_relaxed": sum(1 for x in res[f"mace_{e}"].values() if not x.get("from_M_MP")),
        "not_converged": [k for k, x in res[f"mace_{e}"].items() if not x["converged"] and not x.get("from_M_MP")]}
        for e in edits}

    for e in edits:
        for k in ("_boot", "_boot_edit", "_boot_mp"):
            analysis["rho"][e].pop(k, None)
    (OUT / "analysis.json").write_text(json.dumps(no_nan(analysis), indent=1, default=float, allow_nan=False),
                                       encoding="utf-8")
    print("cond1", cond1, "mean Delta(Yb) M_MP", h1_mp.get("mean_Delta_Yb"))
    for e in edits:
        x = analysis["rho"][e]
        print(f"rho[{e}] = {x.get('rho')}  CI {x.get('rho_ci95')}  per family "
              f"{ {f: round(v['rho'], 3) for f, v in x.get('per_family', {}).items()} }")
    print("HYPOTHESIS-9", json.dumps(h9))
    print("HYPOTHESIS-4", json.dumps(h4))
    print("identity check (max |dF| on Yb-free S_probe atoms vs M_MP)", analysis["identity_check"])
    if "E_ref_collateral" in analysis:
        print("E_ref collateral", analysis["E_ref_collateral"])
    for e in edits:
        s4 = analysis["step4"][e]
        print(f"step4[{e}] S={s4.get('S')} guard={s4.get('guard_passes')} r_III={s4.get('r_III')} "
              f"r_II={s4.get('r_II')} flag_two_block={s4.get('framing_flag_two_block')}")
    print("E_emb_F cosine", analysis["E_emb_F_cosine_row_update"])


if __name__ == "__main__":
    main()
