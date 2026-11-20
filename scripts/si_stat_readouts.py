"""SI statistical read-outs: post hoc, descriptive, enter no verdict. No model is loaded or run.

They put into a repository script three values that a pre-submission statistics audit
(2026-11-11; findings STAT-1, STAT-5, STAT-11) computed
in a scratch area, so that the manuscript may cite them.

Run:  envs/mace/.venv/Scripts/python.exe -I scripts/si_stat_readouts.py
Writes results/si/stat_readouts.json (sorted keys, indent 1, LF; no timestamps, no host names: two runs
give the same SHA-256) and results/si/SHA256SUMS (the two JSON files of results/si), and prints a summary.
Reads only stored outputs that are tracked in the repository (list: INPUTS below). Each input is checked
against the frozen hash lists results/fingerprint/SHA256SUMS and results/edits_initial/SHA256SUMS before use.
Nothing else is written. Rerun this script after scripts/si_extra_readouts.py so that SHA256SUMS is current.

Items
 1 rank_test_dependence_bound  HYPOTHESIS-1 rank test: exact p under independent families, and the upper
                               bound of the same probability under arbitrary dependence between families
 2 h4_parent_bootstrap         HYPOTHESIS-4 collateral read-out on the S_edit test split: bootstrap of the
                               rise of the non-Yb force RMSE over parent structures and over frames
 3 table9_ranges               Table 9 (label tab:mae, paper/sections/editing.tex): minimum, maximum and
                               sample standard deviation behind each printed mean absolute error

Derivation for item 1
  Frozen test (fixed before the runs): in family f the ranked set has n_f members, r_f is the rank
  of Delta(Yb, f) (rank 1 = largest), T = prod_f r_f, and p = fraction of the prod_f n_f rank combinations
  whose product is <= T_obs. This p is P(T <= T_obs) when each r_f is uniform on {1..n_f} AND the families
  are independent.
  Without independence, keep only the marginal part of the null: P(r_f = k) = 1/n_f for every k (Yb is
  exchangeable with the clean members inside each family), with any joint law of (r_1, ..., r_F).
  (a) T_obs = 1. The event {T <= 1} is {r_f = 1 for every f}. It is a subset of {r_g = 1} for each single
      family g, so P(T <= 1) <= min_g P(r_g = 1) = min_g 1/n_g = 1/max_g n_g. No independence is used.
      The bound is sharp. Let n* = max_g n_g and a = 1/n*. Put mass a on the cell (1, ..., 1) and spread the
      remaining mass 1 - a as a product law with q_f(1) = (1/n_f - a)/(1 - a) and q_f(k) = (1/n_f)/(1 - a)
      for k >= 2. Every q_f(k) is >= 0 because 1/n_f >= a; every marginal is uniform; and
      P(all ranks 1) = a + (1 - a) prod_f q_f(1) = a, because q_f(1) = 0 for a family of size n*.
      The script builds this joint law in exact rational arithmetic and checks the three properties.
  (b) T_obs > 1 (does not occur in the stored results; coded so that the function is total). Choose integer
      thresholds t_f >= 0 with prod_f (t_f + 1) > T_obs. If r_f >= t_f + 1 for every f, then T > T_obs.
      Hence {T <= T_obs} is a subset of the union over f of {r_f <= t_f}, and Boole's inequality (valid for
      any dependence) gives P(T <= T_obs) <= sum_f min(t_f, n_f)/n_f. The script takes the minimum over all
      threshold vectors, capped at 1. This is a VALID upper bound. It is NOT sharp in general (for sizes
      8, 5, 8 and T_obs = 2 it gives 1/4, and the sharp value from the linear programme is 9/40). For
      T_obs = 1 it reduces to case (a).

Method for item 2
  Statistic: rise = RMSE(edit) - RMSE(E_E0), where RMSE = sqrt(sum of squared force-component errors of the
  non-Yb atoms / number of those components), pooled over the resampled units, in meV/A (the read-out of
  scripts/edits_initial_analyse.py collateral(); E_E0 has the forces of M_MP). The same resample is used for both
  models. Unit of the parent bootstrap: the OMat24 parent structure (parent_id, read from
  results/fingerprint/h2/energies.csv; the unit of the frozen HYPOTHESIS-2 bootstrap); a drawn parent carries all
  its frames. Unit of the frame bootstrap: one frame (the procedure of an earlier
  recomputation outside this repository, whose values the SI quotes).
  10,000 resamples, numpy default_rng(20261106) started anew for each bootstrap and each model, indices
  from rng.integers(0, n_units, size=(n_resamples, n_units)), percentile interval 2.5 to 97.5
  (numpy.percentile, linear interpolation).
"""
import csv
import hashlib
import itertools
import json
import math
import pathlib
from fractions import Fraction

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "si"
OUT_FILE = OUT_DIR / "stat_readouts.json"
SUMS_FILE = OUT_DIR / "SHA256SUMS"
SUMS_MEMBERS = ("extra_readouts.json", "stat_readouts.json")
SP = "results/edits_initial/sp"
LABEL = "post hoc, descriptive, enters no verdict"
SEED, N_BOOT = 20261106, 10_000
P_THRESHOLD = 0.02  # frozen threshold of condition 2 of HYPOTHESIS-1
RISE_THRESHOLDS = (10.0, 30.0)  # meV/A, frozen thresholds of HYPOTHESIS-4
BOOT_MODELS = ("E_emb", "E_emb_F")

# Every input, with the frozen hash list that records it and its name in that list.
INPUTS = {
    "results/fingerprint/analysis.json": ("results/fingerprint/SHA256SUMS", "results/fingerprint/analysis.json"),
    "results/fingerprint/h2/energies.csv": ("results/fingerprint/SHA256SUMS", "results/fingerprint/h2/energies.csv"),
    "results/fingerprint/inputs/shells.json": ("results/fingerprint/SHA256SUMS", "results/fingerprint/inputs/shells.json"),
    "results/edits_initial/analysis.json": ("results/edits_initial/SHA256SUMS", "analysis.json"),
    f"{SP}/labels/S_edit_test.npz": ("results/edits_initial/SHA256SUMS", "sp/labels/S_edit_test.npz"),
    f"{SP}/E_E0/S_edit_test.npz": ("results/edits_initial/SHA256SUMS", "sp/E_E0/S_edit_test.npz"),
    f"{SP}/mace_mp/S_edit_test.npz": ("results/edits_initial/SHA256SUMS", "sp/mace_mp/S_edit_test.npz"),
    f"{SP}/E_emb/S_edit_test.npz": ("results/edits_initial/SHA256SUMS", "sp/E_emb/S_edit_test.npz"),
    f"{SP}/E_emb_F/S_edit_test.npz": ("results/edits_initial/SHA256SUMS", "sp/E_emb_F/S_edit_test.npz"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check_inputs():
    """SHA-256 of every input; stops if an input differs from its frozen hash list."""
    lists = {}
    out = {}
    for rel, (sums, name) in INPUTS.items():
        if sums not in lists:
            lists[sums] = dict(reversed(line.split(" *", 1)) for line in
                               (ROOT / sums).read_text(encoding="utf-8").splitlines() if " *" in line)
        got = sha256(ROOT / rel)
        if lists[sums].get(name) != got:
            raise SystemExit(f"{rel}: SHA-256 {got} is not the value recorded in {sums} ({lists[sums].get(name)})")
        out[rel] = {"sha256": got, "recorded_in": sums}
    return out


def frac(x):
    return {"fraction": f"{x.numerator}/{x.denominator}", "value": float(x)}


# ------------------------------------------------------------------ item 1
def exact_p(sizes, t_obs):
    hits = sum(1 for c in itertools.product(*[range(1, n + 1) for n in sizes]) if math.prod(c) <= t_obs)
    return hits, math.prod(sizes)


def coupling_all_rank1(sizes):
    """Joint law with uniform marginals that puts mass 1/max(sizes) on the cell (1, ..., 1); docstring (a)."""
    a = Fraction(1, max(sizes))
    cells = list(itertools.product(*[range(1, n + 1) for n in sizes]))
    if a == 1:
        return {c: Fraction(1) for c in cells}
    q = [[(Fraction(1, n) - (a if k == 1 else 0)) / (1 - a) for k in range(1, n + 1)] for n in sizes]
    joint = {}
    for c in cells:
        mass = (1 - a) * math.prod(q[f][k - 1] for f, k in enumerate(c))
        joint[c] = mass + (a if all(k == 1 for k in c) else 0)
    return joint


def union_bound(sizes, t_obs):
    """min over thresholds t with prod(t_f + 1) > t_obs of sum_f t_f / n_f, capped at 1; docstring (b)."""
    best, arg = Fraction(1), None
    for t in itertools.product(*[range(0, n + 1) for n in sizes]):
        if math.prod(x + 1 for x in t) > t_obs:
            b = sum(Fraction(x, n) for x, n in zip(t, sizes))
            if b < best:
                best, arg = b, t
    return best, arg


def item1(h1_all):
    out = {"label": LABEL,
           "source": "results/fingerprint/analysis.json, H1.<pair>.families.<family>.size / rank_Yb / ties_with_Yb and "
                     "H1.<pair>.T / p_hits / p_total / p (MACE = M_MP vs M_OMAT, the pair of the HYPOTHESIS-1 verdict; "
                     "eqV2-S, Nequix = replication pairs; SevenNet = supporting pair, outside the verdict)",
           "definitions": {
               "rank": "r_f = rank of Delta(Yb, f) in the ranked set of family f; rank 1 = largest; a tie takes the worse rank",
               "T_obs": "product of the observed ranks of Yb over the families of the pair",
               "p_independent_families": "fraction of all rank combinations with product <= T_obs; equals P(T <= T_obs) "
                                         "if each rank is uniform and the families are independent (the frozen p-value)",
               "bound_arbitrary_dependence": "upper bound of P(T <= T_obs) over every joint law of the ranks whose "
                                             "marginals are uniform (each rank of Yb equally probable in each family); "
                                             "no independence between families is assumed",
               "threshold": P_THRESHOLD},
           "derivation": {
               "T_obs_equal_1": "The event is 'rank 1 in every family'. It is a subset of 'rank 1 in family g' for each g, "
                                "so its probability is at most min_g 1/n_g = 1/max_g n_g. The bound is sharp: a joint law "
                                "with uniform marginals reaches it (mass 1/max n on the cell of all ranks 1, the rest a "
                                "product law; built and checked in exact arithmetic, see coupling_check).",
               "T_obs_above_1": "For integer thresholds t_f >= 0 with prod_f (t_f + 1) > T_obs, the event is a subset of the "
                                "union over f of 'r_f <= t_f'; Boole's inequality gives sum_f t_f / n_f, minimised over the "
                                "thresholds and capped at 1. Valid for any dependence; not sharp in general. Not used: "
                                "T_obs = 1 in every stored pair."},
           "pairs": {}}
    for pair, h in h1_all.items():
        fams = list(h["families"])
        sizes = [h["families"][f]["size"] for f in fams]
        ranks = [h["families"][f]["rank_Yb"] for f in fams]
        t_obs = math.prod(ranks)
        hits, total = exact_p(sizes, t_obs)
        p_ind = Fraction(hits, total)
        ub, arg = union_bound(sizes, t_obs)
        rec = {"verdict_of_pair_for_reference": h["verdict"],
               "families": fams, "dropped_families": h["dropped_families"],
               "family_sizes": dict(zip(fams, sizes)), "ranks_Yb": dict(zip(fams, ranks)),
               "ties_with_Yb": {f: h["families"][f]["ties_with_Yb"] for f in fams},
               "T_obs": t_obs, "T_stored": h["T"],
               "p_independent_families": {**frac(p_ind), "hits": hits, "total": total,
                                          "stored": {"p_hits": h["p_hits"], "p_total": h["p_total"], "p": h["p"]},
                                          "matches_stored": bool(hits == h["p_hits"] and total == h["p_total"]
                                                                 and t_obs == h["T"] and float(p_ind) == h["p"]),
                                          "le_threshold": bool(p_ind <= Fraction(str(P_THRESHOLD)))}}
        if not rec["p_independent_families"]["matches_stored"]:
            raise SystemExit(f"{pair}: recomputed rank test differs from results/fingerprint/analysis.json")
        if t_obs == 1:
            n_star = max(sizes)
            bound = Fraction(1, n_star)
            joint = coupling_all_rank1(sizes)
            marg_ok = all(sum(m for c, m in joint.items() if c[f] == k) == Fraction(1, n)
                          for f, n in enumerate(sizes) for k in range(1, n + 1))
            chk = {"total_mass_is_1": bool(sum(joint.values()) == 1),
                   "all_masses_nonnegative": bool(min(joint.values()) >= 0),
                   "all_marginals_uniform": bool(marg_ok),
                   "P_all_ranks_1": frac(joint[tuple(1 for _ in sizes)]),
                   "reaches_bound": bool(joint[tuple(1 for _ in sizes)] == bound),
                   "union_bound_gives_same_value": bool(ub == bound)}
            if not all(v for k, v in chk.items() if k != "P_all_ranks_1"):
                raise SystemExit(f"{pair}: the coupling check of the dependence bound failed: {chk}")
            rec["bound_arbitrary_dependence"] = {
                **frac(bound), "kind": "sharp", "rule": "min over families of 1/n_f = 1/max n_f",
                "binding_family_size": n_star, "binding_families": [f for f, n in zip(fams, sizes) if n == n_star],
                "le_threshold": bool(bound <= Fraction(str(P_THRESHOLD))), "coupling_check": chk}
        else:
            rec["bound_arbitrary_dependence"] = {
                **frac(ub), "kind": "valid upper bound, not shown to be sharp",
                "rule": "Boole's inequality over the families, thresholds t_f with prod(t_f + 1) > T_obs",
                "thresholds": (dict(zip(fams, arg)) if arg is not None else None),
                "le_threshold": bool(ub <= Fraction(str(P_THRESHOLD)))}
        rec["range_of_p"] = {"independent_families": float(p_ind),
                             "arbitrary_dependence_upper_bound": rec["bound_arbitrary_dependence"]["value"]}
        out["pairs"][pair] = rec
    mace = out["pairs"]["MACE"]
    if mace["p_independent_families"]["fraction"] != "1/320":
        raise SystemExit("MACE: exact p under independent families is not 1/320")
    out["statement"] = ("HYPOTHESIS-1, MACE pair: p = " + mace["p_independent_families"]["fraction"]
                        + " if the families are independent; at most " + mace["bound_arbitrary_dependence"]["fraction"]
                        + " under arbitrary dependence between the families (sharp). The bound is "
                        + ("<=" if mace["bound_arbitrary_dependence"]["le_threshold"] else ">")
                        + f" {P_THRESHOLD}, so condition 2 of HYPOTHESIS-1 "
                        + ("does not rest" if mace["bound_arbitrary_dependence"]["le_threshold"] else "rests")
                        + " on the independence assumption.")
    return out


# ------------------------------------------------------------------ item 2
def boot_rise(sse_edit, sse_base, ncomp):
    """Percentile bootstrap of the pooled RMSE rise (meV/A) over the rows of the three arrays."""
    n = len(ncomp)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    cnt = ncomp[idx].sum(axis=1)
    b = (np.sqrt(sse_edit[idx].sum(axis=1) / cnt) - np.sqrt(sse_base[idx].sum(axis=1) / cnt)) * 1000.0
    return {"n_units": int(n), "n_resamples": N_BOOT,
            "ci95_meV_A": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "frac_resamples_above_10_meV_A": float(np.mean(b > RISE_THRESHOLDS[0])),
            "frac_resamples_above_30_meV_A": float(np.mean(b > RISE_THRESHOLDS[1])),
            "frac_resamples_above_0": float(np.mean(b > 0.0)),
            "median_meV_A": float(np.median(b))}


def item2(analysis12):
    lab = dict(np.load(ROOT / SP / "labels" / "S_edit_test.npz", allow_pickle=False))
    ids = [str(x) for x in lab["ids"]]
    nf = len(lab["offsets"]) - 1
    assert nf == len(ids) == len(set(ids))
    parent_of = {}
    with open(ROOT / "results" / "fingerprint" / "h2" / "energies.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            parent_of.setdefault(r["sid"], set()).add(r["parent_id"])
    if set(parent_of) != set(ids) or any(len(v) != 1 or "" in v for v in parent_of.values()):
        raise SystemExit("S_edit_test frames and the parent_id column of results/fingerprint/h2/energies.csv do not match")
    parents = np.array([next(iter(parent_of[i])) for i in ids])
    uniq, pidx = np.unique(parents, return_inverse=True)
    n_par = len(uniq)
    fpp = np.bincount(pidx, minlength=n_par)
    frame_of_atom = np.repeat(np.arange(nf), np.diff(lab["offsets"]))
    non_yb = lab["Z"] != 70
    ncomp = np.bincount(frame_of_atom[non_yb], minlength=nf) * 3.0

    def per_frame_sse(model):
        p = dict(np.load(ROOT / SP / model / "S_edit_test.npz", allow_pickle=False))
        assert np.array_equal(p["ids"], lab["ids"]) and np.array_equal(p["Z"], lab["Z"]), model
        d2 = ((p["forces"] - lab["forces"]) ** 2).sum(axis=1)  # per atom, (eV/A)^2
        return np.bincount(frame_of_atom[non_yb], weights=d2[non_yb], minlength=nf), p["forces"]

    base, f_e0 = per_frame_sse("E_E0")
    _, f_mp = per_frame_sse("mace_mp")
    rmse = lambda s: math.sqrt(float(s.sum()) / float(ncomp.sum())) * 1000.0  # noqa: E731
    stored = analysis12["collateral"]["S_edit_test"]
    out = {"label": LABEL,
           "source": f"DFT forces and frames: {SP}/labels/S_edit_test.npz; model forces: {SP}/<model>/S_edit_test.npz "
                     "(stored single points); parent of each frame: column parent_id of results/fingerprint/h2/energies.csv "
                     "(OMat24 parent_id, the unit of the frozen HYPOTHESIS-2 bootstrap)",
           "statistic": "rise = RMSE(edit) - RMSE(E_E0) in meV/A; RMSE = sqrt(sum of squared force-component errors of "
                        "the non-Yb atoms (Z != 70) / number of those components), pooled over the resampled units; "
                        "the same resample for both models",
           "baseline": "E_E0 (as in scripts/edits_initial_analyse.py collateral(); it has the forces of M_MP)",
           "max_abs_force_diff_M_MP_vs_E_E0_eV_A": float(np.abs(f_mp - f_e0).max()),
           "bootstrap": {"n_resamples": N_BOOT, "seed": SEED, "percentiles": [2.5, 97.5],
                         "generator": "numpy.random.default_rng(seed), started anew for each bootstrap and each model; "
                                      "indices = rng.integers(0, n_units, size=(n_resamples, n_units))",
                         "interval": "percentile, numpy.percentile with linear interpolation",
                         "parent_unit": "a drawn parent carries all its frames",
                         "numpy_version": np.__version__},
           "thresholds_meV_A": list(RISE_THRESHOLDS),
           "n_frames": int(nf), "n_parents": int(n_par),
           "frames_per_parent": {"min": int(fpp.min()), "median": float(np.median(fpp)), "max": int(fpp.max())},
           "n_non_Yb_atoms": int(non_yb.sum()),
           "missing_data": "none: the per-atom DFT and model forces of all 649 frames and the parent of every frame "
                           "are stored in tracked files, so the per-frame squared errors are recomputed here",
           "models": {}}
    if out["n_non_Yb_atoms"] != stored["E_E0"]["n_atoms"]:
        raise SystemExit("number of non-Yb atoms differs from results/edits_initial/analysis.json")
    # SI text (paper/si/si.tex, paragraph 'Frame bootstrap'): interval and fractions quoted for the frame level.
    si_quote = {"E_emb": {"ci95_1dp": [-84.7, 81.2], "pct_above_10": 46, "pct_above_30": 28},
                "E_emb_F": {"ci95_1dp": [-86.5, 81.8]}}
    for m in BOOT_MODELS:
        sse, _ = per_frame_sse(m)
        rise = rmse(sse) - rmse(base)
        if abs(rise - stored[m]["rise_nonYb_meV_A"]) > 1e-6:
            raise SystemExit(f"{m}: rise {rise} differs from results/edits_initial/analysis.json")
        fb = boot_rise(sse, base, ncomp)
        pb = boot_rise(np.bincount(pidx, weights=sse, minlength=n_par), np.bincount(pidx, weights=base, minlength=n_par),
                       np.bincount(pidx, weights=ncomp, minlength=n_par))
        q = si_quote[m]
        rep = {"si_quoted_ci95_meV_A": q["ci95_1dp"],
               "ci95_reproduced_to_1_decimal": bool([round(x, 1) for x in fb["ci95_meV_A"]] == q["ci95_1dp"])}
        if "pct_above_10" in q:
            rep["si_quoted_pct_above_10_and_30"] = [q["pct_above_10"], q["pct_above_30"]]
            rep["pct_reproduced"] = bool(round(100 * fb["frac_resamples_above_10_meV_A"]) == q["pct_above_10"]
                                         and round(100 * fb["frac_resamples_above_30_meV_A"]) == q["pct_above_30"])
        out["models"][m] = {
            "rise_meV_A": rise, "analysis_json_rise_meV_A": stored[m]["rise_nonYb_meV_A"],
            "F_rmse_nonYb_E_E0_meV_A": rmse(base), "F_rmse_nonYb_edit_meV_A": rmse(sse),
            "parent_bootstrap": pb, "frame_bootstrap": fb,
            "frame_bootstrap_against_si_text": rep,
            "width_ratio_parent_over_frame": (pb["ci95_meV_A"][1] - pb["ci95_meV_A"][0])
                                             / (fb["ci95_meV_A"][1] - fb["ci95_meV_A"][0]),
            "parent_interval_contains_10_and_30_meV_A": bool(pb["ci95_meV_A"][0] < RISE_THRESHOLDS[0]
                                                           and pb["ci95_meV_A"][1] > RISE_THRESHOLDS[1])}
    return out


# ------------------------------------------------------------------ item 3
TABLE9_COLUMNS = (("M_MP", "mace_mp"), ("M_MPA", "mace_mpa"), ("M_OMAT", "mace_omat"),
                  ("E_emb", "mace_E_emb"), ("E_elem", "mace_E_elem"), ("E_ref", "mace_E_ref"))
# Means printed in Table 9 (paper/sections/editing.tex, label tab:mae), used only as a reproduction check.
TABLE9_PRINTED = {"Yb(II)": (0.032, 0.028, 0.125, 0.031, 0.115, 0.166),
                  "Yb(III)": (0.078, 0.082, 0.026, 0.033, 0.027, 0.032)}
TABLE9_N = {"Yb(II)": 7, "Yb(III)": 6}


def spread(values, names):
    v = np.array(values, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "sd_sample": float(v.std(ddof=1)), "min_at": names[int(v.argmin())], "max_at": names[int(v.argmax())]}


def item3(analysis12, analysis10, shells):
    table = analysis12["central_table_signed_d_minus_exp"]
    rows = {"Yb(II)": [], "Yb(III)": []}
    for key in table:
        cod = key[key.index("[") + 1:key.index("]")]
        rows[f"Yb({shells[cod]['valence']})"].append(key)
    out = {"label": LABEL,
           "table": "Table 9, label tab:mae, paper/sections/editing.tex, subsection 'The edited models against experiment' "
                    "(mean absolute error |d - d_exp| of the mean Yb-X distance by valence class)",
           "source": "results/edits_initial/analysis.json, central_table_signed_d_minus_exp (signed d - d_exp in A, 13 compounds); "
                     "valence class of each compound: field 'valence' of results/fingerprint/inputs/shells.json",
           "quantity": "|d - d_exp| in A per compound; mean, min, max and sample standard deviation (ddof = 1) over the "
                       "compounds of the class",
           "classes": {}}
    worst = 0.0
    for cls, keys in rows.items():
        if len(keys) != TABLE9_N[cls]:
            raise SystemExit(f"{cls}: {len(keys)} compounds, Table 9 has n = {TABLE9_N[cls]}")
        ent = {"n": len(keys), "compounds": keys, "columns": {}}
        for (col, k), printed in zip(TABLE9_COLUMNS, TABLE9_PRINTED[cls]):
            s = spread([abs(table[c][k]) for c in keys], keys)
            s["printed_mean_in_table"] = printed
            s["abs_diff_mean_vs_printed"] = abs(s["mean"] - printed)
            s["reproduces_printed_mean"] = bool(s["abs_diff_mean_vs_printed"] <= 0.0005 + 1e-12)
            s["range_3dp"] = f"{s['min']:.3f}-{s['max']:.3f}"
            worst = max(worst, s["abs_diff_mean_vs_printed"])
            ent["columns"][col] = s
        out["classes"][cls] = ent
    out["all_printed_means_reproduced"] = bool(all(s["reproduces_printed_mean"] for e in out["classes"].values()
                                                   for s in e["columns"].values()))
    out["max_abs_diff_mean_vs_printed"] = worst
    if not out["all_printed_means_reproduced"]:
        raise SystemExit("Table 9: a printed mean is not reproduced from results/edits_initial/analysis.json")
    # Companion value of STAT-11 for the Discussion sentence ('too long by 0.08 A on average for 43 Yb(III) compounds').
    cs = [c for c in analysis10["H7"]["compounds"] if c["converged_all"] and c["valence"] == "III"]
    names = [f"{c['formula']} [{c['key']}]" for c in cs]
    s = spread([c["d_mace_mp"] - c["d_exp"] for c in cs], names)
    if s["n"] != analysis10["H7"]["class_III"]["n"]:
        raise SystemExit("H7: number of Yb(III) compounds differs from results/fingerprint/analysis.json")
    out["discussion_sentence_M_MP_signed_error_Yb_III"] = {
        "source": "results/fingerprint/analysis.json, H7.compounds with converged_all and valence III",
        "quantity": "signed d(M_MP) - d_exp in A; mean, min, max and sample standard deviation (ddof = 1)", **s}
    return out


# ------------------------------------------------------------------ main
def sanitize(x):
    if isinstance(x, dict):
        return {str(k): sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def main():
    inputs = check_inputs()
    analysis10 = jload("results/fingerprint/analysis.json")
    analysis12 = jload("results/edits_initial/analysis.json")
    shells = jload("results/fingerprint/inputs/shells.json")
    result = {"_meta": {"label": LABEL, "script": "scripts/si_stat_readouts.py",
                        "note": "No model is loaded or run. Every item enters no verdict and no frozen rule.",
                        "audit": "pre-submission statistics audit of 2026-11-11, findings STAT-1, STAT-5, STAT-11",
                        "inputs": inputs},
              "rank_test_dependence_bound": item1(analysis10["H1"]),
              "h4_parent_bootstrap": item2(analysis12),
              "table9_ranges": item3(analysis12, analysis10, shells)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(sanitize(result), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(SUMS_FILE, "w", encoding="utf-8", newline="\n") as fh:
        for name in SUMS_MEMBERS:
            fh.write(f"{sha256(OUT_DIR / name)} *{name}\n")

    # ---- summary
    print("== item 1 rank_test_dependence_bound")
    for pair, r in result["rank_test_dependence_bound"]["pairs"].items():
        b = r["bound_arbitrary_dependence"]
        print(f"  {pair}: sizes={list(r['family_sizes'].values())} ranks={list(r['ranks_Yb'].values())} T={r['T_obs']} "
              f"p_indep={r['p_independent_families']['fraction']} bound={b['fraction']} ({b['kind']}) "
              f"bound<={P_THRESHOLD}: {b['le_threshold']}")
    print("  " + result["rank_test_dependence_bound"]["statement"])
    h4 = result["h4_parent_bootstrap"]
    print(f"== item 2 h4_parent_bootstrap: frames={h4['n_frames']} parents={h4['n_parents']} "
          f"frames per parent={h4['frames_per_parent']}")
    for m, r in h4["models"].items():
        for lvl in ("parent_bootstrap", "frame_bootstrap"):
            b = r[lvl]
            print(f"  {m} {lvl}: rise={r['rise_meV_A']:.2f} ci95={b['ci95_meV_A'][0]:.1f}..{b['ci95_meV_A'][1]:.1f} meV/A "
                  f">10: {b['frac_resamples_above_10_meV_A']:.4f} >30: {b['frac_resamples_above_30_meV_A']:.4f}")
        print(f"  {m} frame level against the SI text: {r['frame_bootstrap_against_si_text']}")
    t9 = result["table9_ranges"]
    print("== item 3 table9_ranges: printed means reproduced:", t9["all_printed_means_reproduced"])
    for cls, e in t9["classes"].items():
        print(f"  {cls}, n = {e['n']}")
        for col, s in e["columns"].items():
            print(f"    {col}: mean={s['mean']:.4f} min={s['min']:.4f} max={s['max']:.4f} sd={s['sd_sample']:.4f} "
                  f"(max at {s['max_at']})")
    d = t9["discussion_sentence_M_MP_signed_error_Yb_III"]
    print(f"  M_MP signed error, Yb(III), n = {d['n']}: mean={d['mean']:.4f} sd={d['sd_sample']:.4f} "
          f"min={d['min']:.4f} max={d['max']:.4f}")
    print("wrote", OUT_FILE)
    print("wrote", SUMS_FILE)
    for line in SUMS_FILE.read_text(encoding="utf-8").splitlines():
        print(" ", line)


if __name__ == "__main__":
    main()
