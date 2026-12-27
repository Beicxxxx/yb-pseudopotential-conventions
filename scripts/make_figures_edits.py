"""Figures 3 to 5 of the paper (edits), read only from the frozen result files.

Usage: python -I scripts/make_figures_edits.py  ->  paper/figures/fig3_edits, figS_dose_data, fig4_transfer, fig5_sites (.pdf and .png)

Inputs, with results/refs_v2/*/compare.json for the replaced reference structures (nothing else is read): results/edits/{analysis,compound_readout,confirm_readout,transplant_readout}.json,
results/edits_initial/seeds/summary.json, results/edits_initial/analysis.json. The JSON keys used by each panel are listed in
paper/FIGURE_SOURCES.md, heading "v3 figures".

Style: scientific-figure-making house style as in scripts/make_figures.py (Arial, top/right spines off, frameless
legends, palette of make_figures.P, bold lower-case panel letters at the top-left outside the frame). Width 180 mm
(7.09 in), vector PDF with embedded TrueType text (pdf.fonttype 42), PNG preview at 300 dpi. Text sizes: 8 pt for
labels, 7.5 pt for ticks and legends, 7 pt for in-panel annotations, 11 pt bold for the panel letters.

Definitions used here: rho = 1 - mean Delta(Yb)[edit vs ref] / mean Delta(Yb)[parent vs ref];
for the reverse edits the quantity is the injected fraction (key "injected"). Displacement = d_edit - d_parent of
the shortest-shell bond length; "in place" = |displacement| < 0.02 Angstrom (criteria.TOL_A of the read-out files).
"""
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


A = load("results/edits/analysis.json")
CR = load("results/edits/compound_readout.json")
CF = load("results/edits/confirm_readout.json")
# Yb(MnAs)2 left the Yb(II) set on 2026-12-26 (Supplementary Information, 'Replaced experimental structures')
for _rec in CF["runs"] + list(CF["by_variant"].values()):
    _rec["compounds"].pop("1525186", None)
TR = load("results/edits/transplant_readout.json")
SD = load("results/edits_initial/seeds/summary.json")
T12 = load("results/edits_initial/analysis.json")
# Relaxations from the replaced reference structures (Supplementary Information, 'Replaced experimental structures'): Yb(MnSb)2 and LnVO4
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
from new_readouts import YBMNSB, eref_efficacy, new_efficacy, renew_efficacy, renew_further, renew_transplants  # noqa: E402
renew_transplants(TR)
for _rec in A["runs"]:
    renew_efficacy(_rec)
for _s, _rec in SD["per_seed"].items():
    for _v in ("E_emb", "E_elem"):
        _rec[_v]["rho"], _rec[_v]["rho_per_family"] = new_efficacy(
            _v, "s" + _s.split(" ")[0], _rec[_v]["rho_per_family"])
_d = {}
for _rec in CF["runs"]:
    _old = _rec["compounds"][YBMNSB]["displacement"]
    renew_further(_rec)
    if _rec["seed"].endswith("_hw2"):      # the copy of a run on the second GPU is in no summary
        continue
    _v = _rec["variant"] + ("/" + _rec["tag"].split("__")[-1] if _rec["variant"] == "dose_E_emb" else "")
    _d.setdefault(_v, []).append((_old, _rec["compounds"][YBMNSB]["displacement"]))
for _v, _rec in CF["by_variant"].items():     # mean, min and max over the runs; the first-version mean must match
    if _v in _d:
        _x, _new = _rec["compounds"][YBMNSB]["displacement"], [n for _, n in _d[_v]]
        assert abs(_x["mean"] - sum(o for o, _ in _d[_v]) / len(_d[_v])) < 1e-9, _v
        _x.update(mean=sum(_new) / len(_new), min=min(_new), max=max(_new))

P = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B", "red_strong": "#B64342",
     "neutral": "#CFCECE", "grey": "#767676", "dark": "#4D4D4D", "teal": "#42949E", "violet": "#9A4D8E",
     "orange": "#E08A2E", "green": "#4C9F50", "green_dark": "#2E6B32", "brown": "#8C5A2B"}
# Colour of the family of an edit (Figures 3 and 4c; Figure 4b uses one colour per model inside the same hues).
FAM = {"row": P["blue_main"], "more": P["orange"], "other": P["green"], "ft": P["red_strong"], "ctrl": P["grey"]}
FAM_MARK = {"row": "o", "more": "s", "other": "^", "ft": "D", "ctrl": "v", "dose": "*"}
FAM_LABEL = {"row": "row edit, data variants", "more": "edits of more weights",
             "other": "other parents", "ft": "fine-tuning", "ctrl": "controls",
             "dose": "row edit, dose path"}
VARIANT_FAMILY = {}
for _v in ("E_emb", "E_emb_boot", "E_emb_cap10", "E_emb_cap20", "E_emb_distill", "E_emb_n1", "E_emb_n10",
           "E_emb_n100"):
    VARIANT_FAMILY[_v] = "row"
for _v in ("E_elem", "site_int0", "site_int1", "site_prod0", "site_prod1"):
    VARIANT_FAMILY[_v] = "more"
for _v in ("E_emb_mpa", "N_emb", "N_emb_skip", "N_emb_nbr", "N_emb_part_skip", "N_emb_part_nbr"):
    VARIANT_FAMILY[_v] = "other"
for _v in ("FT_naive", "FT_naive_lr1e-04", "FT_readout", "FT_naive_n1", "FT_naive_n10", "FT_naive_n100"):
    VARIANT_FAMILY[_v] = "ft"
for _v in ("ctrl_rand128", "ctrl_rand128_shared", "ctrl_Tm_emb"):
    VARIANT_FAMILY[_v] = "ctrl"

TOL = CR["criteria"]["TOL_A"]          # 0.02 Angstrom
T_TRANSFER = CR["criteria"]["T_TRANSFER"]  # 0.75
FAMILIES = A["runs"][0]["efficacy"]["families"]  # the three S_exp families
FAM_NAMES = {"Ln2O3_C-type": "C-type Ln$_2$O$_3$", "LnPO4_xenotime": "xenotime LnPO$_4$",
             "LnVO4_zircon": "zircon LnVO$_4$"}
FAM_PT = dict(zip(FAMILIES, ("o", "s", "^")))

W = 180 / 25.4  # figure width, inches
FS, TS, SS = 8, 7.5, 7


def style():
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"], "font.size": FS,
                         "axes.labelsize": FS, "xtick.labelsize": TS, "ytick.labelsize": TS,
                         "legend.fontsize": TS, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                         "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False,
                         "pdf.fonttype": 42, "mathtext.default": "regular", "lines.linewidth": 1.0})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def chem(formula):
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def panel_labels(axes, letters="abc", size=11, dx=-4, dy=4):
    for ax, letter in zip(axes, letters):
        t = ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                        ha="right", va="bottom", fontsize=size, fontweight="bold", annotation_clip=False)
        t.set_in_layout(False)


def spread(vals, gap):
    """Label heights for sorted values: at least `gap` apart, each crowded run centred on the mean of its values."""
    groups = [[v] for v in vals]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups) - 1):
            a, b = groups[i], groups[i + 1]
            top_a = sum(a) / len(a) + gap * (len(a) - 1) / 2
            bot_b = sum(b) / len(b) - gap * (len(b) - 1) / 2
            if bot_b - top_a < gap:
                groups[i:i + 2] = [a + b]
                merged = True
                break
    out = []
    for g in groups:
        c = sum(g) / len(g)
        out += [c + gap * (k - (len(g) - 1) / 2) for k in range(len(g))]
    return out


# ----------------------------------------------------------------------------------------------------- data access
def seed_of(name):
    """'20261106 (frozen)' -> 's20261106'."""
    return "s" + name.split()[0]


def efficacy_runs():
    """variant -> list of {seed, rho, pf (3 per-family values)}; reverse edits give the injected fraction.

    The three initial-edit seeds of E_emb and E_elem come from results/edits_initial/seeds/summary.json, the other runs from
    results/edits/analysis.json. The second-host copy s20261112_hw2, the continuation E_emb_mpa_ext and the dose
    runs are not listed here (the dose runs are read by dose_points)."""
    out = {}
    for r in A["runs"]:
        v = r["variant"]
        if r["seed"].endswith("_hw2") or v in ("E_emb_mpa_ext", "dose_E_emb"):
            continue
        e = r["efficacy"]
        rho = e["rho"] if "rho" in e else e["injected"]
        out.setdefault(v, []).append({"seed": r["seed"], "rho": rho, "pf": [e["per_family"][f] for f in FAMILIES]})
    for sname, rec in SD["per_seed"].items():
        for v in ("E_emb", "E_elem"):
            if any(x["seed"] == seed_of(sname) for x in out.get(v, [])):
                continue      # analysis.json reads the initial-edit runs itself
            out[v].append({"seed": seed_of(sname), "rho": rec[v]["rho"],
                           "pf": [rec[v]["rho_per_family"][f] for f in FAMILIES]})
    return out


def eref_run():
    """E_ref (initial edit stage, one run): rho and per-family rho = 1 - Delta_Yb_edit / Delta_Yb_MP."""
    r = T12["rho"]["E_ref"]
    pf = [1 - r["per_family"][f]["Delta_Yb_edit"] / r["per_family"][f]["Delta_Yb_MP"] for f in FAMILIES]
    assert abs(min(pf) - r["per_family_rho_range"][0]) < 1e-9 and abs(max(pf) - r["per_family_rho_range"][1]) < 1e-9
    rho, per = eref_efficacy()      # replaced LnVO4 members
    return {"seed": "edits_initial", "rho": rho, "pf": [per[f] for f in FAMILIES]}


def in_place_orig7_initial(sname, edit):
    """Displacements (A) of the original seven Yb(II) compounds for an initial-edit seed: s * d_parent, with the relative
    shift s = (d_edit - d_MP) / d_MP of results/edits_initial/seeds/summary.json (scripts/edits_initial_analyse.py, step 4) and
    d_parent from compound_readout.json (same parent M_MP)."""
    rec = None
    for k, v in SD["per_seed"].items():
        if seed_of(k) == sname:
            rec = v[edit]
    ref_run = next(r for r in CR["runs"] if r["variant"] == "E_emb")
    d_parent = {k: c["d_parent"] for k, c in ref_run["compounds"]["II"].items()}
    out = {}
    for label, s in rec["Yb_II_s"].items():
        key = re.search(r"\[(\d+)\]", label).group(1)
        out[key] = s * d_parent[key]
    assert set(out) == set(d_parent)
    return out


def n_inplace(disp):
    return int(sum(abs(v) < TOL for v in disp.values()))


def cr_run(variant, seed, name=None):
    for r in CR["runs"]:
        if r["variant"] == variant and r["seed"] == seed and (name is None or r["name"] == name):
            return r
    return None


def cf_run(variant, seed, tag=None):
    for r in CF["runs"]:
        if r["variant"] == variant and r["seed"] == seed and (tag is None or r["tag"] == tag):
            return r
    return None


def n_yb2(variant, seed, name=None, tag=None, rec=None):
    """Number of the 15 Yb(II) compounds within TOL of the parent for one run, or None if the original seven are
    not available. Original seven: compound_readout.json (runs of results/edits) or, for the three initial-edit seeds,
    s * d_parent; further eight: confirm_readout.json."""
    further = cf_run(variant, seed, tag)
    if further is None:
        return None
    n8 = n_inplace({k: c["displacement"] for k, c in further["compounds"].items()})
    r7 = cr_run(variant, seed, name)
    if r7 is not None:
        n7 = n_inplace({k: c["displacement"] for k, c in r7["compounds"]["II"].items()})
    elif variant in ("E_emb", "E_elem") and seed in ("s20261106", "s20261110", "s20261111"):
        n7 = n_inplace(in_place_orig7_initial(seed, variant))
    else:
        return None
    return n7 + n8


def dose_points():
    """t -> {rho, n_yb2}. t = 0 is the parent (rho 0 by construction, T12 rho.E_E0; the seven original compounds are
    the parent's own, so they count as in place); t = 1 is the frozen E_emb seed 20261106."""
    pts = {}
    for r in A["runs"]:
        if r["variant"] != "dose_E_emb":
            continue
        t = int(r["name"].split("_t")[1]) / 100
        tag = f"dose_E_emb__s20261106__dose_t{t:.2f}".replace(".", "_")
        pts[t] = {"rho": r["efficacy"]["rho"], "n_yb2": n_yb2("dose_E_emb", r["seed"], name=r["name"], tag=tag)}
    frozen = SD["per_seed"]["20261106 (frozen)"]["E_emb"]
    tag1 = "dose_E_emb__s20261106__dose_t1_00"
    n8 = n_inplace({k: c["displacement"] for k, c in cf_run("dose_E_emb", "s20261106", tag1)["compounds"].items()})
    pts[1.0] = {"rho": frozen["rho"], "n_yb2": n8 + n_inplace(in_place_orig7_initial("s20261106", "E_emb"))}
    tag0 = "dose_E_emb__s20261106__dose_t0_00"
    n8_0 = n_inplace({k: c["displacement"] for k, c in cf_run("dose_E_emb", "s20261106", tag0)["compounds"].items()})
    n7_0 = len(next(r for r in CR["runs"] if r["variant"] == "E_emb")["compounds"]["II"])
    pts[0.0] = {"rho": T12["rho"]["E_E0"]["rho"], "n_yb2": n8_0 + n7_0}
    return dict(sorted(pts.items()))


def class_displacements(variant, which):
    """Mean displacement per compound over the runs of a variant.
    which = 'III' (common set of the parent), 'II7' (original seven), 'II8' (further eight)."""
    if which == "III":
        parent = CR["by_variant"][variant]["parent"]
        keys = CR["common_sets"][parent]["III"]
        d = CR["by_variant"][variant]["compounds"]["III"]
        return {k: d[k] for k in keys}
    if which == "II7":
        return dict(CR["by_variant"][variant]["compounds"]["II"])
    return dict(CF["by_variant"][variant]["compounds"])


# ----------------------------------------------------------------------------------------------------- Figure 3
def fig3_edits():
    runs = efficacy_runs()
    runs["E_ref"] = [eref_run()]
    rows = [("hdr", "row edit and all Yb-indexed weights, MACE-MP-0", None),
            ("E_emb", r"$E_{emb}$", "row"), ("E_elem", r"$E_{elem}$", "more"),
            ("hdr", "fine-tuning, MACE-MP-0", None),
            ("FT_naive", r"FT$_{naive}$", "ft"), ("FT_naive_lr1e-04", r"FT$_{naive}$, lr 10$^{-4}$", "ft"),
            ("E_ref", r"$E_{ref}$ (replay)", "ft"), ("FT_readout", r"FT$_{readout}$", "ft"),
            ("hdr", "other parents (row edit)", None),
            ("E_emb_mpa", r"$E_{emb,MPA}$", "other"), ("N_emb", r"$N_{emb}$ (Nequix)", "other"),
            ("hdr", "reverse, injected fraction (MACE-OMAT-0)", None),
            ("R_emb", r"$R_{emb}$", "row"), ("R_elem", r"$R_{elem}$", "more"),
            ("hdr", "controls, MACE-MP-0", None),
            ("ctrl_rand128", "128 random weights", "ctrl"), ("ctrl_rand128_shared", "128 random shared", "ctrl"),
            ("ctrl_Tm_emb", r"Tm row", "ctrl")]
    fig = plt.figure(figsize=(W, 5.6))
    ax = fig.add_axes([0.27, 0.135, 0.60, 0.845])
    n = len(rows)
    ticks, labels = [], []
    ax.axvline(1, color=P["grey"], lw=0.9, ls="--", zorder=0)
    ax.axvline(0, color=P["neutral"], lw=0.9, zorder=0)
    for i, (v, lab, fam) in enumerate(rows):
        y = n - 1 - i
        if v == "hdr":
            ax.text(-0.56, y, lab, fontsize=SS, fontstyle="italic", color=P["dark"], va="center", ha="left",
                    clip_on=False, zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
            continue
        rr = runs[v]
        col = FAM[fam]
        pf = np.mean([r["pf"] for r in rr], axis=0)
        rho = [r["rho"] for r in rr]
        for f, x in zip(FAMILIES, pf):
            ax.scatter(x, y + 0.14, s=14, marker=FAM_PT[f], facecolor="none", edgecolor=col, linewidth=0.9, zorder=3)
        if len(rho) > 1:
            ax.plot([min(rho), max(rho)], [y - 0.2] * 2, color=col, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.scatter(np.mean(rho), y - 0.2, s=26, marker="D", color=col, edgecolor="black", linewidth=0.5, zorder=4)
        ticks.append(y)
        labels.append(f"{lab}  ({len(rr)})")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-0.55, 1.75)
    ax.set_xlabel(r"removed fraction $\rho$ (reverse edits: injected fraction)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], ls="none", marker=FAM_PT[f], mfc="none", mec=P["dark"], ms=4.5, mew=0.9,
                label=FAM_NAMES[f]) for f in FAMILIES]
    h.append(Line2D([], [], color=P["dark"], lw=2.2, marker="D", ms=4.5, mec="black", mew=0.5,
                    label=r"mean and range of $\rho$ over runs"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.42, -0.075), ncol=2, fontsize=SS, handletextpad=0.4,
              columnspacing=1.0)
    save(fig, "fig3_edits")


def figs_dose_data():
    """SI figure: (a) dose path from the parent row to the edited row, (b) efficacy against the number of parents."""
    runs = efficacy_runs()
    fig = plt.figure(figsize=(W, 2.9))
    gs = fig.add_gridspec(1, 2, wspace=0.55, left=0.075, right=0.985, top=0.91, bottom=0.17)
    bx = fig.add_subplot(gs[0, 0])
    cx = fig.add_subplot(gs[0, 1])
    # (a) dose path
    dp = dose_points()
    t = np.array(list(dp))
    rho_t = np.array([dp[k]["rho"] for k in dp])
    cnt = np.array([dp[k]["n_yb2"] for k in dp])
    bx.axhline(1, color=P["grey"], lw=0.9, ls="--", zorder=0)
    bx.plot(t, rho_t, color=P["blue_main"], marker="o", ms=4.5, lw=1.2, zorder=3)
    bx.scatter([0], [rho_t[0]], s=22, marker="o", facecolor="white", edgecolor=P["blue_main"], zorder=4)
    bx.set_xlabel(r"dose $t$ along the path to the frozen $E_{emb}$ ($t = 1$)")
    bx.set_ylabel(r"removed fraction $\rho$", color=P["blue_main"])
    bx.tick_params(axis="y", colors=P["blue_main"])
    bx.set_xticks(t)
    bx.set_xticklabels([f"{k:g}" for k in t])
    bx.set_ylim(-0.1, 1.3)
    bx.set_xlim(-0.08, 1.33)
    bx2 = bx.twinx()
    bx2.spines["right"].set_visible(True)
    bx2.spines["right"].set_color(P["violet"])
    bx2.plot(t, cnt, color=P["violet"], marker="s", ms=4.5, ls="--", lw=1.2, zorder=3)
    bx2.scatter([0], [cnt[0]], s=22, marker="s", facecolor="white", edgecolor=P["violet"], zorder=4)
    bx2.set_ylim(0, 16.5)
    bx2.set_yticks([0, 3, 6, 9, 12, 15])
    bx2.set_ylabel(f"Yb(II) within {TOL:g} Å (of 15)", color=P["violet"])
    bx2.tick_params(axis="y", colors=P["violet"])
    bx.text(0.98, 0.04, r"$t = 0$: parent (open markers)", transform=bx.transAxes, fontsize=SS, color=P["grey"],
            va="bottom", ha="right")
    # (b) data efficiency
    npar_full = 467  # parents of the full edit set (block B of scripts/edits/TRAINING.md; E_emb and FT_naive use all of them)
    series = {"row": ("E_emb", {1: "E_emb_n1", 10: "E_emb_n10", 100: "E_emb_n100"}, 0.84, "row edit", "o"),
              "ft": ("FT_naive", {1: "FT_naive_n1", 10: "FT_naive_n10", 100: "FT_naive_n100"}, 1.19,
                     "fine-tuning, all weights", "D")}
    for fam, (full, small, off, lab, mk) in series.items():
        xs, ys, mean_x, mean_y = [], [], [], []
        pts = {npar_full: runs[full]}
        pts.update({k: runs[v] for k, v in small.items()})
        for npar, rr in pts.items():
            vals = [r["rho"] for r in rr]
            xs += [npar * off] * len(vals)
            ys += vals
            mean_x.append(npar * off)
            mean_y.append(np.mean(vals))
        order = np.argsort(mean_x)
        cx.plot(np.array(mean_x)[order], np.array(mean_y)[order], color=FAM[fam], lw=1.0, zorder=2)
        cx.scatter(xs, ys, s=16, marker=mk, color=FAM[fam], edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3,
                   label=lab)
        cx.scatter(mean_x, mean_y, s=34, marker=mk, facecolor="white", edgecolor=FAM[fam], linewidth=1.1, zorder=4)
    cx.axhline(1, color=P["grey"], lw=0.9, ls="--", zorder=0)
    cx.axhline(0, color=P["neutral"], lw=0.9, zorder=0)
    cx.set_xscale("log")
    cx.set_xticks([1, 10, 100, npar_full])
    cx.set_xticklabels(["1", "10", "100", str(npar_full)])
    cx.minorticks_off()
    cx.set_xlim(0.55, 800)
    cx.set_ylim(-0.25, 1.3)
    cx.set_xlabel("training parents")
    cx.set_ylabel(r"removed fraction $\rho$")
    h, l = cx.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", mfc="white", mec=P["dark"], ms=5, mew=1.1))
    l.append("mean of runs")
    cx.legend(h, l, loc="lower right", fontsize=SS, handletextpad=0.3, borderaxespad=0.2)
    panel_labels([bx, cx], letters="ab")
    save(fig, "figS_dose_data")


# ----------------------------------------------------------------------------------------------------- Figure 4
MODELS4 = [("E_emb", r"$E_{emb}$", P["blue_main"], "o"), ("E_elem", r"$E_{elem}$", P["orange"], "s"),
           ("FT_naive", r"FT$_{naive}$", P["red_strong"], "D"), ("E_emb_mpa", r"$E_{emb,MPA}$", P["green"], "^"),
           ("N_emb", r"$N_{emb}$", P["green_dark"], "v")]


def fig4_transfer():
    fig = plt.figure(figsize=(W, 5.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], height_ratios=[1, 1], hspace=0.42, wspace=0.62,
                          left=0.085, right=0.935, top=0.955, bottom=0.085)
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[:, 1])
    cx = fig.add_subplot(gs[1, 0])
    # (a) held-out Yb(III): displacement against gap, E_emb, mean over its runs
    d3 = class_displacements("E_emb", "III")
    gap = np.array([c["gap"]["mean"] for c in d3.values()])
    dis = np.array([c["displacement"]["mean"] for c in d3.values()])
    lim = (min(gap.min(), dis.min()) - 0.01, max(gap.max(), dis.max()) + 0.01)
    ax.plot(lim, lim, color=P["grey"], lw=0.9, zorder=1)
    ax.plot(lim, [T_TRANSFER * lim[0], T_TRANSFER * lim[1]], color=P["grey"], lw=0.8, ls="--", zorder=1)
    ax.axhline(0, color=P["neutral"], lw=0.8, zorder=0)
    ax.axvline(0, color=P["neutral"], lw=0.8, zorder=0)
    ax.scatter(gap, dis, s=16, color=P["teal"], edgecolor="black", linewidth=0.4, alpha=0.9, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"gap $d_{OMAT} - d_{MP}$ (Å)")
    ax.set_ylabel(r"displacement $d_{edit} - d_{MP}$ (Å)")
    cls = CR["by_variant"]["E_emb"]["classes_common"]["III"]
    nt = cls["n_transferred"]
    nts = f"{nt['min']:g}" if nt["min"] == nt["max"] else f"{nt['min']:g} to {nt['max']:g}"
    ax.text(0.03, 0.97, f"{len(d3)} held-out Yb(III) compounds,\n$E_{{emb}}$, mean of {nt['n_runs']} runs\n"
            f"T ≥ {T_TRANSFER:g}: {nts} of {cls['n_T_stable']['mean']:g}",
            transform=ax.transAxes, fontsize=SS, va="top", ha="left")
    ax.text(0.97, 0.03, f"solid: y = x\ndashed: y = {T_TRANSFER:g} x", transform=ax.transAxes, fontsize=SS,
            color=P["dark"], ha="right", va="bottom")
    # (b) 15 Yb(II) compounds, five models
    comps = []
    for k, c in class_displacements("E_emb", "II7").items():
        comps.append((k, c["formula"], "II7"))
    for k, c in class_displacements("E_emb", "II8").items():
        comps.append((k, c["formula"], "II8"))
    n7 = sum(1 for c in comps if c[2] == "II7")
    nrow = len(comps)
    XMAX, CLIP = 0.46, 0.30
    bx.axvspan(-TOL, TOL, color=P["neutral"], alpha=0.55, lw=0, zorder=0)
    bx.axvline(0, color=P["grey"], lw=0.8, zorder=1)
    bx.axhspan(nrow - n7 - 0.5, -0.5, color="#F2F2F2", lw=0, zorder=-1)
    dod = np.linspace(0.3, -0.3, len(MODELS4))
    texts = {}
    for mi, (v, lab, col, mk) in enumerate(MODELS4):
        for ri, (key, form, grp) in enumerate(comps):
            d = class_displacements(v, grp)[key]["displacement"]["mean"]
            y = nrow - 1 - ri + dod[mi]
            if d > CLIP:
                bx.annotate("", xy=(CLIP + 0.028, y), xytext=(CLIP - 0.012, y),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=6), zorder=4)
                texts.setdefault(ri, []).append((y, d, col))
            else:
                bx.scatter(d, y, s=15, marker=mk, color=col, edgecolor="white", linewidth=0.3, zorder=3)
    gap_rows = 0.42
    for ri, lst in texts.items():
        lst.sort()
        ys = spread([t[0] for t in lst], gap_rows)
        for (y0, d, col), yy in zip(lst, ys):
            bx.text(CLIP + 0.04, yy, f"+{d:.2f}", fontsize=SS, color=col, va="center", ha="left", zorder=5)
    bx.set_ylim(-0.6, nrow - 0.4)
    bx.set_xlim(-0.24, XMAX)
    bx.set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
    bx.set_yticks(range(nrow))
    names = [chem(c[1]) for c in comps][::-1]
    bx.set_yticklabels(names)
    for lab_, name in zip(bx.get_yticklabels(), [c[1] for c in comps][::-1]):
        if name in ("YbCl2", "YbH2", "Yb4Cl6O"):
            lab_.set_fontweight("bold")
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.set_xlabel(r"displacement $d_{edit} - d_{parent}$ (Å)")
    bx.text(1.03, 1 - (n7 / 2) / nrow, "original 7", transform=bx.transAxes, rotation=270, fontsize=SS,
            va="center", ha="left", color=P["dark"])
    bx.text(1.03, (nrow - n7) / 2 / nrow, "further 8", transform=bx.transAxes, rotation=270, fontsize=SS,
            va="center", ha="left", color=P["dark"])
    bx.text(-TOL, nrow - 0.45, f"±{TOL:g} Å", fontsize=SS, color=P["dark"], ha="center", va="bottom")
    h = [Line2D([], [], ls="none", marker=mk, color=col, ms=4.5, label=lab) for v, lab, col, mk in MODELS4]
    bx.legend(handles=h, loc="lower right", bbox_to_anchor=(0.97, 0.03), fontsize=SS, handletextpad=0.2,
              labelspacing=0.3)
    # (c) rho against the number of the 15 Yb(II) compounds in place, every run
    runs = efficacy_runs()
    pts = []  # (rho, n_yb2, family key)
    for v, rr in runs.items():
        if v not in VARIANT_FAMILY:
            continue
        for r in rr:
            k = n_yb2(v, r["seed"])
            if k is not None:
                pts.append((r["rho"], k, VARIANT_FAMILY[v]))
    for t, rec in dose_points().items():
        if t in (0.0, 1.0):
            continue
        pts.append((rec["rho"], rec["n_yb2"], "dose"))
    cells = {}
    for i, (x, y, f) in enumerate(pts):
        cells.setdefault((round(x / 0.06), y), []).append(i)
    jit = np.zeros(len(pts))
    for idx in cells.values():
        if len(idx) > 1:
            step = min(0.2, 0.7 / (len(idx) - 1))
            for j, i in enumerate(idx):
                jit[i] = (j - (len(idx) - 1) / 2) * step
    cx.axvline(1, ymax=0.52, color=P["grey"], lw=0.9, ls="--", zorder=0)
    for fam in ("ctrl", "ft", "more", "other", "row", "dose"):
        sel = [i for i, p in enumerate(pts) if p[2] == fam]
        col = FAM["row"] if fam == "dose" else FAM[fam]
        cx.scatter([pts[i][0] for i in sel], [pts[i][1] + jit[i] for i in sel], s=34 if fam == "dose" else 17,
                   marker=FAM_MARK[fam], color=col, edgecolor="white", linewidth=0.3, alpha=0.85, zorder=3,
                   label=FAM_LABEL[fam])
    cx.set_xlim(-0.3, 1.5)
    cx.set_ylim(-0.8, 16.3)
    cx.set_yticks([0, 3, 6, 9, 12, 15])
    cx.set_xlabel(r"removed fraction $\rho$")
    cx.set_ylabel(f"Yb(II) within {TOL:g} Å (of 15)")
    cx.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=SS, handletextpad=0.2, labelspacing=0.25,
              markerscale=0.9)
    panel_labels([ax, bx, cx])
    save(fig, "fig4_transfer")
    return pts


# ----------------------------------------------------------------------------------------------------- Figure 5
# Number of trainable entries of each Yb-indexed group (design constants of the edit masks, scripts/edits/TRAINING.md
# block C and E; the training summaries list them as mask_size).
GROUPS = [("E_emb", "row", 128), ("site_int0", "int. 0", 16384), ("site_int1", "int. 1", 16384),
          ("site_prod0", "prod. 0", 11008), ("site_prod1", "prod. 1", 3584), ("E_elem", "all", 47488)]


def fig5_sites():
    runs = efficacy_runs()
    fig = plt.figure(figsize=(W, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.1, 1.0], wspace=0.42, left=0.06, right=0.985, top=0.92,
                          bottom=0.28)
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))
    # (a) site groups of MACE-MP-0, one point per run
    ax.axhline(1, color=P["grey"], lw=0.9, ls="--", zorder=0)
    ax.axhline(0, color=P["neutral"], lw=0.9, zorder=0)
    for i, (v, lab, ne) in enumerate(GROUPS):
        rho = np.array([r["rho"] for r in runs[v]])
        col = FAM["row"] if v == "E_emb" else FAM["more"]
        off = np.linspace(-0.18, 0.18, len(rho)) if len(rho) > 1 else np.zeros(1)
        ax.scatter(i + off, rho, s=16, color=col, edgecolor="white", linewidth=0.3, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [rho.mean()] * 2, color="black", lw=1.2, zorder=4)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([f"{lab}\n{ne:,}" for _, lab, ne in GROUPS], fontsize=SS - 0.5)
    ax.set_xlim(-0.6, len(GROUPS) - 0.4)
    ax.set_ylim(-0.05, 1.2)
    ax.set_ylabel(r"removed fraction $\rho$")
    ax.set_xlabel("Yb-indexed group of MACE-MP-0\n(trainable entries)", labelpad=2)
    # (b) row transplant between the two MACE parents
    eff = {m: TR["models"][m]["efficacy"] for m in TR["models"]}
    nat = {"E_emb": np.mean([r["rho"] for r in runs["E_emb"]]), "E_emb_mpa": np.mean([r["rho"] for r in runs["E_emb_mpa"]])}
    cats = [("E_emb_mpa", nat["E_emb_mpa"], None, P["blue_main"], "native\nedit"),
            ("mp_to_mpa_row", eff["mp_to_mpa_row"]["rho"], eff["mp_to_mpa_row"]["per_family_range"], P["red_strong"],
             "MP\nrow"),
            ("mp_to_mpa_delta", eff["mp_to_mpa_delta"]["rho"], eff["mp_to_mpa_delta"]["per_family_range"],
             P["orange"], "MP\nupdate"),
            ("E_emb", nat["E_emb"], None, P["blue_main"], "native\nedit"),
            ("mpa_to_mp_row", eff["mpa_to_mp_row"]["rho"], eff["mpa_to_mp_row"]["per_family_range"], P["red_strong"],
             "MPA\nrow"),
            ("mpa_to_mp_delta", eff["mpa_to_mp_delta"]["rho"], eff["mpa_to_mp_delta"]["per_family_range"],
             P["orange"], "MPA\nupdate")]
    xs = [0, 1, 2, 3.6, 4.6, 5.6]
    bx.axhline(1, color=P["grey"], lw=0.9, ls="--", zorder=0)
    for x, (key, val, rng, col, lab) in zip(xs, cats):
        bx.bar(x, val, 0.7, color=col, edgecolor="black", linewidth=0.6, zorder=2)
        if rng is not None:
            bx.plot([x, x], rng, color="black", lw=0.9, zorder=3)
            for e in rng:
                bx.plot([x - 0.1, x + 0.1], [e, e], color="black", lw=0.9, zorder=3)
        ytxt = max([val] + list(rng or [])) if val >= 0 else min([val] + list(rng or []))
        bx.annotate(f"{val:.2f}".replace("-", "\u2212"), xy=(x, ytxt), xytext=(0, 2 if val >= 0 else -2),
                    textcoords="offset points", fontsize=SS - 0.5, ha="center", va="bottom" if val >= 0 else "top",
                    zorder=5)
    bx.axhline(0, color="black", lw=0.8, zorder=3)
    bx.set_yscale("symlog", linthresh=1, linscale=0.9)
    bx.set_ylim(-16, 3.6)
    bx.set_yticks([-10, -3, -1, 0, 1])
    bx.set_yticklabels(["−10", "−3", "−1", "0", "1"])
    bx.axhspan(-1, 1, color=P["neutral"], alpha=0.25, lw=0, zorder=0)
    bx.set_xticks(xs)
    bx.set_xticklabels([c[4] for c in cats], fontsize=SS - 0.5)
    bx.set_xlim(-0.6, xs[-1] + 0.6)
    bx.set_ylabel(r"removed fraction $\rho$ (symlog)")
    bx.text(1.0, -0.19, "recipient\nMACE-MPA-0", transform=bx.get_xaxis_transform(), fontsize=SS, ha="center",
            va="top")
    bx.text(4.6, -0.19, "recipient\nMACE-MP-0", transform=bx.get_xaxis_transform(), fontsize=SS, ha="center",
            va="top")
    # (c) Nequix split
    sets = [("III", "Yb(III)", P["teal"]), ("II7", "Yb(II)", P["violet"]), ("II8", "Yb(II)", P["violet"])]
    allv = []
    for grp, lab, col in sets:
        joint = class_displacements("N_emb", grp)
        if grp == "III":
            keys = CR["common_sets"]["nequix_mp"]["III"]
            joint = {k: joint_ for k, joint_ in CR["by_variant"]["N_emb"]["compounds"]["III"].items() if k in keys}
        for part, mk in (("N_emb_part_skip", "o"), ("N_emb_part_nbr", "^")):
            pd_ = class_displacements(part, grp)
            ks = [k for k in joint if k in pd_]
            x = np.array([joint[k]["displacement"]["mean"] for k in ks])
            y = np.array([pd_[k]["displacement"]["mean"] for k in ks])
            allv += list(x) + list(y)
            cx.scatter(x, y, s=18, marker=mk, color=col, edgecolor="white", linewidth=0.3, alpha=0.9, zorder=3)
    lo, hi = min(allv) - 0.02, max(allv) + 0.02
    cx.plot([lo, hi], [lo, hi], color=P["grey"], lw=0.9, zorder=1)
    cx.axhline(0, color=P["neutral"], lw=0.8, zorder=0)
    cx.axvline(0, color=P["neutral"], lw=0.8, zorder=0)
    cx.set_xlim(lo, hi)
    cx.set_ylim(lo, hi)
    cx.set_aspect("equal", adjustable="box", anchor="N")
    cx.set_xlabel(r"joint edit $N_{emb}$: displacement (Å)")
    cx.set_ylabel("one row copied: displacement (Å)")
    h = [Line2D([], [], ls="none", marker="o", color=P["dark"], ms=4.5, label="self-connection row"),
         Line2D([], [], ls="none", marker="^", color=P["dark"], ms=4.5, label="neighbour row"),
         Patch(color=P["teal"], label="held-out Yb(III)"), Patch(color=P["violet"], label="15 Yb(II)")]
    cx.legend(handles=h, loc="upper left", fontsize=SS, handletextpad=0.3, labelspacing=0.25, borderaxespad=0.1)
    panel_labels([ax, bx, cx])
    save(fig, "fig5_sites")


def main():
    style()
    fig3_edits()
    figs_dose_data()
    pts = fig4_transfer()
    fig5_sites()
    print("fig4c points:", len(pts))
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
