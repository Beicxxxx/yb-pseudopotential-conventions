"""Figures of the paper (main text 1-4, SI S1), read only from the frozen result files.

Usage: python -I scripts/make_figures.py   ->  paper/figures/fig{1..4}_*.pdf/.png, figS1_*.pdf/.png
Style: scientific-figure-making house style: Arial, top/right spines off, frameless
legends, palette blue/green/red/neutral. Colour roles: MPtrj-trained (Yb_2 convention) red, OMat24-trained (Yb_3)
blue (Figure 2 left, Figure 3); Yb(III) teal, Yb(II) violet (Figure 2 both panels, Figure 4). In Figures 1 and S1
the line colour identifies the model pair only; the marker shape gives the architecture.

Panels carry bold lower-case letters a, b, c at the top-left outside the frame (panel_labels), as the journal
asks for multi-panel figures.

Print size: the figures are 10.5 in wide and are included at \\linewidth (scale 0.600). Text with a mathtext
subscript is set at 12.5 pt or more (subscript 8.75 pt, 5.25 pt in print); no other text is below 9 pt (5.4 pt in
print).
"""
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
T10 = json.loads((ROOT / "results/fingerprint/analysis.json").read_text(encoding="utf-8"))
T12 = json.loads((ROOT / "results/edits_initial/analysis.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
from new_readouts import renew_task10  # noqa: E402
renew_task10(T10)      # bond lengths and volumes from the replaced reference structures
SHELLS = json.loads((ROOT / "results/fingerprint/inputs/shells.json").read_text(encoding="utf-8"))

P = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_2": "#AADCA9", "green_3": "#8BCF8B",
     "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342", "neutral": "#CFCECE",
     "grey": "#767676", "dark": "#4D4D4D", "teal": "#42949E", "violet": "#9A4D8E", "highlight": "#FFD700"}
PAIRS = {"MACE": ("mace_mp", "mace_omat"), "eqV2-S": ("eqv2_mp", "eqv2_omat"),
         "Nequix": ("nequix_mp", "nequix_omat"), "SevenNet": ("sevennet_l3i5", "sevennet_omat")}
PAIR_COLOR = {"MACE": P["blue_main"], "eqV2-S": P["teal"], "Nequix": P["violet"], "SevenNet": P["dark"]}
PAIR_MARKER = {"MACE": "o", "eqV2-S": "s", "Nequix": "^", "SevenNet": "D"}
# Figures 1 and S1: horizontal offset of the Yb marker of each model pair, in units of one atomic-number step.
FAMILIES = [("Ln2O3_C-type", "C-type Ln$_2$O$_3$"), ("LnPO4_xenotime", "xenotime LnPO$_4$"),
            ("LnVO4_zircon", "zircon LnVO$_4$")]
Z = {"La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
     "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71}
CONTROL = {"Ce", "Eu", "Gd"}
SUB = 12.5  # smallest size for text with a mathtext subscript (see the docstring)


def style():
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"], "font.size": 13,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.5,
                         "xtick.major.width": 1.5, "ytick.major.width": 1.5, "legend.frameon": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "mathtext.default": "regular"})


def save(fig, name, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=1)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def chem(formula):
    """'Yb2O3' -> 'Yb$_2$O$_3$' (mathtext subscripts)."""
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def panel_labels(axes, letters="abcdef", size=16, dx=-5, dy=7):
    """Bold lower-case panel letters (a, b, c) at the top-left outside each panel, in the font of the figure.

    The offset is in points from the top-left corner of the axes, so every panel carries its letter at the same
    place relative to its frame. The letter is placed above the topmost tick label and left of the title. The
    letters are left out of the tight-layout computation (set_in_layout), so adding them moves nothing else.
    """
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


def hatch_bars(ax, bars, slope, step):
    """Diagonal hatch of bars as explicit line segments, cut to each bar by geometry (data units).

    A PDF hatch pattern is not used: PyMuPDF reports the pattern cell as page drawings, and the collision audit
    of the nature-figure skill then fails on the text that the cell rectangle covers.
    """
    segs = []
    for b in bars:
        x0, x1 = b.get_x(), b.get_x() + b.get_width()
        ylo, yhi = sorted((b.get_y(), b.get_y() + b.get_height()))
        c = ylo - slope * (x1 - x0) + step / 2
        while c < yhi:
            xa = max(x0, x0 + (ylo - c) / slope)
            xb = min(x1, x0 + (yhi - c) / slope)
            if xb > xa:
                segs.append([(xa, slope * (xa - x0) + c), (xb, slope * (xb - x0) + c)])
            c += step
    ax.add_collection(LineCollection(segs, colors="black", linewidths=0.8, capstyle="butt", zorder=1.5))


# Legend mark for the hatched bars: three diagonal strokes, drawn over the colour patch.
HATCH_MARK = Path([(-0.9, -0.3), (-0.3, 0.3), (-0.3, -0.3), (0.3, 0.3), (0.3, -0.3), (0.9, 0.3)],
                  [Path.MOVETO, Path.LINETO] * 3)


def two_line_ticks(ax, first, second, fontsize):
    """x tick labels in two lines. The second line has a fixed offset, so a descender in line one does not move it."""
    ax.set_xticks(range(len(first)))
    ax.set_xticklabels(first, fontsize=fontsize)
    for i, t in enumerate(second):
        ax.annotate(t, xy=(i, 0), xycoords=("data", "axes fraction"), xytext=(0, -(7 + 1.3 * fontsize)),
                    textcoords="offset points", ha="center", va="top", fontsize=fontsize)


def series_figure(key, ylabel, name, fmt_zero=0.0):
    """Figure 1 (key 'delta', A) and Figure S1 (key 'delta_vol_pct', %).

    Convention for coincident series (author, 2026-11-11): every point sits at its exact atomic number and all
    markers of a series have one size. The primary pair (MACE) is a filled circle drawn first; the three
    replication pairs are open markers of different shapes drawn on top, so coincident points stay readable as
    concentric outlines. Elements are marked by column bands, not by marker style: Yb amber, the controls
    Ce, Eu and Gd grey.
    """
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, (fam, title) in zip(axes, FAMILIES):
        ax.axhline(fmt_zero, color=P["neutral"], lw=1.2, zorder=0)
        present = T10["H1"]["MACE"]["families"][fam]["members"]
        for l in present:
            if l == "Yb":
                ax.axvspan(Z[l] - 0.5, Z[l] + 0.5, color=P["highlight"], alpha=0.22, lw=0, zorder=0)
            elif l in CONTROL:
                ax.axvspan(Z[l] - 0.5, Z[l] + 0.5, color=P["neutral"], alpha=0.45, lw=0, zorder=0)
        for k, pair in enumerate(PAIRS):
            mem = T10["H1"][pair]["families"][fam]["members"]
            lns = sorted(mem, key=Z.get)
            x = [Z[l] for l in lns]
            y = [mem[l][key] for l in lns]
            c = PAIR_COLOR[pair]
            if pair == "MACE":
                ax.plot(x, y, color=c, lw=1.6, marker="o", ms=6.5, zorder=2)
            else:
                ax.plot(x, y, color=c, lw=1.1, alpha=0.9, marker=PAIR_MARKER[pair], ms=7.5, mfc="none", mew=1.3,
                        zorder=3 + 0.1 * k)
        lns = sorted(present, key=Z.get)
        ax.set_xticks([Z[l] for l in lns])
        ax.set_xticklabels(lns, fontsize=9)
        ax.set_title(title, fontsize=13)
    axes[0].set_ylabel(ylabel)
    panel_labels(axes)
    handles = [Line2D([], [], color=PAIR_COLOR["MACE"], marker="o", ms=6.5, lw=1.6, label="MACE")]
    handles += [Line2D([], [], color=PAIR_COLOR[p], marker=PAIR_MARKER[p], ms=7.5, mfc="none", mew=1.3, lw=1.1,
                       label=p) for p in PAIRS if p != "MACE"]
    handles += [Patch(color=P["highlight"], alpha=0.22, label="Yb"),
                Patch(color=P["neutral"], alpha=0.45, label="Ce, Eu, Gd (pseudopotential version changed)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, 1.02),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(pad=1, rect=(0, 0, 1, 0.92))
    save(fig, name, tight=False)


def fig2_crossing():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.2, 1]})
    order = ["O:Yb(II)", "O:Yb(III)", "S:Yb(II)", "S:Yb(III)", "Se:Yb(II)", "Se:Yb(III)"]
    rows = T10["H6"]["MACE"]["rows"]
    ax.axhline(0, color=P["neutral"], lw=1.2, zorder=0)
    for i, lab in enumerate(order):  # valence bands in the hues of the right panel and of Figure 4
        ax.axvspan(i - 0.45, i + 0.45, color=P["violet"] if "(II)" in lab else P["teal"], alpha=0.12, lw=0,
                   zorder=0)
    offs = np.linspace(-0.3, 0.3, 8)  # horizontal offset inside a compound: separates the eight markers only
    j = 0
    for pair, (mp, om) in PAIRS.items():
        r = T10["H6"][pair]["rows"]
        for model, col in ((mp, P["red_strong"]), (om, P["blue_main"])):
            y = [r[lab][f"d_{model}"] - r[lab]["d_exp"] for lab in order]
            ax.scatter(np.arange(6) + offs[j], y, marker=PAIR_MARKER[pair], s=34, color=col, edgecolor="black",
                       linewidth=0.5, zorder=3)
            j += 1
    ax.set_xticks(range(6))
    ax.set_xticklabels([chem(SHELLS[rows[lab]["key"]]["formula"]) + ("\n(II)" if "(II)" in lab else "\n(III)")
                        for lab in order], fontsize=SUB)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylabel(r"$d - d_{exp}$ (Å)")
    ax.set_title(r"$S_{pair}$: signed error against experiment", fontsize=13)
    panel_labels([ax, bx])
    h = [Patch(color=P["red_strong"], label="MPtrj-trained"), Patch(color=P["blue_main"], label="OMat24-trained")]
    h += [Line2D([], [], color="black", marker=PAIR_MARKER[p], lw=0, mfc="white", label=p) for p in PAIRS]
    fig.legend(handles=h, fontsize=10, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.01), handletextpad=0.3,
               columnspacing=1.0)
    # Right: H7 compounds. 40 of the 50 points have x < 0.02 A, so the x axis is symmetric logarithmic: linear from
    # 0 to the 0.02 A threshold (this strip takes 57 % of the axis width) and logarithmic above it. The vertical
    # dashed line is the threshold and also the place where the scale changes. The y axis is linear; no equal
    # aspect. Yb(III): small filled teal circle. Yb(II): larger open violet ring (filled against open also
    # separates the classes without colour; the circle stays the MACE marker of the left panel).
    comp = [c for c in T10["H7"]["compounds"] if c["converged_all"]]
    for cls, lab, kw in (("III", "Yb(III)", dict(s=16, color=P["teal"], edgecolor="black", linewidth=0.5, alpha=0.8,
                                                 zorder=3)),
                         ("II", "Yb(II)", dict(s=34, facecolor="none", edgecolor=P["violet"], linewidth=1.6,
                                               zorder=4))):
        cs = [c for c in comp if c["valence"] == cls]
        x = [abs(c["d_mace_mpa"] - c["d_mace_mp"]) for c in cs]
        y = [abs(c["d_mace_mpa"] - c["d_mace_omat"]) for c in cs]
        bx.scatter(x, y, label=f"{lab} ({len(cs)})", **kw)
    dd = np.linspace(0, 0.115, 461)  # y = x: equal distance from the two models; curved where x is logarithmic
    bx.plot(dd, dd, color=P["neutral"], lw=1.2, zorder=0)
    bx.axvline(0.02, color=P["grey"], ls="--", lw=1.2, zorder=1)
    bx.axhline(0.02, color=P["grey"], ls="--", lw=1.2, zorder=1)
    bx.set_xscale("symlog", linthresh=0.02, linscale=1.0)
    bx.set_xlim(-0.0008, 0.115)
    bx.set_ylim(-0.004, 0.26)
    bx.set_xticks([0, 0.01, 0.02, 0.05, 0.10])
    bx.set_xticklabels(["0.00", "0.01", "0.02", "0.05", "0.10"])
    bx.xaxis.set_minor_locator(FixedLocator([0.005, 0.015, 0.03, 0.04, 0.06, 0.07, 0.08, 0.09]))
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.set_yticks([0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25])
    for txt, dx, ha in (("linear x", -4, "right"), ("log x", 4, "left")):  # the two sides of the scale change
        bx.annotate(txt, xy=(0.02, 1), xycoords=("data", "axes fraction"), xytext=(dx, -1),
                    textcoords="offset points", ha=ha, va="top", fontsize=9, color=P["grey"])
    bx.set_xlabel(r"$|d_{MPA} - d_{MP}|$ (Å)")
    bx.set_ylabel(r"$|d_{MPA} - d_{OMAT}|$ (Å)")
    bx.set_title(r"$S_{valence}$: where $M_{MPA}$ lies (MACE)", fontsize=13)
    # Legend in a region with no point and no line (x > 0.03, 0.13 < y < 0.18).
    bx.legend(fontsize=10, loc="center right", bbox_to_anchor=(1.0, 0.6))
    fig.tight_layout(pad=1, rect=(0, 0, 1, 0.93))
    save(fig, "fig2_crossing", tight=False)


def fig3_ladder():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
    edits = [("MP", r"$M_{MP}$", P["red_strong"]), ("E_emb", r"$E_{emb}$", P["blue_main"]),
             ("E_elem", r"$E_{elem}$", P["blue_secondary"]), ("E_ref", r"$E_{ref}$", P["green_3"])]
    fams = [f for f, _ in FAMILIES]
    w = 0.2
    for i, (e, lab, col) in enumerate(edits):
        src = T12["rho"]["E_emb"] if e == "MP" else T12["rho"][e]
        key = "Delta_Yb_MP" if e == "MP" else "Delta_Yb_edit"
        vals = [src["per_family"][f][key] for f in fams]
        vals.append(src["mean_Delta_Yb_MP"] if e == "MP" else src["mean_Delta_Yb_edit"])
        bars = ax.bar(np.arange(4) + (i - 1.5) * w, vals, w, color=col, edgecolor="black", linewidth=0.8, label=lab)
        if e == "MP":  # the baseline bars are hatched: a second code beside the colour (grayscale print)
            hatch_bars(ax, bars, slope=0.07, step=0.0065)  # about 45 degrees, 5.5 pt apart on the canvas
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Ln$_2$O$_3$", "LnPO$_4$", "LnVO$_4$", "mean"])
    ax.set_ylabel(r"$\Delta$(Yb) against $M_{OMAT}$ (Å)")
    ax.set_title("Yb(III) shift before and after each edit", fontsize=13)
    hs, ls = ax.get_legend_handles_labels()
    hs[0] = (hs[0], Line2D([], [], ls="none", marker=HATCH_MARK, ms=2 * SUB, mec="black", mew=0.8, mfc="none"))
    ax.legend(hs, ls, fontsize=SUB, ncol=4, loc="upper left", handletextpad=0.3, columnspacing=0.8,
              handler_map={tuple: HandlerTuple(ndivide=1)})
    ax.set_ylim(-0.03, 0.145)
    # Right: collateral.
    sets = [("S_edit_test", r"$S_{edit}$ test", "non-Yb"), ("S_val", r"$S_{val}$", "non-Yb"),
            ("S_probe", r"$S_{probe}$", "Yb-free")]
    for i, (e, lab, col) in enumerate(edits[1:]):
        vals = [T12["collateral"]["S_edit_test"][e]["rise_nonYb_meV_A"], T12["collateral"]["S_val"][e]["rise_nonYb_meV_A"],
                T12["S_probe"][e]["rise_Ybfree_meV_A"]]
        bx.bar(np.arange(3) + (i - 1) * 0.26, vals, 0.26, color=col, edgecolor="black", linewidth=0.8, label=lab,
               zorder=2)
    # Symmetric log axis: linear between -10 and +10 (grey band), logarithmic outside, minor ticks at 2..9 per decade.
    bx.set_yscale("symlog", linthresh=10, linscale=1.0, subs=[2, 3, 4, 5, 6, 7, 8, 9])
    bx.axhspan(-10, 10, color=P["neutral"], alpha=0.25, lw=0, zorder=0)
    bx.text(2.78, -5, "linear", fontsize=9, color=P["grey"], ha="right", va="center")
    for lvl in (10, 30):
        bx.axhline(lvl, color=P["grey"], ls="--", lw=1.1, zorder=1)
        bx.text(2.78, lvl * 1.06, f"{lvl}", fontsize=9, va="bottom", ha="right", color=P["grey"])
    bx.axhline(0, color="black", lw=1.0, zorder=3)
    bx.set_yticks([-1000, -100, -10, 0, 10, 100])
    bx.set_yticklabels(["−1000", "−100", "−10", "0", "10", "100"])
    bx.set_ylim(-2000, 100)
    two_line_ticks(bx, [t[1] for t in sets], [t[2] for t in sets], SUB)
    bx.set_xlim(-0.55, 2.8)
    bx.set_ylabel("rise of force RMSE (meV/Å)")
    bx.set_title("Collateral change (symlog; linear within ±10)", fontsize=13)
    bx.legend(fontsize=SUB, loc="lower right")
    panel_labels([ax, bx])
    save(fig, "fig3_ladder")


def fig4_transfer():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    rng = np.random.default_rng(20261106)  # jitter only
    for ax, (e, title) in zip(axes, (("E_emb", r"$E_{emb}$ (Yb embedding row)"),
                                      ("E_elem", r"$E_{elem}$ (all Yb-indexed parameters)"))):
        s = T12["step4"][e]
        # The two reference lines end before the label column, so that no label needs a white mask.
        ax.plot([-0.5, 2.2], [0, 0], color=P["neutral"], lw=1.2, zorder=0)
        ax.plot([-0.5, 2.2], [s["S"]] * 2, color=P["blue_main"], ls="--", lw=1.2, zorder=0)
        ax.text(-0.45, s["S"], r"$S$", color=P["blue_main"], va="bottom", ha="left", fontsize=11)
        ex = list(s["s_exp"].values())
        ax.scatter(np.zeros(len(ex)) + rng.uniform(-0.12, 0.12, len(ex)), ex, s=34, color=P["blue_secondary"],
                   edgecolor="black", linewidth=0.5, zorder=3)
        names = list(s["held_III"]["per_compound"])
        h3 = np.array([s["held_III"]["per_compound"][k] for k in names])
        x3 = 1 + rng.uniform(-0.2, 0.2, len(h3))
        # COD 2002883, BaYb2(MoO4)4: broken CIF coordinates. Open marker and a direct label. It is present only
        # under E_elem (it did not converge under E_emb).
        bad = np.array(["[2002883]" in k for k in names])
        ax.scatter(x3[~bad], h3[~bad], s=22, color=P["teal"], edgecolor="black", linewidth=0.5, alpha=0.9, zorder=3)
        for k in np.flatnonzero(bad):
            ax.scatter(x3[k], h3[k], s=22, facecolor="white", edgecolor=P["teal"], linewidth=1.0, zorder=3)
            ax.annotate(chem(names[k].split(" [")[0]) + ", broken CIF", xy=(x3[k], h3[k]), xytext=(7, 0),
                        textcoords="offset points", fontsize=SUB, va="center", ha="left", zorder=4)
        h2 = s["held_II"]["per_compound"]
        items = sorted(h2.items(), key=lambda kv: kv[1])
        GAP = 0.0092  # label heights at least GAP apart (one text line at 12.5 pt)
        ly = spread([v for _, v in items], GAP)
        for (name, v), yl in zip(items, ly):
            ax.scatter(2, v, s=34, color=P["violet"], edgecolor="black", linewidth=0.5, zorder=3)
            ax.plot([2.04, 2.22], [v, yl], color=P["grey"], lw=0.6, zorder=2)
            ax.text(2.25, yl, chem(name.split(" [")[0]), fontsize=SUB, va="center", ha="left", zorder=4)
        two_line_ticks(ax, ["Yb in $S_{exp}$", "held-out Yb(III)", "Yb(II)"],
                       [f"({len(ex)})", f"({len(h3)})", f"({len(h2)})"], SUB)
        ax.set_xlim(-0.5, 2.85)
        ax.set_title(title, fontsize=13)
    axes[0].set_ylabel(r"relative shift $s$ from $M_{MP}$")
    panel_labels(axes)
    save(fig, "fig4_transfer")


def main():
    style()
    series_figure("delta", r"$\delta$(Ln) = $d_{MP} - d_{OMAT}$ (Å)", "fig1_fingerprint")
    fig2_crossing()
    # Figures 3 to 5 of the paper are made by scripts/make_figures_edits.py; the former ladder and transfer figures are
    # no longer drawn here, so that this script does not overwrite figures/fig4_transfer.pdf.
    series_figure("delta_vol_pct", r"volume difference, % of $V_{exp}$", "figS1_volume")
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
