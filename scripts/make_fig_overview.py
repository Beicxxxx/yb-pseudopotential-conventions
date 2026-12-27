"""Figure 1 of the paper: overview schematic (no data are plotted).

Usage: python -I scripts/make_fig_overview.py  ->  paper/figures/fig1_overview (.pdf and .png)

Reads no result file. Every label is a definition already stated in the manuscript: pseudopotentials and label
sources (Introduction), model pairs (Methods, "Conventions and models"), Yb-indexed parameter groups and their sizes (Methods,
"Edits"), edit and evaluation sets (Methods, "Edit data and label alignment"), and the read-outs (Methods,
"Read-outs of the edits" and Results). Style as scripts/make_figures_edits.py: Arial only, code names included (Liberation Sans,
metric-compatible, only where Arial is missing), width 180 mm, vector PDF with TrueType text (pdf.fonttype 42), PNG preview at 300 dpi; palette of
make_figures_edits.P (red = MPtrj / Yb_2, blue = OMat24 / Yb_3 as in the crossing figure; edit families as in the
edit figures). Smallest text 6.5 pt (5.8 pt when the figure is set at the 160 mm text width of the preprint); panel letters 11 pt bold.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

P = {"blue_main": "#0F4D92", "red_strong": "#B64342", "neutral": "#CFCECE", "grey": "#767676", "dark": "#4D4D4D",
     "teal": "#42949E", "violet": "#9A4D8E", "orange": "#E08A2E", "green": "#4C9F50"}
C2, C3, CPL = P["red_strong"], P["blue_main"], P["grey"]          # Yb_2 / MPtrj, Yb_3 / OMat24, plain Yb / sAlex
FAM = {"row": P["blue_main"], "more": P["orange"], "other": P["green"], "ft": P["red_strong"], "ctrl": P["grey"]}

W_MM, H_MM = 180.0, 118.0
TOP_SHIFT = 6.0  # panels a and b are drawn in their own axes, raised by this many mm
FS, SS, XS = 8, 7, 6.5          # headings / body / small text (pt)


def tint(hex_colour, f):
    """Mix a colour with white; f = share of white."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def box(ax, x, y, w, h, edge, fill=None, lw=0.8, r=1.2, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw, ls=ls,
                                edgecolor=edge, facecolor=fill if fill is not None else "white", zorder=z))


def arrow(ax, p0, p1, col=P["dark"], lw=0.9, ms=7, ls="-", rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=z))


def t(ax, x, y, s, size=SS, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    kw.setdefault("color", "black")
    ax.text(x, y, s, fontsize=size, **kw)


def letter(ax, x, y, s):
    t(ax, x, y, s, size=11, fontweight="bold", va="top")


def bracket(ax, x0, x1, y, col, label, size=XS, up=True, lw=1.0, mono=False, dx=0.0):
    d = 1.0 if up else -1.0
    ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color=col, lw=lw, solid_capstyle="butt", zorder=3)
    t(ax, (x0 + x1) / 2 + dx, y + 0.9 * d, label, size=size, ha="center", va="bottom" if up else "top", color=col,
      family="monospace" if mono else None)


def panel_a(ax):
    letter(ax, 0, 111, "a")
    t(ax, 5, 109.2, "Label sources differ in the Yb pseudopotential", size=FS, fontweight="bold")
    rows = [("MPtrj", "MP, 2022.9 release", r"Yb_2", r"4f$^{14}$ in core: divalent", C2, 100.5),
            ("sAlex", "Alexandria PBE", r"Yb", r"4f in the valence (assumed)", CPL, 91.0),
            ("OMat24", "", r"Yb_3", r"4f$^{13}$ in core: trivalent", C3, 81.5)]
    for name, sub, pp, desc, col, y in rows:
        box(ax, 2, y - 3.6, 25, 7.2, col, tint(col, 0.88))
        t(ax, 14.5, y + (1.3 if sub else 0), name, size=FS, ha="center", fontweight="bold", color=col)
        if sub:
            t(ax, 14.5, y - 1.8, sub, size=XS, ha="center", color=P["dark"])
        arrow(ax, (27.6, y), (32.4, y), col=col)
        box(ax, 33, y - 3.6, 38, 7.2, col, "white")
        t(ax, 35, y + 1.2, pp, size=SS, family="monospace", color=col, fontweight="bold")
        t(ax, 35, y - 1.8, desc, size=XS, color=P["dark"])
    t(ax, 2, 74.6, "Materials Project: Yb_2 until 2 May 2023, then Yb_3.\n"
                   "On a Yb(III) site, Yb_2 leaves holes in the anion p band\n"
                   "and is expected to lengthen the Yb–X bond.", size=XS, va="top", color=P["dark"],
      linespacing=1.15)


def panel_b(ax):
    x0 = 78
    letter(ax, x0, 111, "b")
    t(ax, x0 + 5, 109.2, "Foundation potentials inherit the convention", size=FS, fontweight="bold")
    # model column
    models = [("MACE-MP-0 ($M_{\\mathrm{MP}}$)", "MPtrj", C2, 100.5),
              ("MACE-MPA-0 ($M_{\\mathrm{MPA}}$)", "MPtrj + sAlex", P["violet"], 91.0),
              ("MACE-OMAT-0 ($M_{\\mathrm{OMAT}}$)", "OMat24", C3, 81.5)]
    for name, data, col, y in models:
        box(ax, x0 + 2, y - 3.6, 41, 7.2, col, tint(col, 0.9))
        t(ax, x0 + 4, y + 1.2, name, size=SS, color=col, fontweight="bold")
        t(ax, x0 + 4, y - 1.9, "trained on " + data, size=XS, color=P["dark"])
    t(ax, x0 + 2, 74.6, "Three more model families (eqV2-S,\nNequix, SevenNet): one model trained\n"
                        "on MPtrj, one on OMat24.", size=XS, va="top", color=P["dark"],
      linespacing=1.15)
    # bond sketch: two Yb(III)-X bonds
    bx = x0 + 50
    t(ax, bx, 104.4, "Yb(III)–X bond after relaxation", size=SS, color="black", fontweight="bold")
    for lab, col, length, y in (("Yb_2 labels", C2, 33.0, 98.0), ("Yb_3 labels", C3, 27.0, 90.0)):
        ax.plot([bx + 3, bx + 3 + length], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        for xx, el, fc in ((bx + 3, "Yb", col), (bx + 3 + length, "X", "white")):
            ax.add_patch(plt.Circle((xx, y), 2.3, facecolor=fc, edgecolor=col, lw=0.9, zorder=3))
            t(ax, xx, y - 0.1, el, size=XS, ha="center", color="white" if fc == col else col, fontweight="bold",
              zorder=4)
        t(ax, bx + 3, y - 4.1, lab, size=XS, color=col, family="monospace")
    ax.annotate("", xy=(bx + 36, 84.0), xytext=(bx + 30, 84.0),
                arrowprops=dict(arrowstyle="<->", color=P["dark"], lw=0.7, shrinkA=0, shrinkB=0))
    ax.plot([bx + 30, bx + 30], [85.2, 92.5], color=P["grey"], lw=0.5, ls=":")
    ax.plot([bx + 36, bx + 36], [85.2, 100.5], color=P["grey"], lw=0.5, ls=":")
    t(ax, bx + 37, 84.0, "Yb(III)\nexcess", size=XS, color=P["dark"], linespacing=1.0)
    t(ax, bx, 77.4, "Read against the clean lanthanide\nneighbours in each model; each\n"
                    "convention is closer to experiment\nfor one valence class.", size=XS, va="top", color=P["dark"], linespacing=1.15)
    # arrows from panel a to the models
    for y0, y1, col in ((100.5, 100.5, C2), (100.5, 92.2, C2), (91.0, 90.0, CPL), (81.5, 81.5, C3)):
        arrow(ax, (71.6, y0), (x0 + 1.4, y1), col=col, lw=0.7, ms=6)


def panel_c(ax):
    letter(ax, 0, 68, "c")
    t(ax, 5, 66.2, "Edits of the trained network and their read-outs", size=FS,
      fontweight="bold")
    # edit data
    box(ax, 2, 28, 27, 21, C3, tint(C3, 0.9))
    t(ax, 15.5, 45.4, "$S_{\\mathrm{edit}}$", size=FS, ha="center", color=C3, fontweight="bold")
    t(ax, 15.5, 36.6, "Yb frames of OMat24,\nYb_3 labels; frames with\na composition of $S_{\\mathrm{exp}}$,\n$S_{\\mathrm{pair}}$, $S_{\\mathrm{II}}$ or $S_{\\mathrm{held}}$\nremoved", size=XS,
      ha="center", color=P["dark"], linespacing=1.2)
    arrow(ax, (29.4, 38.5), (33.2, 38.5), col=C3)
    # network: M_MP
    box(ax, 33.5, 25, 94, 27, P["dark"], "#F7F7F7", lw=0.7, r=1.6)
    t(ax, 35.5, 49.6, "$M_{\\mathrm{MP}}$ (MACE-MP-0)", size=SS, color=P["dark"], fontweight="bold")
    t(ax, 125.0, 49.6, "blocks grouped by type; each site group is trained alone", size=XS, color=P["dark"],
      ha="right")
    t(ax, 35.5, 26.6, "edits start after the Yb energy constant $E_{\\mathrm{E0}}$, which changes no force", size=XS,
      color=P["dark"])
    blocks = [("one-hot\nelement", 36, 11, None),
              ("node\nembedding", 50, 15, "Yb row\n128"),
              ("interaction\nblocks 0, 1", 68, 17, "Yb skip slices\n16,384 each"),
              ("product\nblocks 0, 1", 88, 17, "Yb slices\n11,008; 3,584"),
              ("readout", 108, 10, None)]
    yb, hb = 30.6, 14
    for i, (lab, x, w, yb_lab) in enumerate(blocks):
        box(ax, x, yb, w, hb, P["dark"], "white", lw=0.7, r=0.8)
        t(ax, x + w / 2, yb + hb - 3.4, lab, size=XS, ha="center", color="black", linespacing=1.05)
        if yb_lab:
            ax.add_patch(plt.Rectangle((x + 0.9, yb + 0.9), w - 1.8, 5.8, facecolor=tint(P["orange"], 0.75),
                                       edgecolor="none", zorder=2))
            t(ax, x + w / 2, yb + 3.8, yb_lab, size=XS, ha="center", color="black", linespacing=1.05, zorder=3)
        if i + 1 < len(blocks):
            arrow(ax, (x + w + 0.3, yb + hb / 2), (blocks[i + 1][1] - 0.3, yb + hb / 2), lw=0.7, ms=5)
    arrow(ax, (118.3, yb + hb / 2), (121.0, yb + hb / 2), lw=0.7, ms=5)
    t(ax, 121.6, yb + hb / 2, "E, F", size=XS, color="black")
    t(ax, 35.5, 29.0, "shaded: Yb-indexed weights (47,488 with the row)", size=XS, color=P["dark"])
    # edit brackets above the network
    bracket(ax, 51.2, 63.8, 53.6, FAM["row"], "$E_{\\mathrm{emb}}$: Yb row", size=XS)
    bracket(ax, 69, 84, 53.6, FAM["more"], "site_int0/1", size=XS, mono=True)
    bracket(ax, 89, 104, 53.6, FAM["more"], "site_prod0/1", size=XS, mono=True, dx=-0.5)
    bracket(ax, 108.5, 117.5, 53.6, FAM["ft"], "FT_readout", size=XS, mono=True, dx=2.5)
    ax.plot([51.2, 51.2, 104, 104], [54.6 - 1.0 + 3.9, 54.6 + 3.9, 54.6 + 3.9, 54.6 - 1.0 + 3.9],
            color=FAM["more"], lw=1.0, zorder=3)
    t(ax, 77.6, 59.3, "$E_{\\mathrm{elem}}$: all Yb-indexed weights", size=XS, ha="center", va="bottom",
      color=FAM["more"])
    # below the network: fine-tuning, controls, other parents, reverse edits
    bracket(ax, 36, 118, 23.2, FAM["ft"], "fine-tuning of all weights (FT_naive; $E_{\\mathrm{ref}}$ with replay "
            "of Yb-free frames)", size=XS, up=False)
    lines = [(FAM["ctrl"], "Controls: Tm embedding row; 128 random weights that are not Yb-indexed "
                           "(two random sets)"),
             (FAM["other"], "Other parents: Yb row of $M_{\\mathrm{MPA}}$; two Yb rows of Nequix"),
             (C2, "Reverse edits of $M_{\\mathrm{OMAT}}$ (Yb row; all Yb-indexed weights) "
                  "on MPtrj frames with Yb_2 labels")]
    for k, (col, s) in enumerate(lines):
        y = 13.4 - 4.2 * k
        ax.plot([2.5, 5.5], [y, y], color=col, lw=2.2, solid_capstyle="butt")
        t(ax, 7, y, s, size=XS, color="black")
    # read-outs
    rx = 131.5
    box(ax, rx, 7, 47.5, 52, P["dark"], "white", lw=0.7, r=1.6)
    t(ax, rx + 2, 56, "Read-outs of the edits", size=SS, fontweight="bold")
    items = [("Yb(III) excess removed, $\\rho$", "Yb members of the three\nlanthanide oxide series"),
             ("Transfer to unseen Yb(III)", "held-out Yb(III) compounds"),
             ("Cost to Yb(II)", "15 Yb(II) compounds: bond\nmoves by less than 0.02 Å?"),
             ("Non-Yb forces, Yb frames", "$S_{\\mathrm{edit}}$ test frames; $S_{\\mathrm{val}}$\n"
                                         "(OMat24 validation split)"),
             ("Yb-free structures", "Yb-free frames of $S_{\\mathrm{probe}}$ (MPtrj)")]
    for y, (head, body) in zip((50.4, 40.6, 33.5, 23.7, 13.9), items):
        ax.add_patch(plt.Circle((rx + 3.4, y), 1.0, color=P["teal"], zorder=3))
        t(ax, rx + 5.6, y, head, size=SS, color="black", fontweight="bold")
        t(ax, rx + 5.6, y - 2.0, body, size=XS, va="top", color=P["dark"], linespacing=1.05)
    arrow(ax, (127.9, 44.0), (rx - 0.3, 44.0), col=P["teal"], lw=0.9, ms=6)


def main():
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
                         "font.monospace": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
    if "Arial" not in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams.update({"mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                             "mathtext.bf": "Liberation Sans:bold"})
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    top_h = H_MM - TOP_SHIFT
    ax = fig.add_axes([0, 0, 1, 1])
    top = fig.add_axes([0, TOP_SHIFT / H_MM, 1, top_h / H_MM])
    for a, h in ((ax, H_MM), (top, top_h)):
        a.set_xlim(0, W_MM)
        a.set_ylim(0, h)
        a.set_aspect("equal")
        a.axis("off")
        a.patch.set_alpha(0)
    top.plot([0, W_MM], [66.5, 66.5], color=P["neutral"], lw=0.6)
    panel_a(top)
    panel_b(top)
    panel_c(ax)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_overview.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
