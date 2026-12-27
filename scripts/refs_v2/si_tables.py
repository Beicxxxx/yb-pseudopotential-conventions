"""LaTeX rows of the before/after comparison in the Supplementary Information (replaced reference structures).

Run: python3 -I scripts/refs_v2/si_tables.py results/refs_v2/<version>/compare.json
Writes paper/si/tab_refs_sources.tex, tab_refs_errors.tex and tab_refs_excess.tex from that file (published MACE models),
and tab_refs_models.tex (the other published models), tab_refs_edits.tex (edited models) and tab_refs_lanthanides.tex
(errors over the other lanthanide vanadates) from new_readouts.py.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
import new_readouts as nr  # noqa: E402

OUT = ROOT / "paper" / "si"
SRC = {"chakoumakos1994": "Chakoumakos 1994, N", "mullica1996": "Mullica 1996, X", "schellenberg2010": "Schellenberg 2010, X"}
REASON = {"9016426": "c", "1527109": "a2", "1526059": "d", "1526060": "d", "1526061": "d"}
TEXT = {"a": "O position shared", "a2": "O position calculated", "c": "data of NdVO$_4$", "d": "measured at 4.2 K"}
PUBLISHED = {"eqv2_mp": "eqV2-S, MPtrj", "eqv2_omat": "eqV2-S, OMat24", "nequix_mp": "Nequix, MPtrj",
             "nequix_omat": "Nequix, OMat24", "sevennet_l3i5": "SevenNet, MPtrj", "sevennet_omat": "SevenNet, OMat24",
             "eqv2_oms": r"\texttt{eqV2\_31M\_omat\_mp\_salex}", "nequix_oam": r"\texttt{nequix-oam-1}",
             "sevennet_mf_mpa": r"SevenNet-MF-ompa, \texttt{mpa}", "sevennet_mf_omat": r"SevenNet-MF-ompa, \texttt{omat24}"}
EDITS = ("E_emb", "E_elem", "E_emb_F", "E_ref", "E_emb_boot", "E_emb_cap20", "E_emb_cap10", "E_emb_distill", "E_emb_n1",
         "E_emb_n10", "E_emb_n100", "site_int0", "site_int1", "site_prod0", "site_prod1", "FT_naive", "FT_naive_lr1e-04",
         "FT_readout", "FT_naive_n1", "FT_naive_n10", "FT_naive_n100", "E_emb_mpa", "N_emb", "N_emb_skip", "N_emb_nbr",
         "N_emb_part_skip", "N_emb_part_nbr", "R_emb", "R_elem", "ctrl_Tm_emb", "ctrl_rand128", "ctrl_rand128_shared")
MODELS = ("mace_mp", "mace_mpa", "mace_omat")


def num(x, n=3):
    return "--" if x is None else f"${x:+.{n}f}$"


def frac(x):
    return f"{x:.3f}" if x >= 0 else f"${x:.3f}$"


def excess_rows():
    label = {("mace_mp", "mace_omat"): r"\MMP{} $-$ \MOMAT", ("mace_mpa", "mace_omat"): r"\MMPA{} $-$ \MOMAT",
             ("eqv2_mp", "eqv2_omat"): "eqV2-S", ("nequix_mp", "nequix_omat"): "Nequix",
             ("sevennet_l3i5", "sevennet_omat"): "SevenNet"}
    out = []
    for pair, name in label.items():
        first, delta, exc, _ = nr.VANADATE[pair]
        for tag, d, e in (("before", first["delta"], first["Delta_Yb"]), ("after", delta, exc["Yb"])):
            out.append(f"{name} & {tag} & " + " & ".join(num(d[ln], 4) for ln in ("Tm", "Yb", "Lu")) + f" & {num(e, 4)} \\\\")
    return out


def pair_cells(tags, key):
    if any(t.startswith("ctrl_Tm_emb") for t in tags):     # no Yb structure moves: the distances of the parent
        tags = ["mace_mp"]
    rows = [nr.NEW[(t, key)] for t in tags]
    return [num(None if any(r[k] is None for r in rows) else sum(r[k] for r in rows) / len(rows))
            for k in ("err_old", "err_new")]


def model_rows():
    out = []
    for m, name in PUBLISHED.items():
        rows = {k: r for (tag, k), r in nr.NEW.items() if tag == m and r["d_change"] is not None}
        big = max(rows, key=lambda k: abs(rows[k]["d_change"]))
        comp = re.sub(r"(\d+)", r"$_\1$", rows[big]["key"].split("_")[0])
        out.append(f"{name} & " + " & ".join(pair_cells([m], nr.YBVO4) + pair_cells([m], nr.YBMNSB))
                   + f" & {num(rows[big]['d_change'], 4)} ({comp}) \\\\")
    return out


def edit_rows():
    """One row per edit, mean over its runs; removed (R_*: injected) fraction with the first and the new LnVO4 series."""
    seeds = nr.jload(nr.R12 / "seeds" / "summary.json")["per_seed"]
    first = {(v, "s" + s.split(" ")[0]): (r[v]["rho"], r[v]["rho_per_family"], None)
             for s, r in seeds.items() for v in ("E_emb", "E_elem")}
    rho = nr.jload(nr.R12 / "analysis.json")["rho"]
    for v in ("E_emb_F", "E_ref"):
        first[(v, "s20261106")] = (rho[v]["rho"], {f: x["rho"] for f, x in rho[v]["per_family"].items()}, None)
    for r in nr.jload(nr.R28 / "analysis.json")["runs"]:
        e = r["efficacy"]
        if not r["seed"].endswith("_hw2"):
            first[(r["variant"], r["seed"])] = (e["rho"] if "rho" in e else e["injected"], e["per_family"], r["name"])
    out = []
    for v in EDITS:
        runs = {s: x for (w, s), x in first.items() if w == v}
        tags = [nr.tag_of(v, s) for s in runs]
        old = sum(x[0] for x in runs.values()) / len(runs)
        new = sum(nr.new_efficacy(v, s, x[1], x[2])[0] for s, x in runs.items()) / len(runs)
        out.append(r"\texttt{" + v.replace("_", r"\_") + f"}} & {len(runs)} & "
                   + " & ".join(pair_cells(tags, nr.YBVO4) + pair_cells(tags, nr.YBMNSB)) + f" & {frac(old)} & {frac(new)} \\\\")
    return out


def lanthanide_rows():
    """Error over the ten replaced LnVO4 members other than YbVO4: published models, then models with changed shared weights."""
    names = {"mace_mp": r"\MMP", "mace_mpa": r"\MMPA", "mace_omat": r"\MOMAT", **PUBLISHED}
    groups = [(n, [m]) for m, n in names.items()]
    for v in ("FT_naive", "FT_naive_lr1e-04", "FT_readout", "FT_naive_n1", "FT_naive_n10", "FT_naive_n100", "E_ref",
              "ctrl_rand128", "ctrl_rand128_shared"):
        groups.append((r"\texttt{" + v.replace("_", r"\_") + "}", sorted({m for m, _ in nr.NEW if m.startswith(v + "__")})))
    out = []
    for i, (n, tags) in enumerate(groups):
        (a0, s0), (a1, s1) = nr.other_lanthanides(tags)
        out.append((r"\addlinespace" + "\n" if i == len(names) else "")
                   + f"{n} & {len(tags)} & {a0:.4f} & {a1:.4f} & {num(s0, 4)} & {num(s1, 4)} \\\\")
    return out


def main():
    res = json.loads(pathlib.Path(sys.argv[1]).read_text())
    shells = json.loads((ROOT / "data/processed/refs_v2/shells.json").read_text())
    src, err = [], []
    for key, sh in shells.items():
        if sh["replaces"] is None:
            continue
        rows = {r["model"]: r for r in res["rows"] if r["key"] == key}
        r = rows["mace_mp"]
        old = r["old_key"]
        year = re.search(r"_journal_year\s+(\d+)", (ROOT / f"data/raw/cod/{old}.cif").read_text(encoding="utf-8"))[1]
        name = re.sub(r"(\d+)", r"$_\1$", key.split("_")[0])
        reason = "Mn and Sb positions shared" if key.startswith("YbMn") else TEXT[REASON.get(old, "a")]
        src.append(f"{name} & {old} ({year}) & {reason} & {SRC[sh['source']]} & {r['d_exp_old']:.4f} & "
                   f"{r['d_exp_new']:.4f} & {num(r['d_exp_new'] - r['d_exp_old'])} \\\\")
        cells = [f"{num(rows[m]['err_old'])} & {num(rows[m]['err_new'])}" for m in MODELS]
        dmax = max(abs(rows[m]["d_change"]) for m in MODELS if rows[m]["d_change"] is not None)
        err.append(f"{name} & " + " & ".join(cells) + f" & {dmax:.4f} \\\\")
    for name, rows in (("sources", src), ("errors", err), ("excess", excess_rows()), ("models", model_rows()),
                       ("edits", edit_rows()), ("lanthanides", lanthanide_rows())):
        (OUT / f"tab_refs_{name}.tex").write_bytes(("\n".join(rows) + "\n\\bottomrule\n").encode())
        print(name, *rows, sep="\n")


if __name__ == "__main__":
    main()
