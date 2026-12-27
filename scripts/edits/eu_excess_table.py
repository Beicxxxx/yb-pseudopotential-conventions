"""SI table: excess Delta(Eu) of every series with a Eu member, five model pairs (published models)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "refs_v2"))
from new_readouts import PAIRS as MODEL_PAIRS, renew_readout  # noqa: E402

PAIRS = [("MACE", "mp_omat"), ("MACE-MPA", "mpa_omat"), ("eqV2-S", "eqv2_mp_eqv2_omat"),
         ("Nequix", "nequix_mp_nequix_omat"), ("SevenNet", "sevennet_l3i5_sevennet_omat")]
SERIES = [("S_exp:Ln2O3_C-type", "Ln$_2$O$_3$ (C-type)"), ("S_exp:LnVO4_zircon", "LnVO$_4$ (zircon)"),
          ("KLnS2_R-3m", r"KLnS$_2$ ($R\bar{3}m$)"), ("RbLnS2_R-3m", r"RbLnS$_2$ ($R\bar{3}m$)"),
          ("LnN_rocksalt", "LnN (rock salt)"), ("LnS_rocksalt", "LnS (rock salt)"),
          ("LnSe_rocksalt", "LnSe (rock salt)"), ("LnTe_rocksalt", "LnTe (rock salt)")]


def main():
    data = {}
    for name, stem in PAIRS:
        d = renew_readout(json.loads((ROOT / f"results/edits/eval/readout_{stem}.json").read_text()),
                          next(k for k, v in MODEL_PAIRS.items() if v == stem))
        data[name] = d["properties"]["d"]["a_vs_b"]["series"]

    with_eu = {s for v in data.values() for s in v if v[s]["Delta"].get("Eu") is not None}
    assert with_eu == {s for s, _ in SERIES}, with_eu
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", "Series & " + " & ".join(n for n, _ in PAIRS) + r" \\", r"\midrule"]
    for key, label in SERIES:
        cells = []
        for name, _ in PAIRS:
            x = data[name][key]["Delta"].get("Eu")
            cells.append("--" if x is None else ("0.000" if abs(x) < 0.0005 else f"${x:+.3f}$"))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    (ROOT / "paper/si/tab_eu.tex").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
