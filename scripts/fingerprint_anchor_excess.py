"""Fingerprint-stage descriptive check: the Yb excess inside each DFT label source.

For each S_exp family, excess(source) = d(Yb) - (d(Tm) + d(Lu)) / 2 (Yb lies midway between Tm and Lu in
Z, so this is the linear interpolation used for Delta), computed on
  * the DFT anchors (results/fingerprint/inputs/anchors.json: MP = `Yb_2` with `Tm_3`/`Lu_3`; Alexandria = plain
    `Yb` PBE), and
  * the relaxed structures of M_MP and M_OMAT (results/fingerprint/metrics.csv), for comparison.
Descriptive only; no rule. Output: results/fingerprint/anchor_excess.json.
Run: envs/mace/.venv/Scripts/python.exe -I scripts/fingerprint_anchor_excess.py
"""
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
T10 = ROOT / "results" / "fingerprint"
FAMILIES = ["Ln2O3_C-type", "LnPO4_xenotime", "LnVO4_zircon"]


def main():
    anchors = json.loads((T10 / "inputs" / "anchors.json").read_text(encoding="utf-8"))
    shells = json.loads((T10 / "inputs" / "shells.json").read_text(encoding="utf-8"))
    d = {}
    for a in anchors:
        if a["set"] == "S_exp" and a.get("status") == "ok":
            fam, ln = a["label"].split(":")
            d.setdefault(a["source"], {}).setdefault(fam, {})[ln] = a["d_dft"]
    key = {}
    for k, s in shells.items():
        for lab in s["labels"]:
            if lab.startswith("S_exp|"):
                fam, ln = lab.split("|", 1)[1].split(":")
                key[(fam, ln)] = k
    with open(T10 / "metrics.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for m in ("mace_mp", "mace_omat"):
        for (fam, ln), k in key.items():
            if ln in ("Tm", "Yb", "Lu"):
                r = next(r for r in rows if r["key"] == k and r["model"] == m)
                d.setdefault(m, {}).setdefault(fam, {})[ln] = float(r["d_model"])
    out = {}
    for src, fams in d.items():
        ex = {f: fams[f]["Yb"] - (fams[f]["Tm"] + fams[f]["Lu"]) / 2 for f in FAMILIES
              if all(x in fams.get(f, {}) for x in ("Tm", "Yb", "Lu"))}
        out[src] = {"excess_A": ex, "mean_A": sum(ex.values()) / len(ex) if ex else None}
        print(src, {f: round(v, 4) for f, v in ex.items()}, "mean", round(out[src]["mean_A"], 4))
    (T10 / "anchor_excess.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
