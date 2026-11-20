"""Count COD entries per lanthanide for candidate structure families (feasibility only).

No structure is selected and no model is run. Output: data/processed/cod_feasibility.csv,
used to decide whether the selection rules can reach >= 5 families before they were fixed.
Filters mirror the selection rules (room temperature, ambient pressure, R1 <= 0.07).
"""
import csv
import io
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "cod_feasibility.csv"
LN = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]

# family: (COD Hill formula template, accepted space-group numbers, label)
FAMILIES = {
    "Ln2O3_bixbyite": ("{ln}2 O3", {206}, "C-type Ln2O3, Ia-3"),
    "LnPO4_xenotime": ("{ln} O4 P", {141}, "xenotime LnPO4, I41/amd"),
    "LnPO4_monazite": ("{ln} O4 P", {14}, "monazite LnPO4, P21/n"),
    "LnF3_YF3": ("F3 {ln}", {62}, "YF3-type LnF3, Pnma"),
    "LnOCl_PbFCl": ("Cl {ln} O", {129}, "PbFCl-type LnOCl, P4/nmm"),
    "Ln_formate": ("C3 H3 {ln} O6", {160}, "Ln(HCOO)3, R3m"),
    "LnVO4_zircon": ("{ln} O4 V", {141}, "zircon LnVO4, I41/amd"),
    "Ln2O2S": ("{ln}2 O2 S", {164}, "Ln2O2S, P-3m1"),
    "Ln3Al5O12_garnet": ("Al5 {ln}3 O12", {230}, "garnet Ln3Al5O12, Ia-3d"),
    "Ln3Ga5O12_garnet": ("Ga5 {ln}3 O12", {230}, "garnet Ln3Ga5O12, Ia-3d"),
    "Ln2Ti2O7_pyrochlore": ("{ln}2 O7 Ti2", {227}, "pyrochlore Ln2Ti2O7, Fd-3m"),
    "Ln2Sn2O7_pyrochlore": ("{ln}2 O7 Sn2", {227}, "pyrochlore Ln2Sn2O7, Fd-3m"),
    "LnScO3_perovskite": ("{ln} O3 Sc", {62}, "perovskite LnScO3, Pnma"),
}
FIELDS = ["family", "ln", "n_all", "n_sg", "n_pass", "best_file", "best_Robs", "best_year"]


def hill(template, ln):
    """Hill order as COD stores it: C, H first when C is present, then alphabetical."""
    parts = template.format(ln=ln).split()
    sym = {p: p.rstrip("0123456789") for p in parts}
    if "C" in sym.values():
        key = lambda p: (0 if sym[p] == "C" else 1 if sym[p] == "H" else 2, sym[p])
    else:
        key = lambda p: sym[p]
    return "- " + " ".join(sorted(parts, key=key)) + " -"


def query(formula):
    url = "https://www.crystallography.net/cod/result?" + urllib.parse.urlencode(
        {"formula": formula.strip("- ").strip(), "format": "csv"})
    with urllib.request.urlopen(url, timeout=120) as r:
        text = r.read().decode("utf-8", "replace")
    rows = [l for l in text.splitlines() if not l.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(rows))))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def passes(row):
    t = fnum(row.get("celltemp")) or fnum(row.get("diffrtemp"))
    p = fnum(row.get("cellpressure")) or fnum(row.get("diffrpressure"))
    r = fnum(row.get("Robs")) or fnum(row.get("Rall"))
    room = t is None or 283 <= t <= 303
    ambient = p is None or p <= 110          # kPa
    # Many inorganic COD entries report no R factor; a missing R does not exclude an entry,
    # a reported R above 0.07 does (selection rule, revised 2026-11-06).
    return room and ambient and (r is None or r <= 0.07)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for fam, (tmpl, sgs, _label) in FAMILIES.items():
            for ln in LN:
                try:
                    rows = query(hill(tmpl, ln))
                except Exception as e:  # network error is recorded, not hidden
                    w.writerow({"family": fam, "ln": ln, "n_all": f"ERROR {e}"})
                    continue
                sg_rows = [r for r in rows if fnum(r.get("sgNumber")) in sgs]
                ok = [r for r in sg_rows if passes(r)]
                best = max(ok, key=lambda r: (fnum(r.get("Robs")) is not None, fnum(r.get("year")) or 0)) if ok else {}
                w.writerow({"family": fam, "ln": ln, "n_all": len(rows), "n_sg": len(sg_rows),
                            "n_pass": len(ok), "best_file": best.get("file", ""),
                            "best_Robs": best.get("Robs", ""), "best_year": best.get("year", "")})
                time.sleep(0.5)
            print("done", fam, flush=True)


if __name__ == "__main__":
    main()
