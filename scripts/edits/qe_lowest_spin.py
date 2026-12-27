"""Lowest-energy solution of the same-structure DFT test, from the raw pw.x outputs (the main result of Table 3).

One rule for all seven compounds and both cores: the unpolarised and the spin-polarised calculation with the same settings
are compared. If the spin-polarised one keeps a moment (absolute magnetisation above 0.05 mu_B per cell) and has the
lower energy, its distance is used; otherwise both are the same solution and the unpolarised distance stays.
YbN (Gaussian smearing) uses the Gaussian spin-polarised run of the divalent core; for the trivalent core the spin check
exists with Marzari-Vanderbilt smearing only (zero moment).

Run: <python with ase> -I scripts/edits/qe_lowest_spin.py
Output: results/edits/qe_core_readout_lowest.json (qe_core_readout.json is not changed).
"""
import json
import pathlib
import re
import sys

from ase.io import read

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "edits"))
from qe_core_readout import d_first_shell  # noqa: E402

QE = ROOT / "results" / "edits" / "qe_core"
RY = 13605.693122994  # meV


def parse(path):
    t = path.read_text(errors="ignore")
    e = [float(x) for x in re.findall(r"^!\s+total energy\s+=\s+(\S+) Ry", t, flags=re.M)]
    m = re.findall(r"total magnetization\s+=\s+(\S+)", t)
    a = re.findall(r"absolute magnetization\s+=\s+(\S+)", t)
    return {"file": path.relative_to(ROOT).as_posix(), "ended": "End final coordinates" in t, "energy_ry": e[-1],
            "last_pressure_kbar": float(re.findall(r"P=\s*(\S+)", t)[-1]),
            "total_moment": float(m[-1]) if m else None, "absolute_moment": float(a[-1]) if a else None,
            "d": d_first_shell(read(path, index=-1, format="espresso-out"))}


def main():
    old = json.loads((ROOT / "results/edits/qe_core_readout.json").read_text())
    out = {}
    for name, r in old.items():
        row = {k: r.get(k) for k in ("key", "valence", "d_exp", "d_mace_mp", "d_mace_omat", "d_mp_yb2_anchor", "mp_minus_omat")}
        for tag in ("yb2", "yb3"):
            base = QE / "ybn_gauss" / f"gauss_YbN_{tag}.out" if name == "YbN" else QE / "outputs" / f"{name}_{tag}.out"
            spin = QE / "checks" / f"spin_{name}_{tag}.out"
            if name == "YbN" and tag == "yb2":
                spin = QE / "ybn_gauss" / "gauss_spin_YbN_yb2.out"
            if name == "NaYbS2" and tag == "yb3":
                spin = QE / "checks" / "spinscf_NaYbS2_yb3.out"
            b, s = parse(base), parse(spin)
            assert abs(b["d"] - r[f"d_{tag}"]) < 1e-6, (name, tag, b["d"], r[f"d_{tag}"])
            same_smearing = not (name == "YbN" and tag == "yb3")
            de = (s["energy_ry"] - b["energy_ry"]) * RY if same_smearing else None
            use = s["absolute_moment"] > 0.05
            assert not use or de < 0, (name, tag, de)
            row[tag] = {"unpolarised": b, "spin": s, "spin_minus_unpolarised_meV_per_cell": de, "lowest": "spin" if use else "unpolarised"}
            row[f"d_{tag}_unpolarised"] = b["d"]
            row[f"d_{tag}"] = s["d"] if use else b["d"]
            row[f"last_pressure_kbar_{tag}"] = (s if use else b)["last_pressure_kbar"]
        row["yb2_minus_yb3"] = row["d_yb2"] - row["d_yb3"]
        row["ratio"] = row["yb2_minus_yb3"] / row["mp_minus_omat"]
        row["ratio_unpolarised"] = r["yb2_minus_yb3"] / r["mp_minus_omat"]
        out[name] = row
    (ROOT / "results/edits/qe_core_readout_lowest.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    for n, r in out.items():
        for tag in ("yb2", "yb3"):
            s = r[tag]
            de = s["spin_minus_unpolarised_meV_per_cell"]
            print(f"{n:7s}{tag} ended {s['spin']['ended']!s:5s} |m| {s['spin']['absolute_moment']:.2f} dE {'--' if de is None else f'{de:+.2f}'} meV "
                  f"d {s['unpolarised']['d']:.4f} -> spin {s['spin']['d']:.4f} use {s['lowest']}")
        print(f"   diff {r['yb2_minus_yb3']:.4f} ratio {r['ratio']:.4f} (unpolarised {r['ratio_unpolarised']:.4f}); "
              f"|err| div {abs(r['d_yb2']-r['d_exp']):.4f} tri {abs(r['d_yb3']-r['d_exp']):.4f}; "
              f"to model div {r['d_yb2']-r['d_mace_mp']:+.4f} tri {r['d_yb3']-r['d_mace_omat']:+.4f}"
              + (f"; to MP {r['d_yb2']-r['d_mp_yb2_anchor']:+.4f}" if r["d_mp_yb2_anchor"] else ""))


if __name__ == "__main__":
    main()
