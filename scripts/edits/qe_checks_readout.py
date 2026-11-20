"""Read-out of the checks of the same-structure Quantum ESPRESSO test (scripts/edits/qe_core_readout.py),
asked for by the second result-to-claim gate (2026-11-19).

Runs (pw.x outputs in results/edits/qe_core/checks/, inputs and ld1.x files in qe_checks_run.tgz there):
- spin_<compound>_<yb2|yb3>: the production vc-relax with nspin=2 and a ferromagnetic start (Yb 0.5, other species
  0.1); all other settings as in production (ecutwfc 60 / ecutrho 480 Ry, MV 0.01 Ry, 0.15 1/A k spacing).
- cut90_<compound>_<tag>: YbN, YbO, YbTe at ecutwfc 90 / ecutrho 720 Ry, non-spin as production.
- eos90_<s>: the trivalent YbN equation-of-state points at 90 / 720 Ry (same scaled cells as eos_<s>).
- spinscf_NaYbS2_yb3: nspin=2 scf (with stress) at the final geometry of the production NaYbS2 trivalent run. The
  vc-relax spin_NaYbS2_yb3 hung in MPI after four relaxation steps (all with zero magnetization); its output is kept as
  spin_NaYbS2_yb3_hung.out and not read.
- rst_<compound>_<tag>: vc-relax restarted from the final geometry of a production run whose last pressure exceeded
  0.2 kbar in magnitude; same settings.
- ld1_<tag>: ld1.x regeneration of the two Yb potentials with transferability tests (all-electron against PAW
  excitation energies of test valence configurations) and logarithmic derivatives at r = 2.8 bohr.
The distance d is the function of qe_core_readout.py (mean first-shell Yb-anion distance).
Usage: envs/mace/.venv/Scripts/python.exe -I scripts/edits/qe_checks_readout.py
Output: results/edits/qe_checks_readout.json
"""
import json
import pathlib
import re
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qe_core_readout import d_first_shell  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHK = ROOT / "results" / "edits" / "qe_core" / "checks"
BASE = json.loads((ROOT / "results" / "edits" / "qe_core_readout.json").read_text(encoding="utf-8"))


def run(name):
    f = CHK / f"{name}.out"
    if not f.exists():
        return None
    txt = f.read_text(errors="ignore")
    # vc-relax: converged when the final coordinates are printed; scf (spinscf_*): when the job ends
    ok = "End final coordinates" in txt or (name.startswith("spinscf_") and "JOB DONE" in txt)
    p = [float(l.split("P=")[1]) for l in txt.splitlines() if "P=" in l]
    mag = [float(x) for x in re.findall(r"total magnetization\s*=\s*(-?[\d.]+)", txt)]
    absmag = [float(x) for x in re.findall(r"absolute magnetization\s*=\s*(-?[\d.]+)", txt)]
    out = {"converged": ok, "last_pressure_kbar": p[-1] if p else None,
           "d": d_first_shell(read(f, index=-1, format="espresso-out")) if ok else None}
    if mag:
        out["total_magnetization_bohr_mag_per_cell"] = mag[-1]
        out["absolute_magnetization_bohr_mag_per_cell"] = absmag[-1] if absmag else None
    en = [l for l in txt.splitlines() if l.startswith("!")]
    if en:
        out["final_energy_ry"] = float(en[-1].split()[4])
    return out


def eos90():
    from ase.eos import EquationOfState
    bohr, ry = 0.529177210903, 13.605693122994
    v, e, p = [], [], []
    for f in sorted(CHK.glob("eos90_*.out")):
        txt = f.read_text(errors="ignore")
        if "JOB DONE" not in txt:
            continue
        v.append(float([l for l in txt.splitlines() if "unit-cell volume" in l][0].split()[3]) * bohr ** 3)
        e.append(float([l for l in txt.splitlines() if l.startswith("!")][-1].split()[4]) * ry)
        p.append(float([l for l in txt.splitlines() if "P=" in l][-1].split("P=")[1]))
    if len(v) < 5:
        return None
    v0, _, _ = EquationOfState(np.array(v), np.array(e), eos="birchmurnaghan").fit()
    # zero-stress estimate: linear interpolation of the stress pressure in volume
    order = np.argsort(v)
    vz = float(np.interp(0.0, np.array(p)[order][::-1], np.array(v)[order][::-1]))
    return {"d_fit": float((4 * v0) ** (1 / 3) / 2), "d_zero_stress": float((4 * vz) ** (1 / 3) / 2), "n_points": len(v)}


def ld1(tag):
    """Transferability (ld1.x test mode, iswitch=2, on the production UPF) and logarithmic derivatives (ld1.x
    regeneration with rlderiv=2.8 bohr, files <tag>.dlog and <tag>ps.dlog, columns E (Ry) and l = 0..3)."""
    d = CHK / "ld1"
    f = d / f"test_{tag}.out"
    if not f.exists():
        return None
    txt = f.read_text(errors="ignore")
    confs = re.findall(r"configts\(\d\)='([^']*)'", (d / f"test_{tag}.in").read_text())
    ae = [float(x) for x in re.findall(r"dEtot_ae\s*=\s*(-?[\d.]+)", txt)]
    ps = [float(x) for x in re.findall(r"dEtot_ps\s*=\s*(-?[\d.]+)", txt)]
    # test configuration 1 is the reference; dEtot of configurations 2..n is relative to it
    tests = [{"config": c, "dEtot_ae_ry": a, "dEtot_ps_ry": p, "ps_minus_ae_mry": (p - a) * 1e3}
             for c, a, p in zip(confs[1:], ae, ps)]
    out = {"transferability": tests,
           "max_abs_error_mry": max(abs(t["ps_minus_ae_mry"]) for t in tests) if tests else None}
    ldae, ldps = d / f"{tag}.dlog", d / f"{tag}ps.dlog"
    if ldae.exists() and ldps.exists():
        a, p = np.loadtxt(ldae), np.loadtxt(ldps)
        e = a[:, 0]
        chans = {}
        for l in range(4):
            poles = lambda y: [round(float(x), 3) for x in e[1:][np.diff(y) > 3]]  # upward jumps are poles
            dd = np.abs(np.arctan(a[:, l + 1]) - np.arctan(p[:, l + 1]))
            dd = np.minimum(dd, np.pi - dd)
            chans[f"l{l}"] = {"poles_ae_ry": poles(a[:, l + 1]), "poles_ps_ry": poles(p[:, l + 1]),
                              "max_abs_datan": float(dd.max())}
        out["logder"] = {"r_bohr": 2.8, "energy_window_ry": [float(e[0]), float(e[-1])], "channels": chans}
    return out


def main():
    rows = {}
    for name, b in BASE.items():
        row = {}
        for tag in ("yb2", "yb3"):
            # YbN: the checks repeat the Marzari-Vanderbilt runs, so they are compared with the MV values
            r = {"production_d": b.get(f"d_{tag}_mv", b[f"d_{tag}"])}
            for kind in ("spin", "spinscf", "cut90", "rst"):
                x = run(f"{kind}_{name}_{tag}")
                if x is not None:
                    r[kind] = x
                    if x.get("d") is not None and r["production_d"] is not None:
                        r[f"{kind}_minus_production"] = x["d"] - r["production_d"]
            row[tag] = r
        for kind in ("spin", "cut90"):
            a, c = row["yb2"].get(kind, {}).get("d"), row["yb3"].get(kind, {}).get("d")
            if a is not None and c is not None:
                row[f"{kind}_yb2_minus_yb3"] = a - c
        rows[name] = row
    e = eos90()
    if e:
        rows["YbN"]["yb3"]["eos90"] = e
        rows["YbN"]["yb3"]["eos90_minus_production"] = e["d_fit"] - BASE["YbN"].get("d_yb3_mv", BASE["YbN"]["d_yb3"])
    out = {"compounds": rows, "ld1": {t: ld1(t) for t in ("yb2", "yb3")}}
    (ROOT / "results/edits/qe_checks_readout.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, r in rows.items():
        for t in ("yb2", "yb3"):
            s = r[t]
            print(n, t, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k.endswith("_minus_production")},
                  "mag", s.get("spin", {}).get("total_magnetization_bohr_mag_per_cell"),
                  "P_rst", s.get("rst", {}).get("last_pressure_kbar"))
    print(json.dumps(out["ld1"], indent=1))


if __name__ == "__main__":
    main()
