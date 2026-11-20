"""Edit-stage block G: test of scripts/edits/eval_readout.py and of the Birch-Murnaghan fit on synthetic numbers.

Run: envs/mace/.venv/Scripts/python.exe -I scripts/edits/eval_test_readout.py

No model and no result of the project is read. Rock-salt cells with planted lattice constants,
equation-of-state values, force constants and energies are written to a temporary folder in the file
formats of eval_relax.py, eval_eos.py, eval_fc.py and eval_energy.py; the read-out must return the
planted Yb excess, the planted efficacy and a reference-free energy read-out.
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_common import Z, write_json  # noqa: E402
from eval_eos import birch_murnaghan, fit_bm  # noqa: E402

LNS = ["Ho", "Er", "Tm", "Yb", "Lu"]
SERIES = {"famA": ("III", 0.080, 0.30), "famB": ("III", 0.040, -0.10), "famC": ("II", 0.010, 0.0)}
EDIT_LEFT = 0.25           # the edit leaves 25 % of the planted excess: rho = 0.75
E_REF = {"mA": {"Yb": -3.0}, "mB": {"Yb": +7.0}, "mE": {"Yb": -3.0}}   # arbitrary per-model Yb constants


def rocksalt(ln, x, a):
    from ase import Atoms
    return Atoms([ln, x], scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=[a, a, a], pbc=True)


def main():
    from ase.io import write
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="edits_readout_test_"))
    shells, key_of = {}, {}
    for f, (cls, _, _) in SERIES.items():
        for ln in LNS:
            key = f"{f}_{ln}"
            key_of[(f, ln)] = key
            a = 5.0 - 0.01 * (Z[ln] - 67)
            shells[key] = {"sets": ["S28_series"], "labels": [f"S28_series|{f}:{ln}"], "family": f, "ln": ln,
                           "tier": "strict", "anion": "S", "series_yb_valence": cls,
                           "valence": cls if ln == "Yb" else None, "formula": f"{ln}S", "centre": ln, "x": ["S"],
                           "n_atoms": 2, "n_centre": 1, "d_exp": a / 2, "vol_per_atom_exp": a ** 3 / 2,
                           "pairs": [[0, 1, 0, 0, 0]], "ref_vectors": [[0.5, 0.5, 0.5]]}
    write_json(tmp / "shells.json", shells)
    for model in ("mA", "mB", "mE"):
        left = {"mA": 1.0, "mB": 0.0, "mE": EDIT_LEFT}[model]
        (tmp / "relax" / "job1" / model).mkdir(parents=True)
        logs = {k: [] for k in ("relax", "eos", "fc", "energy")}
        for f, (cls, exc, gam) in SERIES.items():
            for ln in LNS:
                key = key_of[(f, ln)]
                yb = left if ln == "Yb" else 0.0
                # d = a * sqrt(3) / 2 for the pair (0,0,0)-(1/2,1/2,1/2); plant the excess in d
                d = shells[key]["d_exp"] * np.sqrt(3) + 0.002 * (Z[ln] - 67) * (model != "mB") + exc * yb
                a = 2 * d / np.sqrt(3)
                atoms = rocksalt(ln, "S", a)
                write(tmp / "relax" / "job1" / model / f"{key}.extxyz", atoms, format="extxyz")
                e = -10.0 - 0.1 * (Z[ln] - 67) + E_REF[model].get(ln, 0.0) + gam * yb
                logs["relax"].append({"key": key, "converged": True, "error": None, "energy": e,
                                      "volume": atoms.get_volume()})
                v0 = atoms.get_volume() / 2
                b0 = 100.0 - 1.0 * (Z[ln] - 67) - 20.0 * yb
                logs["eos"].append({"key": key, "relaxed": {"fit_ok": True, "V0_in_range": True, "V0": v0, "B0_GPa": b0},
                                    "frozen": {"fit_ok": True, "V0_in_range": True, "V0": v0, "B0_GPa": b0}})
                logs["fc"].append({"key": key, "onsite": {"k_on_mean": 10.0 + 0.2 * (Z[ln] - 67) - 3.0 * yb},
                                   "gamma": {"nu_min": 150.0 + 2.0 * (Z[ln] - 67) - 30.0 * yb, "stable_at_gamma": True}})
                logs["energy"].append({"key": key, "energy_per_centre": e})
        for sub, recs in logs.items():
            path = tmp / sub / "job1" / f"{model}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes("".join(json.dumps(r) + "\n" for r in recs).encode("utf-8"))
    out = tmp / "readout.json"
    subprocess.run([sys.executable, "-I", str(HERE / "eval_readout.py"), "--a", "mA", "--b", "mB", "--edits", "mE",
                    "--root", str(tmp), "--shells", str(tmp / "shells.json"), "--out", str(out)], check=True)
    r = json.loads(out.read_text(encoding="utf-8"))

    def close(x, y, tol=1e-6):
        assert abs(x - y) < tol, (x, y)

    d = r["properties"]["d"]
    for f, (cls, exc, _) in SERIES.items():
        close(d["a_vs_b"]["series"][f]["Delta_Yb"], exc)
        assert d["a_vs_b"]["series"][f]["neighbours_are_Tm_Lu"] and d["a_vs_b"]["series"][f]["rank_Yb"] == 1
    close(d["a_vs_b"]["by_class"]["III|strict"]["mean_Delta_Yb"], 0.06)
    close(d["a_vs_b"]["by_class"]["II|strict"]["mean_Delta_Yb"], 0.01)
    close(d["edits"]["mE"]["rho"]["III|strict"]["rho"], 1 - EDIT_LEFT)
    close(r["properties"]["B0"]["a_vs_b"]["by_class"]["III|strict"]["mean_Delta_Yb"], -20.0)
    close(r["properties"]["B0"]["edits"]["mE"]["rho"]["III|strict"]["rho"], 1 - EDIT_LEFT)
    close(r["properties"]["k_on"]["a_vs_b"]["by_class"]["III|strict"]["mean_Delta_Yb"], -3.0)
    close(r["properties"]["nu_min"]["a_vs_b"]["by_class"]["II|strict"]["mean_Delta_Yb"], -30.0)
    # Energy: the per-model Yb constants (-3 and +7 eV) must drop out; Gamma = gam - mean(gam) in the group.
    g = r["energy"]["a_vs_b"]["groups"]["III|Tm-Lu"]
    close(g["Gamma"]["famA"], 0.30 - 0.10)
    close(g["Gamma"]["famB"], -0.10 - 0.10)
    close(r["energy"]["mE"]["rho_E"]["III|Tm-Lu"], 1 - EDIT_LEFT)
    assert "note" in r["energy"]["a_vs_b"]["groups"]["II|Tm-Lu"]
    s = r["compounds"]["summary"]
    assert s["III"]["n"] == 2 and s["II"]["n"] == 1
    # Birch-Murnaghan fit recovers planted parameters.
    v = np.linspace(0.94, 1.06, 11) * 20.0
    fit = fit_bm(v, birch_murnaghan(v, -5.0, 20.3, 0.8, 4.5))
    close(fit["V0"], 20.3, 1e-5)
    close(fit["B0_GPa"], 0.8 * 160.21766208, 1e-3)
    close(fit["B0_prime"], 4.5, 1e-3)
    shutil.rmtree(tmp)
    print("eval_readout and fit_bm: all checks passed")


if __name__ == "__main__":
    main()
