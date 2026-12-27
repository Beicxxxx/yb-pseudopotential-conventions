"""Initial-edit data preparation (label alignment).

1. Per-element constants c_el fitted jointly by least squares on S_edit-train to E_OMat24 - E_M_MP, all
   elements free. [choice] the fit is on per-atom energies (dE_f / N_f against
   n_el,f / N_f), minimum-norm lstsq; condition number reported.
2. Aligned labels for S_edit-train/val/test and S_val: REF_energy = E_OMat24 - sum_{el != Yb} n_el c_el,
   REF_forces = OMat24 forces (unchanged). Yb's constant becomes E_E0.
3. E_E0 checkpoint: M_MP with atomic_energies[Yb] += c_Yb (weights/, never committed).
4. Replay set for E_ref: every S_probe frame without Yb, labelled with M_MP's own float64 predictions.

Run in the MACE env with the GPU: envs/mace/.venv/Scripts/python.exe -I scripts/edits_initial_prepare.py
Outputs: external_data/edits_initial/{S_edit_train,S_edit_val,S_edit_test,S_val}_aligned.extxyz,
replay.extxyz, SHA256SUMS; weights/mace-mp-0-medium-E_E0.model; results/edits_initial/alignment.json.
Model energies are cached in results/edits_initial/mp_energies_train.json (rerun-safe).
"""
import hashlib
import json
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
G = pathlib.Path("external_data")
SETS = G / "omat24" / "sets"
OUT_G = G / "edits_initial"
OUT_R = ROOT / "results" / "edits_initial"
W = ROOT / "weights"
SHA = {"S_edit_train": "82b5246ece6b9d5611eadc4a28012b87773b83d57b29eaa53403938f4b1419fa",
       "S_edit_val": "7eb762ed0293a22485399674c78675870a3b192964cd54ff3eac2a4acfc3095a",
       "S_edit_test": "d745cf537897a1418436639aa7cff9bebc8ece8937d8366a6bca58ab0890ddd2",
       "S_val": "839e257a54c1ddb1852e4ab100418ccae9688578f4a3b0aff4c413e6361f468f"}
PROBE_SHA = "1b8526037d3027a5efbfdf2928ae62c19eadf8b66efb08a6c4ea4a3873699e80"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_checked(path, expected):
    from ase.io import read
    got = sha256(path)
    if got != expected:
        raise SystemExit(f"{path}: SHA-256 {got} != {expected}")
    return read(path, ":")


def mp_calc():
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=str(W / "mace-mp-0-medium.model"), device="cuda", default_dtype="float64")


def main():
    from ase.io import write
    OUT_G.mkdir(parents=True, exist_ok=True)
    OUT_R.mkdir(parents=True, exist_ok=True)
    data = {k: read_checked(SETS / f"{k}.extxyz", v) for k, v in SHA.items()}
    calc = mp_calc()

    # 1. M_MP energies on S_edit-train (cached by sid).
    cache_path = OUT_R / "mp_energies_train.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    for i, a in enumerate(data["S_edit_train"]):
        sid = str(a.info["sid"])
        if sid in cache:
            continue
        b = a.copy()
        b.calc = calc
        cache[sid] = float(b.get_potential_energy())
        if (i + 1) % 500 == 0:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  M_MP energies {i + 1}/{len(data['S_edit_train'])}", flush=True)
    cache_path.write_text(json.dumps(cache), encoding="utf-8")

    train = data["S_edit_train"]
    elements = sorted({s for a in train for s in a.get_chemical_symbols()})
    A = np.array([[a.get_chemical_symbols().count(el) / len(a) for el in elements] for a in train])
    y = np.array([(a.get_potential_energy() - cache[str(a.info["sid"])]) / len(a) for a in train])
    c, _, rank, sv = np.linalg.lstsq(A, y, rcond=None)
    const = dict(zip(elements, map(float, c)))
    resid = y - A @ c
    info = {"fit": "per-atom least squares on S_edit-train, minimum norm", "n_frames": len(train),
            "elements": elements, "rank": int(rank), "condition_number": float(sv[0] / sv[-1]),
            "c_eV": const, "c_Yb_eV": const["Yb"],
            "rms_per_atom_residual_meV": float(np.sqrt(np.mean(resid ** 2)) * 1000)}
    print(f"alignment: {len(elements)} elements, rank {rank}, cond {info['condition_number']:.3g}, "
          f"c_Yb {const['Yb']:.4f} eV, RMS residual {info['rms_per_atom_residual_meV']:.1f} meV/atom")

    # 2. Aligned label files; frames with an element outside the fit are reported and excluded.
    for k, frames in data.items():
        out, skipped = [], []
        for a in frames:
            sym = a.get_chemical_symbols()
            missing = sorted(set(sym) - set(elements))
            if missing:
                skipped.append({"sid": str(a.info["sid"]), "missing": missing})
                continue
            e = a.get_potential_energy() - sum(const[el] for el in sym if el != "Yb")
            b = a.copy()
            f = a.get_forces().copy()
            b.calc = None
            b.info = {**{kk: a.info[kk] for kk in ("sid", "parent_id", "omat_subset")}, "REF_energy": float(e),
                      "config_type": "Default"}
            b.arrays["REF_forces"] = f
            out.append(b)
        write(OUT_G / f"{k}_aligned.extxyz", out, format="extxyz")
        info[f"{k}_frames"] = len(out)
        info[f"{k}_excluded"] = skipped
        print(f"  {k}: {len(out)} aligned, {len(skipped)} excluded (element outside the fit)", flush=True)

    # 3. E_E0 checkpoint.
    m = torch.load(W / "mace-mp-0-medium.model", map_location="cpu", weights_only=False)
    iz = [int(x) for x in m.atomic_numbers.tolist()].index(70)
    with torch.no_grad():
        m.atomic_energies_fn.atomic_energies[iz] += const["Yb"]
    torch.save(m, W / "mace-mp-0-medium-E_E0.model")
    info["E_E0_checkpoint_sha256"] = sha256(W / "mace-mp-0-medium-E_E0.model")

    # 4. Replay set: Yb-free S_probe frames relabelled with M_MP (float64).
    from ase.io import read
    if sha256(G / "mptrj" / "S_probe.extxyz") != PROBE_SHA:
        raise SystemExit("S_probe SHA-256 mismatch")
    probe = read(G / "mptrj" / "S_probe.extxyz", ":")
    replay = []
    for i, a in enumerate(probe):
        if "Yb" in a.get_chemical_symbols():
            continue
        b = a.copy()
        b.calc = calc
        e, f = float(b.get_potential_energy()), b.get_forces().copy()
        b.calc = None
        b.info = {"REF_energy": e, "config_type": "Default", "probe_index": i}
        b.arrays["REF_forces"] = f
        replay.append(b)
        if (i + 1) % 500 == 0:
            print(f"  replay {i + 1}/{len(probe)}", flush=True)
    write(OUT_G / "replay.extxyz", replay, format="extxyz")
    info["replay_frames"] = len(replay)
    info["S_probe_frames"] = len(probe)
    (OUT_R / "alignment.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    with open(OUT_G / "SHA256SUMS", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_G.glob("*.extxyz")):
            fh.write(f"{sha256(p)}  {p.name}\n")
    print(f"replay: {len(replay)} Yb-free frames of {len(probe)}; done")


if __name__ == "__main__":
    main()
