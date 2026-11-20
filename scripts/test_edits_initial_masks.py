"""Localisation-stage unit test: a change confined to the Yb masks leaves Yb-free predictions unchanged.

For each level ("emb", "elem") the masked entries of a CPU float64 copy of M_MP are replaced by random
values (and, for "elem", Yb's E0 is shifted by 1 eV). Checks:
  1. Yb-free structures: energies exactly equal; forces within the noise floor of the unmodified model.
     The floor is measured by running the unmodified model twice: autograd force sums on CPU are not
     bit-reproducible (1-ulp differences, about 2e-16 eV/A, even single-threaded). Tolerance = max(10 x
     floor, 1e-12 eV/A).
  2. the Yb structure changes (energy or forces by more than 1e-6);
  3. sensitivity control: the same perturbation at Tm (present in the Yb-free set) changes the Yb-free
     forces by more than 1e-6 eV/A, i.e. the test can fail.
Structures: C-type Tm2O3 and Lu2O3 (Yb-free), C-type Yb2O3 (with Yb), from the fingerprint-stage inputs.
Run: envs/mace/.venv/Scripts/python.exe -I scripts/test_edits_initial_masks.py
"""
import copy
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import edits_initial_masks as tm  # noqa: E402

torch.manual_seed(20261106)
torch.set_num_threads(1)


def predictions(model, frames):
    from mace.calculators import MACECalculator
    calc = MACECalculator(models=[model], device="cpu", default_dtype="float64")
    out = []
    for a in frames:
        b = a.copy()
        b.calc = calc
        out.append((torch.tensor(b.get_potential_energy()), torch.tensor(b.get_forces())))
    return out


def max_diff(p, q):
    """(max |dE|, max |dF|) over a list of (E, F) predictions."""
    de = max(float((a[0] - b[0]).abs()) for a, b in zip(p, q))
    df = max(float((a[1] - b[1]).abs().max()) for a, b in zip(p, q))
    return de, df


def perturb(model, masks, iz_e0=None):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in masks:
                p.data[masks[name]] = torch.randn(int(masks[name].sum()), dtype=p.dtype)
        if iz_e0 is not None:
            model.atomic_energies_fn.atomic_energies[iz_e0] += 1.0


def main():
    from ase.io import read
    frames = {str(a.info["key"]): a for a in read(ROOT / "results/fingerprint/inputs/inputs.extxyz", ":")}
    yb_free = [frames["1520870"], frames["1537844"]]          # Tm2O3, Lu2O3 (C-type)
    with_yb = [frames["2300542"]]                              # Yb2O3 (C-type)
    base = torch.load(ROOT / "weights/mace-mp-0-medium.model", map_location="cpu", weights_only=False).double()
    ref_free, ref_yb = predictions(base, yb_free), predictions(base, with_yb)
    floor_e, floor_f = max_diff(predictions(copy.deepcopy(base), yb_free), ref_free)
    tol_f = max(10 * floor_f, 1e-12)
    print(f"noise floor of the unmodified model: dE {floor_e:.1e} eV, dF {floor_f:.1e} eV/A; tolerance {tol_f:.1e}")
    ok = floor_e == 0.0
    for level in ("emb", "elem"):
        m = copy.deepcopy(base)
        masks = tm.yb_masks(m, level)
        print(level, "masked entries:", sum(tm.count(masks).values()), tm.count(masks))
        perturb(m, masks, iz_e0=tm.element_index(m, 70) if level == "elem" else None)
        de, df = max_diff(predictions(m, yb_free), ref_free)
        dye, dyf = max_diff(predictions(m, with_yb), ref_yb)
        unchanged = de == 0.0 and df <= tol_f
        changed = dye > 1e-6 or dyf > 1e-6
        print(f"  {level}: Yb-free dE {de:.1e}, dF {df:.1e} -> unchanged = {unchanged}; "
              f"Yb2O3 dE {dye:.3g}, dF {dyf:.3g} -> changed = {changed}")
        m2 = copy.deepcopy(base)
        perturb(m2, tm.yb_masks(m2, level, z=69))
        ce, cf = max_diff(predictions(m2, yb_free), ref_free)
        detects = cf > 1e-6
        print(f"  {level}: control at Tm: Yb-free dF {cf:.3g} -> detected = {detects}")
        ok &= unchanged and changed and detects
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
