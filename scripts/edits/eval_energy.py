"""Edit-stage block G, property (c): energy of the relaxed evaluation structures with one model.

Usage:
  <env python> -I scripts/edits/eval_energy.py --model mace_mp --sets S28_series

A single point at the model's own relaxed structure. Recorded per structure: total energy of the
cell, energy per atom, and energy per centre atom e_Ln = E_cell / n_centre (the lanthanide of the
series member), which is the input of the reaction-energy read-out of scripts/edits/eval_readout.py:

  G_m(s) = e_Yb(s) - [interpolation in Z of e_Ln(s) between the nearest clean neighbours, Tm and Lu]

for model m and series s. G_m(s) alone holds the model's reference-energy constant
E_ref(Yb) - interpolation of E_ref(Tm), E_ref(Lu), which depends on the pseudopotential and has no
physical meaning. The constant is the same for every series with the same two neighbours, so the
difference G_m(s) - G_m(t) between two series is free of it: it is the energy, per Yb atom, of the
balanced exchange reaction
  Yb-member(s) + interpolated Tm/Lu-members(t)  ->  Yb-member(t) + interpolated Tm/Lu-members(s),
in which every element and every anion group occurs on both sides. No DFT reference of our own and
no elemental reference energy is needed. An energy "per atom along one series minus the neighbour
interpolation" (one series only) is not used, because it keeps the constant.
Output: results/edits/eval/energy/<tag>.jsonl (one line per structure; resumable).
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_common import (R28, abs_path, add_model_args, append_jsonl, done_keys, host_info, make_calc,  # noqa: E402
                         model_tag, start_structures)


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--out-dir", default=str(R28 / "energy"))
    args = ap.parse_args()
    tag = args.tag or model_tag(args.model)
    out = abs_path(args.out_dir) / f"{tag}.jsonl"
    todo, shells = start_structures(args, tag)
    done = done_keys(out)
    calc, dtype = make_calc(args.model, args.device, args.head)
    host = host_info()
    for key, atoms, rrec in todo:
        if key in done:
            continue
        centre = shells[key]["centre"]
        n_centre = sum(s == centre for s in atoms.get_chemical_symbols())
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        fmax = float(np.sqrt((atoms.get_forces() ** 2).sum(axis=1).max()))
        append_jsonl(out, {"key": key, "model": tag, "model_arg": args.model, "dtype": dtype, **host,
                           "formula": shells[key]["formula"], "n_atoms": len(atoms), "centre": centre,
                           "n_centre": int(n_centre), "start_converged": bool(rrec["converged"]),
                           "energy": e, "energy_per_atom": e / len(atoms), "energy_per_centre": e / n_centre,
                           "energy_relax_record": rrec.get("energy"), "fmax_atoms": fmax})
        print(f"{tag} {key:10s} {shells[key]['formula']:22s} n={len(atoms):4d} n_centre={n_centre} done",
              flush=True)


if __name__ == "__main__":
    main()
