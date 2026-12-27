"""Energy reference alignment and E_E0 checkpoint for a base model other than the frozen M_MP setup.

Same procedure as scripts/edits_initial_prepare.py steps 1 to 3 (label alignment),
written as a function so that it can run for any base model and any label set:
  1. per-element constants c_el: minimum-norm least squares on the training split of
     (E_label - E_base) / N against n_el / N, all elements free;
  2. aligned labels: REF_energy = E_label - sum_{el != Yb} n_el c_el, REF_forces = label forces (unchanged);
     a frame with an element outside the fit is excluded and listed;
  3. E_E0 checkpoint: the base model with atomic_energies[Yb] += c_Yb (float64 file, never committed).

Setups (--setup):
  edit_mpa    block E: base M_MPA, labels = OMat24 S_edit (SHA-pinned files of the selection stage)
  rev_omat    block D: base M_OMAT, labels = MPtrj S_rev (scripts/edits/build_rev_set.py)
  distill_mp  block F: base M_MP, structures = S_rev, labels = M_OMAT float64 predictions (energy and forces)
  self_mp     block F null: base M_MP, structures = S_rev, labels = the MPtrj DFT labels (`Yb_2`) of the input
              files; the same structures as distill_mp, so E_emb_self and E_emb_distill differ only in the labels
  check_frozen  regression test, no GPU: base M_MP on S_edit with the cached M_MP energies of the initial edit stage; the
                constants must equal results/edits_initial/alignment.json and the aligned files must equal the files
                of DATA/edits_initial (after CRLF -> LF: the frozen files have CRLF line ends). Nothing is written
                outside --out-dir.

Usage (MACE env; GPU float64 inference of the base model on the training split):
  python -I scripts/edits/prepare_alignment.py --setup edit_mpa|rev_omat|distill_mp|self_mp|check_frozen
         [--device cuda] [--out-dir DIR] [--limit N]        (--limit: smoke tests only)
Outputs in --out-dir (default results/edits/prep/<setup>): <stem>_{train,val,test,...}_aligned.extxyz,
alignment.json, <published>-E_E0-<setup>.model, base/label energy caches (resumable), SHA256SUMS.
The raw reverse set stays in results/edits/prep/rev (input of rev_omat, distill_mp and self_mp).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402

W = tc.WEIGHTS
OMAT_SETS = tc.DATA / "omat24" / "sets"
SETUPS = {
    "edit_mpa": {"base": W / "mace-mpa-0-medium.model", "label_model": None, "in_dir": OMAT_SETS,
                 "in_stem": "S_edit", "splits": ("train", "val", "test"), "extra": {"S_val": OMAT_SETS / "S_val.extxyz"},
                 "out_stem": "S_edit", "folder": "edit_mpa", "pinned_sha": True},
    "rev_omat": {"base": W / "mace-omat-0-medium.model", "label_model": None, "in_dir": tc.PREP / "rev",
                 "in_stem": "S_rev", "splits": ("train", "val", "test"), "extra": {},
                 "out_stem": "S_rev", "folder": "rev_omat", "pinned_sha": False},
    "distill_mp": {"base": W / "mace-mp-0-medium.model", "label_model": W / "mace-omat-0-medium.model",
                   "in_dir": tc.PREP / "rev", "in_stem": "S_rev", "splits": ("train", "val", "test"), "extra": {},
                   "out_stem": "S_distill", "folder": "distill_mp", "pinned_sha": False},
    "self_mp": {"base": W / "mace-mp-0-medium.model", "label_model": None, "in_dir": tc.PREP / "rev",
                "in_stem": "S_rev", "splits": ("train", "val", "test"), "extra": {},
                "out_stem": "S_self", "folder": "self_mp", "pinned_sha": False},
    "check_frozen": {"base": W / "mace-mp-0-medium.model", "label_model": None, "in_dir": OMAT_SETS,
                     "in_stem": "S_edit", "splits": ("train", "val", "test"), "extra": {"S_val": OMAT_SETS / "S_val.extxyz"},
                     "out_stem": "S_edit", "folder": "check_frozen", "pinned_sha": True},
}
KEEP_INFO = ("sid", "parent_id", "omat_subset", "subset")


def e0_checkpoint_name(setup):
    return f"{SETUPS[setup]['base'].stem}-E_E0-{setup}.model"


def fit_constants(train, e_base):
    """Step 1. train: frames with label energies (get_potential_energy); e_base: base-model energies, same order."""
    elements = sorted({s for a in train for s in a.get_chemical_symbols()})
    A = np.array([[a.get_chemical_symbols().count(el) / len(a) for el in elements] for a in train])
    y = np.array([(a.get_potential_energy() - e) / len(a) for a, e in zip(train, e_base)])
    c, _, rank, sv = np.linalg.lstsq(A, y, rcond=None)
    const = dict(zip(elements, map(float, c)))
    resid = y - A @ c
    info = {"fit": "per-atom least squares on the training split, minimum norm", "n_frames": len(train),
            "elements": elements, "rank": int(rank), "condition_number": float(sv[0] / sv[-1]),
            "c_eV": const, "c_Yb_eV": const["Yb"],
            "rms_per_atom_residual_meV": float(np.sqrt(np.mean(resid ** 2)) * 1000),
            "median_abs_per_atom_residual_meV": float(np.median(np.abs(resid)) * 1000)}
    return const, info


def aligned_frames(frames, const):
    """Step 2. Returns (aligned frames, excluded list)."""
    out, skipped = [], []
    for a in frames:
        sym = a.get_chemical_symbols()
        missing = sorted(set(sym) - set(const))
        if missing:
            skipped.append({"sid": str(a.info["sid"]), "missing": missing})
            continue
        e = a.get_potential_energy() - sum(const[el] for el in sym if el != "Yb")
        f = a.get_forces().copy()
        b = a.copy()
        b.calc = None
        b.info = {**{k: a.info[k] for k in KEEP_INFO if k in a.info}, "REF_energy": float(e),
                  "config_type": "Default"}
        b.arrays["REF_forces"] = f
        out.append(b)
    return out, skipped


def write_e0_checkpoint(base_path, c_yb, out_path):
    """Step 3. The base model with atomic_energies[Yb] += c_Yb; every other tensor untouched."""
    import torch
    m = torch.load(base_path, map_location="cpu", weights_only=False)
    iz = [int(x) for x in m.atomic_numbers.tolist()].index(70)
    with torch.no_grad():
        m.atomic_energies_fn.atomic_energies[..., iz] += c_yb
    torch.save(m, out_path)
    return float(m.atomic_energies_fn.atomic_energies.reshape(-1, len(m.atomic_numbers))[0, iz])


def model_predictions(model_path, frames, device, cache_path, forces=False, tag=""):
    """Float64 predictions per sid, cached in JSON (energies) and NPZ (forces) so that a rerun continues."""
    from mace.calculators import MACECalculator
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    fpath = cache_path.with_suffix(".forces.npz")
    fcache = dict(np.load(fpath)) if (forces and fpath.exists()) else {}
    todo = [a for a in frames if str(a.info["sid"]) not in cache or (forces and str(a.info["sid"]) not in fcache)]
    if todo:
        calc = MACECalculator(model_paths=str(model_path), device=device, default_dtype="float64")
        for i, a in enumerate(todo, start=1):
            b = a.copy()
            b.calc = calc
            cache[str(a.info["sid"])] = float(b.get_potential_energy())
            if forces:
                fcache[str(a.info["sid"])] = b.get_forces().copy()
            if i % 500 == 0 or i == len(todo):
                tc.write_text(cache_path, json.dumps(cache))
                if forces:
                    np.savez_compressed(fpath, **fcache)
                print(f"  {tag} {i}/{len(todo)}", flush=True)
    return cache, fcache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, choices=sorted(SETUPS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only: first N frames of every split")
    args = ap.parse_args()
    cfg = SETUPS[args.setup]
    out = pathlib.Path(args.out_dir) if args.out_dir else tc.PREP / cfg["folder"]
    out.mkdir(parents=True, exist_ok=True)

    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    files = {f"{cfg['in_stem']}_{s}": cfg["in_dir"] / f"{cfg['in_stem']}_{s}.extxyz" for s in cfg["splits"]}
    files.update(cfg["extra"])
    if cfg["pinned_sha"]:
        import edits_initial_prepare as t12p
        data = {k: t12p.read_checked(p, t12p.SHA[k]) for k, p in files.items()}
    else:
        data = {k: read(p, ":") for k, p in files.items()}
    if args.limit:
        data = {k: v[: args.limit] for k, v in data.items()}
    input_sha = {k: tc.sha256(p) for k, p in files.items()}
    train_key = f"{cfg['in_stem']}_train"

    # Distillation: replace the labels of every split by the label model's predictions.
    if cfg["label_model"] is not None:
        for k, frames in data.items():
            e, f = model_predictions(cfg["label_model"], frames, args.device, out / f"label_{k}.json",
                                     forces=True, tag=f"labels {k}")
            for a in frames:
                sid = str(a.info["sid"])
                a.calc = SinglePointCalculator(a, energy=e[sid], forces=f[sid])

    # 1. Base-model energies on the training split.
    if args.setup == "check_frozen":
        cache = json.loads((tc.ROOT / "results" / "edits_initial" / "mp_energies_train.json").read_text(encoding="utf-8"))
    else:
        cache, _ = model_predictions(cfg["base"], data[train_key], args.device, out / "base_energies_train.json",
                                     tag="base energies")
    train = data[train_key]
    const, info = fit_constants(train, [cache[str(a.info["sid"])] for a in train])
    info.update({"setup": args.setup, "base_model": tc.rel(cfg["base"]), "base_model_sha256": tc.sha256(cfg["base"]),
                 "label_model": tc.rel(cfg["label_model"]) if cfg["label_model"] else None,
                 "labels": "label-model float64 predictions" if cfg["label_model"] else "DFT labels of the input files",
                 "input_files": {k: {"path": tc.rel(p), "sha256": input_sha[k]} for k, p in files.items()},
                 "limit": args.limit})
    print(f"alignment[{args.setup}]: {len(info['elements'])} elements, rank {info['rank']}, cond "
          f"{info['condition_number']:.3g}, c_Yb {const['Yb']:.4f} eV, RMS residual "
          f"{info['rms_per_atom_residual_meV']:.1f} meV/atom", flush=True)

    # 2. Aligned label files.
    written = {}
    for k, frames in data.items():
        al, skipped = aligned_frames(frames, const)
        name = k.replace(cfg["in_stem"], cfg["out_stem"], 1) + "_aligned.extxyz"
        with open(out / name, "w", encoding="utf-8", newline="\n") as fh:
            write(fh, al, format="extxyz")
        written[name] = tc.sha256(out / name)
        info[f"{k}_frames"] = len(al)
        info[f"{k}_excluded"] = skipped
        print(f"  {k}: {len(al)} aligned, {len(skipped)} excluded (element outside the fit)", flush=True)

    # 3. E_E0 checkpoint.
    ck = out / e0_checkpoint_name(args.setup)
    info["Yb_E0_after_eV"] = write_e0_checkpoint(cfg["base"], const["Yb"], ck)
    info["E_E0_checkpoint"] = tc.rel(ck)
    info["E_E0_checkpoint_sha256"] = tc.sha256(ck)
    info["versions"] = tc.package_versions()
    info["gpu"] = tc.gpu_info(args.device)

    if args.setup == "check_frozen":
        ref = json.loads((tc.ROOT / "results" / "edits_initial" / "alignment.json").read_text(encoding="utf-8"))
        same_c = ref["c_eV"] == const
        # The frozen files were written on Windows with CRLF line ends; this script writes LF. Compare the content.
        same_files = {n: (tc.DATA / "edits_initial" / n).read_bytes().replace(b"\r\n", b"\n") == (out / n).read_bytes()
                      for n in written}
        info["check_frozen"] = {"constants_equal": same_c, "max_abs_dc_eV": max(abs(ref["c_eV"][k] - const[k]) for k in const),
                                "aligned_files_equal_after_CRLF_to_LF": same_files, "limit": args.limit}
        print("check_frozen:", json.dumps(info["check_frozen"]), flush=True)
        ok = same_c and (args.limit is not None or all(same_files.values()))
        tc.write_json(out / "alignment.json", info)
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    tc.write_json(out / "alignment.json", info)
    tc.write_text(out / "SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(written.items()))
                  + f"{info['E_E0_checkpoint_sha256']}  {ck.name}\n")
    print(f"done: {tc.rel(out)}", flush=True)


if __name__ == "__main__":
    main()
