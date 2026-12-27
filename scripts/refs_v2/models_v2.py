"""List of the models that are relaxed on the replacement reference structures (Supplementary Information, 'Replaced experimental structures').

Run: python -I scripts/refs_v2/models_v2.py --models-root <checkout with the model files> --out <folder>
Writes <out>/models.json: one record per model with its tag, group (= environment), path relative to the models root,
SHA-256, scope and the folders of its first-version relaxations; and the list of the runs whose model file is missing.

Model files are not in git (.gitignore), so --models-root names the checkout that holds them.
Scope (rule section 6): published models and models that change shared weights relax every structure; an edit that
changes only the entries of one element relaxes the structures with that element (the others are bit-identical to
the parent model).
"""
import argparse
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PUBLISHED = {  # name: (group, weight file; None = downloaded by sevenn and checked against envs/sevennet/WEIGHTS.sha256)
    "eqv2_mp": ("eqv2", "weights/fairchem/eqV2_31M_mp.pt"), "eqv2_omat": ("eqv2", "weights/fairchem/eqV2_31M_omat.pt"),
    "nequix_mp": ("nequix", "weights/nequix/nequix-mp-1.pt"),
    "nequix_omat": ("nequix", "weights/nequix/nequix-omat-1.pt"),
    "sevennet_l3i5": ("sevennet", None), "sevennet_omat": ("sevennet", None),
    # models trained on mixed conventions (exploratory runs, results/explore/)
    "eqv2_oms": ("eqv2", "weights/fairchem/eqV2_31M_omat_mp_salex.pt"),
    "nequix_oam": ("nequix", "weights/nequix/nequix-oam-1.pt"),
    "sevennet_mf_mpa": ("sevennet", None), "sevennet_mf_omat": ("sevennet", None)}
SHARED = ("FT_", "E_ref", "ctrl_rand128")  # every other edit changes entries of one element only


def scope(variant):
    if variant.startswith(SHARED):
        return "all"
    return "Tm" if variant == "ctrl_Tm_emb" else "Yb"


def rows():
    """(tag, variant, seed, group, model file, record folders of the first version) per run."""
    out = []
    for r in json.loads((ROOT / "results/edits/analysis.json").read_text(encoding="utf-8"))["runs"]:
        variant, seed, name = r["variant"], r["seed"], r["name"]
        kind, label = name.split("_", 1)
        base, tag = f"results/edits/{variant}/{seed}", f"{variant}__{seed}"
        confirm = f"results/edits/confirm/relax/{variant}__{seed}"
        if variant == "dose_E_emb":
            t = {"dose_t025": "0.25", "dose_t050": "0.50", "dose_t075": "0.75", "dose_t125": "1.25"}[label]
            path, tag = f"{base}/models/dose_t{t}.model", f"{tag}__{label}"
            base, confirm = f"{base}/{label}", f"{confirm}__dose_t{t.replace('.', '_')}"
        elif variant.startswith("N_emb_part"):
            path = f"results/edits/nequix_split/{seed}/train/{variant}.pt"
        elif kind == "nequix":
            path = f"{base}/train/{label}.pt"
        elif variant in ("E_emb", "E_elem") and seed in ("s20261106", "s20261110", "s20261111"):
            base = "results/edits_initial" + ("" if seed == "s20261106" else f"/seeds/{seed}")
            path = f"{base}/train/{variant}.model"
        elif variant == "E_emb_mpa_ext":
            path = f"{base}/train/E_emb_mpa.model"
        else:
            path = f"{base}/train/{label}.model"
        out.append((tag, variant, seed, kind, path, [f"{base}/relax/{name}", confirm]))
    out.append(("E_emb_F__s20261106", "E_emb_F", "s20261106", "mace", "results/edits_initial/train/E_emb_F.model",
                ["results/edits_initial/relax/mace_E_emb_F"]))
    out.append(("E_ref__s20261106", "E_ref", "s20261106", "mace", "results/edits_initial/E_ref/E_ref.model",
                ["results/edits_initial/relax/mace_E_ref"]))
    for n in ("mp_to_mpa_row", "mp_to_mpa_delta", "mpa_to_mp_row", "mpa_to_mp_delta"):
        out.append((f"transplant__{n}", "transplant", None, "mace", f"results/edits/transplant/{n}.model",
                    [f"results/edits/transplant/relax/mace_{n}"]))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = pathlib.Path(args.models_root), pathlib.Path(args.out)
    models, missing = [], []
    for name, (group, path) in PUBLISHED.items():
        models.append({"tag": name, "variant": "published", "seed": None, "group": group, "path": path,
                       "sha256": sha256(root / path) if path else None, "scope": "all", "head": None,
                       "first_version": [f"results/fingerprint/relax/{name}", f"results/explore/relax/{name}",
                                         f"results/edits/eval/relax/{name}/S28_YbII/{name}"]})
    for tag, variant, seed, group, path, old in rows():
        rec = {"tag": tag, "variant": variant, "seed": seed, "group": group, "path": path}
        if not (root / path).exists():
            missing.append(rec)
            continue
        models.append({**rec, "sha256": sha256(root / path), "scope": scope(variant),
                       "head": "Default" if variant == "E_ref" else None, "first_version": old})
    assert len({m["tag"] for m in models}) == len(models)
    out.mkdir(parents=True, exist_ok=True)
    (out / "models.json").write_bytes((json.dumps({"models": models, "missing": missing}, indent=1) + "\n").encode())
    print(f"{len(models)} models, {len(missing)} without a model file: {[m['tag'] for m in missing]}")


if __name__ == "__main__":
    main()
