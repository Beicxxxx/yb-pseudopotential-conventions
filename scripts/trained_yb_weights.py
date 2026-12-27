"""Trained ytterbium weights as small files: extract them from the edited models and put them back.

An edited model equals its published parent except for the Yb-indexed entries that were trained and the Yb reference
energy (E0) that was set by the label alignment. Each archive file holds only those entries, so the parent weights are
not redistributed. "content hash" = SHA-256 over the names, dtypes, shapes and bytes of all state-dict tensors in name
order; unlike the hash of a saved file, it does not depend on the library version that wrote the file.

  python -I scripts/trained_yb_weights.py plan                      write RUNS.json (runs, parents, expected SHA-256)
  python -I scripts/trained_yb_weights.py extract [--root DIR]      write one .npz per run and SHA256SUMS
                                          [--only LABEL,LABEL]      (needs the edited models and the parents)
  python -I scripts/trained_yb_weights.py apply --parent PATH --npz FILE --out PATH
                                                                    rebuild an edited model and check its content hash
  python -I scripts/trained_yb_weights.py selftest --parent PATH    round trip with made-up values (MACE parent)

MACE files need the environment envs/mace, Nequix files the environment envs/nequix. Every step stops at the first
mismatch: a wrong parent, an edited file whose SHA-256 is not the recorded one, or a changed entry that is not
Yb-indexed.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "trained_yb_weights"
PARENTS = {
    "MACE-MP-0": {"kind": "mace", "file": "weights/mace-mp-0-medium.model", "licence": "MIT"},
    "MACE-MPA-0": {"kind": "mace", "file": "weights/mace-mpa-0-medium.model", "licence": "MIT"},
    "nequix-mp-1": {"kind": "nequix", "file": "weights/nequix/nequix-mp-1.pt", "licence": "CC-BY-4.0"},
}
FIRST = ("20261106", "20261110", "20261111")   # seeds of every variant; E_emb and E_elem have two more
LABELS = {
    "MACE-MP-0": ["E_emb", "E_elem", "E_emb_boot", "E_emb_cap10", "E_emb_cap20", "E_emb_n1", "E_emb_n10", "E_emb_n100",
                  "site_int0", "site_int1", "site_prod0", "site_prod1"],
    "MACE-MPA-0": ["E_emb_mpa"],
    "nequix-mp-1": ["N_emb", "N_emb_nbr", "N_emb_skip"],
}
E0_HINTS = ("atomic_energies", "atom_energies")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(path, kind):
    """(object to save, state dict); the state-dict tensors share memory with the model."""
    if kind == "mace":
        import torch
        model = torch.load(path, map_location="cpu", weights_only=False)
        return (model, None), model.state_dict()
    from nequix.torch_impl.model import load_model as nequix_load
    model, config = nequix_load(str(path), False)
    return (model, config), model.state_dict()


def save_model(obj, path, kind):
    if kind == "mace":
        import torch
        torch.save(obj[0], path)
    else:
        from nequix.torch_impl.model import save_model as nequix_save
        nequix_save(str(path), *obj)


def content_hash(sd):
    h = hashlib.sha256()
    for name in sorted(sd):
        a = sd[name].detach().cpu().contiguous().numpy()
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def runs():
    """Archived runs with the recorded SHA-256 of the edited model file."""
    first = {}
    for line in (ROOT / "results/si/EDITED_WEIGHTS.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split()
        first[path] = digest
    out = []
    for parent, labels in LABELS.items():
        for label in labels:
            early = label in ("E_emb", "E_elem")
            for seed in FIRST + (("20261112", "20261113") if early else ()):
                if early and seed in FIRST:
                    base = "results/edits_initial" if seed == FIRST[0] else f"results/edits_initial/seeds/s{seed}"
                    model = f"{base}/train/{label}.model"
                    digest, size = first[model], {"E_emb": 128, "E_elem": 47489}[label]
                else:
                    f = ROOT / f"results/edits/{label}/s{seed}/train/{label}_summary.json"
                    d = json.loads(f.read_text(encoding="utf-8"))
                    model, digest, size = d["model_file"], d["model_sha256"], d["mask_size"]
                    if not d["mask_check"]["ok"] or d["smoke"]:
                        raise SystemExit(f"{f}: not a clean run")
                out.append({"file": f"{label}_s{seed}.npz", "label": label, "seed": int(seed), "parent": parent,
                            "edited_model": model, "edited_model_sha256": digest, "n_trained_entries": size})
    return out


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def yb_entries(obj, kind):
    """{name: bool array} of the entries that an edit may change: every Yb-indexed weight and the Yb E0."""
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "edits")]
    if kind == "mace":
        import edit_masks
        import edits_initial_masks
        masks = dict(edits_initial_masks.yb_masks(obj[0], "elem"))
        masks.update(edit_masks.e0_mask(obj[0]))
    else:
        import nequix_edit
        masks = dict(nequix_edit.yb_masks(*obj))
        name, = [k for k in obj[0].state_dict() if any(h in k for h in E0_HINTS)]
        e0 = np.zeros(tuple(obj[0].state_dict()[name].shape), dtype=bool)
        e0.reshape(-1)[nequix_edit.species_index(obj[1])] = True
        masks[name] = e0
    return {k: np.asarray(m.cpu() if hasattr(m, "cpu") else m) for k, m in masks.items()}


def difference(sd_parent, sd_edited, allowed):
    """{name: (flat indices, new values)}; refuses any change outside the Yb-indexed entries."""
    if set(sd_parent) != set(sd_edited):
        raise SystemExit("parent and edited model have different tensors")
    out = {}
    for name in sorted(sd_parent):
        a, b = (sd[name].detach().cpu().numpy() for sd in (sd_parent, sd_edited))
        if a.shape != b.shape or a.dtype != b.dtype:
            raise SystemExit(f"{name}: shape or dtype differs")
        d = a != b
        if d.any():
            if name not in allowed or (d & ~allowed[name].reshape(d.shape)).any():
                raise SystemExit(f"{name}: an entry that is not Yb-indexed differs from the parent")
            idx = np.flatnonzero(d)
            out[name] = (idx, b.reshape(-1)[idx].copy())
    return out


def write_npz(path, diff, meta):
    arrays = {"meta": np.array(json.dumps(meta))}
    for name, (idx, val) in diff.items():
        arrays[f"index:{name}"], arrays[f"value:{name}"] = idx.astype(np.int64), val
    np.savez_compressed(path, **arrays)


def apply_npz(parent_path, npz_path, out_path=None):
    """Put the archived entries into the parent; returns the content hash of the result."""
    import torch
    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        diff = {k[6:]: (z[k], z["value:" + k[6:]]) for k in z.files if k.startswith("index:")}
    obj, sd = load_model(parent_path, meta["kind"])
    if content_hash(sd) != meta["parent_content_hash"]:
        raise SystemExit(f"{parent_path} is not the parent of {npz_path} ({meta['parent']})")
    with torch.no_grad():
        for name, (idx, val) in diff.items():
            new = torch.from_numpy(val)
            if new.dtype != sd[name].dtype:
                raise SystemExit(f"{name}: dtype differs")
            sd[name].view(-1)[torch.from_numpy(idx)] = new
    got = content_hash(obj[0].state_dict())
    if got != meta["edited_content_hash"]:
        raise SystemExit(f"{npz_path}: the rebuilt model differs from the edited model")
    if out_path:
        if meta["kind"] == "nequix":   # the Nequix file also keeps the reference energies in its configuration
            name, = [k for k in diff if any(h in k for h in E0_HINTS)]
            obj[1]["atom_energies"]["70"] = float(diff[name][1][0])
        save_model(obj, out_path, meta["kind"])
        if content_hash(load_model(out_path, meta["kind"])[1]) != got:
            raise SystemExit(f"{out_path}: the saved file does not read back as the edited model")
    return got


def archive(parent_path, edited_path, npz_path, meta):
    obj, sd_parent = load_model(parent_path, meta["kind"])
    _, sd_edited = load_model(edited_path, meta["kind"])
    diff = difference(sd_parent, sd_edited, yb_entries(obj, meta["kind"]))
    meta = {**meta, "parent_content_hash": content_hash(sd_parent), "edited_content_hash": content_hash(sd_edited),
            "entries_stored": {k: int(len(i)) for k, (i, _) in diff.items()}}
    write_npz(npz_path, diff, meta)
    with tempfile.TemporaryDirectory() as tmp:   # the archive file alone rebuilds the edited model bit for bit
        apply_npz(parent_path, npz_path, pathlib.Path(tmp) / "rebuilt.pt")
    return meta


def extract(args):
    root = pathlib.Path(args.root)
    only = set(args.only.split(",")) if args.only else None
    parent_sha, done, missing = {}, [], []
    for r in runs():
        if only and r["label"] not in only:
            continue
        p = PARENTS[r["parent"]]
        edited, parent = root / r["edited_model"], root / p["file"]
        if not edited.exists():
            missing.append(r["edited_model"])
            continue
        if sha256(edited) != r["edited_model_sha256"]:
            raise SystemExit(f"{edited}: SHA-256 is not the recorded one")
        parent_sha.setdefault(r["parent"], sha256(parent))
        meta = archive(parent, edited, OUT / r["file"],
                       {**r, "kind": p["kind"], "parent_sha256": parent_sha[r["parent"]],
                        "parent_licence": p["licence"]})
        done.append(r["file"])
        print(r["file"], meta["entries_stored"], flush=True)
    files = sorted(OUT.glob("*.npz"))
    (OUT / "SHA256SUMS").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files), encoding="utf-8",
                                    newline="\n")
    print(f"{len(done)} written, {len(files)} in the archive, {len(missing)} edited models not found")
    for m in missing:
        print("  missing", m)


def selftest(args):
    import torch
    parent = pathlib.Path(args.parent)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for case in ("yb", "outside"):
            obj, sd = load_model(parent, "mace")
            masks = yb_entries(obj, "mace")
            with torch.no_grad():
                for k, m in masks.items():
                    t = sd[k].view(-1)
                    sel = torch.from_numpy(np.flatnonzero(m))
                    t[sel] = t[sel] + 0.1
                if case == "outside":
                    sd["node_embedding.linear.weight"].view(-1)[0] += 1.0
            save_model(obj, tmp / "edited.model", "mace")
            try:
                meta = archive(parent, tmp / "edited.model", tmp / "x.npz", {"kind": "mace", "parent": "test"})
            except SystemExit as err:
                if case == "yb":
                    raise
                print("refused as intended:", err)
                continue
            if case == "outside":
                raise SystemExit("selftest failed: a change outside the Yb entries was accepted")
            apply_npz(parent, tmp / "x.npz", tmp / "rebuilt.model")
            _, again = load_model(tmp / "rebuilt.model", "mace")
            assert content_hash(again) == meta["edited_content_hash"]
            assert sum(meta["entries_stored"].values()) == sum(int(m.sum()) for m in masks.values())
            print("round trip exact:", meta["entries_stored"])
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("extract")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--only")
    p = sub.add_parser("apply")
    for a in ("--parent", "--npz", "--out"):
        p.add_argument(a, required=True)
    p = sub.add_parser("selftest")
    p.add_argument("--parent", required=True)
    args = ap.parse_args()
    if args.cmd == "plan":
        write_json(OUT / "RUNS.json", {"parents": PARENTS, "runs": runs()})
        print(len(runs()), "runs")
    elif args.cmd == "extract":
        extract(args)
    elif args.cmd == "apply":
        print("content hash", apply_npz(args.parent, args.npz, args.out))
    else:
        selftest(args)


if __name__ == "__main__":
    main()
