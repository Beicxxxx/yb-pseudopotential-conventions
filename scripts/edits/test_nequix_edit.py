"""Edit-stage unit test of the Nequix species-embedding masks (scripts/edits/nequix_edit.py). CPU.

Run in the Nequix env: envs/nequix/.venv/Scripts/python.exe -I scripts/edits/test_nequix_edit.py [--check-dir DIR]

  T1 masks      the Yb rows of layers.0.linear_1 (89 entries) and layers.0.skip (256 entries): 345 in all.
  T2 audit      gradient audit in float64: (a) no masked entry has a gradient on a Yb-free structure (exact zero);
                (b) every parameter entry that is active on Yb2O3 and not on the Yb-free structures (Tm2O3, Lu2O3,
                and the Yb2O3 geometry with Yb replaced by Lu or Tm) lies inside the masks, so the two rows are
                every Yb-specific parameter of the network. Scalar = E + sum(F * R), R fixed; thresholds as in
                test_variants.py.
  T3 locality   float64: random values in the masked entries leave the Yb-free predictions unchanged (energy
                exactly, forces within 10 x the noise floor of the unmodified model) and change Yb2O3; control: the
                same change in the Tm rows is detected on Tm2O3.
  T4 save path  nequix_edit.save_edited writes ONLY the masked entries: a fake trained state that differs from the
                start checkpoint in every entry of the two tensors is saved; the reloaded file is bit-identical to
                the start checkpoint outside the mask (native float32), 345 entries changed; control: one changed
                entry outside the mask is detected.
  T7 outputs    with --check-dir: every N_emb*_summary.json below DIR is rechecked against its start checkpoint.
"""
import argparse
import copy
import json
import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_common as tc  # noqa: E402
import nequix_edit as ne  # noqa: E402

ROOT = tc.ROOT
GRAD_REL_TOL, GRAD_SPECIFIC_RATIO = 1e-30, 1e-10
RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


def batches(frames, config):
    for b in ne.make_loader(frames, config, 1, False):
        b.positions, b.edge_attr, b.cell = b.positions.double(), b.edge_attr.double(), b.cell.double()
        yield b


def predictions(model, config, frames):
    model.eval()
    out = []
    for b in batches(frames, config):
        e, f = ne.predict(model, b)
        out.append((e.detach().clone(), f.detach().clone()))
    return out


def max_diff(p, q):
    return (max(float((a[0] - b[0]).abs().max()) for a, b in zip(p, q)),
            max(float((a[1] - b[1]).abs().max()) for a, b in zip(p, q)))


def grad_max(model, config, frames, seed=0):
    params = dict(model.named_parameters())
    for p in params.values():
        p.requires_grad_(True)
    gmax = {k: torch.zeros_like(p) for k, p in params.items()}
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for b in batches(frames, config):
        model.zero_grad(set_to_none=True)
        e, f = ne.predict(model, b)
        r = torch.randn(f.shape, generator=gen, dtype=f.dtype)
        (e.sum() + (f * r).sum()).backward()
        for k, p in params.items():
            if p.grad is not None:
                gmax[k] = torch.maximum(gmax[k], p.grad.abs())
    model.zero_grad(set_to_none=True)
    return gmax


def substitute(atoms, old, new):
    b = atoms.copy()
    b.set_chemical_symbols([new if s == old else s for s in b.get_chemical_symbols()])
    return b


def perturb(model, masks):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, m in masks.items():
            params[name].data[m] = params[name].data[m] + torch.randn(int(m.sum()), dtype=params[name].dtype)


def check_outputs(root):
    n = 0
    for p in sorted(pathlib.Path(root).rglob("N_emb*_summary.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        start, model_file = ROOT / s["start_checkpoint"], ROOT / s["model_file"]
        if not model_file.exists() or not start.exists():
            print(f"[SKIP] T7 {tc.rel(model_file)}: model or start checkpoint not on this machine", flush=True)
            continue
        n += 1
        base, config = ne.load(start)
        part = {"N_emb": "emb", "N_emb_skip": "skip", "N_emb_nbr": "nbr"}[s["label"]]
        masks = ne.yb_masks(base, config, part=part)
        chk = ne.check_outside_identical(ne.load(model_file)[0].state_dict(), base.state_dict(), masks)
        report(f"T7 {tc.rel(model_file)}", chk["ok"] and ne.n_true(masks) == s["mask_size"]
               and tc.sha256(model_file) == s["model_sha256"],
               f"{s['label']} seed {s['seed']}: mask {s['mask_size']} entries, changed inside "
               f"{chk['n_entries_changed_inside']}, outside bit-identical {chk['ok']}")
    if n == 0:
        report("T7 outputs", False, f"no N_emb summary below {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-dir", default=None)
    ap.add_argument("--only-check", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(20261106)
    torch.set_num_threads(1)
    if not args.only_check:
        from ase.io import read
        frames = {str(a.info["key"]): a for a in read(ROOT / "results/fingerprint/inputs/inputs.extxyz", ":")}
        yb_free, with_yb = [frames["1520870"], frames["1537844"]], [frames["2300542"]]  # Tm2O3, Lu2O3 | Yb2O3
        model32, config = ne.load(ne.BASE)
        masks = ne.yb_masks(model32, config)
        sizes = {k: int(m.sum()) for k, m in masks.items()}
        report("T1 masks", sizes == {"layers.0.linear_1.weight": 89, "layers.0.skip.weight": 256},
               f"{sizes}, total {ne.n_true(masks)} of {sum(p.numel() for p in model32.parameters())} parameters; "
               f"species index of Yb {ne.species_index(config)}; index_weights {config['index_weights']}")

        base = copy.deepcopy(model32).double()
        g_free = grad_max(copy.deepcopy(base), config, yb_free + [substitute(with_yb[0], "Yb", "Lu"),
                                                                  substitute(with_yb[0], "Yb", "Tm")])
        g_yb = grad_max(copy.deepcopy(base), config, with_yb)
        leak = sum(int((g_free[k][masks[k]] != 0).sum()) for k in masks)
        n_spec, outside, active = 0, 0, 0
        for k in g_yb:
            tol = GRAD_REL_TOL * float(torch.maximum(g_yb[k].max(), g_free[k].max()))
            spec = (g_yb[k] > tol) & (g_free[k] <= GRAD_SPECIFIC_RATIO * g_yb[k])
            n_spec += int(spec.sum())
            outside += int((spec & ~masks[k]).sum()) if k in masks else int(spec.sum())
            active += int(((g_yb[k] > tol) & masks[k]).sum()) if k in masks else 0
        report("T2 gradient audit", leak == 0 and outside == 0 and active > 0,
               f"masked entries with a non-zero gradient on Yb-free structures: {leak}; Yb-specific entries: {n_spec}, "
               f"of them outside the masks: {outside}; masked entries active on Yb2O3: {active} of {ne.n_true(masks)}")

        ref_free, ref_yb = predictions(base, config, yb_free), predictions(base, config, with_yb)
        floor_e, floor_f = max_diff(predictions(copy.deepcopy(base), config, yb_free), ref_free)
        tol_f = max(10 * floor_f, 1e-12)
        ok_all, lines = floor_e == 0.0, []
        for part in ("emb", "skip", "nbr"):
            m = copy.deepcopy(base)
            mk = ne.yb_masks(m, config, part=part)
            perturb(m, mk)
            de, df = max_diff(predictions(m, config, yb_free), ref_free)
            dye, dyf = max_diff(predictions(m, config, with_yb), ref_yb)
            ok_all &= de == 0.0 and df <= tol_f and (dye > 1e-6 or dyf > 1e-6)
            lines.append(f"{part}({ne.n_true(mk)}): Yb-free dE {de:.1e} dF {df:.1e}; Yb2O3 dE {dye:.3g} dF {dyf:.3g}")
        m2 = copy.deepcopy(base)
        perturb(m2, ne.yb_masks(m2, config, z=69))
        ce, cf = max_diff(predictions(m2, config, yb_free[:1]), ref_free[:1])
        ok_all &= cf > 1e-6
        report("T3 locality", ok_all, f"noise floor dE {floor_e:.1e} dF {floor_f:.1e}, tolerance {tol_f:.1e}; "
               + "; ".join(lines) + f"; control at Tm: Tm2O3 dF {cf:.3g} (detected)")

        start = ne.PREP_DIR / ne.START_NAME
        start = start if start.exists() else ne.BASE
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "N_emb.pt"
            params = dict(model32.named_parameters())
            gen = torch.Generator().manual_seed(1)
            state = {k: params[k].detach() + 0.5 + torch.rand(params[k].shape, generator=gen) for k in masks}
            ne.save_edited(start, masks, state, out)
            sd_base = ne.load(start)[0].state_dict()
            sd_new = ne.load(out)[0].state_dict()
            chk = ne.check_outside_identical(sd_new, sd_base, masks)
            dtype32 = all(v.dtype == torch.float32 for v in sd_new.values() if v.is_floating_point())
            victim = "layers.0.linear_1.weight"
            free = int(torch.nonzero(~masks[victim].reshape(-1))[0])
            sd_new[victim].reshape(-1)[free] += 1e-3
            detected = not ne.check_outside_identical(sd_new, sd_base, masks)["ok"]
        report("T4 save path", chk["ok"] and chk["n_entries_changed_inside"] == ne.n_true(masks) and dtype32
               and detected, f"mask {ne.n_true(masks)} entries; outside bit-identical {chk['ok']}; changed inside "
               f"{chk['n_entries_changed_inside']}; float32 {dtype32}; control detected {detected}")
    if args.check_dir:
        check_outputs(args.check_dir)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"{len(RESULTS)} checks, {n_fail} failed")
    print("PASS" if n_fail == 0 else "FAIL")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
