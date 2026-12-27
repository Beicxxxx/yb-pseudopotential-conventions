"""Edit-stage unit tests of the training variants (extends the idea of scripts/test_edits_initial_masks.py). CPU, float64.

Run: envs/mace/.venv/Scripts/python.exe -I scripts/edits/test_variants.py [--models mp,mpa,omat] [--check-dir DIR]

Per base model (M_MP + E_E0, M_MPA, M_OMAT):
  T1 groups     the element groups (emb, int<i>, prod<i>, other) are disjoint and their union is the "elem" level of
                scripts/edits_initial_masks.py; sizes printed.
  T2 audit      gradient audit of the mask code: (a) no masked Yb entry has a gradient on a Yb-free structure
                (exact zero); (b) every parameter entry that is active on Yb2O3 and not on the Yb-free structures
                (Tm2O3, Lu2O3, and the Yb2O3 geometry with Yb replaced by Lu or Tm) lies inside the "elem" masks:
                nothing Yb-specific is left out. Scalar = E + sum(F * R), R fixed; active = |gradient| above
                1e-30 x the largest gradient of the tensor (denormal weights give rounding-level gradients);
                "not on the Yb-free structures" = below 1e-10 x the entry's gradient on Yb2O3.
  T3 locality   as test_edits_initial_masks.py, for emb, elem, every group and E0: random values in the masked entries
                leave the Yb-free predictions unchanged (energy exactly, forces within 10 x the noise floor of the
                unmodified model) and change Yb2O3; control: the same change at Tm is detected. The Tm-row mask
                leaves the Tm-free structures (Lu2O3, Yb2O3) unchanged and changes Tm2O3.
Per variant of scripts/edits/variants.py:
  T4 save path  train_variant.save_edited_model writes ONLY the masked entries: a fake trained state that differs
                from the start checkpoint in every entry of every trainable tensor is saved, and every tensor entry
                outside the mask is bit-identical to the start checkpoint; the number of changed entries equals the
                mask size; control: one changed entry outside the mask is detected.
Others:
  T5 data       nested parent subsets, bootstrap draws, labels, random-entry masks (seeded, outside the Yb entries).
  T6 path       interpolate_row: t = 0 is the base, t = 1 the edited model, t = 0.5 the midpoint.
  T7 outputs    with --check-dir: every <label>_summary.json below DIR is rechecked against its start checkpoint
                with masks rebuilt from the variant rule (not read from the run).
"""
import argparse
import copy
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_common as tc  # noqa: E402
import edit_masks as mk  # noqa: E402
import variants as vr  # noqa: E402
import train_variant as tv  # noqa: E402
import interpolate_row as ir  # noqa: E402
import edits_initial_masks as tm  # noqa: E402

ROOT = tc.ROOT
BASES = {"mp": tc.WEIGHTS / "mace-mp-0-medium-E_E0.model", "mpa": tc.WEIGHTS / "mace-mpa-0-medium.model",
         "omat": tc.WEIGHTS / "mace-omat-0-medium.model"}
SETUP_BASE = {"edit_mp": "mp", "edit_mpa": "mpa", "rev_omat": "omat", "distill_mp": "mp", "self_mp": "mp"}
E0 = mk.E0_NAME
RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


def load(path, dtype=torch.float64):
    m = torch.load(path, map_location="cpu", weights_only=False)
    return m.double() if dtype == torch.float64 else m.float()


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
    de = max(float((a[0] - b[0]).abs()) for a, b in zip(p, q))
    df = max(float((a[1] - b[1]).abs().max()) for a, b in zip(p, q))
    return de, df


def perturb(model, masks):
    with torch.no_grad():
        for name, m in masks.items():
            tgt = model.atomic_energies_fn.atomic_energies if name == E0 else dict(model.named_parameters())[name]
            tgt.data[m] = tgt.data[m] + torch.randn(int(m.sum()), dtype=tgt.dtype)


GRAD_REL_TOL = 1e-30  # an entry counts as active when |gradient| > GRAD_REL_TOL x the largest of its tensor
GRAD_SPECIFIC_RATIO = 1e-10  # ... and as Yb-specific when its gradient without Yb is below this fraction of it


def grad_support(model, frames, seed=0):
    """{parameter: bool tensor, True where |d(E + sum F*R)/d(parameter)| is above the tolerance for a frame}.

    The published checkpoints hold many weights of denormal size (1e-100 and below); products of such weights
    give gradients of 1e-260 and below, which are zero or not by rounding. The relative tolerance removes them."""
    params = dict(model.named_parameters())
    for p in params.values():
        p.requires_grad_(True)
    gmax = {k: torch.zeros_like(p) for k, p in params.items()}
    gen = torch.Generator().manual_seed(seed)
    for batch in tv.make_loader(frames, model, 1, False):
        model.zero_grad(set_to_none=True)
        out = model(batch.to_dict(), training=True, compute_force=True)
        r = torch.randn(out["forces"].shape, generator=gen, dtype=out["forces"].dtype)
        (out["energy"].sum() + (out["forces"] * r).sum()).backward()
        for k, p in params.items():
            if p.grad is not None:
                gmax[k] = torch.maximum(gmax[k], p.grad.abs())
    model.zero_grad(set_to_none=True)
    return gmax


def substitute(atoms, old, new):
    b = atoms.copy()
    b.set_chemical_symbols([new if s == old else s for s in b.get_chemical_symbols()])
    return b


def test_model(tag, path, frames):
    yb_free, with_yb = [frames["1520870"], frames["1537844"]], [frames["2300542"]]  # Tm2O3, Lu2O3 | Yb2O3
    base = load(path)
    groups = mk.element_groups(base)
    elem = tm.yb_masks(base, "elem")
    sizes = {g: mk.n_true(m) for g, m in groups.items()}
    union = {}
    disjoint = True
    for g in groups.values():
        for name, m in g.items():
            if name in union:
                disjoint &= not bool((union[name] & m).any())
                union[name] = union[name] | m
            else:
                union[name] = m.clone()
    same = set(union) == set(elem) and all(bool((union[k] == elem[k]).all()) for k in elem)
    report(f"T1 {tag} groups", disjoint and same and sizes["other"] == 0,
           f"{sizes}; union = elem level ({mk.n_true(elem)} entries): {same}; total parameters "
           f"{sum(p.numel() for p in base.parameters())}")

    # Yb-free reference: Tm2O3, Lu2O3 and the Yb2O3 geometry with Yb replaced by Lu and by Tm (same geometry and
    # symmetry as the Yb structure, so an entry active only with Yb present is specific to the element).
    g_free = grad_support(copy.deepcopy(base), yb_free + [substitute(with_yb[0], "Yb", "Lu"),
                                                          substitute(with_yb[0], "Yb", "Tm")])
    g_yb = grad_support(copy.deepcopy(base), with_yb)
    leak = sum(int((g_free[k][elem[k]] != 0).sum()) for k in elem)  # exact zero required inside the masks
    specific_outside, n_specific, active = 0, 0, 0
    for k in g_yb:
        tol = GRAD_REL_TOL * float(torch.maximum(g_yb[k].max(), g_free[k].max()))
        spec = (g_yb[k] > tol) & (g_free[k] <= GRAD_SPECIFIC_RATIO * g_yb[k])
        n_specific += int(spec.sum())
        specific_outside += int((spec & ~elem[k]).sum()) if k in elem else int(spec.sum())
        active += int(((g_yb[k] > tol) & elem[k]).sum()) if k in elem else 0
    report(f"T2 {tag} gradient audit", leak == 0 and specific_outside == 0 and active > 0,
           f"masked entries with a non-zero gradient on Yb-free structures: {leak}; Yb-specific entries (active on "
           f"Yb2O3 above {GRAD_REL_TOL:g} x the tensor maximum, and below {GRAD_SPECIFIC_RATIO:g} x that value on "
           f"the Yb-free structures): {n_specific}, of them "
           f"outside the masks: {specific_outside}; masked entries active on Yb2O3: {active} of {mk.n_true(elem)}")

    ref_free, ref_yb = predictions(base, yb_free), predictions(base, with_yb)
    floor_e, floor_f = max_diff(predictions(copy.deepcopy(base), yb_free), ref_free)
    tol_f = max(10 * floor_f, 1e-12)
    cases = {"emb": tm.yb_masks(base, "emb"), "elem": elem, "E0": mk.e0_mask(base)}
    cases.update({g: m for g, m in groups.items() if m and g != "emb"})
    ok_all, lines = floor_e == 0.0, []
    for name, masks in cases.items():
        m = copy.deepcopy(base)
        perturb(m, masks)
        de, df = max_diff(predictions(m, yb_free), ref_free)
        dye, dyf = max_diff(predictions(m, with_yb), ref_yb)
        unchanged = de == 0.0 and df <= tol_f
        changed = dye > 1e-6 or dyf > 1e-6
        ok_all &= unchanged and changed
        lines.append(f"{name}({mk.n_true(masks)}): Yb-free dE {de:.1e} dF {df:.1e}; Yb2O3 dE {dye:.3g} dF {dyf:.3g}")
    m2 = copy.deepcopy(base)
    perturb(m2, tm.yb_masks(m2, "emb", z=69))
    preds = predictions(m2, yb_free + with_yb)
    d_tm = max_diff(preds[:1], ref_free[:1])
    d_rest = max_diff(preds[1:], ref_free[1:] + ref_yb)
    tm_ok = d_tm[1] > 1e-6 and d_rest[0] == 0.0 and d_rest[1] <= tol_f
    ok_all &= tm_ok
    lines.append(f"Tm row (control and ctrl_Tm_emb mask): Tm2O3 dF {d_tm[1]:.3g} (detected); Lu2O3 and Yb2O3 dE "
                 f"{d_rest[0]:.1e} dF {d_rest[1]:.1e}")
    report(f"T3 {tag} locality", ok_all, f"noise floor dE {floor_e:.1e} dF {floor_f:.1e}, tolerance {tol_f:.1e}; "
           + "; ".join(lines))


def variant_masks(variant, model32, rand_seed=20261106):
    spec = vr.VARIANTS[variant]
    try:
        masks, extra = tv.build_masks(model32, spec, rand_seed)
    except SystemExit as e:
        return None, str(e)
    if spec["train_e0"] or spec["mask"] == "E0":
        masks[E0] = mk.e0_mask(model32)[E0]
    return masks, extra


def test_save_path(models_wanted, tmp):
    for variant, spec in vr.VARIANTS.items():
        b = SETUP_BASE[spec["setup"]]
        if b not in models_wanted:
            continue
        start = vr.SETUPS[spec["setup"]]["start"]
        start = start if pathlib.Path(start).exists() else BASES[b]  # same tensors except Yb's E0
        m32 = load(start, torch.float32)
        masks, extra = variant_masks(variant, m32)
        if masks is None:
            report(f"T4 {variant} save path", variant == "site_other", f"refused: {extra}")
            continue
        gen = torch.Generator().manual_seed(1)
        state = {}
        for name in masks:
            src = m32.atomic_energies_fn.atomic_energies if name == E0 else dict(m32.named_parameters())[name]
            state[name] = src.detach() + 0.5 + torch.rand(src.shape, generator=gen)  # every entry differs
        out = tmp / f"{variant}.model"
        saved = tv.save_edited_model(start, masks, state, out)
        base = torch.load(start, map_location="cpu", weights_only=False)
        chk = mk.check_outside_identical(torch.load(out, map_location="cpu", weights_only=False), base, masks)
        n = mk.n_true(masks)
        dtype64 = all(p.dtype == torch.float64 for p in saved.parameters())
        # control: one entry outside the mask
        sd = saved.state_dict()
        victim = next(k for k in sd if sd[k].is_floating_point() and sd[k].numel() > 1
                      and not (k in masks and bool(masks[k].all())) and k != E0)
        flat = sd[victim].reshape(-1)
        free = 0 if victim not in masks else int(torch.nonzero(~masks[victim].reshape(-1))[0])
        with torch.no_grad():
            flat[free] += 1e-9 if flat[free] != 0 else 1e-30
        detected = not mk.check_outside_identical(saved, base, masks)["ok"]
        ok = chk["ok"] and chk["n_entries_changed_inside"] == n and dtype64 and detected
        report(f"T4 {variant} save path", ok, f"mask {n} entries in {len(masks)} tensors; outside bit-identical "
               f"{chk['ok']}; changed inside {chk['n_entries_changed_inside']}; float64 {dtype64}; control detected "
               f"{detected}" + (f"; {chk['violations'][:2]}" if chk["violations"] else ""))
        if variant != "E_emb":
            out.unlink()


def test_data_and_random(base_path):
    parents = [f"p{i:04d}" for i in range(467)]
    a1, a10, a100 = (tv.nested_parents(parents, n, 20261106) for n in (1, 10, 100))
    nested = set(a1) <= set(a10) <= set(a100) and (len(a1), len(a10), len(a100)) == (1, 10, 100)
    determ = a100 == tv.nested_parents(list(reversed(parents)), 100, 20261106)
    other = a100 != tv.nested_parents(parents, 100, 20261110)
    d = tv.bootstrap_draw(parents, 20261106)
    boot = len(d) == len(parents) and len(set(d)) < len(parents) and d == tv.bootstrap_draw(parents, 20261106) \
        and d != tv.bootstrap_draw(parents, 20261110)
    labels = (vr.label("E_emb") == "E_emb" and vr.label("E_emb", bootstrap=True) == "E_emb_boot"
              and vr.label("E_emb", n_parents=10) == "E_emb_n10" and vr.label("E_emb", force_cap=10.0) == "E_emb_cap10"
              and vr.label("FT_naive", lr=1e-4) == "FT_naive_lr1e-04" and vr.label("FT_naive", lr=1e-3) == "FT_naive")
    report("T5 data options", nested and determ and other and boot and labels,
           f"nested {nested}, order-independent and seeded {determ}, other seed differs {other}; bootstrap "
           f"{len(set(d))} distinct of {len(d)} draws {boot}; labels {labels}")
    m = load(base_path, torch.float32)
    elem = tm.yb_masks(m, "elem")
    el_names = mk.element_indexed_names(m)
    ok, lines = True, []
    for pool in ("nonyb", "shared"):
        r1, e1 = mk.random_masks(m, 128, 20261106, pool)
        r2, _ = mk.random_masks(m, 128, 20261106, pool)
        r3, _ = mk.random_masks(m, 128, 20261110, pool)
        same = set(r1) == set(r2) and all(bool((r1[k] == r2[k]).all()) for k in r1)
        differs = not (set(r1) == set(r3) and all(bool((r1[k] == r3[k]).all()) for k in r1))
        no_yb = all(not bool((r1[k] & elem[k]).any()) for k in r1 if k in elem)
        shared_only = pool != "shared" or not (set(r1) & el_names)
        n_el_idx = sum(int(r1[k].sum()) for k in r1 if k in el_names)
        ok &= mk.n_true(r1) == 128 and same and differs and no_yb and shared_only
        lines.append(f"{pool}: pool {e1['pool_size']} entries, 128 drawn, {n_el_idx} in element-indexed tensors, "
                     f"seeded {same}, other seed differs {differs}, no Yb entry {no_yb}")
    report("T5 random-entry masks", ok, "; ".join(lines))


def test_interpolation(tmp):
    base_p, edited_p = BASES["mp"], tmp / "E_emb.model"
    if not edited_p.exists():
        report("T6 interpolation", False, "no E_emb test model")
        return
    base = torch.load(base_p, map_location="cpu", weights_only=False)
    edited = torch.load(edited_p, map_location="cpu", weights_only=False)
    name = "node_embedding.linear.weight"
    row = tm.yb_masks(base, "emb")[name]
    m0, _, diff = ir.interpolate(base_p, edited_p, 0.0)
    m1, _, _ = ir.interpolate(base_p, edited_p, 1.0)
    mh, _, _ = ir.interpolate(base_p, edited_p, 0.5)
    mx, _, _ = ir.interpolate(base_p, edited_p, 1.25)
    is_base = mk.check_outside_identical(m0, base, {})["ok"]
    is_edit = mk.check_outside_identical(m1, edited, {})["ok"]
    b, e = base.state_dict()[name][row], edited.state_dict()[name][row]
    mid = bool(torch.equal(mh.state_dict()[name][row], b + 0.5 * (e - b)))
    ext = bool(torch.equal(mx.state_dict()[name][row], b + 1.25 * (e - b)))
    outside = all(mk.check_outside_identical(m, base, diff)["ok"] for m in (mh, mx))
    only_row = set(diff) == {name} and bool((diff[name] == row).all())
    report("T6 interpolation", is_base and is_edit and mid and ext and outside and only_row,
           f"t=0 is the base {is_base}; t=1 is the edited model {is_edit}; t=0.5 midpoint {mid}; t=1.25 {ext}; "
           f"outside the path identical {outside}; path = the Yb row ({int(diff[name].sum())} entries) {only_row}")


def check_outputs(root):
    found = sorted(pathlib.Path(root).rglob("*_summary.json"))
    n = 0
    for p in found:
        s = json.loads(p.read_text(encoding="utf-8"))
        if s.get("task") != "edits" or "model_file" not in s or s.get("variant") not in vr.VARIANTS:
            continue   # Nequix runs (N_emb*) are rechecked by test_nequix_edit.py --check-dir
        start = ROOT / s["start_checkpoint"]
        model_file = ROOT / s["model_file"]
        if not model_file.exists() or not start.exists():
            print(f"[SKIP] T7 {tc.rel(model_file)}: model or start checkpoint not on this machine", flush=True)
            continue
        n += 1
        m32 = load(start, torch.float32)
        masks, _ = variant_masks(s["variant"], m32, rand_seed=s.get("rand_seed") or s["seed"])
        chk = mk.check_outside_identical(torch.load(model_file, map_location="cpu", weights_only=False),
                                         torch.load(start, map_location="cpu", weights_only=False), masks)
        size_ok = mk.n_true(masks) == s["mask_size"]
        report(f"T7 {tc.rel(model_file)}", chk["ok"] and size_ok and tc.sha256(model_file) == s["model_sha256"],
               f"{s['label']} seed {s['seed']}: mask {s['mask_size']} entries (rebuilt {mk.n_true(masks)}), changed "
               f"inside {chk['n_entries_changed_inside']}, outside bit-identical {chk['ok']}"
               + (f"; {chk['violations'][:2]}" if chk["violations"] else ""))
    if n == 0:
        report("T7 outputs", False, f"no edit-stage training summary below {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mp,mpa,omat")
    ap.add_argument("--check-dir", default=None, help="recheck every trained model below this folder (T7)")
    ap.add_argument("--only-check", action="store_true", help="run T7 only")
    args = ap.parse_args()
    torch.manual_seed(20261106)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    wanted = [m for m in args.models.split(",") if m]
    if not args.only_check:
        from ase.io import read
        frames = {str(a.info["key"]): a for a in read(ROOT / "results/fingerprint/inputs/inputs.extxyz", ":")}
        for tag in wanted:
            test_model(tag, BASES[tag], frames)
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            test_save_path(wanted, tmp)
            if "mp" in wanted:
                test_data_and_random(BASES["mp"])
                test_interpolation(tmp)
    if args.check_dir:
        check_outputs(args.check_dir)
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"{len(RESULTS)} checks, {n_fail} failed")
    print("PASS" if n_fail == 0 else "FAIL")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
