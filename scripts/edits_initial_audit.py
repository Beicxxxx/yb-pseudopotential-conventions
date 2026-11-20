"""HYPOTHESIS-5 (the per-element audit ranks Yb and W first): per-element audit with a planted control.
Inference only, float64.

D_el = RMS over atoms of element el in S_probe of |F_M_MP - F_M_OMAT| (per-atom force-difference vector
norm). Primary ranking: residuals of log D_el after linear regression on log(number of MPtrj structures
containing el); secondary: raw D_el. Supported if Yb and W both rank in the top 5 of the primary ranking;
refuted if either ranks below 15. Reported: how many of the top 5 and top 15 are Appendix-A elements.

Planted control: one hidden element, chosen with seed 20261106 among elements with >= 30 S_probe
structures [choice: "structures" counted in S_probe, the audit set] that are not among the 28 OMat24
Appendix-A elements and not in the top 15 of the unperturbed primary ranking. Copies of M_MP get
dw = alpha * ||w|| * eta / ||eta|| on that element's embedding row w, eta ~ N(0, I) drawn once from the
same generator [choice: one direction for all three levels], alpha in {0.03, 0.10, 0.30}. Only frames
that contain the planted element change; they are recomputed and spliced into M_MP's predictions. Each copy
is audited against M_OMAT with the same pipeline. Reported: the smallest alpha at which the planted element
enters the top 5; the control passes if it does at 0.30.

Needs results/edits_initial/sp/{labels,mace_mp,mace_omat}/S_probe.npz (edits_initial_forces.py).
Usage: <mace env python> -I scripts/edits_initial_audit.py [--device cuda]
Output: results/edits_initial/audit.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import edits_initial_forces as tf  # noqa: E402
import edits_initial_masks as tm  # noqa: E402

SEED = 20261106
ALPHAS = (0.03, 0.10, 0.30)
# OMat24 arXiv Appendix A: the 28 elements whose PAW setting differs from MP.
APPENDIX_A = {"Cl", "S", "Au", "W", "Rh", "Pt", "Ru", "Pd", "P", "As", "Mo", "Ge", "Ag", "Tc", "Co", "Fe",
              "Ga", "Cr", "Mn", "Zr", "Mg", "Y", "Gd", "Eu", "Ce", "Yb", "Li", "Na"}
OUT = tf.OUT.parent


def symbols():
    from ase.data import chemical_symbols
    return chemical_symbols


def d_el(f_a, f_b, Z):
    diff2 = np.sum((f_a - f_b) ** 2, axis=1)
    sym = symbols()
    return {sym[z]: float(np.sqrt(diff2[Z == z].mean())) for z in np.unique(Z)}


def ranking(D, counts):
    els = sorted(D)
    x = np.log([counts[e] for e in els])
    y = np.log([D[e] for e in els])
    slope, icpt = np.polyfit(x, y, 1)
    resid = {e: float(yy - (icpt + slope * xx)) for e, xx, yy in zip(els, x, y)}
    primary = sorted(els, key=lambda e: -resid[e])
    secondary = sorted(els, key=lambda e: -D[e])
    return {"slope": float(slope), "intercept": float(icpt), "resid": resid, "D": D,
            "primary": primary, "secondary": secondary}


def rank_of(r, el, key="primary"):
    return r[key].index(el) + 1 if el in r[key] else None


def summary(r):
    out = {"rank_primary": {e: rank_of(r, e) for e in ("Yb", "W")},
           "rank_secondary": {e: rank_of(r, e, "secondary") for e in ("Yb", "W")},
           "top5": r["primary"][:5], "top15": r["primary"][:15],
           "appendix_A_in_top5": sum(e in APPENDIX_A for e in r["primary"][:5]),
           "appendix_A_in_top15": sum(e in APPENDIX_A for e in r["primary"][:15]),
           "n_elements": len(r["primary"])}
    ry, rw = out["rank_primary"]["Yb"], out["rank_primary"]["W"]
    if ry is None or rw is None:
        out["verdict"] = "not evaluable (Yb or W absent from S_probe)"
    elif ry <= 5 and rw <= 5:
        out["verdict"] = "supported"
    elif ry > 15 or rw > 15:
        out["verdict"] = "refuted"
    else:
        out["verdict"] = "inconclusive"
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]
    lab = dict(np.load(tf.OUT / "labels" / "S_probe.npz"))
    mp = dict(np.load(tf.OUT / "mace_mp" / "S_probe.npz"))
    om = dict(np.load(tf.OUT / "mace_omat" / "S_probe.npz"))
    for d in (mp, om):
        assert np.array_equal(d["ids"], lab["ids"]) and np.array_equal(d["Z"], lab["Z"])
    Z, offsets = lab["Z"], lab["offsets"]
    sym = symbols()

    base = ranking(d_el(mp["forces"], om["forces"], Z), counts)
    audit = {"unperturbed": {**summary(base), "D_el": base["D"], "resid": base["resid"],
                             "slope": base["slope"], "intercept": base["intercept"]}}

    # Planted control.
    n_frames = len(offsets) - 1
    frame_of_atom = np.repeat(np.arange(n_frames), np.diff(offsets))
    struct_count = {sym[z]: int(len(np.unique(frame_of_atom[Z == z]))) for z in np.unique(Z)}
    cands = sorted(e for e, n in struct_count.items()
                   if n >= 30 and e not in APPENDIX_A and e not in base["primary"][:15])
    rng = np.random.default_rng(SEED)
    hidden = str(rng.choice(cands))
    zh = sym.index(hidden)
    audit["planted"] = {"candidates": cands, "hidden_element": hidden, "n_structures": struct_count[hidden],
                        "unperturbed_rank_primary": rank_of(base, hidden), "levels": {}}

    frames = tf.load_set("S_probe")
    assert len(frames) == n_frames and all(len(a) == offsets[i + 1] - offsets[i] for i, a in enumerate(frames))
    sel = [i for i, a in enumerate(frames) if zh in a.numbers]
    model0 = torch.load(tf.MODEL_FILES["mace_mp"], map_location="cpu", weights_only=False).double()
    mask = tm.yb_masks(model0, "emb", z=zh)["node_embedding.linear.weight"]
    w = model0.node_embedding.linear.weight.detach()[mask].clone()
    eta = torch.from_numpy(rng.standard_normal(w.numel())).to(w.dtype)
    audit["planted"]["row_norm"] = float(w.norm())
    wdir = tf.W12
    wdir.mkdir(parents=True, exist_ok=True)
    smallest = None
    for alpha in ALPHAS:
        m = torch.load(tf.MODEL_FILES["mace_mp"], map_location="cpu", weights_only=False).double()
        with torch.no_grad():
            m.node_embedding.linear.weight[mask] = w + alpha * w.norm() * eta / eta.norm()
        path = wdir / f"planted_{hidden}_{alpha:.2f}.model"
        torch.save(m, path)
        calc = tf.make_calc("planted", str(path), args.device)
        _, f_sel = tf.predict(calc, [frames[i] for i in sel])
        forces = mp["forces"].copy()
        for i, f in zip(sel, f_sel):
            forces[offsets[i]:offsets[i + 1]] = f
        r = ranking(d_el(forces, om["forces"], Z), counts)
        rk = rank_of(r, hidden)
        audit["planted"]["levels"][f"{alpha:.2f}"] = {"rank_primary": rk, "rank_secondary": rank_of(r, hidden, "secondary"),
                                                      "D_hidden": r["D"][hidden], "top5": r["primary"][:5],
                                                      "rank_Yb": rank_of(r, "Yb"), "rank_W": rank_of(r, "W")}
        if smallest is None and rk is not None and rk <= 5:
            smallest = alpha
        print(f"planted {hidden} alpha {alpha}: rank {rk}", flush=True)
    audit["planted"]["smallest_alpha_top5"] = smallest
    audit["planted"]["control_passes"] = audit["planted"]["levels"]["0.30"]["rank_primary"] is not None and \
        audit["planted"]["levels"]["0.30"]["rank_primary"] <= 5
    (OUT / "audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    u = audit["unperturbed"]
    print(f"HYPOTHESIS-5 {u['verdict']}: Yb {u['rank_primary']['Yb']}, W {u['rank_primary']['W']} "
          f"(secondary {u['rank_secondary']}); top5 {u['top5']}; Appendix-A in top5/top15 "
          f"{u['appendix_A_in_top5']}/{u['appendix_A_in_top15']}; planted {hidden} passes={audit['planted']['control_passes']}")


if __name__ == "__main__":
    main()
