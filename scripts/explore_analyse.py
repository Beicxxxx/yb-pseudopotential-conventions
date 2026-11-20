"""The three exploratory analyses, fixed before their runs (2026-11-10). Inference only; no frozen verdict
changes.

Uses the frozen functions of scripts/fingerprint_analyse.py unchanged. Only the input directory and the model list of its
loader are redirected to results/explore/relax/, and HYPOTHESIS-7 (which names the MACE models) gets a result dict
whose MACE role names point at the substituted models.

Roles (fixed in the deviation-log row before any result existed):
  (1) SevenNet-MF-ompa: H1 and H6 with modal mpa as M_MP and modal omat24 as M_OMAT; H7 with mpa as M_MPA, omat24 as
      M_OMAT and 7net-l3i5 as M_MP (architecture differs; descriptive).
  (2) eqV2_31M_omat_mp_salex and (3) nequix-oam-1: H7 with the mixed model as M_MPA and the pair's MPtrj and OMat24
      models as M_MP and M_OMAT; H1 and H6 with the mixed model as M_MP against the pair's OMat24 model.

Usage: python -I scripts/explore_analyse.py   ->  results/explore/analysis.json
"""
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fingerprint_analyse as t10  # noqa: E402

EXPLORE = ROOT / "results" / "explore"
NEW = ["sevennet_mf_mpa", "sevennet_mf_omat", "sevennet_l3i5", "eqv2_oms", "eqv2_mp", "eqv2_omat",
       "nequix_oam", "nequix_mp", "nequix_omat"]
ITEMS = {
    "1_SevenNet-MF-ompa": {"h1h6": ("sevennet_mf_mpa", "sevennet_mf_omat"),
                           "h7": {"mp": "sevennet_l3i5", "mpa": "sevennet_mf_mpa", "omat": "sevennet_mf_omat"}},
    "2_eqV2_31M_omat_mp_salex": {"h1h6": ("eqv2_oms", "eqv2_omat"),
                                 "h7": {"mp": "eqv2_mp", "mpa": "eqv2_oms", "omat": "eqv2_omat"}},
    "3_nequix-oam-1": {"h1h6": ("nequix_oam", "nequix_omat"),
                       "h7": {"mp": "nequix_mp", "mpa": "nequix_oam", "omat": "nequix_omat"}},
}


def duplicates():
    out = {}
    for m in NEW:
        p = EXPLORE / "relax" / f"{m}.jsonl"
        keys = [json.loads(x)["key"] for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []
        c = collections.Counter(keys)
        out[m] = {"lines": len(keys), "unique": len(c), "duplicated": sorted(k for k, n in c.items() if n > 1)}
    return out


def h7_roles(shells, res, anchors, roles, exclude=()):
    remapped = {"mace_mp": res[roles["mp"]], "mace_mpa": res[roles["mpa"]], "mace_omat": res[roles["omat"]]}
    out = t10.hypothesis7(shells, remapped, anchors, exclude=exclude)
    # Put the real model names back into the output (the frozen function writes the MACE names).
    txt = json.dumps(out)
    for role, name in (("mace_mpa", roles["mpa"]), ("mace_omat", roles["omat"]), ("mace_mp", roles["mp"])):
        txt = txt.replace(role, name)
    return json.loads(txt)


def main():
    t10.REL = EXPLORE / "relax"
    t10.MODELS = NEW
    shells, res = t10.load()
    anchors = json.loads((t10.INP / "anchors.json").read_text(encoding="utf-8"))
    counts = json.loads((ROOT / "data/processed/selections/mptrj_element_counts.json").read_text(encoding="utf-8"))["frames_per_element"]
    n_keys = {m: len(res.get(m, {})) for m in NEW}
    analysis = {"source": "results/explore/relax", "records_per_model": n_keys, "jsonl_duplicates": duplicates(),
                "items": {}}
    for item, spec in ITEMS.items():
        a, b = spec["h1h6"]
        r = {"H1": t10.hypothesis1(shells, res, a, b, counts), "H6": t10.hypothesis6(shells, res, a, b),
             "H7": h7_roles(shells, res, anchors, spec["h7"]),
             "H7_without_2002883": h7_roles(shells, res, anchors, spec["h7"], exclude=("2002883",)),
             "roles": {"H1_H6": {"M_MP": a, "M_OMAT": b}, "H7": spec["h7"]}}
        analysis["items"][item] = r
    (EXPLORE / "analysis.json").write_text(json.dumps(analysis, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                           newline="\n")
    for item, r in analysis["items"].items():
        h1, h6, h7 = r["H1"], r["H6"], r["H7"]
        print(item, "| H1", h1["verdict"], round(h1.get("mean_Delta_Yb", float("nan")), 4), h1.get("p"),
              "| H6", h6["verdict"], round(h6.get("margin_III", float("nan")), 4), round(h6.get("margin_II", float("nan")), 4),
              "| H7", h7["verdict"], {c: h7.get(f"class_{c}", {}).get("frac_MPA_tracks_better") for c in ("II", "III")},
              "| H7-2002883", r["H7_without_2002883"]["verdict"])
    print("records", n_keys)


if __name__ == "__main__":
    main()
