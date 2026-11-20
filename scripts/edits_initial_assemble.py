"""Assemble the evaluation outputs from the laptop and Kaggle by the source rule below.

Rule (fixed before any result was seen): per edit, relaxations come from OVH if OVH finished them (it never ran),
else from whichever of Kaggle and the laptop finished all of that edit's structures first, by the finish time in
its log. Single points come from Kaggle (the laptop computed none for the edits).

Finish times (UTC, 2026-11-09): E_emb Kaggle 06:10:01 (the laptop never finished its 52nd structure);
E_elem laptop 08:22:01, Kaggle 08:33:52; E_emb_F Kaggle 08:11:12, laptop 09:24:36; E_ref Kaggle 09:52:43
(laptop stopped at 77 of 92).

Usage: python -I scripts/edits_initial_assemble.py
Moves the laptop's own relaxations to results/edits_initial/laptop_run/, extracts the Kaggle output to
results/edits_initial/kaggle_run2/extracted/, writes the chosen files to results/edits_initial/relax and results/edits_initial/sp,
and records the choice and SHA-256 sums in results/edits_initial/eval_sources.json.
"""
import hashlib
import json
import pathlib
import shutil
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = ROOT / "results" / "edits_initial"
K = T / "kaggle_run2"
X = K / "extracted"
LAP = T / "laptop_run"
EDITS = ("E_emb", "E_elem", "E_emb_F", "E_ref")
RELAX_SOURCE = {"E_emb": "kaggle", "E_elem": "laptop", "E_emb_F": "kaggle", "E_ref": "kaggle"}

if not X.exists():
    with tarfile.open(K / "edits_initial_eval_results.tgz") as tar:
        tar.extractall(X, filter="data")
if not LAP.exists():
    (LAP / "relax").mkdir(parents=True)
    for e in EDITS:
        for p in (T / "relax" / f"mace_{e}.jsonl", T / "relax" / f"mace_{e}"):
            if p.exists():
                shutil.move(str(p), LAP / "relax" / p.name)

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rec = {"rule": "source rule in the docstring of scripts/edits_initial_assemble.py (amended 2026-11-09 18:15 AEDT)", "relax": {}, "sp": {}}
for e in EDITS:
    src = (LAP if RELAX_SOURCE[e] == "laptop" else X / "results" / "edits_initial") / "relax"
    j = src / f"mace_{e}.jsonl"
    n = sum(1 for _ in open(j))
    shutil.copy2(j, T / "relax" / j.name)
    if (T / "relax" / f"mace_{e}").exists():
        shutil.rmtree(T / "relax" / f"mace_{e}")
    shutil.copytree(src / f"mace_{e}", T / "relax" / f"mace_{e}")
    rec["relax"][e] = {"source": RELAX_SOURCE[e], "structures": n, "sha256_jsonl": sha(j)}
    (T / "sp" / e).mkdir(parents=True, exist_ok=True)
    rec["sp"][e] = {"source": "kaggle", "files": {}}
    for f in sorted((X / "results" / "edits_initial" / "sp" / e).glob("*.npz")):
        shutil.copy2(f, T / "sp" / e / f.name)
        rec["sp"][e]["files"][f.name] = sha(f)
(T / "eval_sources.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps({e: (rec["relax"][e]["source"], rec["relax"][e]["structures"], len(rec["sp"][e]["files"])) for e in EDITS}))
