"""Registry of the training variants (blocks A to F).

A variant = a setup (base model, start checkpoint, aligned training and validation files) + a mask rule.
Data options of scripts/edits/train_variant.py (--bootstrap-parents, --n-parents, --force-cap, --lr) apply to
any variant and extend the label: E_emb_boot, E_emb_n10, E_emb_cap10, FT_naive_lr1e-04.

Every variant keeps the hyperparameters of the frozen initial-edit masked runs (scripts/edits_initial_train_masked.py):
float32, Adam lr 1e-3 without weight decay, ReduceLROnPlateau(0.5, patience 5), micro-batch 2 accumulated to 8
frames, Huber loss (delta 0.01) with w_E = 1 and w_F = 100, at most 200 epochs, early stopping on the validation
loss (patience 20), best-validation checkpoint. Changes are listed per variant in "changes" and, for the data
options, in OPTION_CHANGES.
"""
import train_common as tc

W = tc.WEIGHTS
D12 = tc.DATA / "edits_initial"

# Setups: where a run starts and what it is trained and validated on.
SETUPS = {
    "edit_mp": {      # the frozen initial-edit setup
        "published": W / "mace-mp-0-medium.model", "start": W / "mace-mp-0-medium-E_E0.model",
        "train": D12 / "S_edit_train_aligned.extxyz", "val": D12 / "S_edit_val_aligned.extxyz",
        "prep": None, "note": "M_MP + E_E0 on aligned S_edit (frozen initial-edit files)"},
    "edit_mpa": {     # block E: same data, alignment refitted against M_MPA
        "published": W / "mace-mpa-0-medium.model", "start": tc.PREP / "edit_mpa" / "mace-mpa-0-medium-E_E0-edit_mpa.model",
        "train": tc.PREP / "edit_mpa" / "S_edit_train_aligned.extxyz",
        "val": tc.PREP / "edit_mpa" / "S_edit_val_aligned.extxyz",
        "prep": "edit_mpa", "note": "M_MPA + E_E0 on S_edit aligned against M_MPA"},
    "rev_omat": {     # block D: M_OMAT on MPtrj Yb frames (Yb_2 labels)
        "published": W / "mace-omat-0-medium.model",
        "start": tc.PREP / "rev_omat" / "mace-omat-0-medium-E_E0-rev_omat.model",
        "train": tc.PREP / "rev_omat" / "S_rev_train_aligned.extxyz",
        "val": tc.PREP / "rev_omat" / "S_rev_val_aligned.extxyz",
        "prep": "rev_omat", "note": "M_OMAT + E_E0 on S_rev (MPtrj Yb frames) aligned against M_OMAT"},
    "distill_mp": {   # block F: M_MP on MPtrj Yb structures labelled by M_OMAT
        "published": W / "mace-mp-0-medium.model",
        "start": tc.PREP / "distill_mp" / "mace-mp-0-medium-E_E0-distill_mp.model",
        "train": tc.PREP / "distill_mp" / "S_distill_train_aligned.extxyz",
        "val": tc.PREP / "distill_mp" / "S_distill_val_aligned.extxyz",
        "prep": "distill_mp", "note": "M_MP + E_E0 on S_rev structures with M_OMAT labels, aligned against M_MP"},
    "self_mp": {      # block F null control: M_MP on the same S_rev structures with their own MPtrj labels
        "published": W / "mace-mp-0-medium.model",
        "start": tc.PREP / "self_mp" / "mace-mp-0-medium-E_E0-self_mp.model",
        "train": tc.PREP / "self_mp" / "S_self_train_aligned.extxyz",
        "val": tc.PREP / "self_mp" / "S_self_val_aligned.extxyz",
        "prep": "self_mp", "note": "M_MP + E_E0 on S_rev structures with their MPtrj (Yb_2) labels, aligned against M_MP"},
}

# mask: "emb" | "elem" | "all" | "readout" | "group:<name>" | "E0" | "row:<Z>" | "rand:<n>:<pool>"
# train_e0: Yb's E0 is trainable in addition to the mask (as in E_elem).
# scope: read-out structures an evaluation must relax: "yb" (only Yb structures can change), "all", or
#        "nomof" (every read-out structure except the 8 MOFs, whose relaxations enter no read-out), or
#        "elements:<symbols>" (structures with any of the listed elements); "none" = no evaluation.
# like: which frozen timing the estimate scales from ("emb" 10 h, "elem" 5.8 h on the RTX 4060).
VARIANTS = {
    # A. run-to-run variance (same protocol as the frozen runs; only the seed or the parent sample differs)
    "E_emb": {"block": "A", "setup": "edit_mp", "mask": "emb", "train_e0": False, "scope": "yb", "like": "emb",
              "changes": []},
    "E_elem": {"block": "A", "setup": "edit_mp", "mask": "elem", "train_e0": True, "scope": "yb", "like": "elem",
               "changes": []},
    # B. fine-tuning baselines
    "FT_naive": {"block": "B", "setup": "edit_mp", "mask": "all", "train_e0": True, "scope": "nomof", "like": "elem",
                 "changes": ["every parameter is trainable (4,688,656) plus Yb's E0; no replay set; the same "
                             "optimiser, loss and schedule as the masked edits (not MACE's multihead protocol of "
                             "E_ref)"]},
    "FT_readout": {"block": "B", "setup": "edit_mp", "mask": "readout", "train_e0": False, "scope": "nomof",
                   "like": "elem", "changes": ["only readouts.* is trainable (2,192 entries, shared by all "
                                               "elements)"]},
    # C. edit-site sweep (site_emb is E_emb itself; site_E0 changes no force)
    "site_int0": {"block": "C", "setup": "edit_mp", "mask": "group:int0", "train_e0": False, "scope": "yb",
                  "like": "elem", "changes": ["only the Yb slice of interactions.0.skip_tp is trainable"]},
    "site_int1": {"block": "C", "setup": "edit_mp", "mask": "group:int1", "train_e0": False, "scope": "yb",
                  "like": "elem", "changes": ["only the Yb slice of interactions.1.skip_tp is trainable"]},
    "site_prod0": {"block": "C", "setup": "edit_mp", "mask": "group:prod0", "train_e0": False, "scope": "yb",
                   "like": "elem", "changes": ["only the Yb slices of products.0 symmetric contractions"]},
    "site_prod1": {"block": "C", "setup": "edit_mp", "mask": "group:prod1", "train_e0": False, "scope": "yb",
                   "like": "elem", "changes": ["only the Yb slices of products.1 symmetric contractions"]},
    "site_other": {"block": "C", "setup": "edit_mp", "mask": "group:other", "train_e0": False, "scope": "yb",
                   "like": "elem", "changes": ["only Yb-indexed parameters outside the four groups above (the "
                                               "group is empty for M_MP: the run refuses to start)"]},
    "site_E0": {"block": "C", "setup": "edit_mp", "mask": "E0", "train_e0": False, "scope": "none", "like": "emb",
                "changes": ["only Yb's E0 is trainable (energy only: no force, stress or geometry can change)"]},
    "ctrl_Tm_emb": {"block": "C", "setup": "edit_mp", "mask": "row:69", "train_e0": False, "scope": "elements:Tm",
                    "like": "small", "control_element": "Tm",
                    "changes": ["the Tm row of the node embedding is trainable instead of the Yb row",
                                "trained on the S_edit-train frames that contain Tm (the only frames with a "
                                "non-zero gradient); S_edit-val has no Tm frame, so 20 % of the Tm parents (at "
                                "least 1, drawn with the run seed) are held out as the validation set",
                                "an epoch repeats the training frames until 64 optimiser updates are done"]},
    "ctrl_rand128": {"block": "C", "setup": "edit_mp", "mask": "rand:128:nonyb", "train_e0": False, "scope": "nomof",
                     "like": "emb", "changes": ["128 parameter entries drawn at random from every entry that is "
                                                "not Yb-indexed (other elements' entries included)"]},
    "ctrl_rand128_shared": {"block": "C", "setup": "edit_mp", "mask": "rand:128:shared", "train_e0": False,
                            "scope": "nomof", "like": "emb",
                            "changes": ["128 parameter entries drawn at random from the species-independent "
                                        "parameters only (every such entry acts on Yb frames)"]},
    # D. reverse direction
    "R_emb": {"block": "D", "setup": "rev_omat", "mask": "emb", "train_e0": False, "scope": "yb", "like": "emb",
              "changes": ["base model M_OMAT; trained and validated on S_rev (MPtrj Yb frames, Yb_2 labels)"]},
    "R_elem": {"block": "D", "setup": "rev_omat", "mask": "elem", "train_e0": True, "scope": "yb", "like": "elem",
               "changes": ["base model M_OMAT; trained and validated on S_rev (MPtrj Yb frames, Yb_2 labels)"]},
    # E. second model
    "E_emb_mpa": {"block": "E", "setup": "edit_mpa", "mask": "emb", "train_e0": False, "scope": "yb", "like": "emb",
                  "changes": ["base model M_MPA; S_edit labels aligned against M_MPA (new c_el, new E_E0)"]},
    # F. edit data (the force caps are data options of E_emb: E_emb_cap10, E_emb_cap20)
    "E_emb_distill": {"block": "F", "setup": "distill_mp", "mask": "emb", "train_e0": False, "scope": "yb",
                      "like": "emb", "changes": ["trained and validated on S_rev structures (MPtrj Yb frames) "
                                                 "labelled with M_OMAT float64 predictions; no OMat24 frame is "
                                                 "used"]},
    "E_emb_self": {"block": "F", "setup": "self_mp", "mask": "emb", "train_e0": False, "scope": "yb",
                   "like": "emb", "changes": ["null control of E_emb_distill: the same S_rev structures with their "
                                              "MPtrj DFT labels (Yb_2), so the two runs differ only in the label "
                                              "convention; no OMat24 frame is used"]},
}

OPTION_CHANGES = {
    "bootstrap": "training parents resampled with replacement (numpy default_rng(bootstrap seed)); every frame of "
                 "a drawn parent is used once per draw; the validation set is unchanged",
    "n_parents": "training frames restricted to the first n parents of a seeded permutation of the sorted parent "
                 "ids (nested subsets for one subset seed); an epoch repeats the training frames until 64 optimiser "
                 "updates are done (the frozen epoch of 4,597 frames has 575); the validation set is unchanged",
    "force_cap": "training frames restricted to max_i |F_i| <= cap (Euclidean norm of the DFT force on an atom); "
                 "the validation set is unchanged",
    "lr": "initial learning rate changed from 1e-3",
}

MIN_UPDATES_SUBSET = 64   # optimiser updates per epoch for --n-parents runs and the Tm control


def label(variant, bootstrap=False, n_parents=None, force_cap=None, lr=None):
    """Label of a run = variant name + option suffixes; names the output files and the results folder."""
    out = variant
    if n_parents:
        out += f"_n{int(n_parents)}"
    if force_cap:
        out += f"_cap{force_cap:g}"
    if bootstrap:
        out += "_boot"
    if lr is not None and abs(lr - 1e-3) > 1e-12:
        out += f"_lr{lr:.0e}"
    return out
