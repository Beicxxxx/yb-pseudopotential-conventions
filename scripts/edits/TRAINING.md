# Edit stage: training side (blocks A to F)

New code only; no file of the fingerprint stage or the initial edit stage is changed. Outputs: `results/edits/<label>/s<seed>/{train,relax,sp}`.
Run every command from the repository root with the MACE env (`envs/mace/.venv`), Python flag `-I`.

## Files

| File | Use |
|---|---|
| `train_variant.py` | the training entry point of every MACE variant (loop of `scripts/edits_initial_train_masked.py`) |
| `variants.py` | registry: setup (base model, start checkpoint, data), mask rule, relaxation scope, listed changes |
| `edit_masks.py` | parameter groups, random-entry masks, the check "outside the mask bit-identical" |
| `prepare_alignment.py` | energy alignment and E_E0 checkpoint for M_MPA, M_OMAT (reverse) and the distillation set |
| `build_rev_set.py` | reverse set S_rev from the local MPtrj file (CPU) |
| `interpolate_row.py` | dose-response models on the path base -> edited (no training) |
| `nequix_edit.py`, `test_nequix_edit.py` | species-embedding edit of `nequix-mp-1` and its mask test (Nequix env) |
| `relax_model.py`, `forces_model.py` | thin wrappers of the unchanged `edits_initial_relax.py` and `edits_initial_forces.py` for any model file |
| `test_variants.py` | unit tests (masks, gradient audit, locality, save path, data options, path tool) |

## Variants

Label = variant + option suffix (`_boot`, `_n<N>`, `_cap<X>`, `_lr<value>`). Mask size = trainable entries.

| Block | Label | Base, data | Trainable | Mask size |
|---|---|---|---|---|
| A | `E_emb`, `E_elem` (new seeds) | M_MP + E_E0, aligned S_edit | as the initial edit stage | 128; 47,488 + E0 |
| A | `E_emb_boot` | same; parents resampled with replacement | Yb embedding row | 128 |
| B | `FT_naive` | same, no replay | every parameter + Yb E0 | 4,688,656 + E0 |
| B | `FT_readout` | same | `readouts.*` | 2,192 |
| B | `E_emb_n1/10/100`, `FT_naive_n1/10/100` | first N parents of a seeded permutation | as the variant | as the variant |
| C | `site_int0`, `site_int1` | M_MP + E_E0, aligned S_edit | Yb slice of `interactions.<i>.skip_tp` | 16,384 each |
| C | `site_prod0`, `site_prod1` | same | Yb slices of `products.<i>` contractions | 11,008; 3,584 |
| C | `site_E0` (not in the job list) | same | Yb E0 | 1 |
| C | `ctrl_Tm_emb` | S_edit-train frames with Tm | Tm embedding row | 128 |
| C | `ctrl_rand128`, `ctrl_rand128_shared` | M_MP + E_E0, aligned S_edit | 128 random entries, not Yb-indexed | 128 |
| C | `dose_t<fraction>` | no training | Yb row at fraction t of the E_emb update | 128 |
| D | `R_emb`, `R_elem` | M_OMAT + E_E0, aligned S_rev (MPtrj) | Yb row; all Yb-indexed + E0 | 128; 96,640 + E0 |
| E | `E_emb_mpa` | M_MPA + E_E0, S_edit aligned against M_MPA | Yb embedding row | 128 |
| E | `N_emb` | nequix-mp-1 + E_E0, S_edit aligned against it | Yb rows of `layers.0.linear_1`, `layers.0.skip` | 345 |
| F | `E_emb_cap10`, `E_emb_cap20` | frames with max \|F_i\| <= 10 or 20 eV/A | Yb embedding row | 128 |
| F | `E_emb_distill` | M_MP + E_E0, S_rev structures with M_OMAT labels | Yb embedding row | 128 |

The site sweep has no `site_emb` (it is `E_emb`) and no `site_other` (no Yb-indexed parameter exists outside the
four groups and the embedding row in M_MP, M_MPA or M_OMAT; `test_variants.py` T1 and T2).

## Hyperparameters

Kept from the frozen masked runs: float32; Adam, lr 1e-3, no weight decay; ReduceLROnPlateau (factor 0.5, patience
5); micro-batch 2 accumulated to 8 frames; Huber loss (delta 0.01), w_E = 1, w_F = 100; at most 200 epochs; early
stopping on the validation loss (patience 20); best-validation checkpoint; every entry outside the mask reset after
every optimiser step; saved model = float64 copy of the start checkpoint with only the trained entries written in.

Changes (also in every summary under `changes_vs_frozen_runs`):

1. `FT_naive`, `FT_readout`: the mask only. No replay, no multihead protocol, no EMA (E_ref used MACE's own protocol).
2. `--n-parents` runs and `ctrl_Tm_emb`: an epoch repeats the training frames until 64 optimiser updates are done.
3. `ctrl_Tm_emb`: trained on the 95 S_edit-train frames with Tm (5 parents); one of the 5 parents (20 %, drawn with
   the run seed) is the validation set, because S_edit-val has no Tm frame.
4. `--bootstrap-parents`, `--force-cap`: the training frames only; the validation set is unchanged.
5. `R_*`, `E_emb_mpa`, `E_emb_distill`, `N_emb`: other base model or labels, so a new alignment (c_el, E_E0) by the
   procedure of `edits_initial_prepare.py`; `R_*` and `E_emb_distill` validate on their own validation split.
6. `N_emb`: Nequix weights and inference are float32; the saved model is the start checkpoint in float32 with only
   the trained entries written in. Nequix's own loss, optimiser and EMA are not used.
7. `FT_naive_lr1e-04`: learning rate 1e-4 (one seed, sensitivity of the baseline).

## Commands

```
PY=envs/mace/.venv/Scripts/python.exe
$PY -I scripts/edits/train_variant.py --variant E_emb --seed 20261112 --out results/edits/E_emb/s20261112/train
$PY -I scripts/edits/train_variant.py --variant E_emb --seed 20261106 --bootstrap-parents --bootstrap-seed 20261110 \
    --out results/edits/E_emb_boot/s20261110/train
$PY -I scripts/edits/train_variant.py --variant FT_naive --seed 20261106 --n-parents 10 --out <dir>
$PY -I scripts/edits/train_variant.py --variant E_emb --seed 20261106 --force-cap 10 --out <dir>
$PY -I scripts/edits/build_rev_set.py --max-frames-per-parent 3          # CPU, MPtrj scan about 4 min
$PY -I scripts/edits/prepare_alignment.py --setup rev_omat|edit_mpa|distill_mp
$PY -I scripts/edits/prepare_alignment.py --setup check_frozen --device cpu   # regression test, no GPU
$PY -I scripts/edits/interpolate_row.py --edited weights/edits_initial/E_emb.model --out-dir <dir>
$PY -I scripts/edits/relax_model.py --name E_emb --model-file <model> --scope yb --out-dir <run>/relax
$PY -I scripts/edits/forces_model.py --name E_emb --model-file <model> --out-root <run> --sets S_edit_test,S_val
envs/nequix/.venv/Scripts/python.exe -I scripts/edits/nequix_edit.py prepare
envs/nequix/.venv/Scripts/python.exe -I scripts/edits/nequix_edit.py train --seed 20261106 --out <dir>
```

Smoke test of any training command: add `--smoke` (16 frames, 1 epoch) or `--limit N --max-steps K`.
Data root: `EDITS_DATA` (else `EDITS_INITIAL_DATA`, else `external_data/`). Prepared inputs: `results/edits/prep/<setup>`.

## Tests

```
$PY -I scripts/edits/test_variants.py                       # CPU, about 6 min for M_MP, M_MPA, M_OMAT
$PY -I scripts/edits/test_variants.py --only-check --check-dir results/edits    # recheck trained models (T7)
envs/nequix/.venv/Scripts/python.exe -I scripts/edits/test_nequix_edit.py        # CPU, about 2 min
```

Every training run also checks its own saved model (`mask_check` in the summary; exit code 1 on a violation).

