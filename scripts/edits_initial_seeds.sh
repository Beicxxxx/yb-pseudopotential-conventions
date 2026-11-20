#!/usr/bin/env bash
# Initial-edit seed replicates of E_emb and E_elem (exploratory, decided on
# 2026-11-10). Every run uses the frozen protocol of scripts/edits_initial_local_train.sh and scripts/edits_initial_local_eval.sh;
# only --seed differs (it sets the shuffle order; every run starts from M_MP + E_E0).
# Per seed folder results/edits_initial/seeds/s<seed>/: train/ (models, logs, summaries), relax/ (Yb read-out structures),
# sp/ (S_edit_test and S_val; labels, M_MP and E_E0 copied from results/edits_initial/sp), analysis.json.
# The runs themselves went to cloud GPUs (launch scripts not part of this repository); this script then finishes
# them locally after the cloud results are copied into results/edits_initial/seeds (training, relaxation and single points are skipped when done;
# a missing step runs locally as a fallback). Two chains: A = E_emb, B = E_elem, each over all seeds.
# Every step resumes or skips finished work, so rerunning this script after an interruption continues it.
cd "$(dirname "$0")/.." || exit 1
PY=envs/mace/.venv/Scripts/python.exe
D="external_data/edits_initial"
R=results/edits_initial/seeds
SEEDS=${SEEDS:-"20261110 20261111"}
mkdir -p $R
log() { echo "$(date -u +%FT%TZ) $*" >> $R/chain.log; }
prep() {
  local S=$R/s$1
  mkdir -p $S/train $S/logs
  for m in labels mace_mp E_E0; do
    mkdir -p $S/sp/$m
    for f in S_edit_test S_val; do [ -f $S/sp/$m/$f.npz ] || cp results/edits_initial/sp/$m/$f.npz $S/sp/$m/; done
  done
}
run_edit() {  # $1 edit, $2 seed
  local S=$R/s$2
  if [ ! -f $S/train/$1_summary.json ]; then
    $PY -I -W ignore scripts/edits_initial_train_masked.py --edit $1 --seed $2 --data-dir "$D" --out-dir $S/train \
        --device cuda --max-epochs 200 --patience 20 --max-hours 48 --micro-batch 2 --accumulate 8 --resume \
        >> $S/logs/train_$1.out 2>&1
    log "train $1 seed $2 exit $?"
  fi
  [ -f $S/train/$1_summary.json ] || { log "train $1 seed $2 has no summary; evaluation skipped"; return 1; }
  EDITS_INITIAL_WEIGHTS=$S/train EDITS_INITIAL_RESULTS=$S $PY -I -W ignore scripts/edits_initial_relax.py --edit $1 --device cuda \
      >> $S/logs/relax_$1.out 2>&1
  log "relax $1 seed $2 exit $?"
  if [ "$(ls $S/sp/$1/*.npz 2>/dev/null | wc -l)" -ne 2 ]; then
    EDITS_INITIAL_RESULTS=$S $PY -I -W ignore scripts/edits_initial_forces.py --model $1 --model-file $S/train/$1.model \
        --sets S_edit_test,S_val --device cuda >> $S/logs/forces_$1.out 2>&1
    log "forces $1 seed $2 exit $?"
  fi
}
for s in $SEEDS; do prep $s; done
log "start seeds $SEEDS"
( for s in $SEEDS; do run_edit E_emb $s; done ) &
( for s in $SEEDS; do run_edit E_elem $s; done ) &
wait
for s in $SEEDS; do
  EDITS_INITIAL_RESULTS=$R/s$s $PY -I -W ignore scripts/edits_initial_analyse.py --edits E_emb,E_elem > $R/s$s/logs/analyse.out 2>&1
  log "analyse seed $s exit $?"
done
$PY -I scripts/edits_initial_seeds_summary.py > $R/summary.out 2>&1
log "summary exit $?"
log SEEDS_DONE
