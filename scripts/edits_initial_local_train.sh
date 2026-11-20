#!/usr/bin/env bash
# Masked training on the local RTX 4060 (8 GB; about 3.2 GB per run, so two run at once).
# Chain A: E_emb then E_emb_F; chain B: E_elem. Every call uses --resume, so rerunning this script after an
# interruption continues each run from its last finished epoch (a finished run is not repeated).
cd "$(dirname "$0")/.." || exit 1
PY=envs/mace/.venv/Scripts/python.exe
D="external_data/edits_initial"
O=results/edits_initial/train
mkdir -p $O results/edits_initial/logs
run() {
  if [ -f "$O/$1_summary.json" ]; then echo "$1 already finished"; return 0; fi
  $PY -I -W ignore scripts/edits_initial_train_masked.py --edit $1 --data-dir "$D" --out-dir $O --device cuda \
      --max-epochs 200 --patience 20 --max-hours 48 --micro-batch 2 --accumulate 8 --resume \
      >> results/edits_initial/logs/$1.local.out 2>&1
  echo "$1 exit $?"
}
( run E_emb; run E_emb_F ) &
( run E_elem ) &
wait
echo LOCAL_TRAIN_DONE
