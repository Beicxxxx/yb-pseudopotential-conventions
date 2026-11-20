#!/usr/bin/env bash
# Initial-edit evaluation on the local GPU (RTX 4060, 2026-11-09). Serial: relax E_emb, E_elem,
# E_emb_F, E_ref, then single points of the four edits. Relaxation resumes from the jsonl files; a model whose
# four single-point files exist is skipped. Before each step the script stops if results/edits_initial/logs/STOP_LOCAL
# exists; the PID of the running Python is in results/edits_initial/logs/local_eval.pid (a cloud launch
# script, not part of this repository, used both to hand the work over to a cloud GPU).
cd "$(dirname "$0")/.." || exit 1
PY=envs/mace/.venv/Scripts/python.exe
L=results/edits_initial/logs
mkdir -p $L
step() {
  [ -f $L/STOP_LOCAL ] && { echo "STOP_LOCAL found; stopping before $*"; exit 0; }
  "$@" & echo $! > $L/local_eval.pid; wait $!; echo "$(date -u +%FT%TZ) $* exit $?"
}
# RELAX and FORCES set the order (2026-11-09: the local GPU started from the end of the cloud run's list).
for e in ${RELAX:-E_emb E_elem E_emb_F E_ref}; do
  step $PY -I -W ignore scripts/edits_initial_relax.py --edit $e --device cuda >> $L/relax_$e.out 2>&1
done
for e in ${FORCES-E_emb E_elem E_emb_F E_ref}; do
  [ "$(ls results/edits_initial/sp/$e/*.npz 2>/dev/null | wc -l)" -eq 4 ] && { echo "forces $e already done"; continue; }
  step $PY -I -W ignore scripts/edits_initial_forces.py --model $e --device cuda >> $L/forces_$e.out 2>&1
done
rm -f $L/local_eval.pid
touch $L/LOCAL_EVAL_DONE
echo LOCAL_EVAL_DONE
