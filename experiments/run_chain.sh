#!/usr/bin/env bash
# Remaining studies, run in sequence (each is resumable). Intended to be started as a *foreground-tracked* background task.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD"
echo "[chain] study v2 start $(date +%T)"
python experiments/dual/run2.py --reps 120 --procs 4 > experiments/dual/run2.log 2>&1; echo "[chain] study v2 done $(date +%T) exit $?"
python experiments/level_power/run_level_n500_B500.py --procs 4 --reps 200 > experiments/level_power/level_n500_B500.log 2>&1; echo "[chain] level done $(date +%T) exit $?"
python experiments/comparison/run_permutation.py --reps 100 --procs 4 > experiments/comparison/permutation.log 2>&1; echo "[chain] hyppo done $(date +%T) exit $?"
echo "[chain] ALL DONE $(date +%T)"
