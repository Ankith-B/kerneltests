#!/usr/bin/env bash
# Run the remaining studies one after another once study v2 has finished.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD"
while pgrep -f "experiments/dual/run2.py" > /dev/null; do sleep 20; done
python experiments/level_power/run_level_n500_B500.py --procs 4 > experiments/level_power/level_n500_B500.log 2>&1
python experiments/comparison/run_permutation.py --reps 200 --procs 4 > experiments/comparison/permutation.log 2>&1
echo "queue finished $(date)" > experiments/queue_done.txt
