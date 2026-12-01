#!/usr/bin/env bash
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; REFS="${1:-$ROOT/../refs}"
export REF_MMDAGG="$REFS/mmdagg" REF_KSDAGG="$REFS/ksdagg" REF_AGGINC="$REFS/agginc" REF_MMDFUSE="$REFS/mmdfuse" PYTHONPATH="$ROOT" OMP_NUM_THREADS=1
cd "$ROOT"
for f in check_mmdagg_full test_vs_reference check_reference_defects bench_fast; do
  echo "== $f"; python "$f.py" > "$HERE/$f.log" 2>&1; echo "exit code $?" >> "$HERE/$f.log"; tail -n 6 "$HERE/$f.log"
done
