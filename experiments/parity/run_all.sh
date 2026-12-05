#!/usr/bin/env bash
# Re-run every parity check against pinned reference commits and save the logs next to this script.
# Usage: bash experiments/parity/run_all.sh [refs_dir]     (default refs_dir: ../refs next to the repository)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
REFS="${1:-$ROOT/../refs}"; mkdir -p "$REFS"
declare -A PIN=( [mmdagg]=baca0a989273b0961b81135b4488fb5695a9e7ab [ksdagg]=55c8de9d72534a37641a664e6e45c3895ceb49e6
                 [agginc]=7c3cb8e36eff767322474c026565b0db55de4b92 [mmdfuse]=0318e031b50832f8c6f736b8c7596ede13c9c958 )
for r in "${!PIN[@]}"; do
  [ -d "$REFS/$r/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q "https://github.com/antoninschrab/$r" "$REFS/$r"
  git -C "$REFS/$r" checkout -q "${PIN[$r]}" || { echo "cannot check out pinned commit for $r"; exit 1; }
done
export REF_MMDAGG="$REFS/mmdagg" REF_KSDAGG="$REFS/ksdagg" REF_AGGINC="$REFS/agginc" REF_MMDFUSE="$REFS/mmdfuse"
export PYTHONPATH="$ROOT" OMP_NUM_THREADS=1
cd "$ROOT"
python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)" > "$HERE/environment.log"
for f in check_mmdagg_full test_vs_reference check_ksdagg_vs_reference check_agginc_vs_reference \
         check_mmdfuse_vs_reference check_jax_backend check_bug_and_level; do
  echo "== $f"; python "$f.py" > "$HERE/$f.log" 2>&1; echo "exit code $?" >> "$HERE/$f.log"; tail -n 4 "$HERE/$f.log"
done
