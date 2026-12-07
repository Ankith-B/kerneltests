# Where each number in `kerneltests_arxiv.tex` comes from, and whether it was re-verified

Re-verification means: re-executed in this repository's current state, with the log committed. Logs: `experiments/parity/`
(pinned reference commits in `REFERENCES.md`, generated `SUMMARY.md` quotes the logs).

| Claim | Source | Re-verified |
|---|---|---|
| MMDAgg 152 cases, bit-identical, max difference 0 (fast=False) | `experiments/parity/check_mmdagg_full.log` | **Yes** |
| 24 further MMDAgg, 30 KSDAgg, 80 AggInc cases, no mismatch at 1e-10 | `experiments/parity/*.log` | **Yes** |
| MMD-FUSE 40 cases, max relative difference 1.3e-10 | `check_mmdfuse_vs_reference.log` | **Yes** (the earlier 1.5e-11 was wrong) |
| JAX backend vs NumPy, 152 cases, max 1.3e-11 | `check_jax_backend.log` | **Yes** |
| 302 = 152 + 30 + 80 + 40 | sum of the above | **Yes** |
| Defects (i)-(v) | (i) `check_bug_and_level.log`, (ii) `check_ksdagg_vs_reference.log`, (iii)-(v) `check_reference_defects.log` | **Yes**, each demonstrated on the pinned reference |
| Defect (v) memory: reference 1485 MB vs kt 261 MB at n=1000 | `check_reference_defects.log` | **Yes** (one run; RSS depends on the machine) |
| Fast path vs reference: 2.8x, 2.6x, 2.2x at n=500, 1000, 2000; decisions 40/40, statistics within 1.6e-12 | `bench_fast.log` | **Yes**, one 4-core machine while another job was running |
| JAX timing table (4.3x, 2.8x, ...) | `experiments/jax_backend/results.md` | No (original machine) |
| MMD-DUAL vs the authors' package | `dual_parity.log` | **Yes**, all checks pass; documented differences in the paper |
| HSIC-DUAL | definitional oracle tests, exactness scripts | No reference available |
| Level and power tables for the older tests (n = 100, 500) | `experiments/level_power/results.md` | **Regenerated from the committed raw CSVs with `summarize.py`: identical to the table in the paper (0 differing lines).** The simulations themselves were not re-run, except the n = 500 level study below. |
| hyppo comparison | `experiments/comparison/` | Not re-run |
| DUAL and KSD-DUAL tables and discussion | `experiments/dual/results_v2.csv` (R = 120 complete repetitions per family) via `paper/make_tables.py`, `experiments/dual/results_v2.md` | **Yes**, generated from the CSV; exact McNemar tests are uncorrected |
| n = 500 level with B = 500 (R = 200) | `experiments/level_power/results_level_n500_B500.csv`, `.md` | **Yes** (new run) |
| hyppo with permutation calibration (R = 100) | `experiments/comparison/permutation.csv`, `permutation.md` | **Yes** (new run) |
| Test count and coverage | final `pytest --cov` runs: 241 passed; 97.27% (NumPy config), 96.70% (JAX config) | **Yes** (Linux, Python 3.13; CI on other platforms was not run here) |

Citations: every entry was checked against arXiv pages or search snippets independently; NeurIPS/ICML/JMLR page
numbers were not checked at the source (those hosts were unreachable). Rabanser et al. and Bi\'nkowski et al. were checked on arXiv.

| KSD-DUAL with parametric calibration (R = 120) | `experiments/ksddual/results_param.csv`, `results_param.md` | **Yes** (new run) |
| Exact size of the DUAL tests (complete enumeration) | `experiments/dual_validity/exact_audit.py`, `.log` | **Yes** (new run) |
| BLOB reproduction vs DUAL paper Table 2 (R = 100) | `experiments/dual/blob.csv`, `blob.md` | **Yes** (new run): DUAL not reproduced |
| Authors' released package on BLOB (R = 30, N = 200) | `experiments/dual/blob_reference_check.py`, `.log` | **Yes** (new run) |
| Every number in the text checked against the raw result files | `paper/verify_numbers.py` (53 checks, 0 mismatches) | **Yes** |
