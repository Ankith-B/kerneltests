# Where each number in `kerneltests_arxiv.tex` comes from

| Claim in paper | Source | Re-verified in this revision? |
|---|---|---|
| 175 tests (1 skipped without JAX), 97.5% coverage | `pytest --cov=kt --cov-config=.coveragerc` (Python 3.13, no JAX) | **Yes** (ran it) |
| 302 parity configurations (152+30+80+40) | `check_*.py`, `test_vs_reference.py`, earlier draft | **No.** Scripts import the reference repos from `/home/claude/ref_*`, which do not exist here |
| MMD-FUSE parity 1.5e-11 | `check_mmdfuse_vs_reference.py`, earlier draft | **No** (same reason) |
| 1.91x / 1.92x `fast=True` vs `fast=False`, same decisions | re-measured, d=10, B1=B2=500, n=500 and 1000 | **Yes** |
| JAX table (4.3x, 2.8x, ...) | `experiments/jax_backend/results.md` | No (JAX not installed here; 2-vCPU VM numbers) |
| Level and power tables | `experiments/level_power/results.md` and CSVs | Transcribed and cross-checked against the markdown; not re-run (about 50 min each) |
| hyppo timings and ratios | `experiments/comparison/timing.csv` (ratios computed from it) | Not re-run |
| hyppo power/level | `experiments/comparison/power.csv` | Not re-run |
| Five reference defects | `UPSTREAM_ISSUES.md`, `docs/verification.md` | Not re-run against the reference |

Citations checked on the web: hyppo (arXiv:1907.02088) and Liu et al. (ICML 2020, PMLR 119:6316-6326).
Not web-checked (written from memory; verify before submitting): Gretton 2005, Gretton 2012, Chwialkowski 2016,
Liu-Lee-Jordan 2016, and the three Schrab et al. entries and Biggs et al. as copied from the README/earlier draft.

Update: an independent check (arXiv pages, search snippets) found no errors in the bibliography. Not checked at the source: NeurIPS/ICML/JMLR page numbers (those hosts were unreachable) and the Chwialkowski 2016 page range (omitted).
