# Exactness checks for DUAL (written by an independent reviewing agent, re-run for f1)

Run each with `OMP_NUM_THREADS=1 PYTHONPATH=/home/user/kerneltests python fN_*.py` from this directory.

* `f1_identity.py` - the statistic computed on literally swapped data equals the wild-bootstrap statistic for the
  same sign pattern, and the orbit multiset is invariant (MMD and HSIC, training covariance). Reproduced: 1.4e-14 / 4.4e-15.
* `f2_testcov.py` - exhaustive orbit check for `covariance="test"`: exact for HSIC (0.09375 for every dataset),
  conditional rates up to 0.121 > 0.09375 for MMD (n=6, alpha=0.1). Slow (minutes). Not re-run by the maintainer.
* `f3_mc.py`, `f4_small.py` - Monte Carlo and small-n exact enumeration through the real `_test`. Not re-run by the maintainer.

The scripts call `kt.dual._test`, a private function; they may need updating if its signature changes.
