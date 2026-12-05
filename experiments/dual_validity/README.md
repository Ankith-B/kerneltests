# Exactness checks for DUAL (written by an independent reviewing agent, re-run for f1)

Run each with `OMP_NUM_THREADS=1 PYTHONPATH=/home/user/kerneltests python fN_*.py` from this directory.

* `f1_identity.py` - the statistic computed on literally swapped data equals the wild-bootstrap statistic for the
  same sign pattern, and the orbit multiset is invariant (MMD and HSIC, training covariance). Reproduced: 1.4e-14 / 4.4e-15.
* `f2_testcov.py` - orbit check for `covariance="test"` *conditional on a fixed permutation*; the MMD rates above the bound it
  reports are not a failure of the test, whose own random permutation must be averaged over (see `exact_audit.py`).
* `f3_mc.py`, `f4_small.py` - Monte Carlo and small-n exact enumeration through the real `_test`. Not re-run by the maintainer.

The scripts call `kt.dual._test`, a private function; they may need updating if its signature changes.

* `exact_audit.py` - **complete enumeration** of the exact size (sign-flip orbit x all permutations): equals the bound for MMD and
  HSIC, both covariance variants. Log: `exact_audit.log`. Supersedes the conclusion drawn from `f2_testcov.py`.
