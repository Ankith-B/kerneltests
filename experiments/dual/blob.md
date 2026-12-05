# BLOB benchmark: kt vs the DUAL paper's Table 2 (generated)

kt: rejection rate [95% Clopper-Pearson] over R repetitions; paper: mean over 10 seeds x 100 tests.

| N | method | R | kt | 95% CI | paper | paper inside CI |
|---|---|---|---|---|---|---|
| 50 | MMD-DUAL (learned) | 100 | 0.060 | [0.022, 0.126] | 0.134 | no |
| 50 | MMD-DUAL (fixed kernels) | 100 | 0.060 | [0.022, 0.126] |  |  |
| 50 | MMDAgg (2N) | 100 | 0.130 | [0.071, 0.212] | 0.124 | yes |
| 50 | MMD-FUSE (2N) | 100 | 0.180 | [0.110, 0.269] | 0.153 | yes |
| 100 | MMD-DUAL (learned) | 100 | 0.010 | [0.000, 0.054] | 0.454 | no |
| 100 | MMD-DUAL (fixed kernels) | 100 | 0.030 | [0.006, 0.085] |  |  |
| 100 | MMDAgg (2N) | 100 | 0.420 | [0.322, 0.523] | 0.270 | no |
| 100 | MMD-FUSE (2N) | 100 | 0.510 | [0.408, 0.611] | 0.346 | no |
| 150 | MMD-DUAL (learned) | 100 | 0.040 | [0.011, 0.099] | 0.750 | no |
| 150 | MMD-DUAL (fixed kernels) | 100 | 0.040 | [0.011, 0.099] |  |  |
| 150 | MMDAgg (2N) | 100 | 0.700 | [0.600, 0.788] | 0.539 | no |
| 150 | MMD-FUSE (2N) | 100 | 0.770 | [0.675, 0.848] | 0.673 | no |
| 200 | MMD-DUAL (learned) | 100 | 0.040 | [0.011, 0.099] | 0.915 | no |
| 200 | MMD-DUAL (fixed kernels) | 100 | 0.100 | [0.049, 0.176] |  |  |
| 200 | MMDAgg (2N) | 100 | 0.970 | [0.915, 0.994] | 0.764 | no |
| 200 | MMD-FUSE (2N) | 100 | 0.950 | [0.887, 0.984] | 0.863 | no |
| 250 | MMD-DUAL (learned) | 100 | 0.110 | [0.056, 0.188] | 0.983 | no |
| 250 | MMD-DUAL (fixed kernels) | 100 | 0.030 | [0.006, 0.085] |  |  |
| 250 | MMDAgg (2N) | 100 | 1.000 | [0.964, 1.000] | 0.941 | no |
| 250 | MMD-FUSE (2N) | 100 | 1.000 | [0.964, 1.000] | 0.972 | yes |
| 300 | MMD-DUAL (learned) | 100 | 0.050 | [0.016, 0.113] | 0.998 | no |
| 300 | MMD-DUAL (fixed kernels) | 100 | 0.080 | [0.035, 0.152] |  |  |
| 300 | MMDAgg (2N) | 100 | 1.000 | [0.964, 1.000] | 0.987 | yes |
| 300 | MMD-FUSE (2N) | 100 | 1.000 | [0.964, 1.000] | 0.998 | yes |

## Level (both samples from P)

| N | R | rate | 95% CI |
|---|---|---|---|
| 100 | 100 | 0.070 | [0.029, 0.139] |
| 300 | 100 | 0.050 | [0.016, 0.113] |
