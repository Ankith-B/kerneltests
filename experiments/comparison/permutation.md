# Permutation-calibrated comparison with hyppo (generated)


## H0_two: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.mmdagg | 0.060 | [0.022, 0.126] | 0.05 |
| kt.mmdfuse | 0.050 | [0.016, 0.113] | 0.20 |
| hyppo.MMD_perm | 0.040 | [0.011, 0.099] | 2.30 |
| hyppo.Energy_perm | 0.050 | [0.016, 0.113] | 2.47 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.mmdagg | hyppo.MMD_perm | 4 | 2 | 0.688 |
| kt.mmdagg | hyppo.Energy_perm | 3 | 2 | 1.000 |
| kt.mmdfuse | hyppo.MMD_perm | 3 | 2 | 1.000 |
| kt.mmdfuse | hyppo.Energy_perm | 2 | 2 | 1.000 |

## meanshift: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.mmdagg | 0.640 | [0.538, 0.734] | 0.05 |
| kt.mmdfuse | 0.550 | [0.447, 0.650] | 0.20 |
| hyppo.MMD_perm | 0.730 | [0.632, 0.814] | 2.35 |
| hyppo.Energy_perm | 0.740 | [0.643, 0.823] | 2.63 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.mmdagg | hyppo.MMD_perm | 0 | 9 | 0.004 |
| kt.mmdagg | hyppo.Energy_perm | 0 | 10 | 0.002 |
| kt.mmdfuse | hyppo.MMD_perm | 3 | 21 | 0.000 |
| kt.mmdfuse | hyppo.Energy_perm | 2 | 21 | 0.000 |

## mixture_fine: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.mmdagg | 0.070 | [0.029, 0.139] | 0.05 |
| kt.mmdfuse | 0.100 | [0.049, 0.176] | 0.19 |
| hyppo.MMD_perm | 0.060 | [0.022, 0.126] | 2.24 |
| hyppo.Energy_perm | 0.050 | [0.016, 0.113] | 2.50 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.mmdagg | hyppo.MMD_perm | 4 | 3 | 1.000 |
| kt.mmdagg | hyppo.Energy_perm | 3 | 1 | 0.625 |
| kt.mmdfuse | hyppo.MMD_perm | 6 | 2 | 0.289 |
| kt.mmdfuse | hyppo.Energy_perm | 6 | 1 | 0.125 |

## pertunif_d1: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.mmdagg | 1.000 | [0.964, 1.000] | 0.05 |
| kt.mmdfuse | 0.960 | [0.901, 0.989] | 0.23 |
| hyppo.MMD_perm | 0.270 | [0.186, 0.368] | 2.48 |
| hyppo.Energy_perm | 0.430 | [0.331, 0.533] | 2.64 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.mmdagg | hyppo.MMD_perm | 73 | 0 | 0.000 |
| kt.mmdagg | hyppo.Energy_perm | 57 | 0 | 0.000 |
| kt.mmdfuse | hyppo.MMD_perm | 69 | 0 | 0.000 |
| kt.mmdfuse | hyppo.Energy_perm | 53 | 0 | 0.000 |

## H0_indep: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.hsicagginc | 0.010 | [0.000, 0.054] | 0.03 |
| hyppo.Hsic_perm | 0.040 | [0.011, 0.099] | 0.33 |
| hyppo.Dcorr_perm | 0.040 | [0.011, 0.099] | 0.33 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.hsicagginc | hyppo.Hsic_perm | 1 | 4 | 0.375 |
| kt.hsicagginc | hyppo.Dcorr_perm | 1 | 4 | 0.375 |

## indep_sin: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.hsicagginc | 0.030 | [0.006, 0.085] | 0.03 |
| hyppo.Hsic_perm | 0.020 | [0.002, 0.070] | 0.33 |
| hyppo.Dcorr_perm | 0.030 | [0.006, 0.085] | 0.33 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.hsicagginc | hyppo.Hsic_perm | 3 | 2 | 1.000 |
| kt.hsicagginc | hyppo.Dcorr_perm | 3 | 3 | 1.000 |

## indep_linear: R = 100

| method | rate | 95% CI | mean s |
|---|---|---|---|
| kt.hsicagginc | 0.030 | [0.006, 0.085] | 0.03 |
| hyppo.Hsic_perm | 0.260 | [0.177, 0.357] | 0.34 |
| hyppo.Dcorr_perm | 0.270 | [0.186, 0.368] | 0.33 |

| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |
|---|---|---|---|---|
| kt.hsicagginc | hyppo.Hsic_perm | 1 | 24 | 0.000 |
| kt.hsicagginc | hyppo.Dcorr_perm | 1 | 25 | 0.000 |
