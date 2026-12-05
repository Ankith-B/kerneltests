# Goodness of fit with a samplable model (generated): R = 120 complete repetitions

| setting | dual_wild_c10_abs | dual_param_c10_abs | dual_param_c4_rel | dual_param_c4_rel_L | ksdagg_param_all | ksdagg_param_half |
|---|---|---|---|---|---|---|
| null_d2 | 0.042 [0.01,0.09] | 0.050 [0.02,0.11] | 0.058 [0.02,0.12] | 0.058 [0.02,0.12] | 0.033 [0.01,0.08] | 0.042 [0.01,0.09] |
| null_d5 | 0.667 [0.57,0.75] | 0.042 [0.01,0.09] | 0.050 [0.02,0.11] | 0.042 [0.01,0.09] | 0.050 [0.02,0.11] | 0.067 [0.03,0.13] |
| shift_d5 | 0.867 [0.79,0.92] | 0.150 [0.09,0.23] | 0.958 [0.91,0.99] | 0.975 [0.93,0.99] | 1.000 [0.97,1.00] | 0.983 [0.94,1.00] |
| scale_d5 | 0.733 [0.64,0.81] | 0.017 [0.00,0.06] | 0.508 [0.42,0.60] | 0.633 [0.54,0.72] | 1.000 [0.97,1.00] | 0.783 [0.70,0.85] |
| t5_d5 | 0.708 [0.62,0.79] | 0.425 [0.34,0.52] | 0.458 [0.37,0.55] | 0.475 [0.38,0.57] | 0.667 [0.57,0.75] | 0.275 [0.20,0.36] |

Mean seconds per test: dual_wild_c10_abs 0.01, dual_param_c10_abs 1.11, dual_param_c4_rel 0.48, dual_param_c4_rel_L 2.56, ksdagg_param_all 10.46, ksdagg_param_half 2.32

## Paired comparisons (b = only A rejects, c = only B rejects; exact McNemar p, uncorrected)

| setting | A | B | rate A | rate B | b | c | p |
|---|---|---|---|---|---|---|---|
| null_d2 | dual_param_c10_abs | dual_wild_c10_abs | 0.050 | 0.042 | 1 | 0 | 1.000 |
| null_d2 | dual_param_c4_rel | ksdagg_param_half | 0.058 | 0.042 | 6 | 4 | 0.754 |
| null_d2 | dual_param_c4_rel_L | ksdagg_param_half | 0.058 | 0.042 | 6 | 4 | 0.754 |
| null_d2 | dual_param_c4_rel_L | dual_param_c4_rel | 0.058 | 0.058 | 0 | 0 | 1.000 |
| null_d2 | dual_param_c4_rel | ksdagg_param_all | 0.058 | 0.033 | 7 | 4 | 0.549 |
| null_d2 | ksdagg_param_all | ksdagg_param_half | 0.033 | 0.042 | 3 | 4 | 1.000 |
| null_d5 | dual_param_c10_abs | dual_wild_c10_abs | 0.042 | 0.667 | 3 | 78 | 0.000 |
| null_d5 | dual_param_c4_rel | ksdagg_param_half | 0.050 | 0.067 | 5 | 7 | 0.774 |
| null_d5 | dual_param_c4_rel_L | ksdagg_param_half | 0.042 | 0.067 | 4 | 7 | 0.549 |
| null_d5 | dual_param_c4_rel_L | dual_param_c4_rel | 0.042 | 0.050 | 2 | 3 | 1.000 |
| null_d5 | dual_param_c4_rel | ksdagg_param_all | 0.050 | 0.050 | 5 | 5 | 1.000 |
| null_d5 | ksdagg_param_all | ksdagg_param_half | 0.050 | 0.067 | 3 | 5 | 0.727 |
| shift_d5 | dual_param_c10_abs | dual_wild_c10_abs | 0.150 | 0.867 | 3 | 89 | 0.000 |
| shift_d5 | dual_param_c4_rel | ksdagg_param_half | 0.958 | 0.983 | 2 | 5 | 0.453 |
| shift_d5 | dual_param_c4_rel_L | ksdagg_param_half | 0.975 | 0.983 | 2 | 3 | 1.000 |
| shift_d5 | dual_param_c4_rel_L | dual_param_c4_rel | 0.975 | 0.958 | 5 | 3 | 0.727 |
| shift_d5 | dual_param_c4_rel | ksdagg_param_all | 0.958 | 1.000 | 0 | 5 | 0.062 |
| shift_d5 | ksdagg_param_all | ksdagg_param_half | 1.000 | 0.983 | 2 | 0 | 0.500 |
| scale_d5 | dual_param_c10_abs | dual_wild_c10_abs | 0.017 | 0.733 | 0 | 86 | 0.000 |
| scale_d5 | dual_param_c4_rel | ksdagg_param_half | 0.508 | 0.783 | 8 | 41 | 0.000 |
| scale_d5 | dual_param_c4_rel_L | ksdagg_param_half | 0.633 | 0.783 | 13 | 31 | 0.010 |
| scale_d5 | dual_param_c4_rel_L | dual_param_c4_rel | 0.633 | 0.508 | 25 | 10 | 0.017 |
| scale_d5 | dual_param_c4_rel | ksdagg_param_all | 0.508 | 1.000 | 0 | 59 | 0.000 |
| scale_d5 | ksdagg_param_all | ksdagg_param_half | 1.000 | 0.783 | 26 | 0 | 0.000 |
| t5_d5 | dual_param_c10_abs | dual_wild_c10_abs | 0.425 | 0.708 | 5 | 39 | 0.000 |
| t5_d5 | dual_param_c4_rel | ksdagg_param_half | 0.458 | 0.275 | 33 | 11 | 0.001 |
| t5_d5 | dual_param_c4_rel_L | ksdagg_param_half | 0.475 | 0.275 | 33 | 9 | 0.000 |
| t5_d5 | dual_param_c4_rel_L | dual_param_c4_rel | 0.475 | 0.458 | 10 | 8 | 0.815 |
| t5_d5 | dual_param_c4_rel | ksdagg_param_all | 0.458 | 0.667 | 11 | 36 | 0.000 |
| t5_d5 | ksdagg_param_all | ksdagg_param_half | 0.667 | 0.275 | 49 | 2 | 0.000 |
