## Paired Bootstrap Significance Tests (B=10000, prompt=cot, seed=3407)

| dataset | prompt | comparison | n_pairs | n_boot | spearman_a | spearman_b | delta | ci_low | ci_high | ci_width | p_value_boot | mean_rank_err_imp | p_value_perm_err | significant_95 | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS12 | cot | TP(-1) vs Vanilla(-1) | 3108 | 10000 | 62.775 | 66.032 | 3.257 | 2.627 | 3.896 | 1.269 | 0.000 | 0.010 | 0.000 | True |  |
| STS12 | cot | TP(-2) vs Vanilla(-2) | 3108 | 10000 | 61.663 | 65.065 | 3.402 | 2.874 | 3.949 | 1.075 | 0.000 | 0.011 | 0.000 | True |  |
| STS12 | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 3108 | 10000 | 62.775 | 61.663 | -1.112 | -1.921 | -0.302 | 1.619 | 0.008 | -0.004 | 0.007 | True |  |
| STS12 | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 3108 | 10000 | 62.775 | 65.065 | 2.290 | 1.364 | 3.217 | 1.853 | 0.000 | 0.007 | 0.000 | True |  |
| STS13 | cot | TP(-1) vs Vanilla(-1) | 1500 | 10000 | 78.779 | 80.282 | 1.503 | 1.005 | 2.023 | 1.018 | 0.000 | 0.005 | 0.000 | True |  |
| STS13 | cot | TP(-2) vs Vanilla(-2) | 1500 | 10000 | 78.239 | 79.551 | 1.312 | 0.936 | 1.706 | 0.769 | 0.000 | 0.004 | 0.000 | True |  |
| STS13 | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 1500 | 10000 | 78.779 | 78.239 | -0.540 | -1.247 | 0.170 | 1.418 | 0.132 | -0.001 | 0.439 | False |  |
| STS13 | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 1500 | 10000 | 78.779 | 79.551 | 0.772 | 0.028 | 1.524 | 1.496 | 0.041 | 0.003 | 0.058 | True |  |
| STS14 | cot | TP(-1) vs Vanilla(-1) | 3750 | 10000 | 68.765 | 69.460 | 0.695 | 0.182 | 1.194 | 1.012 | 0.009 | 0.003 | 0.001 | True |  |
| STS14 | cot | TP(-2) vs Vanilla(-2) | 3750 | 10000 | 70.131 | 71.657 | 1.527 | 1.141 | 1.907 | 0.765 | 0.000 | 0.005 | 0.000 | True |  |
| STS14 | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 3750 | 10000 | 68.765 | 70.131 | 1.366 | 0.747 | 1.986 | 1.239 | 0.000 | 0.004 | 0.000 | True |  |
| STS14 | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 3750 | 10000 | 68.765 | 71.657 | 2.893 | 2.201 | 3.570 | 1.369 | 0.000 | 0.009 | 0.000 | True |  |
| STS15 | cot | TP(-1) vs Vanilla(-1) | 3000 | 10000 | 76.834 | 78.541 | 1.707 | 1.314 | 2.107 | 0.793 | 0.000 | 0.006 | 0.000 | True |  |
| STS15 | cot | TP(-2) vs Vanilla(-2) | 3000 | 10000 | 74.437 | 77.999 | 3.563 | 3.145 | 3.998 | 0.853 | 0.000 | 0.013 | 0.000 | True |  |
| STS15 | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 3000 | 10000 | 76.834 | 74.437 | -2.397 | -3.144 | -1.647 | 1.497 | 0.000 | -0.007 | 0.000 | True |  |
| STS15 | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 3000 | 10000 | 76.834 | 77.999 | 1.165 | 0.484 | 1.866 | 1.382 | 0.001 | 0.006 | 0.000 | True |  |
| STS16 | cot | TP(-1) vs Vanilla(-1) | 1186 | 10000 | 77.477 | 79.549 | 2.072 | 1.448 | 2.702 | 1.254 | 0.000 | 0.007 | 0.000 | True |  |
| STS16 | cot | TP(-2) vs Vanilla(-2) | 1186 | 10000 | 76.609 | 79.151 | 2.542 | 1.913 | 3.175 | 1.262 | 0.000 | 0.010 | 0.000 | True |  |
| STS16 | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 1186 | 10000 | 77.477 | 76.609 | -0.868 | -1.837 | 0.092 | 1.928 | 0.075 | -0.004 | 0.045 | False |  |
| STS16 | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 1186 | 10000 | 77.477 | 79.151 | 1.675 | 0.691 | 2.622 | 1.930 | 0.001 | 0.006 | 0.001 | True |  |
| STS-B | cot | TP(-1) vs Vanilla(-1) | 1379 | 10000 | 74.352 | 76.290 | 1.938 | 1.152 | 2.723 | 1.571 | 0.000 | 0.008 | 0.000 | True |  |
| STS-B | cot | TP(-2) vs Vanilla(-2) | 1379 | 10000 | 76.212 | 78.484 | 2.272 | 1.662 | 2.936 | 1.274 | 0.000 | 0.008 | 0.000 | True |  |
| STS-B | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 1379 | 10000 | 74.352 | 76.212 | 1.860 | 0.881 | 2.887 | 2.006 | 0.001 | 0.006 | 0.001 | True |  |
| STS-B | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 1379 | 10000 | 74.352 | 78.484 | 4.132 | 3.052 | 5.232 | 2.180 | 0.000 | 0.014 | 0.000 | True |  |
| SICK-R | cot | TP(-1) vs Vanilla(-1) | 4927 | 10000 | 72.527 | 72.902 | 0.375 | 0.042 | 0.708 | 0.666 | 0.029 | 0.001 | 0.031 | True |  |
| SICK-R | cot | TP(-2) vs Vanilla(-2) | 4927 | 10000 | 73.306 | 74.105 | 0.799 | 0.508 | 1.092 | 0.584 | 0.000 | 0.003 | 0.000 | True |  |
| SICK-R | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 4927 | 10000 | 72.527 | 73.306 | 0.779 | 0.438 | 1.120 | 0.682 | 0.000 | 0.002 | 0.000 | True |  |
| SICK-R | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 4927 | 10000 | 72.527 | 74.105 | 1.578 | 1.132 | 2.015 | 0.883 | 0.000 | 0.005 | 0.000 | True |  |
| STS22-en | cot | TP(-1) vs Vanilla(-1) | 197 | 10000 | 46.195 | 49.529 | 3.334 | -4.131 | 10.912 | 15.043 | 0.390 | 0.008 | 0.408 | False | Small sample (n=197): wide CI expected |
| STS22-en | cot | TP(-2) vs Vanilla(-2) | 197 | 10000 | 52.946 | 56.373 | 3.427 | -3.345 | 10.475 | 13.819 | 0.327 | 0.007 | 0.411 | False | Small sample (n=197): wide CI expected |
| STS22-en | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 197 | 10000 | 46.195 | 52.946 | 6.751 | 1.994 | 11.733 | 9.739 | 0.004 | 0.017 | 0.011 | True | Small sample (n=197): wide CI expected |
| STS22-en | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 197 | 10000 | 46.195 | 56.373 | 10.178 | 2.573 | 18.089 | 15.516 | 0.010 | 0.025 | 0.010 | True | Small sample (n=197): wide CI expected |
| SemRel-eng | cot | TP(-1) vs Vanilla(-1) | 2600 | 10000 | 78.662 | 78.767 | 0.105 | -0.330 | 0.536 | 0.866 | 0.620 | 0.001 | 0.460 | False |  |
| SemRel-eng | cot | TP(-2) vs Vanilla(-2) | 2600 | 10000 | 79.259 | 79.694 | 0.435 | 0.070 | 0.819 | 0.749 | 0.021 | 0.002 | 0.059 | True |  |
| SemRel-eng | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 2600 | 10000 | 78.662 | 79.259 | 0.597 | -0.178 | 1.362 | 1.540 | 0.135 | 0.002 | 0.204 | False |  |
| SemRel-eng | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 2600 | 10000 | 78.662 | 79.694 | 1.032 | 0.212 | 1.846 | 1.633 | 0.014 | 0.003 | 0.029 | True |  |
| STS17-en | cot | TP(-1) vs Vanilla(-1) | 250 | 10000 | 80.522 | 81.012 | 0.489 | -0.827 | 1.939 | 2.766 | 0.480 | 0.001 | 0.709 | False |  |
| STS17-en | cot | TP(-2) vs Vanilla(-2) | 250 | 10000 | 82.481 | 83.030 | 0.549 | -0.706 | 1.947 | 2.653 | 0.416 | 0.002 | 0.472 | False |  |
| STS17-en | cot | Vanilla(-2) vs Vanilla(-1) [EE only] | 250 | 10000 | 80.522 | 82.481 | 1.959 | -0.487 | 4.762 | 5.248 | 0.122 | 0.005 | 0.244 | False |  |
| STS17-en | cot | TP(-2) vs Vanilla(-1) [TP + EE] | 250 | 10000 | 80.522 | 83.030 | 2.508 | -0.074 | 5.449 | 5.523 | 0.059 | 0.006 | 0.157 | False |  |

> Pipeline is training-free and deterministic given fixed seed=3407 for CPU-generated <PST> init. Uncertainty reflects finite-sample pair variability via paired bootstrap resampling. STS22-en has only n=197 pairs, yielding wider CIs than STS-B (n=1,379), SemRel-eng (n=2,600), or SICK-R (n=4,927).

