## Subgroup Error Analysis on SICK-R (cot, Vanilla L-1 vs TP L-2)

| dataset | feature | subgroup | n_pairs | pct_dataset | spearman_vanilla | spearman_tp | delta_spearman | mean_err_vanilla_rank | mean_err_tp_rank | mean_improvement_rank | pct_pairs_improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SICK-R | length | long (> 10w) | 1623 | 32.941 | 72.109 | 73.210 | 1.100 | 0.161 | 0.156 | 0.005 | 52.619 |
| SICK-R | length | medium (8-10w) | 1563 | 31.723 | 73.009 | 74.938 | 1.928 | 0.160 | 0.154 | 0.006 | 53.935 |
| SICK-R | length | short (<= 8w) | 1741 | 35.336 | 73.706 | 75.773 | 2.067 | 0.163 | 0.158 | 0.005 | 52.039 |
| SICK-R | lexical_overlap | high (>=0.5) | 2459 | 49.909 | 59.207 | 61.105 | 1.898 | 0.173 | 0.170 | 0.003 | 51.403 |
| SICK-R | lexical_overlap | low (<0.2) | 615 | 12.482 | 69.531 | 73.433 | 3.902 | 0.110 | 0.105 | 0.005 | 54.634 |
| SICK-R | lexical_overlap | mid (0.2-0.5) | 1853 | 37.609 | 61.415 | 64.404 | 2.988 | 0.163 | 0.154 | 0.008 | 54.128 |
| SICK-R | negation | asymmetric_negation (1 side) | 1004 | 20.378 | 45.928 | 44.875 | -1.053 | 0.181 | 0.178 | 0.003 | 51.892 |
| SICK-R | negation | both_negation | 1 | 0.020 | NaN | NaN | NaN | 0.114 | 0.114 | 0.000 | 100.000 |
| SICK-R | negation | no_negation | 3922 | 79.602 | 74.412 | 76.430 | 2.018 | 0.157 | 0.151 | 0.006 | 53.060 |
| SICK-R | length_diff | balanced (<=2w diff) | 3597 | 73.006 | 70.900 | 72.757 | 1.857 | 0.166 | 0.160 | 0.006 | 52.877 |
| SICK-R | length_diff | large (>6w diff) | 277 | 5.622 | 67.658 | 67.624 | -0.034 | 0.140 | 0.137 | 0.003 | 51.625 |
| SICK-R | length_diff | moderate (3-6w diff) | 1053 | 21.372 | 69.910 | 71.535 | 1.625 | 0.153 | 0.148 | 0.005 | 52.991 |
| SICK-R | gold_similarity | high_gold (top 1/3) | 2439 | 49.503 | 56.411 | 58.716 | 2.306 | 0.163 | 0.158 | 0.005 | 50.718 |
| SICK-R | gold_similarity | low_gold (bottom 1/3) | 606 | 12.300 | 62.061 | 65.644 | 3.583 | 0.083 | 0.073 | 0.010 | 56.271 |
| SICK-R | gold_similarity | mid_gold (middle 1/3) | 1882 | 38.198 | 28.878 | 29.927 | 1.050 | 0.185 | 0.180 | 0.005 | 54.463 |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

