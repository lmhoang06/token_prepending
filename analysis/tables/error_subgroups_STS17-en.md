## Subgroup Error Analysis on STS17-en (cot, Vanilla L-1 vs TP L-2)

| dataset | feature | subgroup | n_pairs | pct_dataset | spearman_vanilla | spearman_tp | delta_spearman | mean_err_vanilla_rank | mean_err_tp_rank | mean_improvement_rank | pct_pairs_improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS17-en | length | long (> 10w) | 73 | 29.200 | 74.885 | 76.792 | 1.907 | 0.137 | 0.137 | 0.000 | 49.315 |
| STS17-en | length | medium (7-10w) | 89 | 35.600 | 80.213 | 83.200 | 2.987 | 0.139 | 0.135 | 0.004 | 48.315 |
| STS17-en | length | short (<= 7w) | 88 | 35.200 | 76.136 | 82.714 | 6.578 | 0.139 | 0.125 | 0.014 | 54.545 |
| STS17-en | lexical_overlap | high (>=0.5) | 89 | 35.600 | 61.050 | 69.940 | 8.889 | 0.139 | 0.122 | 0.016 | 49.438 |
| STS17-en | lexical_overlap | low (<0.2) | 44 | 17.600 | 49.091 | 49.462 | 0.370 | 0.101 | 0.109 | -0.009 | 47.727 |
| STS17-en | lexical_overlap | mid (0.2-0.5) | 117 | 46.800 | 62.162 | 65.777 | 3.616 | 0.153 | 0.148 | 0.005 | 52.991 |
| STS17-en | negation | asymmetric_negation (1 side) | 7 | 2.800 | 52.254 | 66.669 | 14.415 | 0.175 | 0.136 | 0.039 | 57.143 |
| STS17-en | negation | both_negation | 1 | 0.400 | NaN | NaN | NaN | 0.255 | 0.347 | -0.092 | 0.000 |
| STS17-en | negation | no_negation | 242 | 96.800 | 80.759 | 83.076 | 2.317 | 0.137 | 0.131 | 0.006 | 50.826 |
| STS17-en | length_diff | balanced (<=2w diff) | 168 | 67.200 | 79.940 | 83.433 | 3.493 | 0.136 | 0.126 | 0.009 | 50.595 |
| STS17-en | length_diff | large (>6w diff) | 14 | 5.600 | 87.858 | 89.196 | 1.338 | 0.097 | 0.083 | 0.013 | 78.571 |
| STS17-en | length_diff | moderate (3-6w diff) | 68 | 27.200 | 70.647 | 72.003 | 1.356 | 0.154 | 0.156 | -0.002 | 45.588 |
| STS17-en | gold_similarity | high_gold (top 1/3) | 64 | 25.600 | 50.454 | 59.458 | 9.004 | 0.113 | 0.099 | 0.014 | 45.312 |
| STS17-en | gold_similarity | low_gold (bottom 1/3) | 99 | 39.600 | 44.668 | 44.751 | 0.082 | 0.143 | 0.137 | 0.006 | 51.515 |
| STS17-en | gold_similarity | mid_gold (middle 1/3) | 87 | 34.800 | 43.071 | 42.655 | -0.416 | 0.153 | 0.151 | 0.002 | 54.023 |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

