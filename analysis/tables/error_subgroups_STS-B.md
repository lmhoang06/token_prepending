## Subgroup Error Analysis on STS-B (cot, Vanilla L-1 vs TP L-2)

| dataset | feature | subgroup | n_pairs | pct_dataset | spearman_vanilla | spearman_tp | delta_spearman | mean_err_vanilla_rank | mean_err_tp_rank | mean_improvement_rank | pct_pairs_improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS-B | length | long (> 10w) | 438 | 31.762 | 64.065 | 67.873 | 3.807 | 0.172 | 0.156 | 0.016 | 55.023 |
| STS-B | length | medium (7-10w) | 442 | 32.052 | 76.571 | 79.675 | 3.103 | 0.149 | 0.142 | 0.007 | 55.882 |
| STS-B | length | short (<= 7w) | 499 | 36.186 | 80.121 | 83.493 | 3.372 | 0.152 | 0.133 | 0.019 | 58.116 |
| STS-B | lexical_overlap | high (>=0.5) | 474 | 34.373 | 56.737 | 63.506 | 6.769 | 0.163 | 0.148 | 0.015 | 56.118 |
| STS-B | lexical_overlap | low (<0.2) | 149 | 10.805 | 76.287 | 76.167 | -0.120 | 0.100 | 0.099 | 0.001 | 53.691 |
| STS-B | lexical_overlap | mid (0.2-0.5) | 756 | 54.822 | 65.756 | 71.554 | 5.798 | 0.165 | 0.148 | 0.016 | 57.143 |
| STS-B | negation | asymmetric_negation (1 side) | 48 | 3.481 | 55.528 | 69.078 | 13.550 | 0.182 | 0.156 | 0.026 | 64.583 |
| STS-B | negation | both_negation | 48 | 3.481 | 77.408 | 79.165 | 1.758 | 0.156 | 0.152 | 0.004 | 41.667 |
| STS-B | negation | no_negation | 1283 | 93.038 | 74.467 | 78.478 | 4.011 | 0.156 | 0.142 | 0.014 | 56.664 |
| STS-B | length_diff | balanced (<=2w diff) | 987 | 71.574 | 76.961 | 80.544 | 3.583 | 0.153 | 0.139 | 0.014 | 57.042 |
| STS-B | length_diff | large (>6w diff) | 57 | 4.133 | 65.165 | 68.155 | 2.990 | 0.177 | 0.172 | 0.006 | 47.368 |
| STS-B | length_diff | moderate (3-6w diff) | 335 | 24.293 | 67.331 | 72.893 | 5.562 | 0.166 | 0.150 | 0.017 | 56.119 |
| STS-B | gold_similarity | high_gold (top 1/3) | 534 | 38.724 | 46.365 | 46.829 | 0.463 | 0.160 | 0.146 | 0.014 | 55.618 |
| STS-B | gold_similarity | low_gold (bottom 1/3) | 407 | 29.514 | 55.014 | 53.813 | -1.201 | 0.130 | 0.122 | 0.008 | 54.054 |
| STS-B | gold_similarity | mid_gold (middle 1/3) | 438 | 31.762 | 29.507 | 36.710 | 7.202 | 0.179 | 0.159 | 0.020 | 59.589 |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

