## Subgroup Error Analysis on STS22-en (cot, Vanilla L-1 vs TP L-2)

| dataset | feature | subgroup | n_pairs | pct_dataset | spearman_vanilla | spearman_tp | delta_spearman | mean_err_vanilla_rank | mean_err_tp_rank | mean_improvement_rank | pct_pairs_improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS22-en | length | long (> 503w) | 66 | 33.503 | 48.265 | 48.997 | 0.732 | 0.204 | 0.200 | 0.003 | 51.515 |
| STS22-en | length | medium (291-503w) | 65 | 32.995 | 37.206 | 54.168 | 16.962 | 0.248 | 0.210 | 0.038 | 55.385 |
| STS22-en | length | short (<= 291w) | 66 | 33.503 | 53.977 | 60.865 | 6.888 | 0.229 | 0.196 | 0.033 | 62.121 |
| STS22-en | lexical_overlap | high (>=0.5) | 14 | 7.107 | -27.582 | -3.678 | 23.905 | 0.252 | 0.188 | 0.064 | 50.000 |
| STS22-en | lexical_overlap | low (<0.2) | 101 | 51.269 | 21.465 | 24.486 | 3.021 | 0.231 | 0.217 | 0.013 | 55.446 |
| STS22-en | lexical_overlap | mid (0.2-0.5) | 82 | 41.624 | 29.519 | 50.097 | 20.577 | 0.218 | 0.186 | 0.032 | 58.537 |
| STS22-en | negation | asymmetric_negation (1 side) | 48 | 24.365 | 26.388 | 40.837 | 14.449 | 0.274 | 0.239 | 0.035 | 62.500 |
| STS22-en | negation | both_negation | 127 | 64.467 | 50.288 | 59.813 | 9.525 | 0.212 | 0.191 | 0.021 | 51.969 |
| STS22-en | negation | no_negation | 22 | 11.168 | 80.723 | 83.138 | 2.415 | 0.211 | 0.188 | 0.023 | 68.182 |
| STS22-en | length_diff | balanced (<=2w diff) | 2 | 1.015 | NaN | NaN | NaN | 0.064 | 0.120 | -0.056 | 0.000 |
| STS22-en | length_diff | large (>6w diff) | 190 | 96.447 | 46.461 | 57.084 | 10.623 | 0.227 | 0.199 | 0.028 | 56.316 |
| STS22-en | length_diff | moderate (3-6w diff) | 5 | 2.538 | -41.039 | -56.429 | -15.390 | 0.274 | 0.337 | -0.062 | 80.000 |
| STS22-en | gold_similarity | high_gold (top 1/3) | 103 | 52.284 | -4.358 | 11.508 | 15.865 | 0.249 | 0.214 | 0.036 | 56.311 |
| STS22-en | gold_similarity | low_gold (bottom 1/3) | 58 | 29.442 | -3.891 | 8.062 | 11.953 | 0.201 | 0.179 | 0.023 | 56.897 |
| STS22-en | gold_similarity | mid_gold (middle 1/3) | 36 | 18.274 | -6.464 | -11.383 | -4.919 | 0.203 | 0.206 | -0.003 | 55.556 |
| STS22-en | truncation | both_truncated | 56 | 28.426 | 41.039 | 57.692 | 16.653 | 0.217 | 0.192 | 0.026 | 51.786 |
| STS22-en | truncation | one_truncated | 59 | 29.949 | 42.121 | 42.975 | 0.855 | 0.224 | 0.215 | 0.009 | 49.153 |
| STS22-en | truncation | untruncated | 82 | 41.624 | 58.297 | 66.974 | 8.677 | 0.235 | 0.200 | 0.035 | 64.634 |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

