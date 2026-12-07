## Subgroup Error Analysis on SemRel-eng (cot, Vanilla L-1 vs TP L-2)

| dataset | feature | subgroup | n_pairs | pct_dataset | spearman_vanilla | spearman_tp | delta_spearman | mean_err_vanilla_rank | mean_err_tp_rank | mean_improvement_rank | pct_pairs_improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SemRel-eng | length | long (> 14w) | 804 | 30.923 | 76.823 | 77.173 | 0.349 | 0.146 | 0.146 | 0.000 | 48.507 |
| SemRel-eng | length | medium (10-14w) | 840 | 32.308 | 77.768 | 78.220 | 0.452 | 0.148 | 0.147 | 0.001 | 49.286 |
| SemRel-eng | length | short (<= 10w) | 956 | 36.769 | 79.984 | 81.857 | 1.873 | 0.148 | 0.140 | 0.008 | 53.243 |
| SemRel-eng | lexical_overlap | high (>=0.5) | 440 | 16.923 | 35.307 | 38.764 | 3.457 | 0.130 | 0.126 | 0.004 | 50.227 |
| SemRel-eng | lexical_overlap | low (<0.2) | 1319 | 50.731 | 50.272 | 47.803 | -2.469 | 0.149 | 0.151 | -0.002 | 48.976 |
| SemRel-eng | lexical_overlap | mid (0.2-0.5) | 841 | 32.346 | 55.796 | 59.591 | 3.795 | 0.154 | 0.143 | 0.011 | 53.032 |
| SemRel-eng | negation | asymmetric_negation (1 side) | 370 | 14.231 | 63.019 | 62.235 | -0.784 | 0.141 | 0.139 | 0.002 | 50.541 |
| SemRel-eng | negation | both_negation | 249 | 9.577 | 78.085 | 82.525 | 4.441 | 0.143 | 0.132 | 0.011 | 54.618 |
| SemRel-eng | negation | no_negation | 1981 | 76.192 | 78.399 | 79.128 | 0.729 | 0.149 | 0.147 | 0.003 | 49.975 |
| SemRel-eng | length_diff | balanced (<=2w diff) | 1439 | 55.346 | 78.459 | 79.866 | 1.407 | 0.145 | 0.141 | 0.003 | 50.382 |
| SemRel-eng | length_diff | large (>6w diff) | 369 | 14.192 | 51.258 | 52.654 | 1.396 | 0.157 | 0.155 | 0.003 | 52.033 |
| SemRel-eng | length_diff | moderate (3-6w diff) | 792 | 30.462 | 75.814 | 77.094 | 1.280 | 0.148 | 0.144 | 0.004 | 50.000 |
| SemRel-eng | gold_similarity | high_gold (top 1/3) | 506 | 19.462 | 24.367 | 29.243 | 4.876 | 0.126 | 0.119 | 0.007 | 51.976 |
| SemRel-eng | gold_similarity | low_gold (bottom 1/3) | 778 | 29.923 | 22.951 | 19.745 | -3.206 | 0.141 | 0.140 | 0.001 | 49.100 |
| SemRel-eng | gold_similarity | mid_gold (middle 1/3) | 1316 | 50.615 | 58.275 | 60.839 | 2.564 | 0.160 | 0.156 | 0.004 | 50.760 |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

