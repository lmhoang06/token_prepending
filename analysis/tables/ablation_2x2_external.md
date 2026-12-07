## 2x2 Ablation Decomposition on External Datasets (Qwen/Qwen2-7B, Pretended CoT, from results/external_evaluation/external_full.csv)

| dataset | prompt | n_pairs | vanilla_last | vanilla_ee | tp_last | tp_ee | delta_tp_only | delta_ee_only | delta_total | interaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| STS22-en | cot | 197 | 44.27 | 46.56 | 38.14 | 40.82 | -6.13 | 2.29 | -3.45 | 0.40 |
| SemRel-eng | cot | 2600 | 78.66 | 79.26 | 78.77 | 79.69 | 0.10 | 0.60 | 1.03 | 0.33 |
| STS17-en | cot | 250 | 80.51 | 82.47 | 81.00 | 83.02 | 0.49 | 1.96 | 2.51 | 0.06 |
| External Macro Avg. | cot | 3047 | 67.82 | 69.43 | 65.97 | 67.85 | -1.85 | 1.61 | 0.03 | 0.26 |

> delta_tp_only = TP(-1) - Vanilla(-1); delta_ee_only = Vanilla(-2) - Vanilla(-1); delta_total = TP(-2) - Vanilla(-1); interaction = delta_total - (delta_tp_only + delta_ee_only). Reused directly from Member C's verified Kaggle 2xT4 run.

