## Top-15 Pairs Most Degraded by TP on SICK-R (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 681 | 3.0000 | 0.9263 | 0.9411 | 0.1021 | 0.4243 | -0.3222 | 9.5000 | 0.7000 | False | False | The lady isn 't measuring the ankle of another woman | The lady is measuring the ankle of another woman |
| 2614 | 3.0000 | 0.9399 | 0.9523 | 0.2138 | 0.4785 | -0.2647 | 12.0000 | 0.8333 | True | False | The man is adding seasoning to the water in a bowl | The man is not adding seasoning to the / some water in a bowl |
| 2405 | 4.6000 | 0.9555 | 0.8750 | 0.2596 | 0.5207 | -0.2611 | 5.0000 | 0.2500 | False | False | A man is doing pull-ups | The man is exercising |
| 2689 | 4.0000 | 0.9302 | 0.8133 | 0.2698 | 0.5215 | -0.2517 | 6.0000 | 0.7143 | False | False | A man is drawing some figures | A man is erasing some figures |
| 2017 | 3.0000 | 0.9244 | 0.9253 | 0.0859 | 0.3350 | -0.2491 | 6.5000 | 0.8333 | False | False | A horse is riding over a man | A man is riding a horse |
| 747 | 3.7000 | 0.9433 | 0.8523 | 0.0394 | 0.2826 | -0.2432 | 4.0000 | 0.6000 | False | False | A man is resting | A man is exercising |
| 2539 | 4.3150 | 0.9343 | 0.8319 | 0.3522 | 0.5883 | -0.2361 | 4.5000 | 0.5000 | True | False | There is no baby talking | A baby is talking |
| 3038 | 3.5000 | 0.9412 | 0.9480 | 0.0361 | 0.2684 | -0.2322 | 7.5000 | 0.3000 | False | False | A policeman is sitting on a motorcycle | A motorcyclist is sitting by a police man |
| 2015 | 2.9000 | 0.9190 | 0.9134 | 0.0660 | 0.2980 | -0.2320 | 6.5000 | 0.7143 | False | False | The man is riding a horse | A horse is riding over a man |
| 2399 | 4.4000 | 0.9625 | 0.9005 | 0.1244 | 0.3337 | -0.2093 | 5.5000 | 0.5714 | False | False | A man is doing pull-ups | A man is doing exercises |
| 714 | 3.3000 | 0.9311 | 0.8027 | 0.0379 | 0.2445 | -0.2067 | 4.0000 | 0.6000 | False | False | A man is crying | A man is scared |
| 2901 | 3.6850 | 0.9425 | 0.8618 | 0.0259 | 0.2273 | -0.2014 | 7.0000 | 0.4444 | False | False | A dog is chasing a ball through dirt | The dog is catching a ball |
| 1422 | 4.1000 | 0.9416 | 0.8612 | 0.2102 | 0.4069 | -0.1967 | 9.0000 | 0.4545 | False | False | A girl , who is little , is playing a grand piano on stage | A girl is playing the piano |
| 684 | 2.9000 | 0.9024 | 0.8986 | 0.0331 | 0.2227 | -0.1896 | 8.5000 | 0.2727 | False | False | The woman is measuring the other woman | The lady isn 't measuring the ankle of another woman |
| 736 | 3.3000 | 0.9256 | 0.8237 | 0.0082 | 0.1958 | -0.1876 | 4.0000 | 0.6000 | False | False | A man is talking | A man is laughing |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

