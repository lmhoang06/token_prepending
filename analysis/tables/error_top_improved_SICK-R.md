## Top-15 Pairs Most Improved by TP on SICK-R (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 547 | 3.7000 | 0.8960 | 0.9116 | 0.3678 | 0.0168 | 0.3510 | 16.0000 | 0.4500 | False | False | A girl is wearing a pink shirt with white writing on it and is lying in the grass | The young girl with a pink shirt isn 't peacefully lying on the grass |
| 1214 | 2.4000 | 0.9384 | 0.8282 | 0.3152 | 0.0344 | 0.2808 | 4.5000 | 0.5000 | False | False | A man is running | A man is standing still |
| 1170 | 4.3000 | 0.9191 | 0.9166 | 0.4605 | 0.2133 | 0.2473 | 9.0000 | 0.2143 | False | False | The oriental lady is cutting a carrot into thin pieces | A carrot is being sliced by a woman |
| 1879 | 3.7000 | 0.9160 | 0.9124 | 0.2582 | 0.0128 | 0.2454 | 12.0000 | 0.6429 | True | False | The woman is not picking up and holding a baby kangaroo | A woman is picking up and holding a baby kangaroo in her arms |
| 3083 | 3.4000 | 0.8689 | 0.8686 | 0.3195 | 0.0769 | 0.2426 | 17.0000 | 0.4500 | True | False | A white dog is wearing a Christmas reindeer headband and is playing with a brown dog in the grass | The white dog is not wearing reindeer ears and isn 't near a brown dog |
| 4475 | 4.9000 | 0.9375 | 0.9405 | 0.5181 | 0.2903 | 0.2278 | 13.0000 | 0.6000 | False | False | A veteran is showing different things from a war to some people | Different things from a war are being shown to some people by a veteran |
| 1742 | 2.1000 | 0.9357 | 0.8417 | 0.3207 | 0.1054 | 0.2154 | 4.0000 | 0.3333 | False | False | A man is thinking | A person is sitting |
| 2411 | 4.4000 | 0.9220 | 0.9149 | 0.4742 | 0.2609 | 0.2134 | 5.5000 | 0.8333 | True | False | A baby is not crawling happily | A baby is crawling happily |
| 389 | 4.4000 | 0.9099 | 0.8985 | 0.5540 | 0.3435 | 0.2105 | 10.5000 | 0.7500 | False | False | The presentation isn 't being watched by a classroom of students | The presentation is being watched by a classroom of students |
| 650 | 2.7000 | 0.9394 | 0.8534 | 0.2786 | 0.0722 | 0.2065 | 4.0000 | 0.6000 | False | False | A man is sitting | A man is dancing |
| 225 | 3.6000 | 0.9157 | 0.9035 | 0.2176 | 0.0128 | 0.2048 | 9.5000 | 0.5000 | True | False | Two men are not holding fishing poles | Two men are standing near the water and are holding fishing poles |
| 1222 | 4.2000 | 0.9395 | 0.9390 | 0.2604 | 0.0580 | 0.2024 | 10.0000 | 0.4615 | False | False | The man is playing the piano with his nose | The keyboard is being played with his nose by a man |
| 2116 | 3.4000 | 0.9599 | 0.8970 | 0.2461 | 0.0448 | 0.2014 | 4.5000 | 0.5000 | False | False | A plane is landing | A plane is taking off |
| 3681 | 4.0000 | 0.9285 | 0.9226 | 0.2830 | 0.0820 | 0.2010 | 22.5000 | 0.9444 | True | False | The woman is wearing a red jacket and holding a glass in front of the man in a white t-shirt | The woman is not wearing a red jacket and is not holding a glass in front of the man in a white t-shirt |
| 716 | 3.1000 | 0.9469 | 0.8702 | 0.2381 | 0.0394 | 0.1987 | 4.0000 | 0.6000 | False | False | A man is crying | A man is screaming |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

