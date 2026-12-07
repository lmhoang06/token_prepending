## Top-15 Pairs Most Degraded by TP on STS17-en (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | 2.8000 | 0.9192 | 0.8121 | 0.1606 | 0.4177 | -0.2570 | 5.0000 | 0.6667 | False | False | A man is performing labor. | A man is performing today. |
| 61 | 0.2000 | 0.8754 | 0.8450 | 0.1205 | 0.3373 | -0.2169 | 10.0000 | 0.3333 | False | False | A pole is behind a person that is playing peekaboo with a child. | There is a child with a ball |
| 24 | 0.2000 | 0.8680 | 0.8268 | 0.0843 | 0.2289 | -0.1446 | 8.0000 | 0.3636 | False | False | The woman is kneeling next to a cat. | A girl is standing next to a man. |
| 16 | 2.2000 | 0.9284 | 0.9144 | 0.0422 | 0.1787 | -0.1365 | 6.5000 | 0.2000 | False | False | a woman watches a rap group live | An audience watches a girl dance. |
| 173 | 0.4000 | 0.8577 | 0.8193 | 0.0141 | 0.1466 | -0.1325 | 6.5000 | 0.0833 | False | False | Friends walk into a building | a man walks along walkway to the store |
| 117 | 2.0000 | 0.9282 | 0.9098 | 0.0884 | 0.2129 | -0.1245 | 7.0000 | 0.2727 | False | False | four people walk toward a tower | Two men walk toward a dome-shaped building. |
| 66 | 1.0000 | 0.9037 | 0.8679 | 0.1225 | 0.2390 | -0.1165 | 10.5000 | 0.1176 | False | False | A woman looks at a duck as she walks behind it. | A woman is going on a walk with her dog. |
| 47 | 2.6000 | 0.9425 | 0.9312 | 0.0462 | 0.1627 | -0.1165 | 10.5000 | 0.5000 | False | False | the tan dog is playing with the red dog out in the snow | A yellow dog is playing in the snow. |
| 72 | 2.0000 | 0.9155 | 0.8909 | 0.0120 | 0.1245 | -0.1124 | 15.0000 | 0.2273 | False | False | A small blond boy slides head first down a blue playground slide toward another blond youth. | A young boy with his hair standing up, is sliding down a blue slide |
| 156 | 0.6000 | 0.8892 | 0.8403 | 0.1024 | 0.2108 | -0.1084 | 9.0000 | 0.3636 | False | False | A man is throwing a penny into a fountain. | A little boy is throwing a man in water. |
| 34 | 3.8000 | 0.9625 | 0.9159 | 0.0321 | 0.1325 | -0.1004 | 5.5000 | 0.5000 | False | False | A human riding a skateboard. | A child is riding a skateboard. |
| 228 | 2.2000 | 0.8982 | 0.8062 | 0.1988 | 0.2992 | -0.1004 | 9.0000 | 0.6364 | False | False | A group of people are nervous about crossing the water. | A group of people are on the water. |
| 52 | 1.8000 | 0.9031 | 0.8164 | 0.0743 | 0.1707 | -0.0964 | 9.5000 | 0.0556 | False | False | Girls are holding hands in blue clothes | The young people are wearing jeans with their red and green shirts. |
| 150 | 4.0000 | 0.9709 | 0.9317 | 0.0100 | 0.1024 | -0.0924 | 9.0000 | 0.7778 | False | False | A group of people living in the desert | A group of people in the middle of the desert. |
| 217 | 4.6000 | 0.9467 | 0.8939 | 0.2550 | 0.3474 | -0.0924 | 7.5000 | 0.6667 | True | False | The man without a shirt is jumping. | The man jumping is not wearing a shirt. |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

