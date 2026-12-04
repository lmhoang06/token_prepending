## Top-15 Pairs Most Improved by TP on STS17-en (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 75 | 4.0000 | 0.8992 | 0.9259 | 0.5482 | 0.1305 | 0.4177 | 4.0000 | 0.6000 | False | False | man on steps | A man sits on steps. |
| 154 | 5.0000 | 0.9346 | 0.9524 | 0.4076 | 0.1426 | 0.2651 | 6.0000 | 0.7143 | False | False | people getting their dirty clothes cleaned | People are getting their clothes cleaned. |
| 221 | 3.8000 | 0.8876 | 0.8746 | 0.5743 | 0.3173 | 0.2570 | 8.0000 | 0.5000 | False | False | A soccer player is kicking the ball. | The soccer player gave the ball a high kick. |
| 226 | 5.0000 | 0.9542 | 0.9804 | 0.2590 | 0.0261 | 0.2329 | 5.5000 | 0.8333 | False | False | the people are running a marathon | People are running a marathon |
| 229 | 1.2000 | 0.9265 | 0.8354 | 0.2610 | 0.0723 | 0.1888 | 8.5000 | 0.6667 | False | False | A group of kids are having a jumping contest. | A group of kids are having a sleepover. |
| 62 | 1.0000 | 0.9184 | 0.8268 | 0.2349 | 0.0622 | 0.1727 | 7.0000 | 0.4444 | False | False | A woman is about to paint. | A boy is about to take a picture. |
| 108 | 0.2000 | 0.9143 | 0.8185 | 0.3695 | 0.2008 | 0.1687 | 8.0000 | 0.1818 | False | False | A person is scaling a rock wall. | A person and a horse are above a fence. |
| 227 | 3.0000 | 0.8765 | 0.8373 | 0.5020 | 0.3414 | 0.1606 | 9.5000 | 0.2143 | False | False | A motorcross driver going by during a race | A race car driver performs in the race of his life. |
| 205 | 3.0000 | 0.9736 | 0.9322 | 0.1888 | 0.0683 | 0.1205 | 5.0000 | 0.6000 | False | False | A man holding a cat. | A man holding a dog. |
| 203 | 2.8000 | 0.9685 | 0.9242 | 0.2008 | 0.0843 | 0.1165 | 8.0000 | 0.6000 | False | False | A helicopter is getting ready to take off. | The plane is getting ready to take off. |
| 183 | 3.0000 | 0.9189 | 0.8930 | 0.2209 | 0.1044 | 0.1165 | 9.5000 | 0.6364 | True | False | A girl in water without goggles or a swimming cap. | A girl in water, with goggles and swimming cap. |
| 237 | 2.6000 | 0.9559 | 0.9030 | 0.1426 | 0.0301 | 0.1124 | 8.5000 | 0.3077 | False | False | A pair of men walk along the beach. | Two men standing in the surf on a beach. |
| 131 | 0.8000 | 0.9239 | 0.8445 | 0.3112 | 0.1988 | 0.1124 | 14.0000 | 0.2174 | True | False | A woman doesn't have her arms up because she's paralyzed from the neck down | A woman is sitting on the steps because she tripped and hurt her ankle. |
| 215 | 4.4000 | 0.9605 | 0.9570 | 0.1506 | 0.0422 | 0.1084 | 6.0000 | 0.7143 | False | False | The two men are wearing jeans. | The two men are wearing pants. |
| 50 | 3.0000 | 0.9739 | 0.9353 | 0.1968 | 0.0964 | 0.1004 | 4.5000 | 0.5000 | False | False | There are four people outside. | Five people are outside. |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

