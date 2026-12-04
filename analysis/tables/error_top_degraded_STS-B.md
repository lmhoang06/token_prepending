## Top-15 Pairs Most Degraded by TP on STS-B (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1088 | 2.0000 | 0.9233 | 0.9563 | 0.0181 | 0.4093 | -0.3911 | 10.0000 | 0.2500 | True | False | mgm , nbc and liberty executives were not immediately available for comment . | a microsoft spokesman was not immediately available to comment . |
| 1005 | 2.5000 | 0.9375 | 0.9539 | 0.0189 | 0.2961 | -0.2772 | 18.0000 | 0.2500 | False | False | a 25 percent increase would raise undergraduate tuition to about $ 5,247 annually , including miscellaneous , campus-based fees . | the 25 percent hike takes annual uc undergraduate tuition to $ 4,794 and graduate fees to $ 5,019 . |
| 1283 | 3.6000 | 0.9459 | 0.8665 | 0.1626 | 0.3824 | -0.2199 | 6.0000 | 0.5000 | False | False | southwest jet hit nose first | southwest jet 's nose gear landed first |
| 240 | 3.2000 | 0.9441 | 0.8648 | 0.0806 | 0.2939 | -0.2134 | 5.0000 | 0.2500 | False | False | the man is exercising . | a man is doing pull-ups . |
| 1359 | 2.0000 | 0.9404 | 0.9461 | 0.1284 | 0.3266 | -0.1981 | 8.5000 | 0.3077 | False | False | redford touts alberta economy ahead of vote on leadership | redford addresses pc convention ahead of leadership review |
| 475 | 2.8000 | 0.9314 | 0.8418 | 0.0718 | 0.2656 | -0.1938 | 9.5000 | 0.5455 | False | False | a little girl is riding a toy tricycle on springs . | a little girl is playing on a toy outdoors . |
| 926 | 2.8000 | 0.9503 | 0.9544 | 0.0624 | 0.2460 | -0.1836 | 14.5000 | 0.4737 | False | False | yesterday , shares closed up 29 cents , or 0.54 percent , at $ 54.32 . | amazon 's shares yesterday closed at $ 54.32 on the nasdaq stock market , up 29 cents . |
| 506 | 2.8000 | 0.9102 | 0.7931 | 0.1974 | 0.3810 | -0.1836 | 5.0000 | 0.6667 | False | False | a man is performing labor . | a man is performing today . |
| 1369 | 0.0000 | 0.9399 | 0.9436 | 0.4380 | 0.6172 | -0.1792 | 9.5000 | 0.2667 | False | False | funeral of ian paisley to take place in belfast | funeral of mh17 victim liam sweeney takes place in newcastle |
| 979 | 3.4000 | 0.9587 | 0.9648 | 0.0196 | 0.1938 | -0.1742 | 21.5000 | 0.6250 | False | False | but the country is scrambling to prevent it spreading to the vast countryside where most of its 1.3 billion people live . | china is scrambling to stop the disease from spreading to the countryside , where most of its 1.3 billion people live . |
| 994 | 1.8000 | 0.9370 | 0.9398 | 0.1520 | 0.3211 | -0.1691 | 19.0000 | 0.3103 | False | False | police official s.k. tonapi told reuters at least 40 people had been killed and more than 100 wounded . | state interior ministry spokesman vasant pitke told reuters that at least 42 people had been killed and 112 injured . |
| 761 | 0.0000 | 0.8403 | 0.8346 | 0.0062 | 0.1745 | -0.1684 | 5.5000 | 0.3750 | False | False | what is your lid made of ? | what is your paper for ? |
| 960 | 3.0000 | 0.9546 | 0.9585 | 0.0682 | 0.2358 | -0.1676 | 20.0000 | 0.5500 | False | False | idec shareholders would own 50.5 percent of the stock of the combined company , and biogen shareholders the remaining 49.5 percent . | the companies said idec holders would own about 50.5 percent of the stock of the combined company . |
| 1123 | 3.4000 | 0.9482 | 0.8926 | 0.0893 | 0.2518 | -0.1626 | 22.0000 | 0.4194 | False | False | prof sally baldwin , 63 , from york , fell into a cavity which opened up when the structure collapsed at tiburtina station , italian railway officials said . | sally baldwin , from york , was killed instantly when a walkway collapsed and she fell into the machinery at tiburtina station . |
| 1198 | 3.8000 | 0.9712 | 0.9813 | 0.0475 | 0.2050 | -0.1575 | 6.0000 | 0.5000 | False | False | pakistan blocks twitter over anti-islamic material | pakistan blocks twitter over ' blasphemy' |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

