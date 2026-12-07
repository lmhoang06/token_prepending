## Top-15 Pairs Most Improved by TP on SemRel-eng (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 961 | 0.6800 | 0.8154 | 0.8860 | 0.6787 | 0.2008 | 0.4779 | 13.5000 | 0.5625 | False | False | ITS A SORE TO HEAR BOTH INDIANS STRUGGLING TO SPEAK ENGLISH WITH EACH OTHER? | It's terrible to hear them both struggling to speak english with each other. |
| 102 | 0.5800 | 0.8263 | 0.8711 | 0.4288 | 0.0202 | 0.4086 | 19.0000 | 0.3333 | True | False | when im trying dont let them, they start get mad, and thinking that i dont like them | When I am trying, do not permit them, they begin to become mad, and believing that I do not favor them. |
| 1635 | 0.7300 | 0.8886 | 0.9487 | 0.4248 | 0.0589 | 0.3659 | 17.5000 | 0.4783 | False | False | WHY IS IT THAT THESE WOMEN HAVE SUCH AN EFFECT ON ME AS WELL AS MOST MEN | Why is it that women like this have such a strong effect on myself and most other men? |
| 1526 | 0.5700 | 0.8406 | 0.8753 | 0.3649 | 0.0056 | 0.3594 | 6.5000 | 0.1818 | False | False | even give them a little timer to watch. | They can use a timer. |
| 1176 | 0.4800 | 0.7956 | 0.8177 | 0.4204 | 0.0668 | 0.3536 | 18.0000 | 0.1613 | True | False | if you do not configure this policy setting , the option to ask your username and password will be used. `` | `` nothing if you do n't count the damage that came - as i have understood - in your room . '' |
| 2046 | 0.6500 | 0.8163 | 0.8288 | 0.6139 | 0.2776 | 0.3363 | 5.5000 | 0.4286 | False | False | missing conditions in a condition | missing condition id in condition parameter |
| 1472 | 0.7700 | 0.8489 | 0.8804 | 0.6749 | 0.3424 | 0.3324 | 10.0000 | 0.2500 | True | False | YOU MIGHT BE SURPISED!~ I TELL NOT LIES! | You may be surprised to find out that I do not lie. |
| 1393 | 0.4800 | 0.8064 | 0.8175 | 0.3984 | 0.0675 | 0.3309 | 20.0000 | 0.3810 | False | False | Despite this , the guest in room 1 goes to the guest in room 2 to get a cigar . | This can be done by moving the guest in room 1 to room 2 , the guest in room 2 , and so on . |
| 2362 | 0.8900 | 0.9151 | 0.9656 | 0.4144 | 0.0881 | 0.3263 | 13.0000 | 0.6000 | False | False | it's the paper with the warm spot (from his arm and hand). | It is the paper that has the warm spot from his arm and hand. |
| 2522 | 0.7700 | 0.8750 | 0.9261 | 0.5352 | 0.2093 | 0.3259 | 6.5000 | 0.4444 | True | False | DON'T SHAKE YOUR ASS TOO MUCH. | Do not shake your butt too much. |
| 624 | 0.2800 | 0.8834 | 0.7306 | 0.3673 | 0.0621 | 0.3051 | 10.0000 | 0.2667 | False | False | A man is upside down on an outside gymnastics bar. | A barefoot man on a hill side is bent over. |
| 239 | 0.6600 | 0.8851 | 0.9293 | 0.3165 | 0.0214 | 0.2951 | 6.0000 | 0.7143 | False | False | N WHAT WE WANT OF LIFE? | And what we want of life. |
| 223 | 0.6800 | 0.8706 | 0.9098 | 0.4302 | 0.1358 | 0.2943 | 11.0000 | 0.2941 | False | False | Men 's hanbok consists of jeogori and baji which means pants in Korea . | Men usually wore Jeogori and baggy pants called Baji . |
| 65 | 0.6200 | 0.8667 | 0.8999 | 0.3274 | 0.0381 | 0.2893 | 8.5000 | 0.2308 | False | False | You wanted equality so very much, now you've got it. | You now have to equality you desired. |
| 1945 | 0.4400 | 0.7940 | 0.7949 | 0.2813 | 0.0042 | 0.2770 | 10.5000 | 0.2500 | False | False | didnt richard remirez rap young white grls? | I believe that Richard Remirez is the artist behind the song "Young White Girls". |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

