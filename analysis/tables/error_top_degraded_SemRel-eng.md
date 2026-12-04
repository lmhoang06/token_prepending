## Top-15 Pairs Most Degraded by TP on SemRel-eng (cot, Vanilla L-1 vs TP L-2)

| pair_idx | gold | cos_vanilla | cos_tp | err_vanilla_rank | err_tp_rank | improvement_rank | mean_len_w | jaccard_overlap | has_negation | any_truncated | sentence1 | sentence2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 66 | 0.6700 | 0.8659 | 0.6680 | 0.4377 | 0.7570 | -0.3194 | 9.0000 | 0.2000 | False | False | A steam engine and train moving toward the camera. | A large bird of prey flying towards the camera. |
| 1474 | 0.5200 | 0.8772 | 0.7219 | 0.1293 | 0.4348 | -0.3055 | 12.0000 | 0.2000 | False | False | This book can be described in two words: completely unexpected. | There's some unanswered questions that I feel will be found out in book two. |
| 1527 | 0.5200 | 0.8716 | 0.7122 | 0.1624 | 0.4579 | -0.2955 | 9.0000 | 0.2143 | False | False | A young man in a black shirt is cutting meat. | A young man with dreadlocks flexes his muscles. |
| 1155 | 0.4200 | 0.8584 | 0.6726 | 0.0090 | 0.2868 | -0.2778 | 18.5000 | 0.0667 | False | False | How she could be annoying and endlessly hot-headed and confused and unsure. | She and Katniss both lived in a very hard world, where food was scarce and you had to go to great bounds to survive. |
| 472 | 0.2700 | 0.8070 | 0.8014 | 0.0458 | 0.3194 | -0.2736 | 6.0000 | 0.0909 | False | False | what ? i put a coin in every pudding . | what does it mean ? |
| 2483 | 0.4800 | 0.8831 | 0.7440 | 0.0629 | 0.3242 | -0.2613 | 8.0000 | 0.0000 | False | False | Chandlodiya railway station is 10 km from Ahmedabad Junction. | Passenger, Express, and Superfast trains halt here. |
| 2521 | 0.5200 | 0.8991 | 0.7667 | 0.0289 | 0.2890 | -0.2601 | 17.0000 | 0.0312 | True | False | It is also a reason why a few other movies/books don't work with repeat viewings. | If the entire excellence of your film/book is based on this "wow, I didn't see that coming! |
| 2333 | 0.2400 | 0.8104 | 0.7976 | 0.0810 | 0.3322 | -0.2513 | 15.5000 | 0.0333 | False | False | I felt like Katy has the worst luck, first with Blake, then getting hurt, and now this. | Oh boy, the next book, Origin, is definitely going to be an interesting one. |
| 1248 | 0.4500 | 0.8764 | 0.7342 | 0.0139 | 0.2532 | -0.2393 | 16.5000 | 0.1481 | True | False | It kept you on the edge of your seat for the entire book. | There is a lot of detail in the book but it never has an info-dump which is very good. |
| 2246 | 0.3300 | 0.8327 | 0.8124 | 0.0092 | 0.2374 | -0.2282 | 4.5000 | 0.1429 | False | False | it totally works ! - what works ? | what we , maybe more . |
| 1166 | 0.6600 | 0.9022 | 0.7789 | 0.2430 | 0.4658 | -0.2228 | 6.5000 | 0.0833 | True | False | Can't wait for the final book. | So...I kind of love this book. |
| 2013 | 0.3200 | 0.8200 | 0.7993 | 0.0067 | 0.2210 | -0.2143 | 8.0000 | 0.2500 | False | False | I just have to say this - I LOVED TREMORS!!! | i just got 2 points answering this |
| 736 | 0.3200 | 0.8250 | 0.7994 | 0.0102 | 0.2214 | -0.2112 | 14.0000 | 0.1250 | False | False | There is a plaque near the footbridge at the side that gives details of its history and construction . | There are a number of other approaches to quantum gravity . |
| 534 | 0.4600 | 0.8673 | 0.7352 | 0.0777 | 0.2866 | -0.2089 | 12.0000 | 0.1500 | False | False | I also felt that when Daisy was telling her story, she was devoid of emotion. | She was also a very real character to me. |
| 1809 | 0.2700 | 0.7438 | 0.7783 | 0.0358 | 0.2420 | -0.2062 | 15.0000 | 0.0870 | False | False | Chloranthaceae is the botanical name of a family of flowering plants . | John Hancock , the famous signer of the United States Declaration of Independence , signed the school 's articles of incorporation . |

> Normalization: percentile-rank scaling to [0, 1] (aligned with Spearman rank correlation). err = |rank_norm(cos) - rank_norm(gold)|; improvement_rank = err_vanilla - err_tp (>0 means TP improved).

