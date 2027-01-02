# S6 real pumps of late 2019 that nobody had used (run 2026-12-30)
Code 98a66c0, model version 2026-12-01, CPU. 46 pumps of July to December 2019 that only the lists of Hu et al. and PumpSense hold; 45 have complete files. Nothing was trained or chosen with them. Rules: `protocols/V2_real_pumps.md`, "More lists", written before any price of them was read. Numbers copied from the output of the author's Colab run.

| Detector | Found at 2 false episodes per coin-day (95% CI) | Chance |
|---|---|---|
| **Integrity Score** | **0.911 [0.830, 0.979]** | 0.067 |
| xgboost | 0.911 [0.830, 0.978] | 0.052 |
| sequence_known | 0.911 [0.825, 0.978] | 0.037 |
| autoencoder | 0.800 [0.696, 0.902] | 0.096 |
| comovement | 0.133 [0.045, 0.243] | 0.037 |
| sequence_unknown, feature_graph | 0.000 | 0.000 |
| XGBoost, planted events only | 0.644 [0.500, 0.783] | 0.037 |
| transformer, planted events only | 0.444 [0.292, 0.596] | 0.044 |
| price only | 0.600 [0.465, 0.720] | 0.030 |

| ID | Result on these 45 pumps |
|---|---|
| H-V1 above chance | passed, +0.758 to +0.929 |
| H-V2 better than price only at 0.2 false episodes | **passed**: 0.600 against 0.378, +0.067 to +0.370 |
| H-V3 not worse than price only | passed |
| H-V4 models that saw planted events only | passed, both |
| H-V5 names | passed: all 23 shown names are "Pump-and-dump-like"; 18 of 41 found pumps get "no clear match" |
| H-V6 ALERT level of the product | passed: ALERT at 29 of 45 pumps (0.644), chance 0.007, 0.29 ALERT episodes per quiet day |

## Are the new lists good enough? By the rule: no
Price only finds 0.600 of the Hu pumps and 0.607 of the PumpSense pumps; 0.8 was asked for. **Both lists missed the rule.**
The rule rested on a wrong assumption: that price only misses a pump only if the list is wrong. The score finds 0.900 and 0.929 of the same pumps at the same minutes, with a chance of 0.067. With wrong coins or times it could not. More likely these are weaker pumps with a smaller jump of the price.
We do not change the rule afterwards: taking the lists in because **our score** does well on them would choose the test in our favour. What is done instead: protocol V2, "Decision on the lists".

## What we read from it
- The 52 pumps of the first rehearsal had helped to choose the models, and the score found all of them. On pumps nobody had used it finds **0.911**. That is the more honest number, and the later pumps may well be lower again.
- On weaker pumps the score is clearly better than the size of the price move. On the Sapienza pumps of 2019 it was not.
- The ALERT level of the product finds fewer of these pumps (0.644) than of the others (0.904).
- The names were never wrong, but more pumps get "no clear match" (44% against 23%).
- These 45 pumps are development data from now on.
