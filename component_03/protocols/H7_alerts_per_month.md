# Protocol H7: too many alerts in some months
Written 2026-12-29, before the run. Code: `src/c03/scoring/monthly.py` (`python -m c03 score monthly`). It reads stored scores; nothing is trained and nothing is written over.

## Why
H-S7 failed on TEST: 9 of 28 symbol-months had more than 1.3 times the planned ALERT minutes (`results/S4_test.md`). TEST is used, so nothing can be repaired **and** proven on it. **The score and the level of the released version stay as they are.**

## A. Where is the excess?
A conformal p-value keeps its promise only if the present score and the past ones could have come in any order. Two things can break that:
1. **The change of models.** Models are refreshed at the start of every month. In the stored scores, days 1 to 7 are compared with a week that was scored partly by the older models. If this is the reason, days 1 to 7 have more ALERT minutes than the later days: 95% interval of the difference (share over the planned share, bootstrap over months) above 0. The first month of DEV has no change before it and is left out.
   The live service already scores the past week again with the new models when it starts with them (`engine/live.py`, `Coin`), so it would not have this fault.
2. **The market.** Shown: how many of the months with too many alerts still have too many without days 1 to 7, and without their 3 worst days. If the excess sits on a few days, it is unusual days and not a slow drift.
Both on DEV and CAL. The same table for TEST only explains the failed result; nothing is chosen with it.

## B. Would another reference help?
Only DEV and CAL, from the third month on, same level (p <= 0.0034): a reference of 14 or 28 days instead of 7, and the adaptive level of [Gibbs and Candes 2021](https://arxiv.org/abs/2106.00170) with the step of protocol S4. It lost on CAL before; here it has more months. [Conformal PID control](https://arxiv.org/abs/2307.16895) adds more settings to the same idea and is not tried.
Rule: a way is worth a test if at least 80% of the symbol-months are inside 0.7 to 1.3 **and** it stays within 2 episodes per symbol-day. The adaptive level pulls the share to the plan by construction, so a good number for it is no surprise.
If more than one way qualifies, the one with the most months inside; on a tie the first of the table. It must then also keep the recall on planted DEV days (loss at most 0.02) before it goes on.
If the released way qualifies itself, or none does, nothing is changed and the monthly number of alerts is only watched.

## What can count as proof
Only days nobody has seen: December 2026 and later. That is two symbol-months for now, too few for the 80% of H-S7. They can show that nothing is badly wrong, not that the fault is gone.

## Result
Not run yet.
