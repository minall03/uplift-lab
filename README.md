# Uplift lab: who should you treat?

Average treatment effects say *whether* a program works. Uplift models try to say *for whom*, so scarce treatment goes to the people it helps most. This repo builds S-, T- and X-learners from scratch on gradient boosting, scores them with Qini curves and bootstrap intervals, and tests them two ways: on simulated data where the true individual effect is known, and on a real randomised trial.

![overview](results/overview.png)

## 1. Simulation (true effect known; 20,000-row test set)
| Training n | S-learner RMSE | T-learner RMSE | X-learner RMSE | Predicting one average for everyone |
|---|---|---|---|---|
| 1,000 | 0.623 | 0.529 | **0.355** | 1.412 |
| 5,000 | 0.376 | 0.312 | **0.187** | 1.412 |
| 20,000 | 0.380 | 0.229 | **0.126** | 1.412 |

X-learner recovers individual effects best at every size. With n=20,000 its Qini area matches the oracle's (8,010 vs 8,003; the small excess is noise). Targeting by the best model captures essentially all the available gain over treating at random.

## 2. Real RCT: NSW job training (445 people, 185 treated; ATE about $1,794 in 1978 earnings)
Out-of-fold scores, 5-fold, 200 bootstrap resamples:

| Score | Qini area ($) | 95% CI |
|---|---|---|
| S-learner | 32,424 | -141,639 to 188,846 |
| T-learner | -78,514 | -218,850 to 91,768 |
| X-learner | -92,182 | -259,383 to 66,897 |
| Random | -1,254 | n/a |

**Honest conclusion: with 445 people, no learner beats random targeting; every interval spans zero.** Models that shine at n=20,000 in simulation have no reliable signal here, and even which half gains more (top or bottom by predicted uplift) depends on the learner. The program effect is real (the trial shows it); who benefits most is not identifiable from this sample.

## Tied scores
People with the same score can't be ranked against each other, so the Qini curve is only measured where a group of tied scores ends and is a straight line in between. A score that is the same for everyone therefore has exactly the random-targeting area, zero, however the rows are sorted. The same applies to a top-k slice that happens to contain only treated or only control rows: it has no effect estimate and is skipped. An earlier version broke ties by row order, which mattered because the NSW file lists all treated rows first.

## Run
`pip install -r requirements.txt && python run_study.py && pytest`

## Limits
- Simulation effect structure (a threshold plus a linear term) is simple by design; real heterogeneity is messier.
- Plain gradient boosting with fixed hyperparameters, no tuning or causal forests; Qini is computed on randomised data only (no observational adjustment).
- NSW is the Dehejia-Wahba subsample from the Mixtape copy; earnings are heavy-tailed, which widens the intervals.
