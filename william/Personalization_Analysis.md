# Personalization: Analysis and Learnings

**Project:** Just-in-Time Adaptive Intervention (JITAI) for stress, RELAX dataset
**Date:** December 2, 2026
**Code:** `code/03_personalization.py`. Background on the data and the generic classifier is in `Milestones_Analysis.md`.

## Summary

We tested whether a few labels from a new user improve stress detection for that user.

- With 15 personal labels, pooled AUROC rises from 0.48 to 0.80 (+0.32, 10-minute window) and from 0.47 to 0.77 (+0.30, 30-minute window). Balanced accuracy rises by about 0.2 and F1 by about 0.2 (Section 3.1).
- A control model that ignores the sensors and only knows how often the person reported stress does as well: 0.81 and 0.79. **The gain comes from each person's stress base rate, not from physiology.**
- Telling *when* a given person is stressed remains hard. Within-person AUROC is 0.60 with the 30-minute window and at chance with the 10-minute window. Personalization did not reliably improve either.
- We therefore do not count the proposal's AUROC > 0.80 target as met.

## 1. Why we tried it

The generic classifier worked very differently from person to person: in leave-one-subject-out (LOSO) testing, per-subject AUROC ranged from 0.20 to 1.00. People also differ in how often they report stress, from 0% to 88% of their usable windows. Both suggested adapting the model to each user, which the proposal listed as a stretch goal.

## 2. What we did

**Task.** Predict whether a momentary self-report (EMA) is "stress", defined as a score of 3 or less on "I feel: excited (1) … calm (7)". The inputs are 15 heart-rate-variability and movement features from the 10 or 30 minutes before the report.

**Simulating a new user.** Each subject is held out in turn.

1. Their first 15 usable windows, in time order, are the calibration period.
2. The model adapts on the first k = 5, 10, or 15 calibration labels.
3. It is tested on all later windows. The test windows are the same for every model and every k.

Subjects needed at least 20 usable windows, which leaves 24 of 31. The test sets have 457 windows (10 min) and 680 windows (30 min), about 30% of them stress.

**Preventing leakage.** Features are centered on the person's calibration-period mean, so no future data is used. Regularization and personalization strength are tuned only on the training subjects, by running the same calibrate-then-test procedure on inner folds.

**Models.** All are logistic regressions. Personal weights are pulled toward a prior so that a few labels cannot move them too far.

| Model | What is personal | Uses sensors? |
|---|---|---|
| Generic | Nothing | Yes |
| Personal base rate (control) | Intercept | No |
| Personal intercept | Intercept | Yes, with population feature weights |
| Personal intercept + slopes | Intercept and all feature weights | Yes |

**Two versions of AUROC.**

- **Pooled AUROC** ranks every test window from every person together. It rewards knowing *who* is often stressed.
- **Within-person AUROC** compares only stress and non-stress windows from the same person. It rewards knowing *when* someone is stressed, which is what a JITAI needs.

## 3. Results

### 3.1 With vs. without personalization

This compares the generic model (no personal labels) with the personal-intercept model after 15 labels, on the same test windows.

| Metric | Window | Without | With | Difference [95% CI] |
|---|---|---|---|---|
| Pooled AUROC | 10 min | 0.480 | 0.804 | **+0.324** [0.197, 0.443] |
| Pooled AUROC | 30 min | 0.468 | 0.765 | **+0.297** [0.174, 0.402] |
| Balanced accuracy | 10 min | 0.480 | 0.703 | **+0.223** [0.110, 0.329] |
| Balanced accuracy | 30 min | 0.518 | 0.704 | **+0.187** [0.076, 0.278] |
| F1 | 10 min | 0.358 | 0.588 | **+0.230** [0.078, 0.364] |
| F1 | 30 min | 0.376 | 0.587 | **+0.210** [0.092, 0.329] |
| Within-person AUROC | 10 min | 0.502 | 0.502 | 0 (cannot change) |
| Within-person AUROC | 30 min | 0.603 | 0.603 | 0 (cannot change) |

Bold marks differences whose CI excludes zero. Personalization is much better at knowing *who* is often stressed. It does not improve knowing *when* someone is stressed: a personal intercept cannot change that, and personal slopes gave no reliable benefit (Section 3.4).

The improvement should not be credited to the sensors. The no-sensor base rate reaches pooled AUROC 0.805 (10 min) and 0.785 (30 min) with the same 15 labels.

**How the pooled AUROC gain grows with more labels** (personal intercept minus generic):

| Labels | 10 min [95% CI] | 30 min [95% CI] |
|---|---|---|
| 5 | +0.164 [−0.014, 0.358] | +0.093 [−0.050, 0.248] |
| 10 | **+0.286** [0.156, 0.409] | **+0.241** [0.074, 0.381] |
| 15 | **+0.324** [0.197, 0.443] | **+0.297** [0.174, 0.402] |

Five labels are not enough to show a clear gain. Ten are.

### 3.2 Pooled AUROC by number of personal labels

| Window | Model | k = 0 | k = 5 | k = 10 | k = 15 [95% CI] |
|---|---|---|---|---|---|
| 10 min | Personal base rate (no sensors) | 0.500 | 0.664 | 0.775 | **0.805** [0.71–0.87] |
| 10 min | Personal intercept | 0.480 | 0.644 | 0.766 | 0.804 [0.71–0.87] |
| 10 min | Personal intercept + slopes | 0.480 | 0.624 | 0.761 | 0.796 [0.70–0.86] |
| 30 min | Personal base rate (no sensors) | 0.500 | 0.623 | 0.710 | **0.785** [0.69–0.84] |
| 30 min | Personal intercept | 0.468 | 0.561 | 0.709 | 0.765 [0.67–0.83] |
| 30 min | Personal intercept + slopes | 0.468 | 0.560 | 0.708 | 0.758 [0.66–0.82] |

For the two sensor models, k = 0 is the generic model. For the control, k = 0 is chance by definition. CIs come from resampling subjects 2,000 times.

### 3.3 Within-person AUROC by number of personal labels

| Window | Model | k = 0 | k = 5 | k = 10 | k = 15 [95% CI] |
|---|---|---|---|---|---|
| 10 min | Personal intercept | 0.502 | 0.502 | 0.502 | 0.502 [0.37–0.61] |
| 10 min | Personal intercept + slopes | 0.502 | 0.539 | 0.520 | 0.546 [0.46–0.61] |
| 30 min | Personal intercept | 0.603 | 0.603 | 0.603 | **0.603** [0.54–0.65] |
| 30 min | Personal intercept + slopes | 0.603 | 0.590 | 0.582 | 0.544 [0.49–0.59] |

The base-rate control is always 0.500 here because it gives every window from a person the same score. A personal intercept shifts all of a person's scores equally, so it cannot change their ranking, and its row stays constant.

![Personalization learning curves](outputs/figures/personalization.png)

### 3.4 Paired comparisons at k = 15

| Comparison | Metric | 10 min [95% CI] | 30 min [95% CI] |
|---|---|---|---|
| Personal intercept − generic | Pooled AUROC | **+0.324** [0.197, 0.443] | **+0.297** [0.174, 0.402] |
| Personal intercept − base rate | Pooled AUROC | −0.001 [−0.016, 0.011] | −0.021 [−0.067, 0.010] |
| Intercept + slopes − generic | Within-person AUROC | +0.044 [−0.033, 0.129] | −0.059 [−0.104, 0.008] |

Bold marks differences whose CI excludes zero. Only the first row does.

### 3.5 Classification at a threshold of 0.5

| Model | Balanced acc. (10 / 30 min) | F1 (10 / 30 min) |
|---|---|---|
| Always "stress" | 0.500 / 0.500 | 0.466 / 0.458 |
| Generic | 0.480 / 0.518 | 0.358 / 0.376 |
| Personal base rate, k = 15 | 0.703 / 0.703 | 0.588 / 0.586 |
| Personal intercept, k = 15 | 0.703 / 0.704 | 0.588 / 0.587 |
| Personal intercept + slopes, k = 15 | 0.703 / 0.699 | 0.588 / 0.581 |

The personalized models beat "always stress" on F1, but so does the control, by the same amount.

## 4. Why the base rate does so well

**Pooled AUROC is almost entirely a between-person measure here.** It counts how often a stress window scores above a non-stress window. Only about 3% of those pairs come from the same person (1,407 of 44,202 at 10 min; 3,227 of 96,556 at 30 min). The other 97% compare different people, so knowing each person's typical stress rate is enough to score well.

**A person's stress rate is fairly stable over time.** Across the 24 subjects, the stress rate in the calibration labels correlates with the rate in the later test windows, and more labels give a better estimate:

| Calibration labels | Pearson r (10 min) | Pearson r (30 min) |
|---|---|---|
| 5 | 0.39 | 0.35 |
| 10 | 0.57 | 0.58 |
| 15 | 0.69 | 0.73 |

It is not stable for everyone. At 10 minutes, subject 13 went from 27% stress in calibration to 83% afterwards, and subject 56 went from 27% to 6%. A one-time calibration would be wrong for users like these.

**The tuning also found little use for the sensors.** At 10 minutes it usually chose the strongest regularization available, which shrinks the sensor weights almost to zero.

## 5. Learnings

1. **Include a no-sensor baseline.** Without it, we would have reported an AUROC of 0.80 as successful stress detection. Any personalized model should have to beat the person's own base rate.
2. **Choose the metric that matches the product.** A JITAI has to choose the right moment, so within-person AUROC should be the main metric. Pooled AUROC can look good for a model that never changes its prediction for a given user.
3. **Personalizing the intercept and the slopes are different things.** The intercept learns how often someone is stressed. The slopes would learn how their body responds. We have evidence that the first works and none that the second does.
4. **Fifteen labels appear too few to learn personal slopes.** There are 15 feature weights, the labels are noisy, and only about 30% of them are stress. At 30 minutes the estimate fell as labels were added, although that drop is within the uncertainty.
5. **The window length matters more than we assumed.** The 30-minute window has a weak within-person signal and the 10-minute window does not. The longer window contains more heartbeats and has more usable labels, but we have not tested which of these explains the difference.
6. **Calibration has a real cost.** Collecting 15 usable windows took a median of 13 days at 10 minutes and 10 days at 30 minutes, and up to about 47 days, partly because the sensor was often not worn or the signal was too noisy. These are calendar days and include the study's three-week break for anyone whose calibration crossed it.

## 6. What this means for the JITAI

- **Use the base rate to set how often to prompt**, for example the daily cap. It should be updated over time because some people's rates drift.
- **Do not rely on the current model to choose the moment.** A within-person AUROC of 0.60 means a stress window outranks a non-stress window from the same person 60% of the time, against 50% by chance. Many prompts would be mistimed.
- **The sustained-stress, low-activity, and cooldown rules are still untested.** A replay evaluation should compare them with prompts sent at random times at the same frequency.

## 7. Limitations

- **Small sample.** There are 24 subjects, and only 19 (10 min) and 22 (30 min) have both classes in their test windows and count toward within-person AUROC. The CIs are wide, so a modest benefit from personal slopes cannot be ruled out.
- **Selected subjects.** Requiring 20 usable windows excludes the 7 subjects with the least data.
- **One tuning change after seeing results.** The first run often chose the edge of its tuning grid, so we widened the grid and reran. All tables show the second run. The main conclusions were the same in both. Some choices still fall on the new edge.
- **The label is a proxy.** "Excited … calm" may capture positive excitement as well as stress.
- **Differences in reporting style.** The base rate may partly reflect how someone uses the 1–7 scale, not how stressed they are. A fixed cutoff of 3 cannot separate the two.
- **Not comparable with the generic results in `Milestones_Analysis.md`** (0.54 / 0.57). The subjects, test windows, and normalization differ.

## 8. Next steps

1. Define stress relative to each person's own typical score, which removes the base-rate shortcut and targets timing directly.
2. Build personal sensor baselines from all wear time, not only from the windows before EMAs.
3. Personalize fewer weights, such as heart rate and activity only.
4. Update the personal base rate as new labels arrive and test whether it handles drift.
5. Evaluate the random forest with the same split, the same control, and within-person AUROC.

## Reproduce

```bash
python -X utf8 code/03_personalization.py outputs    # about 5 minutes
```

| Output file (in `outputs/`) | Contents |
|---|---|
| `personalization_results.csv` | All metrics with CIs, by model, k, and window |
| `personalization_differences.csv` | Paired differences between models with CIs |
| `personalization_predictions.csv` | Predicted probability for every test window |
| `personalization_hyperparams.csv` | Tuned settings for each held-out subject |
| `figures/personalization.png` | Learning curves |

The pair counts, stress-rate correlations, and calibration durations in Sections 4 and 5 were computed separately from the predictions and the feature tables. The script does not output them.
