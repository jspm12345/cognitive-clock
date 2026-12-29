# Cognitive Clock specification

[The configuration file](../config/clock.json) defines the predictor order, task groupings, value bounds, coding of inability, random seed and model parameters. The clock identifier is `B01`. The [standalone command](../README.md#fit-the-clock) and [article workflow](analysis-map.md) share the [same estimator](../src/cognitive_clock/model.py).

## Inputs to the age model

The age model uses exactly **17 scores**. The rows below follow the feature order in the model matrix. A direction constraint limits the change in predicted age when the feature value increases and all other features are fixed. The sampling weight controls feature sampling in XGBoost. It does not specify a coefficient or a percentage of predicted age.

| Position | Score field | Domain | Direction constraint | Sampling weight |
| ---: | --- | --- | --- | ---: |
| 1 | `bha_favdelay_totalsme` | Memory | Unconstrained | 1.00 |
| 2 | `bha_favorites_alltrials_totaldk` | Memory | Unconstrained | 1.00 |
| 3 | `bha_favrec_totaltruepositive` | Memory | Nonincreasing | 1.00 |
| 4 | `bha_lo_totaltasktrialstimedout` | Visuospatial function | Nondecreasing | 1.00 |
| 5 | `exa_flanker_correct_medianrt` | Executive function | Unconstrained | 1.00 |
| 6 | `cog_craft_verb_delayed` | Memory | Nonincreasing | 1.00 |
| 7 | `cog_category_animals` | Language | Nonincreasing | 1.00 |
| 8 | `cog_tmt_a` | Attention and processing speed | Unconstrained | 1.00 |
| 9 | `cog_tmt_a_err` | Attention and processing speed | Unconstrained | 1.00 |
| 10 | `cog_tmt_b_corr` | Executive function | Unconstrained | 1.00 |
| 11 | `cog_mint_total` | Language | Unconstrained | 1.00 |
| 12 | `cog_verbal_reps_total` | Executive function | Unconstrained | 1.00 |
| 13 | `cog_verbal_rv_total` | Executive function | Unconstrained | 1.00 |
| 14 | `stmb_task2` | Visual short-term memory | Nonincreasing | 1.00 |
| 15 | `bha_favdelay_totalcorrect` | Memory | Nonincreasing | 1.00 |
| 16 | `cog_category_vegetables` | Language | Nonincreasing | 1.00 |
| 17 | `minisea_total` | Social cognition | Unconstrained | 0.10 |

## How the clock is fitted

1. **Determine eligibility.** Count each of the 12 core tasks once if there is an observed score or documented inability. Require at least nine core tasks. Total mini-SEA contributes to the age model but is outside the availability rule. Imputation cannot make an ineligible participant eligible.
2. **Prepare cognitive data.** Use the specified worst scores for documented inability where defined. Keep ordinary missing values for [fold-specific imputation](../src/cognitive_clock/imputation.py). ExtraTrees uses 79 cognitive fields, including the 17 model scores. Standardization and imputation are fitted on the imputer training rows. The original five-iteration limit is retained even if the convergence tolerance is not reached.
3. **Estimate age.** Split the cognitively normal participants into five folds before the task-coverage restriction. For each fold, withhold its controls from imputation and age fitting. Patient cognitive records contribute to imputer fitting. Age and diagnosis are excluded from imputer predictors. XGBoost uses the eligible training controls to predict the held-out controls. A model trained on all eligible controls predicts patients with Alzheimer’s disease and frontotemporal dementia.
4. **Calibrate.** Compute raw gap as predicted age minus chronological age. Regress the raw gap on chronological age using the eligible controls' out-of-fold predictions. Subtract this fitted age trend from each participant's raw gap to obtain the corrected CAG. Apply the same intercept and slope to patients.
5. **Summarize.** Apply the study's post-fit exclusion flag for reporting. In ReDLat, 1,733 controls contributed to calibration and 1,719 to the reported performance estimates. The 14 excluded controls retain a prediction with an analysis flag of false.

## Outputs

The standalone command produces the following files in a protected directory.

| File | Contents |
| --- | --- |
| `run.json` | Run status, input and configuration digests, package versions and cache use |
| `flow.json` | Sample counts and the intercept and slope for the raw gap calibration |
| `clock_metrics.json` | Counts by diagnosis and age prediction R², mean absolute error and mean bias in reporting controls |
| `caches/imputed.npz` | Restricted imputation matrices if recomputed |
| `predictions.npz` | Only with `--keep-predictions`. The arrays `pred`, `gap`, `eligible` and `analyzed` preserve the original cohort row order. Ineligible rows have missing predictions and gaps. |

To read the optional arrays inside the protected environment, keep rows aligned with the source cohort and use the analysis flag when summarizing the study.

```python
import numpy as np

with np.load("/secure/clock/predictions.npz", allow_pickle=False) as scores:
    keep = scores["analyzed"]
    predicted_age = scores["pred"][keep]
    adjusted_gap = scores["gap"][keep]
```

The command fits the reference model in a cohort. It requires eligible controls across all five folds with variability in chronological age. Fitting on a different cohort produces its own reference, so the result cannot be interpreted as external validation of a frozen ReDLat model. Both the age predictions and the gaps are research estimates in years.
