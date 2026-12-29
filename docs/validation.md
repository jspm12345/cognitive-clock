# Reproduction checks and limits

## Three different checks

1. Run `python -m unittest discover -s tests -v` and `python run.py demo` from a clean checkout. These use synthetic examples and aggregate specifications. They check software behavior without access to the cohort.
2. With authorization, run the article workflow on the inputs in [the contract](inputs.md). Use `python run.py verify /secure/full` on the completed output directory. The verifier reads only summary files and [aggregate benchmarks](../reference/benchmarks.json). It checks the stages present in the manifest and reports each mismatch. A reduced number of simulations or permutations is a smoke test and need not match the reference.
3. To verify an independent rerun, compare eligibility flags, folds, participant order and analysis outcomes against an approved local reference inside the secure environment. Check the source scales, diagnostic linkage and outcome-specific denominators before comparing coefficients. The aggregate verifier cannot prove row-level equivalence, validate the study design or establish external validity.

The local reconstruction used Python 3.12.10 and the pinned dependencies. Retain the generated `run.json` in the protected environment. It records package versions, input and specification digests, stage selection and simulation counts. The verifier expects absolute differences no larger than 10⁻⁸ for the stored aggregate checks. Hardware, libraries and multithreaded reductions can alter tree splits or bootstrap ties. Investigate a failure using the unrounded outputs.

## Clock and study agreement

The standalone clock and the article workflow use the same six imputations, age model and calibration. The predicted ages and corrected gaps matched exactly for all 3,194 eligible ReDLat participants when both commands used the same imputation matrices. For this cohort, the verification command checks ten summaries for the standalone clock and 91 for all 13 study stages. Other cohorts have different denominators and performance estimates.

## What was checked during reconstruction

| Analysis | Check against the study materials |
| --- | --- |
| Cohort and Table 1 | All 530 numerical entries inspected across the three table panels agreed at displayed precision. Source counts and the CAG-specific denominator were checked separately. |
| Neuropsychiatric factors | Three factors were refitted in 2,249 complete patient records from the reference frame. Scores for 4,465 complete records were calculated. The linked S2 scores agreed across CN, AD and FTD. |
| Main clock | Five fold-specific imputations plus the final imputation were recomputed from cleaned scores. All 3,194 eligible predictions matched the archived model and CAG values agreed to numerical precision. |
| Age prediction | The 1,719 analyzed controls yield R² 0.22620 and MAE 6.89186. The fitted age-bias correction used 1,733 controls before exclusion. |
| Individual and national models | All 182 S2 rows and nine S3 rows were checked against the reported estimates. The 18 sex-specific national fits use their archived reference scales. The 1,092 country-by-model rows reproduce the estimable and unavailable cells of the final target set. |
| Discrimination | All 120 S4 rows were checked, including 116 paired comparisons. The comparisons of conventional cognitive scores were checked separately, in main and held-out predictions. |
| Joint models | The 56 separate and 108 paired models agree with the study results. The generated Figure 6 PNG matched the accepted rendering byte for byte with the original fonts. Different font installations can alter line lengths. |
| Internal holdouts | Six country fits, 15 random partitions and treating inability as missing were rerun using validated, split-specific imputation matrices. The held-out pooled CN R² is 0.16604 and MAE is 7.08639. The imputation caches for these variants were reused during this check. |
| Clinical and sensitivity analyses | The 14 post-fit exclusions, 191 analyzed controls with MMSE ≤ 25, primary sensitivity classifications, size-matched samples, random country omissions, and all five BBAG variants were checked. |
| MRI | Inference and regional counts were recomputed from archived t maps. The original voxel regressions were not rerun for the entire imaging sample. The audit tested 408,036 voxels per diagnosis and recovered 247,661 negative FDR-significant voxels in AD and 92,479 in FTD. |

## Interpretation details

**Age model and imputation.** Exclude the held-out CN fold from training each imputer. The imputer uses 79 cognitive measures and includes patient records from the training pool. Neither diagnosis nor chronological age is an imputation predictor. Diagnosis determines the folds and training pools. The final imputer sees patient cognitive scores. XGBoost predicts age using eligible CN only. This distinction matters when describing out-of-sample prediction in patients. The five-iteration ExtraTrees implementation is a single-imputation procedure. Its fitted values are held fixed in most subsequent uncertainty calculations.

**Calibration.** For each participant compute predicted age minus chronological age. Fit the linear relation of this raw difference to age on out-of-fold predictions in eligible CN, then subtract the fitted value from the raw difference. The slope of predicted age against chronological age is 0.27741 in the 1,733 calibration CN and 0.27437 in the 1,719 reporting CN. The latter rounds to 0.27. These slopes describe scale compression and differ from R². The gap describes a cross-sectional deviation in predicted-age units.

**Reported cohort.** The 14 excluded controls participated in model development and calibration. Twelve had positive recorded global CDR and two additional controls had a global zero inconsistent with the box rule. The exclusion is downstream. In particular, the 1,000-permutation archive evaluated the 1,733 eligible controls. The code also evaluates the same null predictions in the reported 1,719. Both observed R² values exceed all 1,000 null values. The corrected empirical P is 1/1,001, displayed as 0.001. The permutations hold B01 fixed.

**Multiple testing.** S2 contains 71 BH-significant rows. Six pooled brain-gap rows and one combined-brain row are outside the 64 primary diagnosis-specific findings used for sensitivity analyses. The final CN clinical family contains only the MMSE deficit. A historical country simulation included the CN CDR sum as an additional test. Recalculation using the final CN family changes some adjusted P values without changing the retention decisions in those archived draws. All estimates including nonsignificant results are retained.

**Sensitivity classification.** Retention requires a consistent coefficient direction and a within-family adjusted P below 0.05. The robustness classification first checks the country, education, country-plus-education and inability-as-missing scenarios. It then checks all six country omissions and the separate refit without Peru. This yields 22 robust, 22 country-dependent and 20 adjustment-sensitive findings. Removing one country while keeping predictions fixed, refitting the age model while retaining the original imputation, and refitting the entire pipeline outside one country have different estimands.

**Geographical inference.** Individual national-indicator models use six country clusters, a finite-sample CR1 adjustment and a t distribution with five degrees of freedom. A large number of individual observations cannot replace independent country-level information. The random omissions preserve sample size by endpoint and measure precision loss on the fixed fitted model.

**Diagnostic comparisons.** The age-adjusted area is the mean placement of cases in the age-adjusted reference score distribution. Restrict both groups to overlapping age ranges. Some tables report biomarker availability before this restriction. For the high vs normal p-tau217 subset, 178 AD and 202 CN were eligible and 178 AD and 178 CN contributed on common age support. In the broader p-tau217 sample, availability was 277 AD and 213 CN and the common support sample was 276 AD and 212 CN. Cognitive scores may overlap with the diagnostic assessment. Interpret these comparisons as discrimination within the study.

**MRI.** The atrophy count includes only negative associations with FDR-adjusted P < 0.05. When this count is zero for a group, its median partial η² is undefined and the corresponding field in `imaging.csv` is blank. If both counts are zero, `regions.csv` contains only the column headers.

**Figure 6.** Each comparison tests the additional contribution of CAG conditional on one conventional cognitive measure, and that of the conventional measure conditional on CAG. A dark symbol requires a positive CAG contribution meeting the FDR threshold and no corresponding positive FDR result for its comparator. A light symbol applies the analogous nominal rule when the CAG term misses the FDR threshold. The other 71 comparisons include several possible patterns. BBAG includes MMSE and is shown only in the separate models. The symbols do not test a difference between the two effects. They cannot establish that one predictor is superior.

**Internal validation.** The clock was developed and evaluated within ReDLat. The 17 measures, their constraints and their sampling weights remained fixed during five-fold cross-validation, leave-one-country-out analyses and random train–test splits. These estimates describe the performance of the [fixed clock specification](clock.md) within ReDLat. External validation would require applying the trained clock and its calibration to an independent cohort.
