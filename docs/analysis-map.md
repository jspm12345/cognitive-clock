# Where each result comes from

Each analysis is selected with `python run.py reproduce --steps ...`. Supply the input and output paths in the [quick start](../README.md). Every run performs `core`. The driver adds the necessary dependent stages. Each output listed below is a CSV unless a file extension is shown. Keep output tables and figures in the protected environment.

## Main article

| Article item | Steps | Analysis outputs and implementation |
| --- | --- | --- |
| Figure 1. Cohort, task coverage and procedure | `core` | `flow.json`, `sample`, `clinical_checks.json`, [task rules](../src/cognitive_clock/data.py), [imputation](../src/cognitive_clock/imputation.py), [fixed age model](../src/cognitive_clock/model.py) |
| Figure 2. Age prediction, SHAP and observed scores | `core permutations` | `performance`, `feature`, `domain`, `shap_age`, `profile`, `slopes`, `permutation`, [age bands and trends](../src/cognitive_clock/domains.py) |
| Figure 3. Clinical contrasts and discrimination | `core associations discrimination` | `sample`, `cliff`, `group_contrasts`, `associations`, `aauc`, [clinical definitions](../src/cognitive_clock/clinical.py) |
| Figure 4. Gray matter and plasma | `imaging associations discrimination` | `imaging`, `regions`, `quality`, `maps/`, plasma subsets of `associations` and `aauc`, [imaging models](../src/cognitive_clock/imaging.py) |
| Figure 5. Other aging clocks | `associations discrimination` | BAG, BBAG and epigenetic rows in `associations` and `aauc`, [panel preparation](../src/cognitive_clock/comparators.py) |
| Figure 6. Added information from CAG | `comparison` | `figure6`, `incremental`, [separate and joint models](../src/cognitive_clock/incremental.py), [renderer](../scripts/figure6.py) |
| Extended Data Figure 1. Social conditions | `associations` | Individual social rows in `associations` and nine indicators in `national`, [individual and clustered models](../src/cognitive_clock/associations.py) |
| Table 1. Descriptive sample | `descriptives` | `table1`, [source characteristics and modality availability](../src/cognitive_clock/source_table.py) |

The repository regenerates numerical sources for the figures. Add `--curves` to export `roc_points`. Individual scatter coordinates require the protected `--keep-predictions` option and local cohort linkage. The original layouts and editorial assets for Figures 1–5 and the supplement remain in the institutional archive. Only Figure 6 has a standalone renderer here.

## Supplementary figures

| Figure | Steps | Output |
| --- | --- | --- |
| S1. Cross-validation procedure | `core` | `fold_checks`, `flow.json` and the fold construction in [data.py](../src/cognitive_clock/data.py) |
| S2. Main and sex-stratified results | `core associations sensitivity` | `performance`, `feature`, `domain`, `shap_age`, `profile`, `slopes`, `sex_group_contrasts`, `sex_aauc`, `sex_national`, `sex_contrasts` and the sex-specific rows of `sensitivity` |
| S3. Country sensitivity | `sensitivity omissions validation` | `sensitivity`, `country_contrasts`, `robustness`, `omissions`, `heldout_country`, `pooled.json`, `heldout_associations`, `heldout_aauc` |
| S4. Random holdouts | `validation` | `splits`, `split_associations`, [training and holdout rules](../src/cognitive_clock/validation.py) |

## Supplementary tables

| Table | Steps | Output |
| --- | --- | --- |
| S1. Country, diagnosis and recorded sex | `core` | `sample` |
| S2. Individual associations | `associations` | `associations`, `primary_findings` |
| S3. National context | `associations` | `national` |
| S4. Age-adjusted discrimination | `discrimination` | `aauc`, [placement estimates and bootstrap](../src/cognitive_clock/discrimination.py) |
| S5. Gray-matter areas | `imaging` | `regions`, `imaging`, [region mapping](../config/regions.json) |
| S6. Association robustness | `sensitivity` | `sensitivity`, `sensitivity_summary`, `robustness`, [classification](../src/cognitive_clock/sensitivity.py) |
| S7. Missing-data strategies | `sensitivity matched` | `subset_profiles`, `matched`, `sensitivity_summary`, `sensitivity` |
| S8. Clinical contrasts with additional adjustments | `core` | `group_contrasts` |
| S9. Access at diagnosis and biomarker subsets | `diagnosis` | `diagnostic_access`, `diagnostic_subsets`, [definitions](../src/cognitive_clock/diagnosis.py) |
| S10. Cognitive comparators | `comparison validation` | `figure6`, `incremental`, `heldout_incremental`, `cognitive_aauc`, `heldout_cognitive_aauc` |
| S11. CN exclusions, CDR and MMSE | `core sensitivity` | `clinical_checks.json`, `education`, `sensitivity_summary`, `sensitivity` |
| S12. MRI quality | `imaging` | `quality` by site and diagnosis |
| S13. BBAG refits | `bbag` | `bbag`, [five comparator variants](../src/cognitive_clock/bbag.py) |
| S14. Random training and test partitions | `validation` | `splits` and `split_associations` for both original and refitted models |

## Rebuilding the NPI-Q factors

The optional factor audit requires the separate reference frame described in [the inputs](inputs.md). The main analysis accepts previously scored constructs. With the reference frame, use the following commands to repeat minimum-residual extraction, promax rotation, factor orientation and regression scoring.

```console
python -m pip install -r requirements-factors.txt
python scripts/npi_factors.py /secure/input /secure/factor_check
```

The audit fits the three factors on complete AD and FTD records, scores all complete diagnoses and compares the linked scores with the S2 predictors. It writes loadings and aggregate agreement checks. It does not export individual factor scores.
