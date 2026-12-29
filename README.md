# ReDLat Cognitive Clock

Research software for *Cognitive age gaps link brain health and multidimensional aging across Latin America*.

The Cognitive Clock estimates age from **17 cognitive measures across seven domains**. It computes the cognitive age gap (CAG) as the difference between predicted and chronological age after correcting for age-related prediction bias. Positive values indicate a higher predicted age than expected for someone of that age in the reference group.

This repository implements one fixed specification. Both commands below use the same predictors, imputation procedure, age model and calibration. The software fits the clock in a cohort of cognitively normal (CN) participants. The repository contains the fitting code and parameters. Trained models and participant records remain with the study team.

[Clock and predictors](docs/clock.md) · [Study inputs](docs/inputs.md) · [Figures and tables](docs/analysis-map.md) · [Reproduction checks](docs/validation.md)

## Try it without study data

Use Python 3.12.10 in an activated virtual environment. Run from the repository root.

```console
python -m pip install -r requirements.txt
python run.py demo
python -m unittest discover -s tests -v
```

The demo creates fictitious records in a temporary folder. It runs the age model with a shorter imputation step, checks the main calculations and discards the temporary files. The example results have no scientific interpretation.

## Fit the clock

Use authorized, harmonized cohort data. Replace the example paths with separate protected locations outside the repository. Each output folder must be new or empty.

```console
python scripts/prepare.py /secure/exports /secure/inputs --clock-only
python run.py clock --input /secure/inputs --output /secure/clock
```

The clock requires only two [source tables](docs/inputs.md#clock-only). It fits the model in the supplied CN reference group and reports sample counts, age-bias correction and prediction performance. Add `--keep-predictions` to save the predicted ages and adjusted gaps locally. See [how to read the outputs](docs/clock.md#outputs).

## Reproduce the article

Use the [full input specification](docs/inputs.md). The additional tables support the clinical, social, imaging and biological analyses. The [article index](docs/analysis-map.md) links each main and supplementary item to its code and numerical outputs.

```console
python scripts/prepare.py /secure/study-exports /secure/study-inputs
python run.py reproduce --input /secure/study-inputs --output /secure/core
python run.py verify /secure/core
```

For the complete study workflow, including MRI summaries and Figure 6, run the following commands.

```console
python -m pip install -r requirements-mri.txt
python run.py reproduce --input /secure/study-inputs --output /secure/full --steps all --curves
python run.py verify /secure/full
python scripts/figure6.py /secure/full /secure/figure6
```

To reproduce a specific analysis, use `python run.py reproduce --help` and select the steps listed in the index. The complete run includes 2,000 bootstrap draws per relevant comparison, 1,000 age permutations, 500 matched draws per scenario, six held-out countries and 15 random partitions. MRI summaries use archived statistical maps by default. Use `--refit-mri` with aligned individual voxel matrices to rerun the image regressions.

Both commands check existing imputation caches before use. Missing caches are generated outside the repository. Use `--from-scratch` to regenerate the required imputations. The `verify` command compares a run with the reference ReDLat summaries and applies only to the original study cohort.

## Interpretation and access

The clock was developed and evaluated within ReDLat. The [internal validation analyses](docs/validation.md#interpretation-details) assess the fixed clock across folds, countries and random train–test splits. CAG describes a cross-sectional deviation. It cannot measure an individual's rate of aging or establish a clinical diagnosis.

Data access requires permission from the study custodians. Keep all derived outputs in an authorized environment. See [data handling](SECURITY.md) and [how to cite the software](CITATION.cff).
