# Preparing authorized inputs

Access to the original study and to derived individual data requires authorization from the data custodians. Use an approved storage location outside the repository. Never put a data directory, source identifiers or an identifier crosswalk in Git.

The public interface starts with a **cleaned and harmonized** cognitive matrix, the study codebook and aligned phenotypes. The institutional export, instrument scoring, site harmonization, DNA methylation processing, other teams' clock derivations and MRI segmentation precede this interface. Acquire these inputs through the study team. The repository cannot infer missing test codes or derive a clinical diagnosis.

## Clock only

The standalone preparation step reads a directory with two tables. This command requires no biomarker, imaging or symptom data.

| File | Required columns |
| --- | --- |
| `cohort.csv` | `study_key`, `age`, `diagnosis`, `country`, `excluded` and the 79 measure fields in [clock.json](../config/clock.json) |
| `unable.csv` | `study_key` and an inability indicator for each of the 79 measure fields |

Use the field definitions and encoding below. The exclusion flag is applied only to summaries after fitting and calibration. Supply the authorized post-fit exclusions for ReDLat. Set the flag to zero for participants retained in reporting. The standalone command trusts the supplied flag. The full article workflow checks it against the clinical records.

```console
python scripts/prepare.py /secure/exports /secure/inputs --clock-only
python run.py clock --input /secure/inputs --output /secure/clock
```

Preparation writes only `cohort.npz`. The resulting input can also be replaced by the complete study bundle. Both commands use the same cognitive matrix. The 17 measures used for age prediction are listed in the [clock specification](clock.md). The extra cognitive measurements provide information for imputation.

## Preparing the full study inputs

Use UTF-8 CSV files with a header row, a period as decimal separator, and blank, `NA` or `NaN` for missing values. Convert data collection sentinel values to missing before packing. Use a temporary pseudonymous `study_key` of string type in each participant table. Preserve the original row order of `cohort.csv`. It determines the folds, seeded bootstrap samples and seeded model fits. Other wide participant files are reordered to match it. Supply one row per participant, including participants without that modality.

```console
python scripts/prepare.py /secure/exports /secure/input
python run.py reproduce --input /secure/input --output /secure/results
```

Use an empty destination. The packer drops the linking key and writes numeric, Boolean or Unicode arrays. Row alignment remains sensitive. Files are bound to the bytes of the packed cohort via a SHA-256 digest. A digest detects accidental mixing of cohorts. It cannot verify the origin of a score.

| File | Columns and coding |
| --- | --- |
| `cohort.csv` | `study_key`, `age` in years, `diagnosis` in CN, AD or FTD, `country`, `site`, `sex` (1 female, 2 male, blank unknown), `education` in years, `mmse` total, `cdr_global`, six CDR boxes, `excluded` (0 or 1) and all 79 measure keys from [clock.json](../config/clock.json) |
| CDR boxes in that file | `memory`, `orientation`, `judgment`, `community`, `home`, `personal_care` in the order used to reconstruct the box sum |
| `unable.csv` | `study_key` and the 79 measure keys. Use 1 for documented inability to perform a test with no observed score. Use 0 for all other cells, including ordinary missing scores. |
| `excluded` in the cohort | Post-fit flag for eligible CN with a positive recorded global CDR or a zero global CDR inconsistent with the prespecified box rule. The clinical audit checks the supplied flag. |

Task availability is assessed **before** assigning a worst score or imputing. An observed value or documented inability contributes information. Count each core task once, even when it contributes several scores. At least nine of the 12 core tasks are required. Total mini-SEA contributes to age prediction as a thirteenth task and is excluded from that availability count. Inability receives a fixed score only where the configuration specifies a worst value.

## Optional inputs by stage

### Source-sample descriptives

The `descriptives` stage uses `panel.csv` and a separate `source.csv` with the row key and the fields in [source_table.py](../src/cognitive_clock/source_table.py). Include the three observed T-ADLQ percentage scores, the complete GAD-7 total, `BBAG_source` at the availability stage, untransformed `AB40`, `AB42` and `AB42_40`, the 15 scored binary GDS items and 12 NPI-Q presence and severity pairs. An absent symptom scores zero. A present symptom needs severity 1–3. An unknown response is missing. The total requires information across all 12 domains.

The descriptive BBAG field records availability by link to the source sample. The paired BBAG field in `panel.csv` additionally requires agreement on age and diagnosis. This distinction accounts for a difference of three records before applying other eligibility criteria.

For a separate refit of NPI-Q factors, also supply `factors.csv`. This is the original reference frame in its own order, with `study_key`, `diagnosis` and the 12 binary presence fields (the entries in `PRESENCE`). Unknown values must be treated as missing. Participants outside the cognitive cohort can contribute to this reference frame. The factor fit uses complete AD and FTD records. These presence indicators differ from the 12 severity scores used for the total.

### Associations and resampling

`targets.csv` is a long table. Each row contains `study_key`, `variable`, `dx`, `x`, `oos`, `reference_mean` and `reference_sd`. Use the exact variable and stratum pairs in [targets.json](../config/targets.json). Each subject may have a row for their diagnostic group and additional rows for DEM (AD or FTD) or ALL. Leave out unavailable measurements. Each pair must have a single positive reference SD and a single reference mean. These are the original analysis scales, retained across exclusions and sensitivities. `oos` is the out-of-sample brain age source indicator (0 or 1). Set it to zero for measures without a source adjustment.

Provide analysis-scale predictors in `x`. Examples include the MMSE deficit (30 minus total), CDR sum of six boxes, the complete 15-item GDS score, scored functional and symptom scales, oriented social constructs, source-defined age gaps and oriented epigenetic residuals. Use natural logs for the two p-tau markers, NfL and GFAP. Preserve the study orientation of the amyloid measures. [Labels](../config/labels.json) identify the reported measures. No person-level biomarker or outcome is imputed by the CAG pipeline.

`national.csv` has one row per country and indicator. Provide `country`, `indicator`, `family` and `standardized_value`, with the original disadvantage orientation and canonical mean and SD. The sensitivity stage also needs `women_value` and `men_value` from the corresponding canonical sex-specific reference scales. The reference scales precede the final exclusions. The nine indicators form five thematic families. Country names must match the cohort. The historical omissions use Argentina, Brazil, Chile, Colombia, Mexico and Peru.

The optional `resampling.npz` preserves the historical random stream for the matched country omissions. It contains `identity`, `target` (zero-based index into the target plan, or −1 for archived ancillary outcomes) and `layout` (one row of ordered cohort indices per target, padded with −1). The historical procedure consumed random draws for additional outcomes. Without this file the program repeats the same design on the final target list and labels the new stream in `omissions.csv`.

### Biological panels and diagnostic overlap

`panel.csv` is a wide table used by the discrimination, comparison, diagnosis and validation stages. Include `study_key`, the 23 original epigenetic scores named in the epigenetic block of [targets.json](../config/targets.json), `BBAG`, `BAG_structural`, `BAG_funct`, `source_BAG_structural`, `source_BAG_funct`, `p-tau217`, `p-tau181`, `NfL`, `GFAP` and `oriented_ratio`. The source columns distinguish IN from OOS. Leave source blank when a BAG is unavailable. Supply positive plasma concentrations in their original units and the amyloid ratio in its analysis orientation. The code log-transforms the four concentrations, fits the age trend separately for each epigenetic score and reverses the intrinsic-capacity residual. The paired ROC and joint analyses build their own intersections.

`diagnosis.csv` adds the binary flags `MMSE`, `UDS`, `STMB`, `mini_SEA` and `complete_assessment` to the key. These record access to test information at diagnosis (1 available, 0 unavailable, blank unknown). They are different from test completion in the research battery.

### BBAG variants

`bbag.csv` contains the comparator training frame in its own original order. It may include people outside the CAG cohort. Supply `study_key`, `diagnosis`, `age`, `sex`, `education`, `FAQ`, `MMSE`, `diabetes`, `hypertension`, `heart`, `vision` and `hearing` using the comparator study coding. The analysis replaces FAQ with 35 minus FAQ. It links scores back on the key and checks both age and diagnosis. The five variants retain the same full-feature complete sample.

### Imaging

Supply `gm.npz` with a three-dimensional Boolean gray-matter `mask` and 4 × 4 `affine`. For each of AD and FTD, supply `scans_AD.csv` or `scans_FTD.csv` with `study_key`, `TIV`, `IQR`, `NCR` and `ICR` in image-row order. Only the corresponding imaging subset belongs in this file.

The default mode also requires `maps_AD.npz` and `maps_FTD.npz`, each containing a signed vector `t` in Boolean mask order and scalar residual degrees of freedom `df`. For a voxelwise refit, provide `voxels_AD.npy` and `voxels_FTD.npy` in the prepared directory and use `--refit-mri`. These memory-mapped matrices must have one row per scan in exactly the order above, one column per masked voxel, and identical mask geometry. Validate this alignment in the imaging environment before fitting. The packer does not copy multi-gigabyte image matrices.

## Caches

Each imputation cache contains five fold-specific matrices and one final matrix. The loader checks the cohort, imputer definition, folds, training mask, inability treatment and preservation of observed entries. The primary file is `imputed.npz` in the input directory. Optional scenario caches go in `validation/`. Run with `--from-scratch` to regenerate all required matrices in the restricted output tree. The command never overwrites the input directory. Caches, predictions, bootstrap outputs, image files and derived tables remain restricted.
