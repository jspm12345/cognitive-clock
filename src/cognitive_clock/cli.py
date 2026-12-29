"""Run the individual analysis stages and record the execution environment."""

import argparse
import importlib.metadata
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .data import (Cohort, ROOT, check, digest, ensure_outside, load_config,
                   participants, save_json)

STAGES = ("core", "descriptives", "associations", "discrimination", "comparison", "diagnosis", "sensitivity",
          "validation", "matched", "omissions", "permutations", "bbag", "imaging")


def write(folder, name, frame):
    frame.to_csv(folder/(name+".csv"), index=False, encoding="utf-8", float_format="%.15g")


def environment():
    deps = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib", "nibabel", "atlasreader")
    versions = {"python": platform.python_version()}
    for dep in deps:
        try:
            versions[dep] = importlib.metadata.version(dep)
        except importlib.metadata.PackageNotFoundError:
            versions[dep] = None
    return versions


def run_paths(args):
    directory, output = ensure_outside(args.input), ensure_outside(args.output)
    check(directory.is_dir(), "The study input directory does not exist")
    check(not output.is_relative_to(directory) and not directory.is_relative_to(output),
          "Use separate input and output folders")
    check(not output.exists() or not any(output.iterdir()), "Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    return directory, output


def estimate_clock(args, directory, output, data, spec, shap=True):
    """Use the identical estimator and the same fold-specific imputations for both commands."""
    from .imputation import cache, create_cache
    from .model import fit_clock

    source = directory/"imputed.npz"
    if args.from_scratch or not source.is_file():
        source = output/"caches/imputed.npz"
        create_cache(data, spec, directory, source, args.jobs)
    matrices = cache(data, spec, directory, source)
    print("Fitting the cognitive clock in eligible CN", flush=True)
    fit = fit_clock(data, spec, matrices, shap=shap)
    return fit, matrices


def record_flow(output, data, fit):
    flow = dict(input=len(data.age), eligible=int(fit.eligible.sum()), excluded=int(data.excluded.sum()),
                analyzed=int(fit.analyzed.sum()), age_bias_slope=fit.slope, intercept=fit.intercept)
    save_json(output/"flow.json", flow)


def clock(args):
    """Fit the study clock and compute cognitive age gaps without any downstream outcomes."""
    from .model import accuracy

    directory, output = run_paths(args)
    spec = load_config()
    data = Cohort.read(directory, spec)
    eligible = data.task_count(spec) >= spec["min_tasks"]
    cn = (data.diagnosis == "CN") & eligible
    check(np.bincount(data.fold[cn], minlength=spec["folds"]).min() > 0,
          "Each fold needs eligible CN participants")
    check(np.all(~data.excluded | cn), "Post-fit exclusions must be eligible CN")
    keep = cn & ~data.excluded
    check(keep.sum() > 1 and np.ptp(data.age[keep]) > 0, "Need variation in analyzed CN ages")
    start = time.monotonic()
    info = dict(status="started", model=spec["name"], versions=environment(), steps=["clock"],
                input_digest=digest(directory/"cohort.npz"),
                specification_digest=digest(ROOT/"config/clock.json"),
                cached_main=(directory/"imputed.npz").is_file() and not args.from_scratch,
                keep_predictions=bool(args.keep_predictions))
    save_json(output/"run.json", info)
    fit, _ = estimate_clock(args, directory, output, data, spec, shap=False)
    record_flow(output, data, fit)
    stats = accuracy(data.age[keep], fit.prediction[keep], reps=0)
    stats.update({dx.lower(): int((fit.analyzed & (data.diagnosis == dx)).sum())
                  for dx in ("CN", "AD", "FTD")})
    save_json(output/"clock_metrics.json", stats)
    if args.keep_predictions:
        np.savez_compressed(output/"predictions.npz", pred=fit.prediction, gap=fit.gap,
                            eligible=fit.eligible, analyzed=fit.analyzed)
    info.update(status="complete", elapsed_seconds=round(time.monotonic()-start, 2))
    save_json(output/"run.json", info)
    print("Clock fit complete. Treat all outputs as restricted.", flush=True)


def reproduce(args):
    from .associations import Targets, country_indicators, individual
    from .clinical import cdr_audit, describe, group_contrasts
    from .comparators import biological, cognition
    from .diagnosis import diagnostic_overlap
    from .discrimination import panel, conventional
    from .domains import domain_tables, performance
    from .incremental import compare
    from .model import inspect_folds
    from .sensitivity import (education_profile, main_findings, matched_subsets, random_omissions,
                              scenarios)
    from .strata import difference_by_country, difference_by_sex, profiles, sex_analyses
    from .validation import Validation

    directory, output = run_paths(args)
    steps = set(STAGES) if "all" in args.steps else set(args.steps)
    steps.add("core")
    if steps & {"sensitivity", "validation", "matched", "omissions", "bbag"}:
        steps.add("associations")
    if "validation" in steps:
        steps.add("comparison")
    spec = load_config()
    data = Cohort.read(directory, spec)
    people = participants(directory, data)
    source = directory/"imputed.npz"
    info = dict(status="started", model=spec["name"], versions=environment(), steps=sorted(steps),
                bootstrap=args.bootstrap, simulations=args.simulations, permutations=args.permutations,
                input_digest=digest(directory/"cohort.npz"),
                specification_digest=digest(ROOT/"config/clock.json"),
                cached_main=source.is_file() and not args.from_scratch,
                imaging="voxel_refit" if args.refit_mri else "archived_maps",
                curves=bool(args.curves), keep_predictions=bool(args.keep_predictions),
                recompute_all_imputations=args.from_scratch)
    save_json(output/"run.json", info)
    start = time.monotonic()
    fit, matrices = estimate_clock(args, directory, output, data, spec)
    cdr = cdr_audit(data, people, fit)
    save_json(output/"clinical_checks.json", cdr)
    check(not cdr["differs_from_exclusions"], "Review post-fit CDR exclusions")
    record_flow(output, data, fit)
    write(output, "performance", performance(data, people, fit, args.bootstrap))
    write(output, "fold_checks", inspect_folds(data, fit, spec))
    for name, frame in domain_tables(data, people, fit, spec).items():
        write(output, name, frame)
    sample, delta = describe(data, people, fit, spec, args.bootstrap)
    write(output, "sample", sample)
    write(output, "cliff", delta)
    write(output, "group_contrasts", group_contrasts(data, people, fit.gap, fit.analyzed))
    write(output, "education", education_profile(data, people, fit))
    write(output, "subset_profiles", profiles(data, people, fit, spec))
    if args.keep_predictions:
        np.savez_compressed(output/"predictions.npz", pred=fit.prediction, gap=fit.gap,
                            eligible=fit.eligible, analyzed=fit.analyzed, contributions=fit.contributions)
    if "descriptives" in steps:
        from .source_table import table1
        write(output, "table1", table1(directory, data, people, fit))
    if "associations" in steps:
        print("Refitting individual and country models", flush=True)
        targets = Targets.read(directory, data)
        assoc = individual(data, people, targets, fit.gap, fit.analyzed)
        main = main_findings(assoc)
        assoc.insert(1, "label", assoc.variable.map(load_config("labels")))
        write(output, "associations", assoc)
        write(output, "primary_findings", main)
        national = pd.read_csv(directory/"national.csv")
        write(output, "national", country_indicators(data, people, fit, national))
    if steps & {"comparison", "discrimination", "diagnosis"}:
        outcomes, sources = biological(data, directory)
        scores = cognition(data, people, fit, spec, matrices[-1])
    if "discrimination" in steps:
        print("Computing 120 age-adjusted ROC analyses", flush=True)
        results, curves = panel(data, fit, outcomes, sources, args.bootstrap, curves=args.curves)
        write(output, "aauc", results)
        if args.curves:
            write(output, "roc_points", curves)
    if "comparison" in steps:
        separate, joint = compare(data, people, fit, scores, outcomes)
        write(output, "figure6", separate)
        write(output, "incremental", joint)
        write(output, "cognitive_aauc", conventional(data, scores, fit.analyzed, args.bootstrap))
    if "diagnosis" in steps:
        first, second = diagnostic_overlap(directory, data, fit, scores, outcomes, args.bootstrap)
        write(output, "diagnostic_access", first)
        write(output, "diagnostic_subsets", second)
    check_fits = Validation(data, spec, directory, output, args.jobs, args.from_scratch)
    if "sensitivity" in steps:
        print("Checking sensitivity to task availability, sample composition and adjustment", flush=True)
        results = scenarios(data, people, fit, spec, targets, matrices, check_fits.inability_as_missing(), main)
        for name, frame in zip(["sensitivity", "sensitivity_summary", "robustness"], results):
            write(output, name, frame)
        write(output, "sex_contrasts", difference_by_sex(results[0]))
        write(output, "country_contrasts", difference_by_country(results[0]))
        sex_tables = sex_analyses(data, people, fit, national, args.bootstrap)
        for name, frame in zip(["sex_aauc", "sex_group_contrasts", "sex_national"], sex_tables):
            write(output, name, frame)
    if "validation" in steps:
        print("Refitting six geographic and fifteen stratified splits", flush=True)
        gap, geo, pooled, deltas = check_fits.country_validation(fit, args.bootstrap)
        write(output, "heldout_country", geo)
        write(output, "heldout_aauc", deltas)
        save_json(output/"pooled.json", pooled)
        corrected = dict(scores, CAG=gap)
        write(output, "heldout_cognitive_aauc", conventional(data, corrected, fit.analyzed, args.bootstrap))
        write(output, "heldout_associations", individual(data, people, targets, gap, fit.analyzed))
        _, joint = compare(data, people, fit, corrected, outcomes)
        write(output, "heldout_incremental", joint)
        splits, detail = check_fits.splits(fit, people, targets, main)
        write(output, "splits", splits)
        write(output, "split_associations", detail)
    for name, fn in (("matched", matched_subsets), ("omissions", random_omissions)):
        if name in steps:
            print("Repeating size-matched samples for "+name, flush=True)
            positional = ((data, people, fit, targets, main, spec) if name == "matched" else
                          (directory, data, people, targets, fit, main))
            result = fn(*positional, reps=args.simulations)
            write(output, name, result)
    if "permutations" in steps:
        from .permutation import age_permutation
        print("Refitting the age model with permuted labels", flush=True)
        obs, null = age_permutation(data, fit, matrices, spec, args.permutations, workers=args.workers)
        write(output, "permutation", obs)
        write(output, "permutation_null", null)
    if "bbag" in steps:
        from .bbag import variants
        print("Refitting five biobehavioral age models", flush=True)
        write(output, "bbag", variants(directory, data, people, fit, targets))
    if "imaging" in steps:
        from .imaging import imaging
        print("Analyzing MRI from "+("subject voxels" if args.refit_mri else "archived maps"), flush=True)
        result = imaging(directory, data, people, fit, output/"maps", args.refit_mri)
        for name, table in zip(["imaging", "regions", "quality"], result):
            write(output, name, table)
    info.update(status="complete", elapsed_seconds=round(time.monotonic()-start, 2))
    save_json(output/"run.json", info)
    print("Completed. Treat all outputs as restricted.", flush=True)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Synthetic smoke test. No study inputs needed.")
    standalone = sub.add_parser("clock", help="Fit the clock and calculate CAG for an authorized cohort")
    run = sub.add_parser("reproduce", help="Run study analyses on authorized local data")
    for command in (standalone, run):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="New external folder")
        command.add_argument("--jobs", type=positive, default=8, help="Imputation threads")
        command.add_argument("--keep-predictions", action="store_true", help="Write restricted row-level arrays")
        command.add_argument("--from-scratch", action="store_true", help="Ignore imputation caches")
    run.add_argument("--steps", choices=(*STAGES, "all"), nargs="+", default=["core"])
    run.add_argument("--bootstrap", default=2000, type=positive)
    run.add_argument("--simulations", default=500, type=positive)
    run.add_argument("--permutations", default=1000, type=positive)
    run.add_argument("--workers", type=positive, default=1, help="Concurrent age permutations")
    run.add_argument("--curves", action="store_true", help="Include ROC curve coordinates")
    run.add_argument("--refit-mri", action="store_true", help="Use aligned subject voxel matrices")
    verify = sub.add_parser("verify", help="Compare a completed run with aggregate reference values")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import demo
        demo()
    elif args.command == "clock":
        clock(args)
    elif args.command == "verify":
        from .verification import verify_results
        verify_results(ensure_outside(args.directory))
    else:
        reproduce(args)
