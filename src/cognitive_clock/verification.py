"""Compare an authorized run with manuscript-level checks. No raw data are read."""

import json
import numpy as np
import pandas as pd

from .data import ROOT, check


def verify_results(directory):
    def read(file):
        return json.loads(file.read_text(encoding="utf-8"))

    def csv(name):
        return pd.read_csv(directory/(name+".csv"))

    run = read(directory/"run.json")
    check(run["status"] == "complete", "Run is not complete")
    expected = read(ROOT/"reference/benchmarks.json")
    flow = read(directory/"flow.json")
    if run["steps"] == ["clock"]:
        stats = read(directory/"clock_metrics.json")
        values = {k: flow[k] for k in ("input", "eligible", "excluded", "analyzed")}
        values.update({k: stats[k] for k in ("cn", "ad", "ftd")})
        values.update(cn_r2=stats["R2"], cn_mae=stats["MAE"], cn_age_slope=1+flow["age_bias_slope"])
        targets = {k: expected["core"][k] for k in values}
        return compare_checks({"clock": values}, {"clock": targets}, ["clock"])
    perf = csv("performance").query("subset == 'All'").iloc[0]
    sample = csv("sample").query("country == 'All'").set_index("diagnosis")
    screen = csv("fold_checks")
    found = {"core": dict(input=flow["input"], eligible=flow["eligible"], excluded=flow["excluded"],
                          analyzed=flow["analyzed"], cn=sample.n["CN"], ad=sample.n["AD"],
                          ftd=sample.n["FTD"], fully_observed=sample.fully_observed.sum(),
                          imputed=sample.n.sum()-sample.no_imputation.sum(),
                          worst=sample.n.sum()-sample.no_worst.sum(), cn_r2=perf.R2, cn_mae=perf.MAE,
                          cn_age_slope=1+flow["age_bias_slope"],
                          cn_screen_all=screen.all_training_folds_pass.sum(),
                          cn_screen_stable=screen.same_as_full.sum(),
                          domains=csv("domain").domain.nunique())}
    if "descriptives" in run["steps"]:
        table = csv("table1").query("diagnosis == 'Overall'").set_index("variable")
        found["descriptives"] = table.n.to_dict()
    if "associations" in run["steps"]:
        assoc, nat = csv("associations"), csv("national")
        found["associations"] = dict(tests=len(assoc), significant=(assoc.q < .05).sum(),
                                     primary=len(csv("primary_findings")), national_n=nat.n.min(),
                                     clusters=nat.clusters.min(), national_tests=len(nat),
                                     national_significant=(nat.q < .05).sum())
    if "discrimination" in run["steps"]:
        d = csv("aauc")
        solo = d[d.comparator == "none"].set_index("contrast").CAG_AAUC
        found["discrimination"] = dict(models=len(d), paired=d.p.notna().sum(), **solo.to_dict())
    if "comparison" in run["steps"]:
        j = csv("incremental")
        c = csv("cognitive_aauc")
        ad = c.query("contrast == 'AD_vs_CN' and comparator == 'MMSE'").iloc[0]
        found["comparison"] = dict(separate=len(csv("figure6")), joint=len(j),
                                   cognitive_pairs=len(c), delta_mmse_ad=ad.delta, dark=(j.code == 2).sum(),
                                   light=(j.code == 1).sum(), other=(j.code == 0).sum())
    if "diagnosis" in run["steps"]:
        d = csv("diagnostic_subsets")
        k = d.query("status == 'high_vs_normal_ptau'").iloc[0]
        found["diagnosis"] = dict(overlap_models=len(d), high_ptau_aauc=k.AAUC,
                                  eligible_controls=k.n_CN, common_age_controls=k.support_CN)
    if "sensitivity" in run["steps"]:
        counts = csv("robustness").classification.value_counts().to_dict()
        counts.update(csv("sensitivity_summary").set_index("scenario").retained.to_dict())
        sex = csv("sex_contrasts")
        country = csv("country_contrasts")
        counts.update(country_tests=country.q_Q.notna().sum(), country_significant=(country.q_Q < .05).sum())
        counts.update(sex_tests=len(sex), sex_significant=(sex.q < .05).sum(),
                      sex_national=len(csv("sex_national")), sex_aauc=len(csv("sex_aauc")),
                      lowest_sex_q=sex.q.min())
        found["sensitivity"] = counts
    if "validation" in run["steps"]:
        pool = read(directory/"pooled.json")
        h = csv("heldout_cognitive_aauc")
        ftd = h.query("contrast == 'FTD_vs_CN' and comparator == 'MMSE'").iloc[0]
        found["validation"] = dict(countries=len(csv("heldout_country")), r2=pool["R2"], mae=pool["MAE"],
                                   heldout_tests=len(csv("heldout_associations")),
                                   heldout_aauc_count=len(h), heldout_delta_mmse_ftd=ftd.delta,
                                   random_splits=(csv("splits").version == "refit").sum(),
                                   heldout_incremental=(csv("heldout_incremental").code == 2).sum())
    if "permutations" in run["steps"]:
        a = csv("permutation").query("population == 'original_eligible'").iloc[0]
        found["permutations"] = dict(eligible=a.n, original_r2=a.R2, reps=a.permutations,
                                     exceed=a.at_least_as_high)
    if "bbag" in run["steps"]:
        table = csv("bbag")
        found["bbag"] = dict(versions=table.version.nunique(), models=len(table),
                            n=table.groupby("version").n.sum().min())
    if "imaging" in run["steps"]:
        m = csv("imaging").set_index("dx")
        found["imaging"] = dict(tested=m.tested.min(), ad_atrophy=m.atrophy["AD"],
                                ftd_atrophy=m.atrophy["FTD"], ad_n=m.n["AD"], ftd_n=m.n["FTD"])
    if "matched" in run["steps"]:
        found["matched"] = dict(models=len(csv("matched")), reps=run["simulations"])
    if "omissions" in run["steps"]:
        d = csv("omissions")
        found["omissions"] = dict(countries=d.omitted.nunique(), reps=d.iteration.nunique(),
                                  primary=d.groupby(["omitted", "iteration"]).size().min())
    return compare_checks(found, expected, run["steps"])


def compare_checks(found, expected, steps):
    checks, errors = 0, []
    for stage in steps:
        for key, target in expected[stage].items():
            checks += 1
            value = found[stage].get(key, np.nan)
            if not np.isclose(value, target, atol=1e-8, rtol=0):
                errors.append(f"{stage}.{key} expected {target}, got {value}")
    check(not errors, "\n".join(errors))
    label = "stage" if len(steps) == 1 else "stages"
    print(f"PASS | {checks} aggregate benchmarks across {len(steps)} {label}.")
    return checks
