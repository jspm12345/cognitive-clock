"""Pack restricted, pseudonymized study exports. Input order defines the fold assignment."""

from pathlib import Path
import numpy as np
import pandas as pd

from .data import Cohort, check, digest, ensure_outside, load_config, make_folds
from .associations import Targets, dx_mask
from .comparators import BRAIN, PLASMA
from .bbag import COLUMNS
from .source_table import PRESENCE, SOURCE_FIELDS

ID = "study_key"


def read_table(path):
    return pd.read_csv(path, dtype={ID: "string"}, float_precision="round_trip", keep_default_na=False,
                       na_values=["", "NA", "NaN"])


def aligned(frame, keys):
    check(frame[ID].notna().all() and frame[ID].is_unique, "Missing or duplicate row key")
    check(len(keys) == len(frame) and frame[ID].isin(keys).all(), "Participant key mismatch")
    return frame.set_index(ID).reindex(keys)


def pack(source, destination, *, clock_only=False):
    source, output = ensure_outside(source), ensure_outside(destination)
    check(not source.is_relative_to(output) and not output.is_relative_to(source),
          "Use separate input and output directories")
    check(not output.exists() or not any(output.iterdir()), "Choose an empty destination")
    output.mkdir(parents=True, exist_ok=True)
    spec = load_config()
    df = read_table(source/"cohort.csv")
    keys = pd.Index(df[ID])
    df = aligned(df, keys)
    features = list(spec["measures"])
    unavailable = aligned(read_table(source/"unable.csv"), keys)[features]
    check(unavailable.isin([0, 1]).all().all(), "Inability mask must be binary")
    check(df["excluded"].isin([0, 1]).all(), "Exclusions must be binary")
    metadata = ["diagnosis", "country"] if clock_only else ["diagnosis", "country", "site"]
    check(df[metadata].notna().all().all(), "Missing study metadata")
    dx = df.diagnosis.to_numpy(str)
    cohort = Cohort(df[features].to_numpy(float), unavailable.to_numpy(bool), df.age.to_numpy(float),
                    dx, df.country.to_numpy(str), df.excluded.to_numpy(bool),
                    make_folds(dx, spec["seed"], spec["folds"]), np.array(features))
    cohort.validate(spec)
    np.savez_compressed(output/"cohort.npz", **vars(cohort))
    if clock_only:
        return len(keys)
    identity = digest(output/"cohort.npz")

    def write(name, **arrays):
        check(all(not np.asarray(x).dtype.hasobject for x in arrays.values()), "Object array")
        np.savez_compressed(output/(name+".npz"), identity=identity, **arrays)

    pcols = ["sex", "education", "mmse", "cdr_global"]
    boxes = ["memory", "orientation", "judgment", "community", "home", "personal_care"]
    write("participants", **{k: df[k].to_numpy(float) for k in pcols},
          site=df.site.to_numpy(str), cdr_items=df[boxes].to_numpy(float))

    if (source/"source.csv").is_file():
        table = aligned(read_table(source/"source.csv"), keys)
        write("source", **{k: table[k].to_numpy(float) for k in SOURCE_FIELDS})

    if (source/"factors.csv").is_file():
        raw = read_table(source/"factors.csv")
        check(raw[ID].notna().all() and raw[ID].is_unique, "Invalid reference frame linkage")
        selected = raw[raw.diagnosis.isin(["AD", "FTD", "CN"])]
        write("factors", presence=selected[PRESENCE].to_numpy(float),
              dx=selected.diagnosis.to_numpy(str), link=keys.get_indexer(selected[ID]))

    if (source/"targets.csv").is_file():
        table = read_table(source/"targets.csv")
        plan = load_config("targets")
        index = {(m["variable"], m["dx"]): i for i, m in enumerate(plan)}
        check(table[ID].isin(keys).all(), "Unmatched target row")
        check(not table.duplicated([ID, "variable", "dx"]).any(), "Duplicate target row")
        values = np.full((len(keys), len(plan)), np.nan)
        origin = np.zeros_like(values, bool)
        scales = np.full((len(plan), 2), np.nan)
        for (key, group), subset in table.groupby(["variable", "dx"], dropna=False):
            check((key, group) in index, "Unknown outcome or stratum")
            j = index[key, group]
            idx = keys.get_indexer(subset[ID])
            check(dx_mask(dx, group)[idx].all(), "Incompatible stratum")
            values[idx, j] = subset.x.to_numpy(float)
            check(subset.oos.isin([0, 1]).all(), "Source indicator must be binary")
            origin[idx, j] = subset.oos.to_numpy(bool)
            scale = subset[["reference_mean", "reference_sd"]].drop_duplicates()
            check(len(scale) == 1, "Nonunique reference scale")
            scales[j] = scale.iloc[0].to_numpy(float)
        write("targets", predictor=values, source=origin, scales=scales,
              variable=np.array([m["variable"] for m in plan]), dx=np.array([m["dx"] for m in plan]))
        Targets.read(output, cohort)
        national = read_table(source/"national.csv")
        fields = ["country", "indicator", "family", "standardized_value"]
        fields.extend(k for k in ("women_value", "men_value") if k in national)
        check(not national.duplicated(["country", "indicator"]).any(), "Duplicate national inputs")
        national[fields].to_csv(output/"national.csv", index=False)

    if (source/"panel.csv").is_file():
        panel = aligned(read_table(source/"panel.csv"), keys)
        epi = list(dict.fromkeys(m["variable"] for m in load_config("targets") if m["block"] == "epigenetic"))
        write("panel", epi=panel[epi].to_numpy(float), epi_names=np.array(epi),
              bbag=panel.BBAG.to_numpy(float), brain=panel[BRAIN].to_numpy(float),
              brain_source=panel[["source_"+k for k in BRAIN]].fillna("").to_numpy(str),
              plasma=panel[PLASMA].to_numpy(float), ratio=panel.oriented_ratio.to_numpy(float))

    if (source/"diagnosis.csv").is_file():
        available = aligned(read_table(source/"diagnosis.csv"), keys)
        write("diagnosis", access=available[["MMSE", "UDS", "STMB", "mini_SEA",
                                             "complete_assessment"]].to_numpy(float))

    if (source/"bbag.csv").is_file():
        raw = read_table(source/"bbag.csv")
        check(raw[ID].notna().all() and raw[ID].is_unique, "BBAG linkage is not one-to-one")
        fields = ["FAQ" if z == "reversed_FAQ" else z for z in COLUMNS]
        raw = raw[raw.diagnosis.isin(["CN", "AD", "FTD"])].dropna(subset=fields+["age"])
        write("bbag", raw=raw[fields].to_numpy(float), age=raw.age.to_numpy(float),
              dx=raw.diagnosis.to_numpy(str), link=keys.get_indexer(raw[ID]))

    if (source/"gm.npz").is_file():
        with np.load(source/"gm.npz", allow_pickle=False) as gm:
            write("gm", mask=gm["mask"].astype(bool), affine=gm["affine"])
        for group in ("AD", "FTD"):
            sample = read_table(source/f"scans_{group}.csv")
            check(sample[ID].is_unique and sample[ID].isin(keys).all(), "Invalid MRI linkage")
            idx = keys.get_indexer(sample[ID])
            check((dx[idx] == group).all(), "MRI diagnosis mismatch")
            write("scans_"+group, rows=idx, tiv=sample.TIV.to_numpy(float),
                  quality=sample[["IQR", "NCR", "ICR"]].to_numpy(float))
            fields = source/f"maps_{group}.npz"
            if fields.is_file():
                with np.load(fields, allow_pickle=False) as m:
                    write("maps_"+group, t=m["t"], df=m["df"])
    return len(keys)
