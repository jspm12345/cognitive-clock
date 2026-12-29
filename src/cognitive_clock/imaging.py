"""Voxelwise CAG regressions and an independent audit of archived t maps."""

from importlib.util import find_spec
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from .data import check, load_config, read_linked
from .statistics import basis, dummies, residual, zscore

REGIONS = ("Frontal", "Temporal", "Parietal", "Occipital", "Cingulate", "Insula",
           "Subcortical", "Cerebellum")
AREA_COLUMNS = ("region", "label", "AD", "AD_L", "AD_R", "FTD", "FTD_L", "FTD_R")


def voxelwise(voxels, y, z, block=8000):
    """CAG ~ intercept + covariates + voxel, processed in blocks of columns."""
    q = basis(z)
    yr = residual(y, q)
    df = len(y)-q.shape[1]-1
    check(df > 0 and voxels.shape[0] == len(y), "Image model dimension error")
    beta = np.empty(voxels.shape[1])
    t = np.empty_like(beta)
    for start in range(0, len(beta), block):
        j = slice(start, start+block)
        x = residual(np.asarray(voxels[:, j], dtype=float), q)
        ss = np.einsum("ij,ij->j", x, x)
        check((ss > 0).all(), "Constant or missing voxel inside mask")
        beta[j] = (yr@x)/ss
        rss = yr@yr-beta[j]**2*ss
        t[j] = beta[j]/np.sqrt(rss/df/ss)
    return dict(beta=beta, t=t, df=df)


def map_stats(t, df):
    check(np.isfinite(t).all() and df > 0, "Unusable t statistics")
    p = 2*stats.t.sf(abs(t), df)
    q = stats.false_discovery_control(p)
    atrophy = (t < 0) & (q < .05)
    eta = t**2/(t**2+df)
    return q, atrophy, eta


def atlas_grid(mask, affine):
    """Use the locally installed atlas in its native orientation, no interpolation."""
    import nibabel as nib
    module = find_spec("atlasreader")
    check(module is not None, "Install the optional MRI dependencies first")
    directory = Path(module.submodule_search_locations[0]) / "data/atlases"
    atlas = nib.load(directory/"atlas_neuromorphometrics.nii.gz")
    labels = pd.read_csv(directory/"labels_neuromorphometrics.csv")
    transform = np.linalg.inv(atlas.affine) @ affine
    check(np.allclose(transform, transform.round()), "Expected an integer atlas transformation")
    ijk = np.column_stack(np.where(mask))
    xyz = (ijk @ transform[:3, :3].T + transform[:3, 3]).round().astype(int)
    inside = ((xyz >= 0) & (xyz < atlas.shape)).all(axis=1)
    result = np.zeros(len(xyz), int)
    result[inside] = np.asarray(atlas.dataobj)[tuple(xyz[inside].T)]
    return result, dict(zip(labels["index"].astype(int), labels.name))


def anatomy(name, spec):
    if not name or any(s in name for s in spec["exclude"]):
        return "Excluded", "Other tissue or unlabeled", ""
    parts = name.split("_")
    side = {"Left": "L", "Right": "R"}.get(parts[0], "")
    if side:
        parts = parts[1:]
    code = parts[0]
    if len(parts) > 1 and parts[1][0].islower():
        parts = parts[1:]
    area = " ".join(w for w in parts if w not in ("Exterior", "Proper")).capitalize()
    for region, codes in spec["groups"].items():
        if code in codes or any(a in name for a in codes if len(a) > 4):
            return region, area, side
    raise ValueError("Unclassified region "+name)


def area_table(raw):
    table = pd.DataFrame(raw)
    if table.empty:
        return pd.DataFrame(columns=AREA_COLUMNS)
    wide = table.groupby(["region", "area", "side", "dx"]).count_voxels.sum().unstack(
        ["dx", "side"], fill_value=0)
    summaries = []
    for region in [*REGIONS, "Excluded"]:
        if region not in wide.index.get_level_values(0):
            continue
        entries, others = [], {"AD": 0, "FTD": 0}
        for label, record in wide.loc[region].iterrows():
            row = dict(region=region, label=label)
            for dx in ("AD", "FTD"):
                left, right, mid = [int(record.get((dx, s), 0)) for s in ("L", "R", "")]
                row.update({dx: left+right+mid, dx+"_L": left, dx+"_R": right})
            if region == "Excluded" or max(row["AD"], row["FTD"]) >= 50:
                entries.append(row)
            else:
                for dx in others:
                    others[dx] += row[dx]
        summaries.extend(sorted(entries, key=lambda entry: -entry["AD"]-entry["FTD"]))
        if any(others.values()):
            summaries.append(dict(region=region, label="Other areas (<50 voxels each)", **others))
    output = pd.DataFrame(summaries, columns=AREA_COLUMNS)
    output.loc[output.region == "Excluded", ["AD_L", "AD_R", "FTD_L", "FTD_R"]] = np.nan
    return output


def imaging(directory, data, people, fit, destination, refit=False):
    """Read an aligned voxel matrix or a frozen map from the specified analysis."""
    import nibabel as nib
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    grid = read_linked(directory, "gm")
    mask, affine = grid["mask"], grid["affine"]
    atlas, labels = atlas_grid(mask, affine)
    spec = load_config("regions")
    overview, areas, quality = [], [], []
    for group in ("AD", "FTD"):
        scans = read_linked(directory, "scans_"+group)
        ix = scans["rows"]
        check(np.all(data.diagnosis[ix] == group) and fit.analyzed[ix].all()
              and len(ix) == len(np.unique(ix)), "Unaligned MRI sample")
        z = np.column_stack([np.ones(len(ix)), zscore(data.age[ix]), people["sex"][ix] == 2,
                             zscore(scans["tiv"]), zscore(people["education"][ix]),
                             *dummies(people["site"][ix]), zscore(scans["quality"][:, 0])])
        if refit:
            x = np.load(Path(directory)/("voxels_"+group+".npy"), mmap_mode="r", allow_pickle=False)
            check(x.shape == (len(ix), int(mask.sum())), "Incorrect masked image matrix")
            fields = voxelwise(x, fit.gap[ix], z)
        else:
            fields = read_linked(directory, "maps_"+group)
        t, df = fields["t"], int(fields["df"])
        check(len(t) == mask.sum() and df == len(ix)-np.linalg.matrix_rank(z)-1,
              "Map and design are incompatible")
        q, keep, eta = map_stats(t, df)
        overview.append(dict(dx=group, origin="refit" if refit else "archive", n=len(ix),
                             df=df, tested=len(t), significant=(q < .05).sum(),
                             atrophy=keep.sum(), median_eta2=np.median(eta[keep]) if keep.any() else np.nan))
        for name, values in [("t_atrophy", np.where(keep, -t, 0.)), ("q", q)]:
            image = np.zeros(mask.shape, dtype=np.float32)
            image[mask] = values
            nib.save(nib.Nifti1Image(image, affine), destination/f"{name}_{group}.nii.gz")
        for k, count in zip(*np.unique(atlas[keep], return_counts=True)):
            region, label, side = anatomy(labels.get(k, "") if k else "", spec)
            areas.append(dict(region=region, area=label, side=side, dx=group, count_voxels=count))
        site = pd.DataFrame(scans["quality"], columns=["IQR", "NCR", "ICR"])
        groups = list(site.groupby([data.country[ix], people["site"][ix]]))
        for (country, center), subset in groups + [(("All sites", ""), site)]:
            record = dict(diagnosis=group, country=country, site=center, n=len(subset))
            for name in ("IQR", "NCR", "ICR"):
                record[name+"_mean"], record[name+"_sd"] = subset[name].mean(), subset[name].std()
            quality.append(record)
    return pd.DataFrame(overview), area_table(areas), pd.DataFrame(quality)
