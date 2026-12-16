"""Paired contour study. Run with a private directory containing the five *_paired.npz files."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from abus_classification.data.lesion_cache import ISO, PATCH
from abus_classification.features.shape_descriptor.malignancy_signs import line_field, line_summary, radial_lines
from abus_classification.features.shape_descriptor.shape_descriptors import lb_spectrum
from abus_classification.features.tan.spiculation import coronal_spiculation_map
from abus_classification.lb_invariance import largest_component
from abus_classification.lb_stability import surface
from abus_classification.protocol import folds
from abus_classification.utils.spacing import TDSC_DEPTH_AXIS

SPACING = (ISO,) * 3
FEATURES = ["size", "radial", "sp90", "lb1", "lb20"]
MODELS = {"size": ["size"], "radial": ["size", "radial"], "sp90": ["size", "sp90"],
          "spectrum": ["size", "lb1", "lb20"]}
FOLD_HASH = "7e0be5153e3d5cbcb5a96a65f9d605334dd6dea2a42172851b2badc12779e1c9"
REVISION = "4c88b1c4c83a45bde6e0794d05d7033c756b80e6"


def geometry(truth, pred):
    if not truth.any():
        raise ValueError("Empty reference")
    dice = 2 * (truth & pred).sum() / (truth.sum() + pred.sum())
    edges = [m ^ ndimage.binary_erosion(m) for m in (truth, pred)]
    distances = [ndimage.distance_transform_edt(~a)[b] for a, b in (edges, edges[::-1])] if pred.any() else []
    return dict(dice=dice, hd95=ISO * np.percentile(np.concatenate(distances), 95) if distances else np.nan)


def pair(volume, truth, pred):
    image = volume.astype(np.float32) * 255
    theta, strength = line_field(image, SPACING, TDSC_DEPTH_AXIS)
    spic = coronal_spiculation_map(image, SPACING, TDSC_DEPTH_AXIS)
    row = geometry(truth, pred)
    for condition, raw in (("ref", truth), ("pred", pred)):
        mask = largest_component(raw)
        row[condition + "_edge"] = any(np.take(raw, [0, -1], axis=i).any() for i in range(3))
        row[condition + "_components"] = ndimage.label(raw, np.ones((3, 3, 3)))[1]
        values = np.full(5, np.nan)
        if mask.any():
            size = mask.sum() * ISO**3
            lines = radial_lines(theta, strength, mask, SPACING, TDSC_DEPTH_AXIS)
            values[:3] = np.log(size), line_summary(lines, 0)["radial"], np.percentile(spic[mask], 90)
            try:
                mesh, _ = surface(mask, SPACING, size**(1/3))
                if mesh.is_watertight and len(mesh.vertices) > 21:
                    values[3:] = lb_spectrum(mesh, 21)[[1, 20]]
            except (ValueError, RuntimeError) as exc:
                print(condition, "mesh failure", exc, flush=True)
        row.update(zip([condition + "_" + key for key in FEATURES], values))
    return row


def read_fold(path, fold):
    with np.load(path) as data:
        case, train = data["case"], data["train"]
        if (data["fold"] != fold or data["seed"] != 0 or data["revision"] != REVISION
                or len(case) != 26 or not np.array_equal(np.sort(np.r_[case, train]), np.arange(130))
                or any(data[k].shape != (26, *PATCH) for k in ("vol", "truth", "pred"))):
            raise ValueError(f"Invalid fold {fold}")
        vol, truth, pred = data["vol"], data["truth"], data["pred"]
        if pred.dtype != bool or truth.dtype != bool or not np.isfinite(vol).all():
            raise ValueError("Invalid volume or masks")
        rows = [dict(case=c, fold=fold, y=y, **pair(v, t, p))
                for c, y, v, t, p in zip(case, data["y"], vol, truth, pred, strict=True)]
    return pd.DataFrame(rows)


def scores(df):
    y = df.y.to_numpy()
    if not np.array_equal(df.index, np.arange(130)) or set(y) != {0, 1} or y.sum() != 75:
        raise ValueError("Expected 130 distinct consecutive cases and 75 positives")
    if hashlib.sha256(df.fold.to_numpy(np.uint8).tobytes()).hexdigest() != FOLD_HASH:
        raise ValueError("Fold manifest mismatch")
    result = pd.DataFrame(index=df.index)
    for i, (train, held) in enumerate(folds(y, df.index.to_numpy(), 0), 1):
        if not np.array_equal(held, np.flatnonzero(df.fold == i)):
            raise ValueError("Label/fold mismatch")
        for name, features in MODELS.items():
            ref = df[["ref_" + key for key in features]].to_numpy()
            fit = train[np.isfinite(ref[train]).all(axis=1)]
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(ref[fit], y[fit])
            for condition in ("ref", "pred"):
                x = df[[condition + "_" + key for key in features]].to_numpy()
                valid = held[np.isfinite(x[held]).all(axis=1)]
                col = condition + "_" + name
                result.loc[held, col] = y[train].mean()
                if len(valid):
                    result.loc[valid, col] = model.predict_proba(x[valid])[:, 1]
    return result


def agreement(x, z):
    # Two-way random effects, single measurement, absolute agreement.
    n = x.shape[1]
    between = 2 * ((x + z) / 2).var(axis=1, ddof=1)
    residual = (x - z).var(axis=1, ddof=1) / 2
    bias = n * (x - z).mean(axis=1)**2 / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        icc = (between - residual) / (between + residual + 2 * (bias - residual) / n)
        a, b = [rankdata(v, axis=1) - (n + 1)/2 for v in (x, z)]
        rho = (a*b).sum(1) / np.sqrt((a*a).sum(1) * (b*b).sum(1))
    return rho, icc


def draws(y):
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    return np.vstack((np.arange(len(y)), np.hstack([rng.choice(g, (2000, len(g))) for g in groups])))


def discrimination(y, predictions):
    idx = draws(y)
    positive = y[idx] == 1
    n = y.sum()
    if n == 0 or n == len(y):
        raise ValueError("Both classes required")
    out = {}
    for col, p in predictions.items():
        ranks = rankdata(p.to_numpy()[idx], axis=1)
        out[col] = ((ranks * positive).sum(1) - n*(n+1)/2) / (n*(len(y)-n))
    for name in MODELS:
        out[name] = out["pred_" + name] - out["ref_" + name]
    out["primary"] = out["radial"] - out["sp90"]
    return out


def report(df, p):
    rows = []
    def add(group, key, values, n):
        low, high = np.nanpercentile(values[1:], [2.5, 97.5])
        rows.append(dict(group=group, measure=key, n=n, estimate=values[0], low=low, high=high))
    for label, keep in [("all", np.ones(len(df), bool)), ("interior", ~(df.ref_edge | df.pred_edge))]:
        for key, values in discrimination(df.y[keep].to_numpy(), p[keep]).items():
            add(label, key, values, keep.sum())
    for key in FEATURES:
        x, z = [df[c + key].to_numpy() for c in ("ref_", "pred_")]
        valid = np.isfinite(x) & np.isfinite(z)
        if valid.sum() < 2:
            rows.append(dict(group=key, measure="insufficient pairs", n=valid.sum()))
            continue
        idx = draws(df.y[valid].to_numpy())
        for stat, values in zip(("rho", "icc"), agreement(x[valid][idx], z[valid][idx])):
            add(key, stat, values, valid.sum())
        for col in ("ref_size", "dice", "hd95"):
            ok = valid & np.isfinite(df[col])
            rows.append(dict(group=key, measure="change vs " + col, n=ok.sum(),
                             estimate=spearmanr(abs(x[ok]-z[ok]), df[col][ok]).statistic))
    return pd.DataFrame(rows)


def main(folder):
    tables = []
    for i in range(1, 6):
        path = folder / f"zhou2021_fold{i}_seed0_paired.npz"
        table = read_fold(path, i)
        table.to_csv(path.with_suffix(".csv"), index=False)
        tables.append(table)
    df = pd.concat(tables).set_index("case").sort_index()
    quality = df.assign(empty=df.pred_components == 0, disconnected=df.pred_components > 1,
                        missing_spectrum=df.pred_lb20.isna(), missing_radial=df.pred_radial.isna())
    quality.groupby("fold").agg(cases=("y", "size"), mean_dice=("dice", "mean"), median_hd95=("hd95", "median"),
                                empty=("empty", "sum"), disconnected=("disconnected", "sum"),
                                ref_edge=("ref_edge", "sum"), pred_edge=("pred_edge", "sum"),
                                missing_spectrum=("missing_spectrum", "sum"),
                                missing_radial=("missing_radial", "sum")).to_csv(folder / "quality.csv")
    p = scores(df)
    p.to_csv(folder / "scores.csv")
    report(df, p).to_csv(folder / "summary.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
