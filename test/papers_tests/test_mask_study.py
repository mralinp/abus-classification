import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from abus_classification.mask_study import agreement, discrimination, geometry, pair, report, scores, FEATURES


def test_masks():
    grid = np.indices((80, 24, 80))
    truth = ((grid - np.array([40, 12, 40])[:, None, None, None])**2).sum(0) < 36
    volume = np.random.default_rng(0).random(truth.shape)
    row = pair(volume, truth, truth)
    assert row["dice"] == 1 and row["hd95"] == 0
    for key in FEATURES:
        assert np.isfinite(row["ref_" + key])
        assert np.isclose(row["ref_" + key], row["pred_" + key])
    miss = geometry(truth, np.zeros_like(truth))
    assert miss["dice"] == 0 and np.isnan(miss["hd95"])


def test_paired_analysis(monkeypatch):
    import abus_classification.mask_study as study
    rng = np.random.default_rng(4)
    y = np.arange(130) < 75
    df = pd.DataFrame(dict(y=y, fold=0, ref_edge=False, pred_edge=False, dice=1., hd95=0.))
    for i, (_, held) in enumerate(study.folds(y, np.arange(130), 0), 1):
        df.loc[held, "fold"] = i
    for key in FEATURES:
        df["ref_" + key] = df["pred_" + key] = rng.normal(size=130)
    monkeypatch.setattr(study, "FOLD_HASH", study.hashlib.sha256(df.fold.to_numpy(np.uint8).tobytes()).hexdigest())
    p = scores(df)
    auc = discrimination(y, p)
    assert np.allclose(auc["primary"], 0)
    assert np.isclose(auc["ref_sp90"][0], roc_auc_score(y, p.ref_sp90))
    assert np.allclose(agreement(y[None].astype(float), y[None].astype(float)), 1)
    df.loc[0, "pred_radial"] = np.nan
    p = scores(df)
    assert p.pred_radial.iloc[0] == 75 / 130
    assert len(report(df, p)) == 51
    with pytest.raises(ValueError):
        scores(df.iloc[::-1])
