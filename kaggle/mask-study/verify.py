"""Check a downloaded private fold against its checkpoint and original development images."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nrrd
import torch

from abus_classification.data.lesion_cache import patch
from abus_classification.mask_study import FOLD_HASH, REVISION, geometry
from abus_classification.protocol import folds


def verify(directory, root, fold):
    frames = []
    for split in ("Train", "Validation"):
        folder = root / split
        frames.append(pd.read_csv(folder / "labels.csv").assign(folder=folder))
    rows = pd.concat(frames).sort_values("case_id")
    np.testing.assert_array_equal(rows.case_id, np.arange(130))
    y = (rows.label == "M").to_numpy(dtype=int)
    assignment = np.zeros(130, np.uint8)
    for i, (_, held) in enumerate(folds(y, np.arange(130), 0), 1):
        assignment[held] = i
    assert hashlib.sha256(assignment.tobytes()).hexdigest() == FOLD_HASH
    tag = f"zhou2021_fold{fold}_seed0"
    ckpt = directory / (tag + ".pt")
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == ckpt.with_suffix(".sha256").read_text().strip()
    assert torch.load(ckpt, map_location="cpu", weights_only=True)["epoch"] == 100
    with np.load(directory / (tag + "_paired.npz")) as d:
        assert d["seed"] == 0 and d["fold"] == fold and d["revision"] == REVISION
        np.testing.assert_array_equal(d["case"], np.flatnonzero(assignment == fold))
        np.testing.assert_array_equal(d["train"], np.flatnonzero(assignment != fold))
        np.testing.assert_array_equal(d["y"], y[d["case"]])
        vol, truth, pred = d["vol"], d["truth"], d["pred"]
        assert truth.shape == pred.shape == vol.shape == (26, 128, 64, 80)
        assert truth.dtype == pred.dtype == bool
        stats = []
        for i, case in enumerate(d["case"]):
            row = rows.iloc[case]
            mask = nrrd.read(row.folder / row.mask_path.replace(chr(92), "/"))[0]
            np.testing.assert_array_equal(d["shape"][i], mask.shape)
            np.testing.assert_allclose(d["centre"][i], np.argwhere(mask).mean(0))
            if i in (0, 12, 25):
                image = nrrd.read(row.folder / row.data_path.replace(chr(92), "/"))[0]
                v, m = patch(image, mask)
                np.testing.assert_array_equal(truth[i], m)
                np.testing.assert_allclose(vol[i], v, atol=0.001)
            stats.append(geometry(truth[i], pred[i]))
    np.testing.assert_allclose([s["dice"] for s in stats], np.load(directory / (tag + "_test.npz"))["dice"], atol=1e-6)
    print("Verified fold", fold, len(stats), "pairs")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
