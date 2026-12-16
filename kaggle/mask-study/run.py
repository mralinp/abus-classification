from pathlib import Path
import hashlib, subprocess, sys
import torch
revision = "4c88b1c4c83a45bde6e0794d05d7033c756b80e6"
base = Path("/kaggle/input")
assert not list(base.rglob("Test"))
for split, count in [("Train", 100), ("Validation", 30)]:
    folder, = [p.parent for p in base.rglob("labels.csv") if p.parent.name == split]
    assert len(list((folder / "DATA").glob("*.nrrd"))) == count
    assert len(list((folder / "MASK").glob("*.nrrd"))) == count
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.__version__, revision, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pynrrd", "trimesh", "tdsc-abus2023-pytorch"], check=True)
subprocess.run(["git","clone","-q","--no-checkout","https://github.com/mralinp/abus-classification.git","/tmp/study"],check=True)
subprocess.run(["git","-C","/tmp/study","checkout","-q",revision],check=True)
sys.path.insert(0,"/tmp/study")
from abus_classification.papers.zhou2021.model import MultiTaskVNet
import numpy as np
import pandas as pd
import nrrd
from abus_classification.protocol import folds
from abus_classification.data.lesion_cache import patch
from abus_classification.papers.zhou2021.train import train_eval

fold = 1
tables = []
for split in ("Train", "Validation"):
    path, = [p for p in base.rglob("labels.csv") if p.parent.name == split]
    tables.append(pd.read_csv(path).assign(folder=path.parent))
rows = pd.concat(tables).sort_values("case_id")
assert np.array_equal(rows.case_id, np.arange(130)) and set(rows.label) == {"M", "B"}
y = (rows.label == "M").to_numpy(dtype=int)
assignment = np.zeros(len(rows), np.uint8)
for i, (_, held) in enumerate(folds(y, np.arange(len(y)), 0), 1):
    assignment[held] = i
assert hashlib.sha256(assignment.tobytes()).hexdigest() == "7e0be5153e3d5cbcb5a96a65f9d605334dd6dea2a42172851b2badc12779e1c9"
train, held = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
assert len(train) == 104 and len(held) == 26
volumes, masks, centres, shapes = [], [], [], []
for j, row in enumerate(rows.itertuples()):
    volume, mask = [nrrd.read(row.folder / p.replace(chr(92), "/"))[0] for p in (row.data_path, row.mask_path)]
    assert volume.shape == mask.shape and mask.any()
    centres.append(np.argwhere(mask).mean(0))
    shapes.append(mask.shape)
    v, m = patch(volume, mask)
    assert m.any()
    volumes.append(v)
    masks.append(m)
    if j % 10 == 0:
        print("patch", j, flush=True)
X = dict(vol=np.stack(volumes), mask=np.stack(masks))
tag = f"zhou2021_fold{fold}_seed0"
checkpoint = Path(tag + ".pt")
import shutil
for saved in base.rglob(checkpoint.name):
    assert not checkpoint.exists()
    assert hashlib.sha256(saved.read_bytes()).hexdigest() == saved.with_suffix(".sha256").read_text()
    shutil.copyfile(saved, checkpoint)
_, dice = train_eval(X, y, train, held, 100, 0, name=f"fold{fold}")
checkpoint.with_suffix(".sha256").write_text(hashlib.sha256(checkpoint.read_bytes()).hexdigest())
net = MultiTaskVNet().cuda().eval()
net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["net"])
predictions = []
with torch.no_grad():
    for pair in held.reshape(-1, 2):
        x = torch.as_tensor(X["vol"][pair], device="cuda", dtype=torch.float32)[:, None]
        first = net(x)[0].sigmoid()
        predictions.extend((net(x + first[:, None])[0] > 0).cpu().numpy())
pred = np.stack(predictions)
truth = X["mask"][held].astype(bool)
axes = (1, 2, 3)
np.testing.assert_allclose((2*(pred & truth).sum(axes)/(pred.sum(axes)+truth.sum(axes))).mean(), dice, atol=1e-6)
np.savez_compressed(tag + "_paired.npz", case=held, train=train, fold=fold, seed=0, revision=revision,
                    centre=np.array(centres)[held], shape=np.array(shapes)[held], pred=pred, truth=truth, vol=X["vol"][held], y=y[held])
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open("environment.txt", "w"), check=True)
