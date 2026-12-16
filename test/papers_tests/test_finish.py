from pathlib import Path
from types import SimpleNamespace
import json


def test_pilot_before_followup(tmp_path, monkeypatch):
    here = Path(__file__).resolve().parents[2] / "kaggle" / "mask-study"
    monkeypatch.syspath_prepend(str(here))
    import finish
    import verify
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle/owners.json").write_text('{"tdsc-abus2023-trainval":"owner"}')
    order = []
    def fake(args, **kwargs):
        if args[2] == "push":
            kernel = Path(args[-1])
            meta = json.loads((kernel / "kernel-metadata.json").read_text())
            assert meta["is_private"] and meta["dataset_sources"] == ["owner/tdsc-abus2023-trainval"]
            assert order and order[0] == 1
            assert meta["id"].startswith(kwargs["env"]["KAGGLE_API_TOKEN"] + "/")
            return SimpleNamespace(returncode=0, stdout="Kernel version 1 successfully pushed", stderr="")
        if args[2] == "output":
            fold = args[3].split("fold")[1][0]
            (Path(args[-1]) / f"zhou2021_fold{fold}_seed0_paired.npz").touch()
        return SimpleNamespace(returncode=0, stdout="KernelWorkerStatus.COMPLETE")
    monkeypatch.setattr(finish.subprocess, "run", fake)
    monkeypatch.setattr(finish.time, "sleep", lambda _: None)
    monkeypatch.setattr(verify, "verify", lambda directory, root, fold: order.append(fold))
    monkeypatch.setattr(finish, "main", lambda _: order.append("analysis"))
    finish.execute(tmp_path, tmp_path, [("A", "A"), ("B", "B")])
    assert order == [1, 2, 3, 4, 5, "analysis"]
