"""Finish one private five-fold study after the manually launched pilot. No retries of submissions."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from abus_classification.mask_study import main

HERE = Path(__file__).resolve().parent


def execute(out, root, accounts):
    from verify import verify
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    source = (HERE / "run.py").read_text()
    owners = json.loads((Path.home() / ".kaggle/owners.json").read_text())
    slug, = meta["dataset_sources"]
    assert slug == "tdsc-abus2023-trainval" and meta["is_private"] and not meta["kernel_sources"]
    meta["dataset_sources"] = [owners[slug] + "/" + slug]
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    deadline = time.monotonic() + 24*3600
    for batch in ((1,), (2, 3), (4, 5)):
        pending = set(batch)
        while pending:
            if time.monotonic() > deadline:
                raise TimeoutError("Study exceeded 24 hours")
            for fold in sorted(pending):
                name = f"abus-mask-fold{fold}-v01"
                who, token = accounts[(fold+1) % 2]
                ref = who + "/" + name
                directory = out / name
                directory.mkdir(exist_ok=True)
                marker = directory / "submitted"
                def cli(*args):
                    return subprocess.run(["kaggle", "kernels", *args], text=True, capture_output=True,
                                          env=dict(os.environ, KAGGLE_API_TOKEN=token), timeout=600)
                if fold != 1 and not marker.exists():
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp)
                        code = source.replace("fold = 1\n", f"fold = {fold}\n")
                        assert code != source
                        (path / "run.py").write_text(code)
                        (path / "kernel-metadata.json").write_text(json.dumps(dict(meta, id=ref, title=name)))
                        marker.touch(exist_ok=False)
                        result = cli("push", "-p", tmp)
                        if result.returncode or "version 1 successfully pushed" not in result.stdout + result.stderr:
                            raise RuntimeError(f"Check fold {fold} submission manually")
                        marker.write_text(hashlib.sha256(code.encode()).hexdigest())
                        print(time.ctime(), fold, "submitted", flush=True)
                    continue
                r = cli("status", ref)
                status = re.search(r"KernelWorkerStatus\.([A-Z_]+)", r.stdout)
                if r.returncode or status is None:
                    print(time.ctime(), fold, "status unavailable", flush=True)
                    continue
                state = status[1]
                print(time.ctime(), fold, state, flush=True)
                if state in ("QUEUED", "RUNNING", "PENDING", "INITIALIZING"):
                    continue
                if state != "COMPLETE":
                    raise RuntimeError(f"Fold {fold} stopped: {state}")
                tag = f"zhou2021_fold{fold}_seed0"
                if not (directory / "verified").exists():
                    if cli("output", ref, "-p", str(directory)).returncode:
                        raise RuntimeError(f"Fold {fold} download failed")
                    verify(directory, root, fold)
                    (directory / "verified").touch()
                paired = directory / (tag + "_paired.npz")
                shutil.copyfile(paired, out / paired.name)
                pending.remove(fold)
            if pending:
                time.sleep(180)
    main(out)
    print(time.ctime(), "analysis complete", flush=True)


if __name__ == "__main__":
    # Private local configuration, one token path and kernel owner per profile.
    profiles = json.loads(Path(sys.argv[3]).read_text())
    accounts = [(name, Path(token).read_text().strip()) for name, token in profiles]
    assert len(accounts) == 2 and accounts[0][0] != accounts[1][0]
    execute(Path(sys.argv[1]), Path(sys.argv[2]), accounts)
