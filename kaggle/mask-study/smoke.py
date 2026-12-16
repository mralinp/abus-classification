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
model = MultiTaskVNet().cuda().eval()
x = torch.zeros(1,1,128,64,80,device="cuda")
with torch.no_grad():
    a = model(x)[0]
    torch.save(model.state_dict(), "/tmp/model.pt")
    b = MultiTaskVNet().cuda().eval()
    b.load_state_dict(torch.load("/tmp/model.pt",weights_only=True))
    torch.testing.assert_close(a,b(x)[0])
torch.save({"epoch":1,"probe":a.mean().cpu()}, "probe.pt")
Path("probe.sha256").write_text(hashlib.sha256(Path("probe.pt").read_bytes()).hexdigest())
print("smoke passed")
