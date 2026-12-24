"""Score the finished baseline models (all bands / RGB / both) on the TEST split. Writes test_results.json."""
import sys, json, glob, numpy as np, torch
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # the repo root
sys.path.insert(0, str(Path(REPO) / "src"))
from dataset import HyperDriveDataset
import train as T
from models import ResUNet, HERE
dev = torch.device("cuda"); N = ["Dirt", "Gravel", "Paved", "GrassVeg", "Obst", "Sky"]
f = HERE / "cache_test.npz"
if not f.exists():
    ds = HyperDriveDataset("test", "rgb+hsi", six=True, border=1, flip=False)
    np.savez(f, X=np.stack([ds[i][0].numpy().astype(np.float16) for i in range(len(ds))]), M=np.stack([ds[i][1].numpy().astype(np.uint8) for i in range(len(ds))]))
d = np.load(f); X = torch.from_numpy(d["X"]); M = torch.from_numpy(d["M"]); print("test frames", len(X))
def four(c):
    g = [[0, 1, 2], [3], [4], [5]]; c4 = np.array([[c[np.ix_(i, j)].sum() for j in g] for i in g])
    return float(np.mean(np.diag(c4) / (c4.sum(0) + c4.sum(1) - np.diag(c4))))
out = {}
for p in sorted(glob.glob(str(HERE / "run_*_e150_s?.pt"))):
    name = p.split("run_")[-1][:-3]; model_name, rest = name.split("_", 1); ch = rest.rsplit("_e150", 1)[0]
    if ch == "rgb": sel = list(range(3))
    elif ch == "hsi": sel = list(range(3, 36))
    elif ch == "rgb_hsi": sel = list(range(36))
    else: sel = [3 + int(b) for b in ch.split("-")]
    m = (ResUNet(len(sel), 6, pretrained=False) if model_name == "resnet34" else T.UNet(len(sel), 6, width=32, dropout=0.2)).to(dev)
    m.load_state_dict(torch.load(p)); m.eval(); conf = torch.zeros(6, 6, dtype=torch.long)
    with torch.no_grad():
        for s in range(0, len(X), 8):
            with torch.autocast("cuda"): pr = m(X[s:s + 8][:, sel].to(dev).float()).argmax(1)
            conf += T.confusion(pr, M[s:s + 8].to(dev).long(), 6).cpu()
    r = T.scores(conf, N); out[name] = dict(miou=r["miou"], acc=r["pixel_acc"], iou=r["iou"], miou4=four(conf.numpy().astype(float)), conf=conf.tolist())
    print(f"{name:34s} test mIoU {r['miou']:.3f} acc {r['pixel_acc']:.3f} 4cls {out[name]['miou4']:.3f}", flush=True)
(HERE / "test_results.json").write_text(json.dumps(out))
