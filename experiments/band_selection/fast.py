"""Fixed-schedule trainer (no early stopping, last-epoch score). Reuses UNet, augment, class weights from the repo's train.py.
usage: fast.py <channels> <epochs> <seed> [key=value ...]   keys: model(unet|resnet34), lr, weights(sqrt|none), jitter, wd, width, tag"""
import sys, json, time, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # the repo root
sys.path.insert(0, str(Path(REPO) / "src"))
from pathlib import Path
from dataset import HyperDriveDataset, class_weights
import train as T
HERE = Path(__file__).parent
ch, epochs, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
opt = dict(lr=1e-3, weights="sqrt", smin=0.9, smax=1.25, jitter=0.0, wd=1e-4, width=32, tag="", drop=0.2, model="unet")
for a in sys.argv[4:]:
    k, v = a.split("="); opt[k] = v if k in ("weights", "tag", "model") else float(v)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
dev = torch.device("cuda")

class Block(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = None if (stride == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x)))))
        return F.relu(y + (x if s.downsample is None else s.downsample(x)))

class ResUNet(nn.Module):
    """U-Net with a ResNet-34 encoder (ImageNet weights). First layer for N channels = mean RGB filter copied N times, scaled 3/N."""
    def __init__(s, cin, ncls, pretrained=True):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); s.bn1 = nn.BatchNorm2d(64)
        def layer(i, o, n, st): return nn.Sequential(Block(i, o, st), *[Block(o, o, 1) for _ in range(n - 1)])
        s.layer1 = layer(64, 64, 3, 1); s.layer2 = layer(64, 128, 4, 2); s.layer3 = layer(128, 256, 6, 2); s.layer4 = layer(256, 512, 3, 2)
        if pretrained:
            sd = torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet34-b627a593.pth", model_dir=str(HERE / "weights"))
            miss = s.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=True)
        if cin != 3:
            w = s.conv1.weight.data.mean(1, keepdim=True).repeat(1, cin, 1, 1) * (3.0 / cin)
            s.conv1 = nn.Conv2d(cin, 64, 7, 2, 3, bias=False); s.conv1.weight.data = w
        def up(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                           nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        s.d4 = up(512 + 256, 256); s.d3 = up(256 + 128, 128); s.d2 = up(128 + 64, 64); s.d1 = up(64 + 64, 64); s.d0 = up(64, 32)
        s.head = nn.Conv2d(32, ncls, 1)
    def forward(s, x):
        c1 = F.relu(s.bn1(s.conv1(x))); c2 = s.layer1(F.max_pool2d(c1, 3, 2, 1)); c3 = s.layer2(c2); c4 = s.layer3(c3); c5 = s.layer4(c4)
        u = lambda a: F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False)
        y = s.d4(torch.cat([u(c5), c4], 1)); y = s.d3(torch.cat([u(y), c3], 1)); y = s.d2(torch.cat([u(y), c2], 1)); y = s.d1(torch.cat([u(y), c1], 1))
        return s.head(s.d0(u(y)))

def cached(split):
    f = HERE / f"cache_{split}.npz"
    if not f.exists():
        ds = HyperDriveDataset(split, "rgb+hsi", six=True, border=1, flip=False)
        X = np.stack([ds[i][0].numpy().astype(np.float16) for i in range(len(ds))]); M = np.stack([ds[i][1].numpy().astype(np.uint8) for i in range(len(ds))])
        np.savez(f, X=X, M=M)
    d = np.load(f); return d["X"], d["M"]
sel = {"rgb": slice(0, 3), "hsi": slice(3, 36), "rgb+hsi": slice(0, 36)}.get(ch) or [3 + int(b) for b in ch.split(",")]
Xtr, Mtr = cached("train"); Xva, Mva = cached("val")
Xtr = torch.from_numpy(np.ascontiguousarray(Xtr[:, sel])); Xva = torch.from_numpy(np.ascontiguousarray(Xva[:, sel]))
Mtr = torch.from_numpy(Mtr); Mva = torch.from_numpy(Mva)
T.SCALES = (opt["smin"], opt["smax"])
if opt["model"] == "resnet34": model = ResUNet(Xtr.shape[1], 6).to(dev)
else: model = T.UNet(Xtr.shape[1], 6, width=int(opt["width"]), dropout=opt["drop"]).to(dev)
w = class_weights("train", six=True).to(dev) if opt["weights"] == "sqrt" else None
loss_fn = nn.CrossEntropyLoss(weight=w, ignore_index=255)
optim = torch.optim.AdamW(model.parameters(), lr=opt["lr"], weight_decay=opt["wd"])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)
scaler = torch.amp.GradScaler()
NAMES = ["Dirt", "Gravel", "Paved", "GrassVeg", "Obst", "Sky"]
@torch.no_grad()
def evaluate(X, M):
    model.eval(); conf = torch.zeros(6, 6, dtype=torch.long); tot = 0; nb = 0
    for s in range(0, len(X), 8):
        x = X[s:s + 8].to(dev).float(); m = M[s:s + 8].to(dev).long()
        with torch.autocast("cuda"): lg = model(x)
        tot += loss_fn(lg.float(), m).item(); nb += 1
        conf += T.confusion(lg.argmax(1), m, 6).cpu()
    r = T.scores(conf, NAMES); r["loss"] = tot / nb; r["conf"] = conf.tolist(); return r
hist = []; t0 = time.time(); n = len(Xtr)
for ep in range(1, epochs + 1):
    model.train(); perm = torch.randperm(n); tl = 0; nb = 0
    for s in range(0, n - 7, 8):
        i = perm[s:s + 8]; x = Xtr[i].to(dev).float(); m = Mtr[i].to(dev).long()
        flip = torch.rand(8, device=dev) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x); m = torch.where(flip[:, None, None], m.flip(-1), m)
        if opt["jitter"] > 0:
            x = x * (1 + opt["jitter"] * torch.randn(8, x.shape[1], 1, 1, device=dev)) + opt["jitter"] * torch.randn(8, x.shape[1], 1, 1, device=dev)
        x, m = T.augment(x, m)
        with torch.autocast("cuda"): loss = loss_fn(model(x).float(), m)
        optim.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(optim); scaler.update()
        tl += loss.item(); nb += 1
    sched.step()
    v = evaluate(Xva, Mva); hist.append(dict(epoch=ep, train_loss=round(tl / nb, 4), val_loss=round(v["loss"], 4), val_miou=round(v["miou"], 4)))
    if ep % 10 == 0 or ep == epochs: print(hist[-1], round(time.time() - t0), "s", flush=True)
tr = evaluate(Xtr, Mtr)
name = f"{opt['model']}_{ch.replace('+','_').replace(',','-')}_e{epochs}_s{seed}{opt['tag']}"
out = dict(name=name, opt=opt, secs=round(time.time() - t0), final_val=v, final_train=tr, best_val=max(h["val_miou"] for h in hist),
           mean_last5=float(np.mean([h["val_miou"] for h in hist[-5:]])), hist=hist)
(HERE / f"run_{name}.json").write_text(json.dumps(out))
torch.save(model.state_dict(), HERE / f"run_{name}.pt")
print(f"RESULT {name}: {out['secs']}s final val mIoU {v['miou']:.4f} acc {v['pixel_acc']:.4f} | mean last5 {out['mean_last5']:.4f} best {out['best_val']:.4f} | train mIoU {tr['miou']:.4f}", flush=True)
print("  val IoU", v["iou"], flush=True)
