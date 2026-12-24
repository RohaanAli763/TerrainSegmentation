"""Rank the 33 HSI bands by permutation importance on the TRAIN split, using the three trained 33-band pretrained models.
Bands 0-23 = VNIR, 24-32 = SWIR. Writes ranking.json. Val is scored too, for information only (not used to choose bands)."""
import sys, json, numpy as np, torch
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # the repo root
sys.path.insert(0, str(Path(REPO) / "src"))
import train as T
from models import ResUNet, HERE
dev = torch.device("cuda"); NB = 33; NG = 10; REPS = 3
def load(split):
    d = np.load(HERE / f"cache_{split}.npz"); return torch.from_numpy(np.ascontiguousarray(d["X"][:, 3:36])), torch.from_numpy(d["M"])
Xtr, Mtr = load("train"); Xva, Mva = load("val")
models = []
for s in range(3):
    m = ResUNet(NB, 6, pretrained=False).to(dev); m.load_state_dict(torch.load(HERE / f"run_resnet34_hsi_e150_s{s}.pt")); m.eval(); models.append(m)

# ---- groups of similar bands: average-linkage clustering on correlation between bands (train pixels) ----
g = torch.Generator().manual_seed(0)
flat = Xtr[torch.randperm(len(Xtr), generator=g)[:120]].float().permute(1, 0, 2, 3).reshape(NB, -1)[:, ::37]
corr = np.corrcoef(flat.numpy())
groups = [[b] for b in range(NB)]
while len(groups) > NG:
    best = (-2, 0, 1)
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            c = corr[np.ix_(groups[i], groups[j])].mean()
            if c > best[0]: best = (c, i, j)
    _, i, j = best; groups[i] = sorted(groups[i] + groups[j]); del groups[j]
groups.sort()

@torch.no_grad()
def miou(model, X, M, bands=None, perm=None):
    conf = torch.zeros(6, 6, dtype=torch.long)
    for s in range(0, len(X), 16):
        x = X[s:s + 16].clone()
        if bands is not None: x[:, bands] = X[perm[s:s + 16]][:, bands]      # take these bands from another frame
        with torch.autocast("cuda"): p = model(x.to(dev).float()).argmax(1)
        conf += T.confusion(p, M[s:s + 16].to(dev).long(), 6).cpu()
    return T.scores(conf, list("abcdef"))["miou"]

def importance(X, M, sets):
    out = np.zeros((len(models), len(sets)))
    for mi, model in enumerate(models):
        base = miou(model, X, M)
        for r in range(REPS):
            perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(100 + r))
            for si, b in enumerate(sets): out[mi, si] += (base - miou(model, X, M, b, perm)) / REPS
        print("model", mi, "base", round(base, 4), flush=True)
    return out
single = importance(Xtr, Mtr, [[b] for b in range(NB)])
group = importance(Xtr, Mtr, groups)
single_val = importance(Xva, Mva, [[b] for b in range(NB)])
res = dict(groups=groups, corr=corr.round(3).tolist(),
           single_train=single.mean(0).tolist(), single_train_per_model=single.tolist(),
           group_train=group.mean(0).tolist(), group_train_per_model=group.tolist(),
           single_val=single_val.mean(0).tolist())
rank = [int(b) for b in np.argsort(-single.mean(0))]
grank = [int(i) for i in np.argsort(-group.mean(0))]
reps = [max(groups[i], key=lambda b: single.mean(0)[b]) for i in grank]      # best single band of each group, groups in order of importance
res.update(rank_single=rank, rank_groups=grank, group_reps=[int(b) for b in reps])
(HERE / "ranking.json").write_text(json.dumps(res, indent=1))
print("groups", groups); print("single rank", rank); print("single drop", np.round(single.mean(0)[rank], 3))
print("group rank", [groups[i] for i in grank]); print("group drop", np.round(group.mean(0)[grank], 3)); print("group reps", reps)
print("val rank (info)", [int(b) for b in np.argsort(-single_val.mean(0))])
