"""Build the list of band-subset runs from ranking.json. usage: make_queue.py 3 5 [10]   -> subsets.json and queue_all.txt"""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).parent
R = json.loads((HERE / "ranking.json").read_text())
ks = [int(a) for a in sys.argv[1:]]
f = HERE / "subsets.json"; subs = json.loads(f.read_text()) if f.exists() else {}
for k in ks:
    subs[f"pi{k}"] = {"k": k, "method": "top-k by permutation importance", "sets": [sorted(R["rank_single"][:k])] * 3}
    subs[f"grp{k}"] = {"k": k, "method": "one band from each of the k most important groups", "sets": [sorted(R["group_reps"][:k])] * 3}
    subs[f"even{k}"] = {"k": k, "method": "evenly spaced", "sets": [[int(b) for b in np.round(np.linspace(0, 32, k))]] * 3}
    subs[f"rand{k}"] = {"k": k, "method": "random (a different set per seed)",
                        "sets": [sorted(int(b) for b in np.random.default_rng(1000 + 10 * k + s).choice(33, k, replace=False)) for s in range(3)]}
f.write_text(json.dumps(subs, indent=1))
lines, seen = [], set()
for seed in range(3):
    for name, d in subs.items():
        bands = ",".join(map(str, d["sets"][seed]))
        if (bands, seed) in seen: continue          # two methods picked the same bands: train once
        seen.add((bands, seed)); lines.append(f"{bands} {seed}")
with open(HERE / "queue_all.txt", "w", newline="\n") as q: q.write("\n".join(lines) + "\n")   # LF only: the shell script reads this file
for n, d in subs.items(): print(n, d["sets"] if n.startswith("rand") else d["sets"][0])
print(len(lines), "runs in queue")
