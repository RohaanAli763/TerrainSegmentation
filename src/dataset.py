"""PyTorch dataset over the cache written by preprocess.py, and the session split.

    from dataset import HyperDriveDataset
    train = HyperDriveDataset("train", channels="hsi")              # all 33 bands
    val = HyperDriveDataset("val", channels=[3, 10, 27])             # 3 chosen bands
    test = HyperDriveDataset("test", channels="rgb+hsi")             # 36 channels

Each item is (image, mask): image float32 (C, 256, 416), already normalised per frame;
mask int64 (256, 416) with 0..7 = hd.CLASS_NAMES and 255 = ignore
(use nn.CrossEntropyLoss(ignore_index=255)).

    HyperDriveDataset("train", "hsi", six=True, border=2)   # 6 classes, ignore class borders

six=True merges Grass+Vegetation and Dirt+Debris (clean.SIX_NAMES). The labels disagree
mostly on exactly those pairs: between near-identical photos, 37% of pairs differ in 10%+
of pixels with 8 classes and 4% with 6 (borders excluded, 19 Dec 2026). border=k ignores
pixels within k pixels of a class border, where labels and alignment are least reliable.

    python src/dataset.py      # print frames and class pixels per split (check after preprocessing)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import hyperdrive as hd
from clean import SIX_NAMES, SPLITS, prepare_mask
from preprocess import normalise

HSI_BANDS = 33
DEFAULT_ROOT = hd.REPO / "data" / "processed"


def frames(split: str, root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Rows of index.csv for one split, only frames with use = True."""
    table = pd.read_csv(Path(root) / "index.csv")
    table = table[table["session"].isin(SPLITS[split]) & table["use"]]
    return table.sort_values("frame").reset_index(drop=True)


def class_names(six: bool = False) -> list[str]:
    return SIX_NAMES if six else hd.CLASS_NAMES


def class_weights(split: str = "train", root: Path = DEFAULT_ROOT, six: bool = False) -> torch.Tensor:
    """Loss weights against class imbalance: 1 / sqrt(share of pixels), mean 1.

    A class with no pixels in the split gets weight 0.
    """
    counts = frames(split, root)[hd.CLASS_NAMES].sum().to_numpy(np.float64)
    if six:
        merged = np.zeros(len(SIX_NAMES))
        np.add.at(merged, prepare_mask(np.arange(len(counts), dtype=np.uint8), True, 0), counts)
        counts = merged
    weights = np.zeros_like(counts)
    present = counts > 0
    weights[present] = 1 / np.sqrt(counts[present] / counts.sum())
    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


class HyperDriveDataset(Dataset):
    """One item per aligned frame of a split.

    channels: "hsi" (33 bands), "rgb" (3), "rgb+hsi" (36), or a list of HSI band
    indices 0-32 (0-23 VNIR, 24-32 SWIR), e.g. the top bands from band selection.
    flip: random left-right flip (use for train only).
    in_memory: load every frame once at the start (faster epochs; train takes about 2 GB).
    limit: use only the first `limit` frames (quick tests).
    six, border: label options, see the top of this file. Default: 8 classes, no border.
    """

    def __init__(self, split: str, channels="hsi", root: Path = DEFAULT_ROOT,
                 flip: bool | None = None, in_memory: bool = False, limit: int | None = None,
                 six: bool = False, border: int = 0):
        self.root = Path(root)
        self.table = frames(split, self.root)
        if limit is not None:
            self.table = self.table.iloc[:limit]
        self.channels = channels
        self.six, self.border = six, border
        self.flip = (split == "train") if flip is None else flip
        if not isinstance(channels, str):
            bands = list(channels)
            if not bands or min(bands) < 0 or max(bands) >= HSI_BANDS:
                raise ValueError(f"band indices must be 0..{HSI_BANDS - 1}, got {bands}")
        elif channels not in ("hsi", "rgb", "rgb+hsi"):
            raise ValueError(f"unknown channels {channels!r}")
        self.cache = [self._load(i) for i in range(len(self))] if in_memory else None

    def __len__(self):
        return len(self.table)

    def num_channels(self) -> int:
        if not isinstance(self.channels, str):
            return len(self.channels)
        return {"hsi": HSI_BANDS, "rgb": 3, "rgb+hsi": 3 + HSI_BANDS}[self.channels]

    def _load(self, i):
        with np.load(self.root / f"{self.table['frame'][i]}.npz") as data:
            return {key: data[key] for key in ("hsi", "rgb", "mask")}

    def __getitem__(self, i):
        data = self.cache[i] if self.cache is not None else self._load(i)
        hsi = data["hsi"].astype(np.float32)
        seen = (hsi > 0).all(2)              # pixels both HSI cameras cover
        if self.channels == "hsi":
            image = hsi
        elif self.channels == "rgb":
            image = data["rgb"]
        elif self.channels == "rgb+hsi":
            image = np.dstack([data["rgb"].astype(np.float32), hsi])
        else:
            image = hsi[:, :, list(self.channels)]
        # Same pixels for the statistics whatever the channels, so experiments compare fairly
        image = normalise(image, seen)
        mask = data["mask"]
        if self.six or self.border:
            mask = prepare_mask(mask, self.six, self.border)
        if self.flip and torch.rand(()) < 0.5:     # torch: differs per DataLoader worker
            image, mask = image[:, ::-1], mask[:, ::-1]
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return image, torch.from_numpy(mask.astype(np.int64))


def main():
    for split, sessions in SPLITS.items():
        table = frames(split)
        counts = table[hd.CLASS_NAMES].sum()
        print(f"\n{split}: {len(table)} frames from {', '.join(sessions)}")
        print("  % of labeled pixels: " + ", ".join(
            f"{name} {100 * n / counts.sum():.1f}" for name, n in counts.items()))
        missing = [name for name, n in counts.items() if n == 0]
        if missing:
            print(f"  MISSING classes: {', '.join(missing)}")
    print("\nclass weights (train):", class_weights().numpy().round(2))


if __name__ == "__main__":
    main()
