"""PyTorch dataset over the cache written by preprocess.py, and the session split.

    from dataset import HyperDriveDataset
    train = HyperDriveDataset("train", channels="hsi")              # all 33 bands
    val = HyperDriveDataset("val", channels=[3, 10, 27])             # 3 chosen bands
    test = HyperDriveDataset("test", channels="rgb+hsi")             # 36 channels

Each item is (image, mask): image float32 (C, 256, 416), already normalised per frame;
mask int64 (256, 416) with 0..7 = hd.CLASS_NAMES and 255 = ignore
(use nn.CrossEntropyLoss(ignore_index=255)).

    python src/dataset.py      # print frames and class pixels per split (check after preprocessing)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import hyperdrive as hd
from preprocess import normalise

# Split by whole session. 05_15_23_parcel_b and _v2 share near-copies: keep them together.
# Chosen from a 42-frame sample (16 Dec 2026): val has all 8 classes (bands are ranked
# on it), test has paved, gravel, obstacle and sky, and train has every class (sky barely).
# Recheck with `python src/dataset.py` after the full preprocessing run.
SPLITS = {
    "train": ["05_15_23_parcel_b", "05_15_23_parcel_b_v2", "05_15_23_parcel_b_v3",
              "05_16_23_campus", "05_16_23_parcel_b"],
    "val": ["05_15_23_parcel_b_v4"],
    "test": ["05_16_23_parcel_b_v2"],
}
HSI_BANDS = 33
DEFAULT_ROOT = hd.REPO / "data" / "processed"


def frames(split: str, root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Rows of index.csv for one split, only frames with align_ok."""
    table = pd.read_csv(Path(root) / "index.csv")
    table = table[table["session"].isin(SPLITS[split]) & table["align_ok"]]
    return table.sort_values("frame").reset_index(drop=True)


def class_weights(split: str = "train", root: Path = DEFAULT_ROOT) -> torch.Tensor:
    """Loss weights against class imbalance: 1 / sqrt(share of pixels), mean 1.

    A class with no pixels in the split gets weight 0.
    """
    counts = frames(split, root)[hd.CLASS_NAMES].sum().to_numpy(np.float64)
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
    """

    def __init__(self, split: str, channels="hsi", root: Path = DEFAULT_ROOT,
                 flip: bool | None = None, in_memory: bool = False, limit: int | None = None):
        self.root = Path(root)
        self.table = frames(split, self.root)
        if limit is not None:
            self.table = self.table.iloc[:limit]
        self.channels = channels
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
