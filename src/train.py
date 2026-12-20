"""Train a small U-Net on one choice of input channels and keep the best model.

    python src/train.py --channels hsi                 # all 33 HSI bands
    python src/train.py --channels rgb
    python src/train.py --channels rgb+hsi
    python src/train.py --channels 3,10,27             # selected HSI bands (0-23 VNIR, 24-32 SWIR)
    python src/train.py --channels rgb --quick         # 2 epochs on a few frames, to test the setup
    python src/train.py --channels hsi --six --border 2    # 6 classes, ignore class borders (see dataset.py)

Writes to outputs/<name>/: best.pt (model with the best validation mIoU), log.csv (one
row per epoch) and result.json (best validation scores, per class). The test set is only
used with --test: do that once, at the end of the project.

Overfitting guards: small U-Net, random scale + crop + flip, weight decay, dropout, and
early stopping on validation mIoU. Compare train_loss and val_loss in log.csv.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import hyperdrive as hd
from dataset import DEFAULT_ROOT, HyperDriveDataset, class_names, class_weights

NUM_CLASSES = len(hd.CLASS_NAMES)
CROP = (224, 352)          # training crop; both divisible by 16 for the 4 poolings
SCALES = (0.9, 1.25)       # random zoom before cropping


# ---------- model ----------

def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Standard U-Net with 4 down and 4 up steps. `width` = filters in the first level
    (the original paper uses 64; 32 has about 4x fewer weights, which suits our small data)."""

    def __init__(self, in_channels: int, num_classes: int = NUM_CLASSES, width: int = 32,
                 dropout: float = 0.2):
        super().__init__()
        w = [width * 2 ** i for i in range(5)]
        self.down = nn.ModuleList([block(in_channels, w[0])] +
                                  [block(w[i], w[i + 1]) for i in range(4)])
        self.drop = nn.Dropout2d(dropout)
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in range(4)])
        self.merge = nn.ModuleList([block(2 * w[i], w[i]) for i in range(4)])
        self.head = nn.Conv2d(w[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.down):
            x = down(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.drop(skips.pop())
        for i in reversed(range(4)):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


# ---------- augmentation and scores ----------

def augment(image, mask):
    """Random zoom and crop for one batch on the GPU (flips are done in the dataset)."""
    scale = random.uniform(*SCALES)
    size = [round(s * scale) for s in image.shape[-2:]]
    image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
    mask = F.interpolate(mask[:, None].float(), size=size, mode="nearest-exact")[:, 0].long()
    top = random.randint(0, size[0] - CROP[0])
    left = random.randint(0, size[1] - CROP[1])
    return (image[..., top:top + CROP[0], left:left + CROP[1]],
            mask[..., top:top + CROP[0], left:left + CROP[1]])


def confusion(pred, mask, num_classes: int = NUM_CLASSES):
    """num_classes x num_classes counts (rows = true class), ignoring 255."""
    keep = mask != hd.IGNORE
    index = mask[keep] * num_classes + pred[keep]
    return torch.bincount(index, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def scores(conf, names=hd.CLASS_NAMES) -> dict:
    """mIoU over classes that occur in the labels, pixel accuracy and IoU per class."""
    conf = conf.double()
    true, hit = conf.sum(1), conf.diag()
    iou = hit / (true + conf.sum(0) - hit).clamp(min=1)
    present = true > 0
    return {"miou": iou[present].mean().item(), "pixel_acc": (hit.sum() / conf.sum()).item(),
            "iou": {name: (round(iou[i].item(), 4) if present[i] else None)
                    for i, name in enumerate(names)}}


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None, names=hd.CLASS_NAMES) -> dict:
    """Scores of `model` on every frame of `loader`, at full size. Also used for band ranking."""
    model.eval()
    n = len(names)
    conf = torch.zeros(n, n, dtype=torch.long, device=device)
    total, batches = 0.0, 0
    for image, mask in loader:
        image, mask = image.to(device), mask.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(image)
        if loss_fn is not None:
            total, batches = total + loss_fn(logits.float(), mask).item(), batches + 1
        conf += confusion(logits.argmax(1), mask, n)
    result = scores(conf.cpu(), names)
    if loss_fn is not None:
        result["loss"] = total / max(batches, 1)
    return result


# ---------- training ----------

def parse_channels(text: str):
    return text if text in ("hsi", "rgb", "rgb+hsi") else [int(b) for b in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--channels", default="hsi", help='hsi, rgb, rgb+hsi or band list "3,10,27"')
    parser.add_argument("--name", default=None, help="output folder name (default: from channels)")
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT, help="folder with index.csv")
    parser.add_argument("--out", type=Path, default=hd.REPO / "outputs")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--in-memory", action="store_true", help="load all frames into RAM once")
    parser.add_argument("--quick", action="store_true", help="2 epochs on 8 frames, to test the setup")
    parser.add_argument("--test", action="store_true", help="also score the best model on the test set")
    parser.add_argument("--six", action="store_true", help="6 classes: Grass+Vegetation, Dirt+Debris merged")
    parser.add_argument("--border", type=int, default=0, help="ignore pixels this close to a class border")
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels = parse_channels(args.channels)
    name = args.name or "bands_" + args.channels.replace(",", "-").replace("+", "_")
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    limit = 8 if args.quick else None
    epochs = 2 if args.quick else args.epochs

    def loader(split, shuffle):
        data = HyperDriveDataset(split, channels, args.data, in_memory=args.in_memory, limit=limit,
                                 six=args.six, border=args.border)
        return DataLoader(data, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                          pin_memory=device.type == "cuda", drop_last=shuffle and len(data) > args.batch,
                          persistent_workers=args.workers > 0)

    train_loader, val_loader = loader("train", True), loader("val", False)
    in_channels = train_loader.dataset.num_channels()
    names = class_names(args.six)
    model = UNet(in_channels, len(names), width=args.width).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights("train", args.data, args.six).to(device),
                                  ignore_index=hd.IGNORE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    print(f"{name}: {in_channels} channels, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M weights, "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val frames, on {device}")

    log, best, waited = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total = 0.0
        for image, mask in train_loader:
            image, mask = augment(image.to(device), mask.to(device))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(image).float(), mask)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.item()
        schedule.step()

        val = evaluate(model, val_loader, device, loss_fn, names)
        row = {"epoch": epoch, "train_loss": round(total / len(train_loader), 4),
               "val_loss": round(val["loss"], 4), "val_miou": round(val["miou"], 4),
               "val_pixel_acc": round(val["pixel_acc"], 4), "seconds": round(time.time() - start)}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        improved = val["miou"] > best
        print(" ".join(f"{k} {v}" for k, v in row.items()) + ("  *best*" if improved else ""), flush=True)
        if improved:
            best, waited = val["miou"], 0
            torch.save({"model": model.state_dict(), "channels": channels, "width": args.width,
                        "in_channels": in_channels, "epoch": epoch, "six": args.six,
                        "border": args.border}, out / "best.pt")
            result = {"name": name, "channels": channels, "epoch": epoch, "val": val}
            (out / "result.json").write_text(json.dumps(result, indent=2))
        else:
            waited += 1
            if waited >= args.patience:
                print(f"no improvement for {args.patience} epochs, stopping")
                break

    print(f"\nbest val mIoU {best:.4f}; per class IoU: {result['val']['iou']}")
    if args.test:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        test = HyperDriveDataset("test", channels, args.data, limit=limit, six=args.six, border=args.border)
        result["test"] = evaluate(model, DataLoader(test, batch_size=args.batch,
                                                    num_workers=args.workers), device, names=names)
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(f"test mIoU {result['test']['miou']:.4f}; per class IoU: {result['test']['iou']}")


if __name__ == "__main__":
    main()
