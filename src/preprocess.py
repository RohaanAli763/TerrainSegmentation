"""Build the training cache: every frame aligned onto one 256x416 grid.

    python src/preprocess.py                      # all 504 frames -> data/processed
    python src/preprocess.py --per-session 2      # quick try on 14 frames

For each frame it writes <frame_id>.npz with
    hsi   (256, 416, 33) float16   bands 0-23 VNIR, 24-32 SWIR
    rgb   (256, 416, 3)  uint8
    mask  (256, 416)     uint8     0..7 = hd.CLASS_NAMES, 255 = ignore
and one index.csv with a row per frame: session, split, alignment numbers, pixels per
class and `use`. Use only frames with use = True: aligned, not a duplicate, not in the
close-range parallax cluster. `clear` (noise check) is kept for information only.

Steps per frame: remove the fixed sensor patterns of SWIR and VNIR (clean.py), find one whole-image shift per
camera and confirm it (align.py), then, where it is clearly better, a finer homography
that also follows parallax (find_fix). Three SWIR bands are moved by a fixed fraction of a
pixel (BAND_SHIFT). Last, horizontal strips that are still clearly off lose their labels
(align.off_rows; their count is `off_rows` in index.csv).

The values are camera counts. Nothing is normalised here, so that different
normalisations can be compared later without rebuilding the cache: call normalise()
when loading. SWIR is divided by SWIR_SCALE only so that it fits in float16.

Never writes to data/raw. Frames that already have a file are skipped.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import align
import clean
import hyperdrive as hd

SWIR_SCALE = 8        # raw SWIR reaches about 201,000; float16 stops at 65,504
MAX_STRETCH = 0.15    # largest stretch or shear of the finer fix that we still believe
MAX_TILT = 3e-4       # perspective part of the finer fix (about 12% at the image edge)
# Some SWIR bands sit a little higher than the others on the sensor, the same on both days
# (measured 19 Dec 2026 on all usable frames). Rows to move each band down, in grid pixels.
BAND_SHIFT = {"swir": {3: 1.4, 4: 0.9, 5: 0.35}}


def find_fix(red: np.ndarray, grid: np.ndarray, cam: str, dx: int, dy: int):
    """Best fix for one camera: the plain shift, or the finer homography if it is
    clearly better and not far from a plain shift. Returns (fix, refined, match)."""
    image = grid[:, :, :4].mean(2) if cam == "vnir" else grid.mean(2)
    shift = hd.shift_matrix(-dx, -dy)
    fine = hd.refine_alignment(red, image, dx, dy)
    moved = {"shift": cv2.warpPerspective(image, shift, image.shape[::-1])}
    if fine is not None:
        moved["fine"] = cv2.warpPerspective(image, fine, image.shape[::-1])

    # compare both on the same pixels, away from the uncovered border
    seen = np.ones(red.shape, bool)
    for m in moved.values():
        seen &= cv2.erode((m > 0).astype(np.uint8), np.ones((9, 9))) > 0

    def match(name):
        return hd.edge_match(red, moved[name], seen)

    if fine is not None:
        stretch = np.abs(fine[:2, :2] - np.eye(2)).max()
        tilt = np.abs(fine[2, :2]).max()
        if stretch <= MAX_STRETCH and tilt <= MAX_TILT and match("fine") > match("shift") + 0.005:
            return fine, True, round(match("fine"), 3)
    return shift, False, round(match("shift"), 3)


def process(frame_id: str, sensor: dict):
    rgb = hd.rgb_to_grid(hd.load_rgb(frame_id))
    red = rgb[:, :, 0].astype(np.float32)
    cubes = {"vnir": clean.fix_sensor(hd.load_vnir(frame_id), sensor, "vnir"),
             "swir": clean.fix_sensor(hd.load_swir(frame_id), sensor, "swir")}
    grids = {cam: hd.cube_to_grid(cube, hd.CORRECTED[cam]) for cam, cube in cubes.items()}
    info = align.find_moves(rgb, grids["vnir"], grids["swir"])

    fixes = {}
    for cam in cubes:
        if info["align_ok"]:
            fixes[cam], info[f"{cam}_refined"], info[f"{cam}_match"] = find_fix(
                red, grids[cam], cam, info[f"{cam}_dx"], info[f"{cam}_dy"])
        else:
            fixes[cam], info[f"{cam}_refined"], info[f"{cam}_match"] = None, False, None

    covered = np.ones((hd.HEIGHT, hd.WIDTH), bool)
    for cam, cube in cubes.items():
        fix = fixes[cam] if info["align_ok"] else None
        grids[cam] = hd.cube_to_grid(cube, hd.CORRECTED[cam], fix)
        for band, down in BAND_SHIFT.get(cam, {}).items():
            move = np.float32([[1, 0, 0], [0, 1, down]])
            grids[cam][:, :, band] = cv2.warpAffine(np.ascontiguousarray(grids[cam][:, :, band]), move, (hd.WIDTH, hd.HEIGHT))
        covered &= hd.to_grid(np.ones(cube.shape[:2]), hd.CORRECTED[cam], fix) > 0.999

    mask = hd.mask_to_grid(hd.merge_classes(hd.clean_mask(hd.load_mask(frame_id))))
    mask[~covered] = hd.IGNORE      # no label where a camera sees nothing
    for cam in grids:               # pixels at the edge of the view are part black: remove
        grids[cam][~covered] = 0
    off = align.off_rows(rgb, grids["vnir"], grids["swir"], covered) if info["align_ok"] \
        else np.zeros(hd.HEIGHT, bool)
    mask[off] = hd.IGNORE           # strips still clearly misaligned: no labels there

    hsi = np.dstack([grids["vnir"], grids["swir"] / SWIR_SCALE]).astype(np.float16)
    session = hd.parse_id(frame_id)[0]
    row = {"frame": frame_id, "session": session, "split": clean.SPLIT_OF[session]} | info
    row["vnir_signal"] = round(clean.signal_share(grids["vnir"]), 3)
    row["swir_signal"] = round(clean.signal_share(grids["swir"]), 3)
    # Information only, not a reason to drop a frame: on 05_16 it mostly measures scene
    # contrast, and dropping test frames by HSI quality would favour HSI over RGB.
    row["clear"] = min(row["vnir_signal"], row["swir_signal"]) >= clean.MIN_SIGNAL
    row["duplicate"] = frame_id in clean.DUPLICATES
    row["parallax"] = frame_id in clean.PARALLAX
    row["use"] = row["align_ok"] and not row["duplicate"] and not row["parallax"]
    row["off_rows"] = int(off.sum())
    row["white_rgb"] = round(float((rgb >= 250).all(2).mean()), 3)      # overexposed share
    row |= {name: int((mask == i).sum()) for i, name in enumerate(hd.CLASS_NAMES)}
    row["ignore"] = int((mask == hd.IGNORE).sum())
    return hsi, rgb, mask, row


def normalise(image: np.ndarray, seen: np.ndarray | None = None) -> np.ndarray:
    """Give every channel of one frame mean 0 and std 1, so day brightness disappears.

    Works for hsi, rgb or any mix of channels. `seen` marks the pixels both HSI cameras
    cover: only those count for the statistics, the rest are set to 0. Pass it whenever
    you can (`(hsi > 0).all(2)` of the full 33-band cube). Without it, a cube with more than
    3 channels uses its own zeros, and 3 channels are taken as rgb, where every pixel counts.
    """
    x = image.astype(np.float32)
    if seen is None:
        seen = (x > 0).all(2) if x.shape[2] > 3 else np.ones(x.shape[:2], bool)
    x = (x - x[seen].mean(0)) / (x[seen].std(0) + 1e-6)
    x[~seen] = 0
    return x


def report_near_copies(out: Path, table: pd.DataFrame):
    """Compare all photos: are near-copies split apart, and do their labels agree?"""
    table = table[table["use"]].reset_index(drop=True)
    cached = [np.load(out / f"{f}.npz") for f in table["frame"]]
    thumbs = np.stack([clean.thumbnail(c["rgb"]) for c in cached])
    first, second = np.nonzero(np.triu(thumbs @ thumbs.T > clean.NEAR_COPY, 1))
    split = table["split"].to_numpy()
    leaks = split[first] != split[second]
    print(f"\nNear-copies: {len(first)} pairs, {leaks.sum()} of them across different splits")
    for i, j in zip(first[leaks][:10], second[leaks][:10]):
        print(f"  {table['frame'][i]} ({split[i]})  {table['frame'][j]} ({split[j]})")
    for name, six in (("8 classes", False), ("6 classes", True)):
        differ = []
        for i, j in zip(first, second):
            a, b = (clean.prepare_mask(cached[k]["mask"], six, border=0) for k in (i, j))
            both = (a != hd.IGNORE) & (b != hd.IGNORE)
            differ.append((a[both] != b[both]).mean())
        if differ:
            print(f"  label difference with {name}: median {np.median(differ):.1%}, "
                  f"{np.mean(np.array(differ) >= 0.1):.0%} of pairs differ in 10%+ of pixels")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=hd.REPO / "data" / "processed")
    parser.add_argument("--per-session", type=int, default=None,
                        help="use only this many frames per session (quick try)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = args.out / "index.csv"
    sensor = clean.load_sensor_fix(args.out / "sensor_fix.npz")
    rows = pd.read_csv(index).to_dict("records") if index.exists() else []
    if rows and "off_rows" not in rows[0]:
        print("Found frames from an older version; making all frames again.")
        rows = []
    done = {r["frame"] for r in rows if (args.out / f"{r['frame']}.npz").exists()}
    rows = [r for r in rows if r["frame"] in done]

    frames = hd.list_frames(args.per_session)
    for n, frame_id in enumerate(frames, 1):
        if frame_id not in done:
            hsi, rgb, mask, row = process(frame_id, sensor)
            np.savez_compressed(args.out / f"{frame_id}.npz", hsi=hsi, rgb=rgb, mask=mask)
            rows.append(row)
            pd.DataFrame(rows).to_csv(index, index=False)
        if n % 20 == 0 or n == len(frames):
            print(f"{n}/{len(frames)} frames", flush=True)

    table = pd.DataFrame(rows)
    print(f"\nWrote {len(table)} frames to {args.out}")
    print("\nUsable frames per session, and why the others are not used:")
    why = np.select([table["use"], table["duplicate"], table["parallax"]],
                    ["usable", "duplicate", "parallax"], "not aligned")
    print(pd.crosstab([table["split"], table["session"]], why).to_string())
    print(f"total usable: {int(table['use'].sum())} of {len(table)}")
    ok = table[table["use"]]
    print(f"finer fix used on usable frames: VNIR {int(ok['vnir_refined'].sum())}, "
          f"SWIR {int(ok['swir_refined'].sum())} of {len(ok)}")
    print("\nShare of labeled pixels per session (%):")
    counts = ok.groupby(["split", "session"])[hd.CLASS_NAMES].sum()
    print((100 * counts.div(counts.sum(axis=1), axis=0)).round(1).to_string())
    report_near_copies(args.out, table)


if __name__ == "__main__":
    main()
