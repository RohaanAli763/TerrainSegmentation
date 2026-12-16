"""Build the training cache: every frame aligned onto one 256x416 grid.

    python src/preprocess.py                      # all 504 frames -> data/processed
    python src/preprocess.py --per-session 2      # quick try on 14 frames

For each frame it writes <frame_id>.npz with
    hsi   (256, 416, 33) float16   bands 0-23 VNIR, 24-32 SWIR
    rgb   (256, 416, 3)  uint8
    mask  (256, 416)     uint8     0..7 = hd.CLASS_NAMES, 255 = ignore
and one index.csv with a row per frame: session, alignment numbers, pixels per class.
Train only on frames with align_ok = True; the others could not be aligned reliably.

Alignment per frame: first one whole-image shift per camera (find_moves), then, where
it is clearly better, a finer homography that also follows parallax (find_fix).

The values are raw camera counts. Nothing is normalised here, so that different
normalisations can be compared later without rebuilding the cache: call normalise()
when loading. SWIR is divided
by SWIR_SCALE only so that it fits in float16.

Never writes to data/raw. Frames that already have a file are skipped.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import hyperdrive as hd

SWIR_SCALE = 8        # raw SWIR reaches about 201,000; float16 stops at 65,504
MAX_GAP = 4           # grid pixels; how far the three shifts may be from adding up
MAX_STRETCH = 0.15    # largest stretch or shear of the finer fix that we still believe
MAX_TILT = 3e-4       # perspective part of the finer fix (about 12% at the image edge)
MIN_MATCH = 0.15      # edge_match below this: the image is too noisy to trust


def find_moves(red: np.ndarray, vnir: np.ndarray, swir: np.ndarray):
    """Leftover shift of both cubes in this frame, with a check that it is right.

    Shifts are measured for RGB-VNIR, RGB-SWIR and SWIR-VNIR. Going RGB -> SWIR -> VNIR
    must give the same answer as RGB -> VNIR. If it does (within MAX_GAP), all three are
    very likely right. If not, we cannot tell which one is wrong, so the frame is flagged.

    VNIR bands 0-3 are used against RGB because they are the closest to red light.
    """
    vnir_mean, swir_mean = vnir.mean(2), swir.mean(2)
    vx, vy, vnir_score = hd.measure_shift(red, vnir[:, :, :4].mean(2))
    sx, sy, swir_score = hd.measure_shift(red, swir_mean)
    cx, cy, _ = hd.measure_shift(swir_mean, vnir_mean)
    gap = float(np.hypot(sx + cx - vx, sy + cy - vy))
    return {"vnir_dx": vx, "vnir_dy": vy, "vnir_score": round(vnir_score, 3),
            "swir_dx": sx, "swir_dy": sy, "swir_score": round(swir_score, 3),
            "gap": round(gap, 1), "align_ok": gap <= MAX_GAP}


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


def process(frame_id: str):
    rgb = hd.rgb_to_grid(hd.load_rgb(frame_id))
    red = rgb[:, :, 0].astype(np.float32)
    cubes = {"vnir": hd.load_vnir(frame_id), "swir": hd.load_swir(frame_id)}
    grids = {cam: hd.cube_to_grid(cube, hd.CORRECTED[cam]) for cam, cube in cubes.items()}
    info = find_moves(rgb[:, :, 0], grids["vnir"], grids["swir"])

    fixes = {}
    for cam in cubes:
        if info["align_ok"]:
            fixes[cam], info[f"{cam}_refined"], info[f"{cam}_match"] = find_fix(
                red, grids[cam], cam, info[f"{cam}_dx"], info[f"{cam}_dy"])
        else:
            fixes[cam], info[f"{cam}_refined"], info[f"{cam}_match"] = None, False, None
    # The shifts can add up by luck when an image is mostly noise (dark 05_16 frames)
    info["align_ok"] = info["align_ok"] and min(info["vnir_match"], info["swir_match"]) >= MIN_MATCH

    covered = np.ones((hd.HEIGHT, hd.WIDTH), bool)
    for cam, cube in cubes.items():
        fix = fixes[cam] if info["align_ok"] else None
        grids[cam] = hd.cube_to_grid(cube, hd.CORRECTED[cam], fix)
        covered &= hd.to_grid(np.ones(cube.shape[:2]), hd.CORRECTED[cam], fix) > 0.999

    mask = hd.mask_to_grid(hd.merge_classes(hd.clean_mask(hd.load_mask(frame_id))))
    mask[~covered] = hd.IGNORE      # no label where a camera sees nothing

    hsi = np.dstack([grids["vnir"], grids["swir"] / SWIR_SCALE]).astype(np.float16)
    row = {"frame": frame_id, "session": hd.parse_id(frame_id)[0]} | info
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=hd.REPO / "data" / "processed")
    parser.add_argument("--per-session", type=int, default=None,
                        help="use only this many frames per session (quick try)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = args.out / "index.csv"
    rows = pd.read_csv(index).to_dict("records") if index.exists() else []
    done = {r["frame"] for r in rows if (args.out / f"{r['frame']}.npz").exists()}
    rows = [r for r in rows if r["frame"] in done]

    frames = hd.list_frames(args.per_session)
    for n, frame_id in enumerate(frames, 1):
        if frame_id not in done:
            hsi, rgb, mask, row = process(frame_id)
            np.savez_compressed(args.out / f"{frame_id}.npz", hsi=hsi, rgb=rgb, mask=mask)
            rows.append(row)
            pd.DataFrame(rows).to_csv(index, index=False)
        if n % 20 == 0 or n == len(frames):
            print(f"{n}/{len(frames)} frames", flush=True)

    table = pd.DataFrame(rows)
    print(f"\nWrote {len(table)} frames to {args.out}")
    print("\nAlignment per session (ok = the three shifts add up, use only these frames):")
    print(table.groupby("session")["align_ok"].agg(ok="sum", frames="size").to_string())
    print(f"total ok: {int(table['align_ok'].sum())} of {len(table)}")
    ok = table[table["align_ok"]]
    print(f"finer fix used on ok frames: VNIR {int(ok['vnir_refined'].sum())}, "
          f"SWIR {int(ok['swir_refined'].sum())} of {len(ok)}")
    print("\nShare of labeled pixels per session (%):")
    counts = table.groupby("session")[hd.CLASS_NAMES].sum()
    print((100 * counts.div(counts.sum(axis=1), axis=0)).round(1).to_string())


if __name__ == "__main__":
    main()
