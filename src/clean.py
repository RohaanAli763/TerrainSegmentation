"""Cleaning steps used by preprocess.py: sensor faults, split, duplicates, bad frames, labels.

Sensor faults are fixed on the raw cubes, BEFORE alignment, because they sit on fixed
sensor pixels. After alignment they would be in a different place in every frame.
"""
from pathlib import Path

import cv2
import numpy as np

import hyperdrive as hd

# ---------- split and duplicates ----------

# By whole session. 05_15 parcel_b, v2 and v3 share near-copies, so they stay together.
# val has all 8 classes, because bands are ranked on it.
SPLITS = {
    "train": ["05_15_23_parcel_b", "05_15_23_parcel_b_v2", "05_15_23_parcel_b_v3",
              "05_16_23_campus", "05_16_23_parcel_b"],
    "val": ["05_15_23_parcel_b_v4"],
    "test": ["05_16_23_parcel_b_v2"],
}
SPLIT_OF = {session: split for split, sessions in SPLITS.items() for session in sessions}

# Saved twice in the dataset: same RGB, VNIR and SWIR files as frames 14 and 53.
DUPLICATES = {f"{hd.PREFIX}05_15_23_parcel_b_41", f"{hd.PREFIX}05_15_23_parcel_b_63"}

# Near-copies of one close-range view (a bush right in front of the camera). Near bush and
# far ground shift by different amounts, so one shift or homography cannot fit both: the
# ground is still about 15 px off in VNIR after alignment (checked by eye and by mutual
# information, 19 Dec 2026). The alignment check passes because both methods find the same
# compromise. Not used; they are copies of one view, so little real data is lost.
PARALLAX = {f"{hd.PREFIX}05_15_23_parcel_b_v2_{n}" for n in (6, 9, 17, 18, 19, 31, 40, 48, 55, 68)} | \
           {f"{hd.PREFIX}05_15_23_parcel_b_{n}" for n in (8, 66)}

NEAR_COPY = 0.95      # similarity of two small grey photos; above this = almost the same view


def thumbnail(rgb: np.ndarray) -> np.ndarray:
    """Small grey version of a photo, scaled so that a dot product gives the correlation."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    small = cv2.resize(grey, (52, 32), interpolation=cv2.INTER_AREA).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-6)


# ---------- sensor faults ----------

BLUR = 25             # sensor pixels; detail finer than this is compared with its surroundings


def _blur(cube: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cube, (0, 0), BLUR)


def measure_sensor(frames: list[str], load=hd.load_swir) -> dict:
    """Learn the fixed pattern of one camera (SWIR or VNIR) from many frames.

    Each sensor pixel is modelled as offset + gain * (blurred surroundings). Scenes change
    between frames but the pattern does not, so a line fit per pixel finds it. Bright and
    dark days are both needed to tell offset from gain. Labels are not used.
    Known limit: faint rings remain in very bright sky.
    """
    sw = sx = sy = sxx = sxy = 0
    for frame_id in frames:
        y = load(frame_id).astype(np.float32)
        x = _blur(y)
        w = 1 / x.mean((0, 1)).astype(np.float64) ** 2      # so dark frames count too
        sw, sx, sy = sw + w, sx + w * x, sy + w * y
        sxx, sxy = sxx + w * x * x, sxy + w * x * y
    gain = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    offset = (sy - gain * sx) / sw
    return {"offset": offset.astype(np.float32), "gain": gain.astype(np.float32)}


def load_sensor_fix(path: Path) -> dict:
    """Read the saved measurement, or make it from the training sessions.

    Remade if the file is from an older version or the training sessions changed.
    """
    train = sorted(SPLITS["train"])
    if path.exists():
        with np.load(path) as saved:
            fix = dict(saved)
        if "vnir_gain" in fix and fix.get("train_sessions", np.array([])).tolist() == train:
            return fix
    frames = [f for f in hd.list_frames()
              if SPLIT_OF[hd.parse_id(f)[0]] == "train" and f not in DUPLICATES]
    print(f"Measuring the sensor patterns on {len(frames)} training frames...", flush=True)
    fix = {"train_sessions": np.array(train)}
    for cam, load in (("swir", hd.load_swir), ("vnir", hd.load_vnir)):
        fix |= {f"{cam}_{k}": v for k, v in measure_sensor(frames, load).items()}
    np.savez_compressed(path, **fix)
    return fix


def fix_sensor(cube: np.ndarray, fix: dict, cam: str) -> np.ndarray:
    """Remove the fixed pattern of camera `cam` ("swir" or "vnir") from a raw cube."""
    # Kept above 0 because 0 means "not covered by the camera" after alignment
    return np.maximum((cube.astype(np.float32) - fix[f"{cam}_offset"]) / fix[f"{cam}_gain"], 1)


MIN_SIGNAL = 0.7      # below this a camera image is too noisy to learn from


def signal_share(cube: np.ndarray) -> float:
    """How much of a typical band is real scene and not noise (1 = all scene).

    Neighbouring bands see nearly the same scene but have separate noise, so their
    correlation shows the real part. `cube` is on the grid; uncovered pixels are 0.
    """
    x = cube[(cube > 0).all(2)]
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    return float(np.median((x[:, 1:] * x[:, :-1]).mean(0)))


# ---------- labels (applied when loading, so the cache keeps all 8 classes) ----------

SIX_NAMES = ["Dirt/Debris", "Gravel/Rock", "Paved/Concrete", "Grass/Vegetation",
             "Obstacle", "Sky"]
_SIX = np.full(256, hd.IGNORE, np.uint8)
_SIX[:8] = [0, 1, 2, 3, 3, 0, 4, 5]          # from the order of hd.CLASS_NAMES


def prepare_mask(mask: np.ndarray, six: bool = True, border: int = 2) -> np.ndarray:
    """Cached mask -> training target: merge to 6 classes, ignore a strip at class borders."""
    out = _SIX[mask] if six else mask.copy()
    if border:
        kernel = np.ones((2 * border + 1, 2 * border + 1), np.uint8)
        out[cv2.dilate(out, kernel) != cv2.erode(out, kernel)] = hd.IGNORE
    return out
