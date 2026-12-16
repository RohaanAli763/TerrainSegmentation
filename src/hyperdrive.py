"""Helpers for reading the Hyper-Drive dataset. Nothing here writes to it."""
import json
import os
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREFIX = "olin_collection_"

VNIR_SHAPE = (215, 407, 24)
SWIR_SHAPE = (168, 211, 9)

# The 16 classes in label_map.json, plus 0
RAW_CLASSES = {
    0: "Unlabeled", 1: "Dirt", 2: "Rock/Gravel", 3: "Paved", 4: "Rock", 5: "Grass",
    6: "Vegetation", 7: "Sky", 8: "Clouds", 9: "Vehicle", 10: "Infrastructure",
    11: "Directional", 12: "Debris", 13: "Concrete", 14: "Other", 15: "Person/Animal",
    16: "Water",
}

# Proposed 8 classes: name -> (raw ids, plot colour). Raw 0, 14 and 16 are ignored.
IGNORE = 255
CLASSES = {
    "Dirt": ([1], (150, 95, 50)),
    "Gravel/Rock": ([2, 4], (200, 180, 140)),
    "Paved/Concrete": ([3, 13], (110, 110, 120)),
    "Grass": ([5], (130, 210, 70)),
    "Vegetation": ([6], (20, 110, 45)),
    "Debris": ([12], (225, 130, 30)),
    "Obstacle": ([9, 10, 11, 15], (210, 40, 60)),
    "Sky": ([7, 8], (110, 180, 240)),
}
CLASS_NAMES = list(CLASSES)

# Camera pixel -> RGB pixel matrices, corrected for outdoor distances. Fitted from
# image edges averaged over many frames. NOT yet verified frame by frame.
CORRECTED = {
    "vnir": np.array([
        [5.026972888165664, -0.524216552856722, 319.60798299725064],
        [-0.04794292768683918, 5.114804516284188, 385.42129578401347],
        [-1.8189471252016435e-05, 1.4672801501520387e-05, 1.0]]),
    "swir": np.array([
        [8.238398482435398, -0.20414868032343025, 437.62190492827233],
        [-0.1877721092456024, 8.319692723722696, 221.90802724914857],
        [-5.832502150206408e-05, -5.955423000811831e-06, 1.0]]),
}

# Part of the RGB image all cameras see with CORRECTED, and the small grid it maps to
ROW0, ROW1, COL0, COL1 = 402, 1456, 452, 2164
HEIGHT, WIDTH = 256, 416


# ---------- finding frames ----------

def data_root() -> Path:
    default = REPO / "data" / "raw" / "Hyper-Drive"
    root = Path(os.environ.get("HYPERDRIVE_ROOT", default)).expanduser()
    if not (root / "VNIR_RAW").is_dir():
        raise FileNotFoundError(
            f"Dataset not found in {root}. Put it there so that {root / 'VNIR_RAW'} exists, "
            "or set HYPERDRIVE_ROOT.")
    return root


def parse_id(frame_id: str) -> tuple[str, int]:
    """'olin_collection_05_16_23_campus_30' -> ('05_16_23_campus', 30)"""
    session, number = frame_id.removeprefix(PREFIX).rsplit("_", 1)
    return session, int(number)


def list_frames(per_session: int | None = None) -> list[str]:
    """Frame ids sorted by session and number; optionally only some per session."""
    ids = sorted((p.stem for p in (data_root() / "VNIR_RAW").glob("*.npy")), key=parse_id)
    if per_session is None:
        return ids
    chosen = []
    for session in sorted({parse_id(i)[0] for i in ids}):
        group = [i for i in ids if parse_id(i)[0] == session]
        picks = np.linspace(0, len(group) - 1, min(per_session, len(group))).astype(int)
        chosen += [group[k] for k in picks]
    return chosen


# ---------- loading one frame ----------

def _image(path: Path, flag: int) -> np.ndarray:
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_rgb(frame_id: str) -> np.ndarray:
    bgr = _image(data_root() / "RGB_RAW" / f"{frame_id}.jpg", cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(frame_id: str) -> np.ndarray:
    """Raw class ids, including the JPEG noise."""
    return _image(data_root() / "SEGMENTATIONS_RAW" / f"{frame_id}_labeled.jpg",
                  cv2.IMREAD_GRAYSCALE)


def load_vnir(frame_id: str) -> np.ndarray:
    return np.load(data_root() / "VNIR_RAW" / f"{frame_id}.npy").reshape(VNIR_SHAPE)


def load_swir(frame_id: str) -> np.ndarray:
    return np.load(data_root() / "SWIR_RAW" / f"{frame_id}.npy").reshape(SWIR_SHAPE)


def load_solar(frame_id: str) -> np.ndarray:
    return np.load(data_root() / "SOLAR_SPECTRA" / f"{frame_id}.npy")


def load_tags(frame_id: str) -> dict:
    return json.loads((data_root() / "INSTANCE_LABELS" / f"{frame_id}.json").read_text())


def wavelengths() -> dict:
    return json.loads((REPO / "reference" / "wavelengths.json").read_text())


# ---------- masks ----------

def clean_mask(mask: np.ndarray, window: int = 9) -> np.ndarray:
    """Replace each pixel by the most common valid raw id around it.

    JPEG compression blurs ids at class borders (2 next to 6 gives 3, 4 and 5).
    Those false ids form thin lines and lose the vote.
    """
    best = np.zeros(mask.shape, np.float32)
    cleaned = np.zeros(mask.shape, np.uint8)
    for raw_id in np.unique(mask):
        if raw_id > 16:
            continue
        votes = cv2.boxFilter((mask == raw_id).astype(np.float32), -1, (window, window),
                              normalize=False)
        wins = votes > best + 0.5
        best[wins], cleaned[wins] = votes[wins], raw_id
    return cleaned


def merge_classes(mask: np.ndarray) -> np.ndarray:
    """Raw ids -> 0..7, or 255 for ignored pixels."""
    lut = np.full(256, IGNORE, np.uint8)
    for index, (raw_ids, _) in enumerate(CLASSES.values()):
        lut[raw_ids] = index
    return lut[mask]


def color_mask(merged: np.ndarray) -> np.ndarray:
    """Merged mask -> RGB picture. Ignored pixels are black."""
    lut = np.zeros((256, 3), np.uint8)
    lut[:len(CLASSES)] = [color for _, color in CLASSES.values()]
    return lut[merged]


# ---------- alignment ----------

def supplied_matrices() -> dict:
    """The authors' matrices. They fit a close-up board, not outdoor scenes."""
    folder = data_root() / "calibration"
    return {"vnir": np.loadtxt(folder / "ximea_to_rgb_homography.txt"),
            "swir": np.loadtxt(folder / "imec_to_rgb_homography.txt")}


def to_grid(image: np.ndarray, camera_to_rgb: np.ndarray, fix=None) -> np.ndarray:
    """Warp one camera image onto the 256x416 grid. Uncovered pixels become 0.

    `fix` is an optional 3x3 grid -> grid matrix applied after that, to undo what
    is left over in one frame: `shift_matrix(-dx, -dy)` undoes a shift found by
    `measure_shift`, and `refine_alignment` gives a finer one.
    """
    sx, sy = WIDTH / (COL1 - COL0), HEIGHT / (ROW1 - ROW0)
    rgb_to_grid = np.array([[sx, 0, (0.5 - COL0) * sx - 0.5],
                            [0, sy, (0.5 - ROW0) * sy - 0.5],
                            [0, 0, 1]])
    if fix is not None:
        rgb_to_grid = fix @ rgb_to_grid
    return cv2.warpPerspective(image.astype(np.float32), rgb_to_grid @ camera_to_rgb,
                               (WIDTH, HEIGHT))


def cube_to_grid(cube: np.ndarray, camera_to_rgb: np.ndarray, fix=None) -> np.ndarray:
    return np.dstack([to_grid(cube[:, :, b], camera_to_rgb, fix)
                      for b in range(cube.shape[2])])


def shift_matrix(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


def rgb_to_grid(rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(rgb[ROW0:ROW1, COL0:COL1], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def mask_to_grid(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask[ROW0:ROW1, COL0:COL1], (WIDTH, HEIGHT),
                      interpolation=cv2.INTER_NEAREST_EXACT)


def _edges(image: np.ndarray, blur: float = 3) -> np.ndarray:
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), blur)
    image = np.log(image + 1e-3 * image.max() + 1e-6)
    grad = np.hypot(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1))
    return np.minimum(grad, np.percentile(grad, 97))


def measure_shift(rgb: np.ndarray, hsi: np.ndarray, max_x: int = 60,
                  max_y: int = 30) -> tuple[int, int, float]:
    """Shift (dx, dy) in grid pixels of `hsi` relative to `rgb`, and a match score.

    Both are 2-D grid images. Scores under about 0.4 are unreliable.
    """
    patch = _edges(rgb)[max_y:-max_y, max_x:-max_x]
    score = cv2.matchTemplate(_edges(hsi), patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    return x - max_x, y - max_y, float(best)


def edge_match(rgb: np.ndarray, hsi: np.ndarray, valid: np.ndarray) -> float:
    """How well the edges of two grid images line up inside `valid`: 1 = perfectly,
    near 0 = not at all (wrong alignment, or an image that is mostly noise)."""
    a, b = _edges(rgb)[valid], _edges(hsi)[valid]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def refine_alignment(rgb: np.ndarray, hsi: np.ndarray, dx: int, dy: int):
    """Finer fix than one shift: a homography (shift + small stretch and tilt).

    The cameras sit side by side, so near ground and far trees are shifted by
    different amounts (parallax). For flat ground a homography captures this.
    `hsi` is the grid image before any fix, (dx, dy) the shift from `measure_shift`.
    Returns the 3x3 `fix` for `to_grid`, or None if the fit fails.
    """
    start = shift_matrix(dx, dy).astype(np.float32)
    valid = (hsi > 0).astype(np.uint8)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    try:
        _, warp = cv2.findTransformECC(_edges(rgb, 2), _edges(hsi, 2), start,
                                       cv2.MOTION_HOMOGRAPHY, stop, valid, 5)
    except cv2.error:
        return None
    # warp maps grid points to where they are in `hsi`; the fix goes the other way
    fix = np.linalg.inv(warp.astype(np.float64))
    return fix / fix[2, 2]
