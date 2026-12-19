"""Find how far VNIR and SWIR are shifted from the photo in one frame.

All three camera pairs (photo-VNIR, photo-SWIR, SWIR-VNIR) are matched together, so a
weak pair is helped by the two others. This is done twice, with different image features
and different bands. A frame counts as aligned only if both answers agree.
"""
import cv2
import numpy as np

import hyperdrive as hd

MAX_X, MAX_Y = 60, 30     # largest shift searched, in grid pixels
MAX_DIFF = 4              # grid pixels; how far the two answers may be apart
TOP = 300                 # best positions of one camera tried against all of the other


def _direction(image: np.ndarray) -> np.ndarray:
    """Direction of the edges (not their strength); the same if dark and bright swap."""
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2)
    image = np.log(image + 1e-3 * image.max() + 1e-6)
    x, y = cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1)
    size = x * x + y * y
    scale = size + np.median(np.sqrt(size)) ** 2 + 1e-12
    return np.dstack([(x * x - y * y) / scale, 2 * x * y / scale]).astype(np.float32)


def _scores(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Match score for every shift; the middle of the result is 'no shift'."""
    patch = fixed[MAX_Y:-MAX_Y, MAX_X:-MAX_X]
    return cv2.matchTemplate(moving, patch, cv2.TM_CCOEFF_NORMED)


def _best_together(photo, vnir, swir, vnir_for_swir):
    """The VNIR and SWIR shifts with the highest total score over the three pairs.

    `vnir` is compared with the photo and `vnir_for_swir` with SWIR.
    """
    to_vnir, to_swir = _scores(photo, vnir), _scores(photo, swir)
    between = _scores(swir, vnir_for_swir)
    rows, cols = np.mgrid[:to_vnir.shape[0], :to_vnir.shape[1]]

    def search(first, second, sign):
        best = (-np.inf, None, None)
        for k in np.argpartition(-first.ravel(), TOP)[:TOP]:
            r, c = divmod(int(k), first.shape[1])
            dr, dc = sign * (r - rows) + MAX_Y, sign * (c - cols) + MAX_X   # VNIR minus SWIR
            inside = (dr >= 0) & (dr <= 2 * MAX_Y) & (dc >= 0) & (dc <= 2 * MAX_X)
            total = np.full(first.shape, -np.inf)
            total[inside] = first[r, c] + second[inside] + between[dr[inside], dc[inside]]
            j = int(total.argmax())
            if total.flat[j] > best[0]:
                best = (total.flat[j], (r, c), divmod(j, first.shape[1]))
        return best

    a, b = search(to_vnir, to_swir, 1), search(to_swir, to_vnir, -1)
    v, s = (a[1], a[2]) if a[0] >= b[0] else (b[2], b[1])
    return np.array([v[1] - MAX_X, v[0] - MAX_Y]), np.array([s[1] - MAX_X, s[0] - MAX_Y])


def find_moves(rgb: np.ndarray, vnir: np.ndarray, swir: np.ndarray) -> dict:
    """Shifts (dx, dy) of both cubes against the photo, and whether they are confirmed."""
    # 1: edge strength. Red photo channel with VNIR bands 0-3, the closest to red light.
    v1, s1 = _best_together(hd._edges(rgb[:, :, 0]), hd._edges(vnir[:, :, :4].mean(2)),
                            hd._edges(swir.mean(2)), hd._edges(vnir.mean(2)))
    # 2: edge direction. Green photo channel, VNIR bands 12-23, SWIR without bands 3-5.
    vnir_late = _direction(vnir[:, :, 12:].mean(2))
    v2, s2 = _best_together(_direction(rgb[:, :, 1]), vnir_late,
                            _direction(swir[:, :, [0, 1, 2, 6, 7, 8]].mean(2)), vnir_late)
    vnir_diff, swir_diff = np.hypot(*(v1 - v2)), np.hypot(*(s1 - s2))
    return {"vnir_dx": int(v1[0]), "vnir_dy": int(v1[1]), "vnir_diff": round(float(vnir_diff), 1),
            "swir_dx": int(s1[0]), "swir_dy": int(s1[1]), "swir_diff": round(float(swir_diff), 1),
            "align_ok": bool(max(vnir_diff, swir_diff) <= MAX_DIFF)}


STRIP, STEP = 64, 32      # rows per strip and step for the local check
MAX_LOCAL = 6             # grid pixels; a strip further off than this loses its labels
LOCAL_AGREE = 2.5         # grid pixels; how far the two local answers may be apart


def _edges(image: np.ndarray, blur: float) -> np.ndarray:
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), blur)
    image = np.log(np.maximum(image, 0) + 1e-3 * image.max() + 1e-6)
    return np.hypot(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1))


def _offset(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    return np.array(cv2.phaseCorrelate(a, b, window)[0])


def off_rows(rgb: np.ndarray, vnir: np.ndarray, swir: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Rows where VNIR or SWIR is still clearly off the photo after alignment.

    One shift or homography per frame cannot follow everything: the ground near the robot
    can sit a few pixels away from the rest (parallax, or the cameras firing at slightly
    different moments). Each horizontal strip is matched again on its own, with two
    different features. Where both agree that a camera is more than MAX_LOCAL pixels off,
    the strip's rows are returned so their labels can be ignored.
    """
    red, gray = rgb[:, :, 0], rgb.mean(2)
    pairs = [((_edges(red, 1.5), _edges(cube[:, :, :4].mean(2), 1.5)),
              (_edges(gray, 2.5), _edges(cube.mean(2), 2.5))) for cube in (vnir, swir)]
    bad = np.zeros(rgb.shape[0], bool)
    cols = slice(16, rgb.shape[1] - 16)
    for top in range(0, rgb.shape[0] - STRIP + 1, STEP):
        rows = slice(top, top + STRIP)
        if seen[rows, cols].mean() < 0.9:
            continue
        for first, second in pairs:
            one = _offset(first[0][rows, cols], first[1][rows, cols])
            two = _offset(second[0][rows, cols], second[1][rows, cols])
            agree = np.hypot(*(one - two)) < LOCAL_AGREE
            if agree and min(np.hypot(*one), np.hypot(*two)) > MAX_LOCAL:
                bad[rows] = True
    return bad
