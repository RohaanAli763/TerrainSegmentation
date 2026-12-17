# Preprocessing log

**18 Dec 2026:** SWIR stain removal, a noise check and a better alignment check were added. See `WHAT_CHANGED.md`.
The result tables below are from the 16 Dec version and must be updated after the next full run.

What was wrong with the raw data, what we did about it, and what is still open.
Numbers are from all 504 frames (13 Dec 2026) unless noted. "px" means pixels of the 256x416 grid.

## How to run

```bash
python src/preprocess.py                    # all frames -> data/processed (2.8 GB)
python src/preprocess.py --per-session 2    # quick try on 14 frames
```

It continues where it stopped if interrupted, and remakes files from an older version. The output is ignored by git, so everyone runs it once.

## What you get

One `<frame_id>.npz` per frame:

| Key | Shape | Content |
|---|---|---|
| `hsi` | (256, 416, 33) float16 | bands 0-23 VNIR, 24-32 SWIR, aligned, **not normalised** (SWIR divided by 8 to fit) |
| `rgb` | (256, 416, 3) uint8 | cropped to the same area |
| `mask` | (256, 416) uint8 | 0-7 = our 8 classes, 255 = ignore |

`index.csv` has one row per frame: session, split, alignment numbers, `align_ok`, noise, `use`, pixels per class.

To use it: `HyperDriveDataset` in `src/dataset.py` does all of this (only `use` frames, `normalise()`, flips for train).
Pick the input with `channels`: `"hsi"`, `"rgb"`, `"rgb+hsi"` or a list of band indices. Make the loss ignore 255;
`class_weights()` gives weights against class imbalance. `python src/dataset.py` prints frames and classes per split.

## What we fixed

**1. Cameras not lined up.** The leftover shift is different in every frame, so one fixed matrix is not enough.
We measure it per frame and undo it. VNIR bands 0-3 are used for matching because they are closest to red light.
All three pairs (RGB-VNIR, RGB-SWIR, SWIR-VNIR) are matched together, with two different methods. If the two
answers differ by more than 4 px, the frame gets `align_ok = False` and is left uncorrected (`src/align.py`).

**0. SWIR stain (added 18 Dec 2026).** Every SWIR image has the same blob and rings. `clean.py` learns the pattern from the training drives and removes it before alignment.

**1b. Parallax (added 16 Dec 2026).** One shift is not enough because near ground and far trees move by different amounts
(the leftover shift changed from top to bottom of the image). After the shift, `refine_alignment` fits a homography
(shift + small stretch, shear and tilt) per frame and camera. It is kept only if it improves the edge match and stays close
to a plain shift (`MAX_STRETCH`, `MAX_TILT`); otherwise the plain shift is used. `index.csv` has `vnir_refined` / `swir_refined`.
`vnir_match` / `swir_match` show how well the edges fit afterwards.

**2. Noisy labels.** Used the existing `clean_mask` and 8-class merge. Pixels not seen by both HSI cameras are set to 255, and to 0 in `hsi`.

**2b. Noisy frames and duplicates (added 18 Dec 2026).** Frames where less than 70% of a typical band is real scene (`vnir_signal`, `swir_signal`) and two duplicate photos get `use = False`.

**3. Brightness.** 05_15 is about 4x brighter than 05_16. `normalise()` gives every band of every frame mean 0 and std 1.
The sunlight readings do not follow the image brightness (checked on 42 frames), so we do not use them. This is not reflectance.

## Results (16 Dec version)

Full run with step 1b, 16 Dec 2026. (The first version, without 1b and the noise gate, had 421 usable frames.)

**381 of 504 frames are usable.** 421 pass the three-shift check; the noise gate then drops 40, mostly dark 05_16 frames.

| Session | Usable (of 72) |
|---|---|
| 05_15_23_parcel_b | 59 |
| 05_15_23_parcel_b_v2 | 54 |
| 05_15_23_parcel_b_v3 | 62 |
| 05_15_23_parcel_b_v4 | 67 |
| 05_16_23_campus | 62 |
| 05_16_23_parcel_b | 19 |
| 05_16_23_parcel_b_v2 | 58 |

The finer homography was kept for VNIR in 194 and for SWIR in 104 of the 381 frames; the others use the plain shift.

**Leftover misalignment on the 381 usable frames.** Phase correlation in 4x6 tiles, which the fix does not use, so it also sees
local errors. "Shift only" is the first version's alignment on the same frames. Tile numbers are not comparable with the
first version's whole-image check (VNIR 10.4 -> 2.0 px, SWIR 6.6 -> 1.0 px on 421 frames).

| Camera | Shift only | + homography | Frames above 4 px | Frames better / worse by > 1 px |
|---|---|---|---|---|
| VNIR | 3.2 px | 2.2 px | 114 -> 72 of 381 | 111 / 13 |
| SWIR | 2.1 px | 1.9 px | 8 -> 7 of 381 | 26 / 5 |

**Split** (`python src/dataset.py`): every class is in every part, but some only barely.

| Part | Frames | Dirt | Gravel | Paved | Grass | Veg. | Debris | Obstacle | Sky |
|---|---|---|---|---|---|---|---|---|---|
| train | 256 | 4.2 | 3.3 | 13.5 | 20.0 | 50.8 | 4.7 | 3.4 | 0.2 |
| val | 67 | 1.4 | 26.4 | 7.2 | 12.9 | 44.6 | 1.1 | 4.6 | 1.8 |
| test | 58 | 0.1 | 30.2 | 16.3 | 9.9 | 34.7 | 0.9 | 7.5 | 0.4 |

(% of labeled pixels.) Dirt in test (0.1%) is too rare to score reliably.

## Still open

- **VNIR alignment is better, not solved.** 72 of 381 usable frames (19%) are still above 4 px in the second check. We do not know how many are really off and how many are the second check failing.
- **One homography per frame is still a flat-ground model.** Trees, vehicles and bumps stand out of that plane, so parts of a frame can still be off, most likely at class borders. Fixing that would need per-pixel (optical-flow) alignment.
- **05_16_23_parcel_b VNIR is very noisy** (dark session): only 19 of 72 frames are usable.
- **Split (proposed 16 Dec 2026, in `SPLITS` in `src/clean.py`):** train = `05_15_23_parcel_b`, `_v2`, `_v3`, `05_16_23_campus`, `05_16_23_parcel_b`;
  val = `05_15_23_parcel_b_v4`; test = `05_16_23_parcel_b_v2`. Val is the richest session, so bands are ranked on it.
  Sky is 0.2% of train and dirt 0.1% of test. Agree on it as a group.
