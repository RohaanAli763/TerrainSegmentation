> **Note (19 Dec 2026):** this page describes the 18 Dec state. Some of it changed after an independent review:
> the noise check no longer removes frames, a VNIR sensor pattern is also removed, 12 close-range parallax frames
> are excluded and misaligned strips lose their labels. Final numbers (469 of 504 frames used) are in `PREPROCESSING.md`.

# What changed in the data cleaning (18 Dec 2026)

This branch starts from the current `main` (shift + homography alignment, dataset class, U-Net
training) and adds the cleaning steps that were missing. The split is the same as in `main`.

## In short

| | `main` | This branch |
|---|---|---|
| Frames in the dataset | 504 | 504 (nothing is deleted) |
| Frames used | 381 | about 460 (expected; the full run will confirm) |
| Stain on SWIR images | still there | removed |
| Very noisy frames | rejected by edge match | rejected by measured noise |
| Duplicate photos | both used | one of each used |

More frames is a side effect. The aim was cleaner data.

## What we fixed

**1. Stain on all SWIR images.** Every SWIR image has the same blob and rings, because the fault is in
the sensor or lens. A model could learn the stain instead of the terrain. We learn the pattern from
the training drives and remove it before alignment. On two drives not used to learn it, what is left
is about the same as normal scene detail. Faint rings remain in very bright sky.

**2. Black edge pixels.** At the edge of a camera's view, pixels were mixed with black. In dark frames
this made the brightness spread up to 2x too large and squashed the real signal. They are now removed.

**3. Noisy frames.** Some dark 05_16 frames are mostly static in VNIR and would make VNIR bands look
useless in the band ranking. We measure how much of a band is real scene (neighbouring bands should
agree) and reject frames under 70%.

**4. Better check of the alignment.** Before, good frames were lost because one camera match looked
weak. Now the three cameras are matched together, and a frame is kept only if two different methods
give the same shift (within 4 px). With deliberately wrong photos they never agreed (0 of 90).
The homography from `main` is still applied afterwards. In a 56-frame test it improved VNIR by more than 1 px
in 15 of 52 usable frames and made none worse by that much.

**5. Duplicates.** 05_15 parcel_b frames 41 and 63 are copies of 14 and 53, so they are not used.

## Frames expected to be used (of 72 per drive)

| Split | Drive | Used | Not aligned | Too noisy | Duplicate |
|---|---|---|---|---|---|
| train | 05_15 parcel_b | 65 | 4 | 1 | 2 |
| train | 05_15 parcel_b_v2 | 68 | 4 | 0 | 0 |
| train | 05_15 parcel_b_v3 | 68 | 4 | 0 | 0 |
| train | 05_16 campus | 69 | 3 | 0 | 0 |
| train | 05_16 parcel_b | 53 | 5 | 14 | 0 |
| val | 05_15 parcel_b_v4 | 71 | 1 | 0 | 0 |
| test | 05_16 parcel_b_v2 | 66 | 0 | 6 | 0 |
| | **Total** | **460** | **21** | **21** | **2** |

## Checked, no frames removed

- **Blur:** the lowest-scoring frames still look sharp at the size we use.
- **Overexposed photos:** at most 23% of a photo is pure white. `white_rgb` in `index.csv` gives the share.
- **Unlabelled areas:** at most 24% of a frame, and those pixels are already ignored.
- **Near-copies:** 121 pairs of near-identical photos, none split across train, val and test.

## Files

- `src/clean.py` (new): stain, noise check, duplicates, split, optional 6-class labels
- `src/align.py` (new): the two-method alignment check
- `src/preprocess.py`: uses both; `index.csv` has a new column `use`
- `src/dataset.py`: loads frames with `use = True`; the split now lives in `clean.py`

`src/train.py` is unchanged.

## Everyone must do this after merging

Run `python src/preprocess.py` again (about 25 minutes). Old files are detected and remade.
Models trained on the old files must be trained again.

## Still open

- Labels are not consistent: in the near-copy pairs, 48% differ in 10%+ of pixels with 8 classes, 29% with 6.
  Training uses 8; `prepare_mask()` in `clean.py` can merge to 6 and ignore class borders. Decide as a group.
- In the 56-frame test, VNIR was still more than 4 px off in 8 of 52 usable frames by a rough check.
- VNIR bands 0-3 are the noisiest on 05_16, so compare the band ranking per day.
- Dirt is about 0.1% of the test labels and sky about 0.2% of train: too rare to score well.
