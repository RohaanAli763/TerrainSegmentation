# Preprocessing log

What was wrong with the raw data, what we did about it, and what is still open.
Numbers are from the full run of 19 Dec 2026 (all 504 frames) unless noted. "px" means pixels of the 256x416 grid.

History: first version 13 Dec (shift per frame, masks, normalisation); 16 Dec homography for parallax,
split, dataset class; 18 Dec SWIR stain, noise check, duplicates (`WHAT_CHANGED.md`); 19 Dec independent
review and fixes (section "19 Dec review" below).

## How to run

```bash
python src/preprocess.py                    # all frames -> data/processed (2.8 GB, about 15 minutes)
python src/preprocess.py --per-session 2    # quick try on 14 frames
python src/dataset.py                       # frames and class shares per split
```

It continues where it stopped if interrupted, and remakes all files if they come from an older version.
The output is ignored by git: run it once, or get the folder from a teammate.
The first run also measures the sensor patterns (`data/processed/sensor_fix.npz`, about 2 minutes).

## What you get

One `<frame_id>.npz` per frame:

| Key | Shape | Content |
|---|---|---|
| `hsi` | (256, 416, 33) float16 | bands 0-23 VNIR, 24-32 SWIR, aligned, sensor patterns removed, **not normalised** (SWIR divided by 8 to fit) |
| `rgb` | (256, 416, 3) uint8 | cropped to the same area |
| `mask` | (256, 416) uint8 | 0-7 = our 8 classes, 255 = ignore |

`index.csv` has one row per frame: session, split, alignment numbers, `use`, the reason a frame is not used
(`align_ok`, `duplicate`, `parallax`), information columns (`vnir_signal`, `swir_signal`, `clear`, `white_rgb`),
`off_rows` (rows whose labels were removed, see step 2) and pixels per class.

To use it: `HyperDriveDataset` in `src/dataset.py` does everything (only `use` frames, `normalise()`, flips for train).
Pick the input with `channels`: `"hsi"`, `"rgb"`, `"rgb+hsi"` or a list of band indices.
Label options: `six=True` merges Grass+Vegetation and Dirt+Debris; `border=k` ignores pixels within k px of a class border.
In training: `python src/train.py --channels hsi --six --border 1`.

## For the U-Net and band-selection work (read this first)

Short rules for whoever trains models, and for their AI assistant.

1. **Get the data.** Run `python src/preprocess.py` or copy a teammate's `data/processed`. It is the current version if
   `index.csv` has an `off_rows` column. Older folders are remade automatically by `preprocess.py`.
2. **Load only through `HyperDriveDataset`** (`src/dataset.py`). It keeps only `use = True` frames, normalises each frame,
   ignores label 255 and flips train images. Do not normalise again and do not use frames with `use = False`.
3. **Keep the split as it is** (by session, in `clean.SPLIT_OF`): train 326, val 71, test 72 frames.
   Pick models and bands on val; run test once at the end.
4. **Same settings for every input.** RGB, all HSI, RGB+HSI and every band subset must use the same frames, labels,
   epochs and seed, or the comparison is not fair. Channels: `--channels rgb | hsi | rgb+hsi | 3,10,27`.
5. **Labels:** we recommend `--six --border 1` for the main results (the 8-class labels contradict each other between
   near-identical photos). If 8 classes are reported, say so. Dirt and Sky are too rare to score reliably.
6. **Days:** val is all 05_15 (bright day), test all 05_16 (dark day). So a band ranking on val is a ranking for 05_15,
   and the test score measures a new day, not a new place. Report the drop from val to test for RGB and HSI side by side.
7. **Band numbers:** 0-23 VNIR (about 670-949 nm), 24-32 SWIR. Do not give SWIR bands in nm; their order is unconfirmed.

## Steps, in the order the code runs them

1. **Sensor patterns.** Every SWIR image has the same blob and rings, and VNIR has a blotchy fixed pattern that is
   about 20% of the fine detail on the dark day 05_16. Both sit on fixed sensor pixels. `clean.py` learns a per-pixel
   offset and gain from the training drives (no labels) and removes them from the raw cubes before alignment.
2. **Alignment.** The supplied matrices are far off outdoors; `CORRECTED` fixes the average. The leftover shift differs
   per frame, so `align.py` finds one shift per frame and camera, matching all three camera pairs together, twice, with
   different features and bands. If the two answers differ by more than 4 px the frame is not used (`align_ok`).
   Then, where it clearly helps, a homography (shift + small stretch and tilt) follows parallax (`vnir_refined`, `swir_refined`).
   SWIR bands 3, 4 and 5 sit 1.4, 0.9 and 0.35 px higher than the other SWIR bands on both days; they are moved down by
   that much (`BAND_SHIFT`). After that every band is within 0.2 px of its camera.
   Last, each horizontal strip (64 rows) is matched again on its own with two different features. Where both say VNIR or
   SWIR is still more than 6 px off, those rows get no labels (`align.off_rows`, count in `off_rows`). One shift per frame
   cannot follow everything: in `05_15_23_parcel_b_v4_0`, for example, the ground at the bottom is 15 px off while the top fits.
   Only labels are removed; nothing wrong is added.
3. **Labels.** JPEG noise is removed by a 9x9 majority vote (`clean_mask`), 16 classes are merged to 8, and pixels not
   seen by both HSI cameras become 255. Edge pixels that are part black are set to 0 in `hsi`.
4. **Frames not used:** two exact duplicate photos, and 12 copies of one close-range view (see the review below).
5. **Brightness** (when loading). 05_15 is about 4x brighter than 05_16 and the sunlight readings do not explain it,
   so `normalise()` gives every band of every frame mean 0 and std 1. This is not reflectance.

## Results (19 Dec 2026)

**469 of 504 frames are used (93%).**

| Split | Session | Used (of 72) | Not aligned | Duplicate | Close-range parallax |
|---|---|---|---|---|---|
| train | 05_15_23_parcel_b | 64 | 4 | 2 | 2 |
| train | 05_15_23_parcel_b_v2 | 59 | 7 | 0 | 10 |
| train | 05_15_23_parcel_b_v3 | 68 | 4 | 0 | 0 |
| train | 05_16_23_campus | 70 | 2 | 0 | 0 |
| train | 05_16_23_parcel_b | 65 | 7 | 0 | 0 |
| val | 05_15_23_parcel_b_v4 | 71 | 1 | 0 | 0 |
| test | 05_16_23_parcel_b_v2 | 72 | 0 | 0 | 0 |
| | **Total** | **469** | **25** | **2** | **12** |

A frame can have more than one reason (4 parallax frames also failed alignment), so the reasons add up to more than the 35 frames not used.

**Leftover misalignment on used frames** (whole-image phase correlation, a method the fix does not use):
VNIR 11.1 -> 1.8 px, SWIR 7.1 -> 0.8 px (median). In six 128 px tiles per frame, which also see local errors, the medians are VNIR 15.6 -> 7.3 px and SWIR 8.0 -> 2.3 px
(tiles on dark, flat ground give noisy answers, so these are upper bounds). After alignment 142 of 469 frames are still
more than 4 px off in VNIR (whole image), 15 in SWIR. The homography was kept for VNIR in 212 and for SWIR in 124 of the
469 frames.

**Misaligned strips:** 97 of the 469 frames lost the labels of at least one strip, 5.9% of all rows in total (on average
70-80 rows in a frame that has any). A third method (intensity matching, red vs VNIR band 0) confirms 61 of the 67
flagged VNIR strips it can measure as more than 4 px off. In low-texture strips (smooth ground, sky) no method can
measure the alignment reliably, so errors there can neither be confirmed nor ruled out.

**Split** (% of labelled pixels). Every class is in every split, but some only barely.

| Split | Frames | Dirt | Gravel | Paved | Grass | Veg. | Debris | Obstacle | Sky |
|---|---|---|---|---|---|---|---|---|---|
| train | 326 | 3.8 | 3.4 | 11.9 | 18.4 | 54.2 | 5.3 | 2.9 | 0.2 |
| val | 71 | 1.2 | 22.1 | 6.3 | 13.2 | 49.4 | 1.2 | 4.8 | 1.9 |
| test | 72 | 0.1 | 33.0 | 13.7 | 10.6 | 34.4 | 1.6 | 6.2 | 0.4 |

Class weights for training (8 classes, 1/sqrt(share)): 0.84 0.89 0.47 0.38 0.22 0.70 0.96 3.55.

## 19 Dec review

An independent audit and a second check of it found no bug that blocks training. Changes made:

- **VNIR sensor pattern removed** (step 1). On the test session the fixed pattern in band 0 went from 23% to 5% of the fine
  detail; nothing was clipped and band means are unchanged. On 05_15 it was already small.
- **12 frames excluded for close-range parallax:** `05_15_23_parcel_b_v2` 6, 9, 17, 18, 19, 31, 40, 48, 55, 68 and
  `05_15_23_parcel_b` 8, 66, all copies of one view with a bush right in front of the camera. After alignment the ground
  was still about 15 px off in VNIR (checked by eye and with two different measurements). One shift or homography cannot
  fit a near bush and the ground at once. Little real data is lost because they are copies.
- **The noise check no longer drops frames.** It mostly measured scene contrast, not noise: the dropped frames had the
  same noise level as kept ones and half the contrast. It also dropped 7 test frames by HSI quality, which would favour
  HSI over RGB. `vnir_signal`, `swir_signal` and `clear` stay in `index.csv` for information. This brought back 23 frames.
- **`train.py`:** the mask was resized with `nearest` and the image bilinearly, so they were up to about 1 px apart after
  the random zoom; now `nearest-exact`.
- **Label options** (`--six`, `--border`) added to `dataset.py` and `train.py`, default unchanged (8 classes, no border).
- **SWIR band offsets fixed** (`BAND_SHIFT`, step 2).
- **Misaligned strips lose their labels** (`off_rows`, step 2). This replaces trying to warp them, which on dark,
  low-texture images could invent movement and could not be checked.

## Still open

- **Labels disagree** between near-identical photos, almost all Grass vs Vegetation and Dirt vs Debris: 45% of the 55 near-copy
  pairs differ in 10%+ of pixels with 8 classes, 15% with 6 classes (37% and 4% if class borders are left out). Results with 8 classes should be read with care; training
  with `--six` is recommended. Decide as a group.
- **Smaller local errors remain.** Strips 4-6 px off keep their labels, and strips without texture cannot be checked. Exact per-pixel alignment would need optical flow; we judged it too risky to verify.
- **The day is still visible after normalisation.** A simple pixel classifier tells 05_15 from 05_16 from one normalised HSI pixel
  about 97% of the time, and HSI learned on 05_15 transfers worse to 05_16 than RGB does. Rank bands per day, or on data from both days.
- **Val and test are the same trail on different days**, so the test score measures a new day, not a new place.
  The 469 frames are about 350 distinct views; val has about 47.
- **Rare classes:** Dirt is 0.1% of test and Sky 0.2% of train, too little to score reliably.
- **VNIR band 0** is about 0.8 px off the other VNIR bands on 05_16 but not on 05_15, so it was not moved.
- **The near-copy check** (`clean.NEAR_COPY`) is weak: different places can score 0.95. No near-copies cross the split by feature matching.
- SWIR band order is unconfirmed; do not name SWIR bands in nm.
