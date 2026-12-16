# Preprocessing log

What was wrong with the raw data, what we did about it, and what is still open.
Numbers are from all 504 frames (13 Dec 2026) unless noted. "px" means pixels of the 256x416 grid.

## How to run

```bash
python src/preprocess.py                    # all frames -> data/processed (2.8 GB)
python src/preprocess.py --per-session 2    # quick try on 14 frames
```

It continues where it stopped if interrupted. The output is ignored by git, so everyone runs it once.

## What you get

One `<frame_id>.npz` per frame:

| Key | Shape | Content |
|---|---|---|
| `hsi` | (256, 416, 33) float16 | bands 0-23 VNIR, 24-32 SWIR, aligned, **not normalised** (SWIR divided by 8 to fit) |
| `rgb` | (256, 416, 3) uint8 | cropped to the same area |
| `mask` | (256, 416) uint8 | 0-7 = our 8 classes, 255 = ignore |

`index.csv` has one row per frame: session, alignment numbers, `align_ok`, pixels per class.

To use it: keep only rows with `align_ok = True`, call `normalise()` from `src/preprocess.py` on `hsi` or `rgb`, and make the loss ignore 255.

## What we fixed

**1. Cameras not lined up.** The leftover shift is different in every frame, so one fixed matrix is not enough.
We measure it per frame and undo it. VNIR bands 0-3 are used for matching because they are closest to red light.
To know if a measurement is right, we measure RGB-VNIR, RGB-SWIR and SWIR-VNIR: if the three do not add up within 4 px, the frame gets `align_ok = False` and is left uncorrected.

**2. Noisy labels.** Used the existing `clean_mask` and 8-class merge. Pixels not seen by both HSI cameras are set to 255.

**3. Brightness.** 05_15 is about 4x brighter than 05_16. `normalise()` gives every band of every frame mean 0 and std 1.
The sunlight readings do not follow the image brightness (checked on 42 frames), so we do not use them. This is not reflectance.

## Results

**421 of 504 frames are usable:**

| Session | Usable (of 72) |
|---|---|
| 05_15_23_parcel_b | 62 |
| 05_15_23_parcel_b_v2 | 55 |
| 05_15_23_parcel_b_v3 | 62 |
| 05_15_23_parcel_b_v4 | 67 |
| 05_16_23_campus | 63 |
| 05_16_23_parcel_b | 42 |
| 05_16_23_parcel_b_v2 | 70 |

**Median leftover shift on usable frames**, measured with a second method (phase correlation) that the fix does not use:

| Camera | Before | After | Still above 4 px |
|---|---|---|---|
| VNIR | 10.4 px | 2.0 px | 136 of 421 frames |
| SWIR | 6.6 px | 1.0 px | 11 of 421 frames |

## Still open

- **VNIR alignment is better, not solved.** About a third of usable frames are above 4 px in the second check. We do not know how many are really off and how many are the second check failing.
- **Only whole-image shifts are fixed.** Near and far objects shift differently, so parts of a frame can still be off, most likely at class borders.
- **The split is not decided.** It must be by session, with `05_15_23_parcel_b` and `05_15_23_parcel_b_v2` on the same side (near-duplicate frames).
  Dirt is rare on 05_16 (0.1-1.4% of labeled pixels) and paved is almost only in campus, `05_15_23_parcel_b_v4` and `05_16_23_parcel_b_v2`.
- The PyTorch dataset class does not exist yet.
