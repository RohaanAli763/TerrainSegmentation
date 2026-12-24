# Project context

Semester machine learning project by a group of 4: band selection for hyperspectral terrain segmentation on the Hyper-Drive dataset.

## Research questions
1. **Main:** can a few selected bands (top 3, 5, 10) segment terrain nearly as well as all 33? Which bands?
2. How does a U-Net do on all HSI bands compared with RGB, and with RGB + HSI?
3. Optional: does it work in a new scenario or on HSI-Drive?

## Current stage
EDA done. Preprocessing is finished (19 Dec 2026): 469 of 504 frames usable; read the section "For the U-Net and band-selection work" in `PREPROCESSING.md` before training. The dataset class with the session split (`src/dataset.py`) and U-Net training (`src/train.py`) exist. Band selection is done (24 Dec 2026): baselines, RGB against hyperspectral, and band subsets of 3, 5 and 10 are trained and scored on validation and test. Code, scores and the report are in `experiments/band_selection/`; read its `README.md` first. Update this section as the project moves.

## Layout
- `data/raw/Hyper-Drive/`: dataset, ignored by git, read-only (or set `HYPERDRIVE_ROOT`)
- `src/hyperdrive.py`: loading, mask cleaning, class grouping, alignment helpers
- `src/preprocess.py`: builds `data/processed`, using `src/clean.py` (SWIR and VNIR sensor patterns, duplicates, parallax frames, split, 6-class labels) and `src/align.py` (shift per frame, check of misaligned strips)
- `src/dataset.py`: PyTorch dataset; `src/train.py`: U-Net training
- `notebooks/01` to `04`: EDA, run in order. Each ends with a `## Summary` of findings; update it when findings change.
- `reference/wavelengths.json`: band and solar wavelengths with sources
- Later work goes in `.py` scripts. Training will run on Colab or Kaggle.

## Dataset facts
- 504 labeled frames: 7 sessions x 72. Only `05_16_23_campus` is on-road; it has almost no dirt, gravel or debris.
- Per frame: RGB 2054x2464, VNIR (215, 407, 24), SWIR (168, 211, 9), mask (RGB-sized), 305 solar values, tags.
- Bands 0-23 are VNIR (about 670-949 nm) and 24-32 are SWIR (about 1122-1657 nm). HSI has no blue or green.
- 16 raw classes; we use 8 merged ones (`CLASSES` in `src/hyperdrive.py`). Raw ids 0, 14 and 16 are ignored.

## Known problems
- **Masks are JPEGs:** false ids appear at class borders, and ids above 16 exist. Use `clean_mask` before merging.
- **Alignment:** the supplied homographies fit a close-up board. `CORRECTED` fixes the average only. `src/preprocess.py` adds a per-frame shift, then a per-frame homography for parallax where it helps, and flags frames it cannot trust (`use`). See `PREPROCESSING.md` for numbers. Objects above the ground plane can still be off.
- **Brightness:** 05_16 cubes are about 4-5x darker than 05_15, but the solar readings are not. Exposure probably changed and is not recorded.
- **No true reflectance:** actual exposure and matching dark frames were not found. Some solar readings are saturated (65535).
- **VNIR band order** (low to high) is inferred from the data, not confirmed.
- **SWIR band order is unconfirmed.** Data suggests SWIR bands 3-5 are 1383, 1467 and 1657 nm, but the 2025 calibration paper hints at plain low-to-high order. Grass vs gravel/paved also pointed to bands 3-5, but on only 2 frames. Do not label SWIR bands in nm yet.
- **Fixed sensor patterns:** SWIR has a ring-shaped stain, VNIR a blotchy pattern (about 20% of the fine detail on 05_16). `src/clean.py` removes both before alignment; faint rings remain in very bright sky.
- **VNIR noise:** dark 05_16 frames are noisier. The noise check (`clear` in `index.csv`) turned out to measure scene contrast, so it no longer removes frames; it is kept for information.
- **Near-copies:** `05_15_23_parcel_b` frames 8 and 66 nearly match frames in `05_15_23_parcel_b_v2` (8 and 66 are now excluded with the close-range parallax frames). Never put near-copies on opposite sides of a split.
- **Labels disagree** between near-identical photos (Grass vs Vegetation, Dirt vs Debris); `--six` in `train.py` merges these pairs.
- **Day is visible after normalisation:** rank bands per day or on both days, not on one day only.
- **Frame numbers are not in time order,** so a session cannot be split by number.

## Decisions
- Split by whole session, never by random frame.
- Bands were ranked on the training frames (not validation, as first planned), so validation stayed untouched for comparing band sets. The test set has now been scored; do not tune anything against it.
- Permutation importance is the ranking method; PCA only shows redundancy. Correlated bands can hide each other, so group them and compare with random band sets.
- Main lighting plan: illumination-robust normalisation (dark subtraction, then per-frame per-band standardisation). Solar correction is an experiment. Do not call either one reflectance.
- If pixels are normalised by their own mean, use only the selected bands.
- Do not contact the dataset authors for now.

## Working rules
- Write the code; the user runs it on the full dataset. Test only on a few frames, in a temporary folder.
- Never modify, move or delete anything in `data/raw`.
- Do not commit or push unless asked. Work on a branch, not `main`.
- Keep the code simple and the file count low. Explain in plain words.
- Say clearly what is measured, inferred or unknown.
- Keep personal details (student IDs, emails) out of the repo.
