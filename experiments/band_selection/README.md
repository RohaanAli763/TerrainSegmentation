# Band selection experiments (23 to 24 Dec 2026)

Baseline, RGB against hyperspectral, and band selection on Hyper-Drive.
The full write-up with figures is `Hyper-Drive_final_results_24dec.pdf` in this folder. Read that first.

## Headline numbers

Pretrained model (U-Net with a ResNet-34 encoder, ImageNet weights, all layers trained). mIoU on six classes, mean of 3 runs.

| Input | Validation | Test |
|---|---|---|
| RGB | 0.629 | 0.678 |
| All 33 bands | 0.622 | 0.502 |
| RGB + all 33 bands | 0.626 | 0.533 |
| Top 10 bands by ranking (3, 4, 5, 8, 13, 24, 25, 26, 29, 32) | 0.621 | 0.550 |
| 5 bands, one per group (3, 4, 5, 24, 29) | 0.622 | 0.484 |
| Top 3 bands by ranking (4, 5, 24) | 0.533 | 0.449 |
| 10 random bands | 0.551 | 0.431 |
| 5 random bands | 0.548 | 0.399 |
| 3 random bands | 0.442 | 0.343 |

Plain U-Net from `src/train.py`, trained from scratch: RGB 0.503 validation / 0.570 test; all 33 bands 0.451 / 0.408.

What it means:

- About 10 chosen bands do as well as all 33.
- Chosen bands beat random bands of the same number. Against evenly spaced bands the lead is small and inside the noise.
- RGB ties with hyperspectral on validation and is clearly better on test.

Runs of one setup differ by several points of mIoU, so do not read differences under about 0.05 as real.

## Files

| File | What it is |
|---|---|
| `fast.py` | Trainer: fixed 150-epoch schedule, no early stopping, score at the last epoch. Reuses the U-Net, augmentation, class weights and scoring from `src/train.py`. |
| `models.py` | The ResNet-34 U-Net. |
| `run_all.sh` | The 18 baseline runs (2 models x 3 inputs x 3 seeds). |
| `rank.py` | Band ranking by permutation importance on the training frames, using the three all-33-band models. Writes `ranking.json`. |
| `make_queue.py` | Builds the band sets (`subsets.json`) and the run list for `run_bands.sh`. |
| `run_bands.sh` | Trains a pretrained model on every band set. |
| `eval_test.py` | Scores every trained model on the test split. Writes `test_results.json`. |
| `run_*.json` | One per trained model: validation scores, confusion matrix, and the score after every epoch. |
| `results_logs/` | The training logs. `log_bands.txt` also holds an accidental repeat of some 3-band and 5-band runs. |

Model weights (`*.pt`) and the cached data (`*.npz`) are not in git. They are on the training laptop.

## To run again

From this folder, with the repo's `.venv` and the data in `data/`:

```
sh run_all.sh                          # 18 baselines, about 4 hours on an RTX 4050 laptop
../../.venv/Scripts/python.exe rank.py # band ranking
../../.venv/Scripts/python.exe make_queue.py 3 5 10
sh run_bands.sh                        # 33 band-subset runs, about 7 hours
../../.venv/Scripts/python.exe eval_test.py
```

Band numbers: 0 to 23 are VNIR, 24 to 32 are SWIR. A band list such as `4,5,24` is passed to `fast.py` as the channels argument.

The scripts were moved here from a working folder outside the repo and their paths were changed to match. Checked from this location: a one-epoch run of `fast.py` works, and `eval_test.py` reproduces a saved test score exactly. `rank.py` and the two shell scripts were not re-run here.

`rank.py` and `eval_test.py` need the trained weights (`run_*.pt`) in this folder, and `eval_test.py` rewrites `test_results.json` from whatever weights it finds. Without the weights, do not run them: the saved JSON files already hold the results.

## Cautions

- The test set has been scored. Do not change the training settings to improve test scores.
- Compare band sets of the same size only: 3-band models keep the original ImageNet first layer, others get an averaged one.
- Do not give SWIR bands in nm; their order is unconfirmed.
- The same seed does not reproduce exactly on the GPU (repeats moved single scores by up to 0.08).
