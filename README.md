# TerrainSegmentation

Which spectral bands matter for terrain segmentation? We use the [Hyper-Drive](https://river-lab.github.io/hyper_drive_data/) dataset (RGB + hyperspectral images from an off-road robot) to test whether a few selected bands can do nearly as well as all 33.

**Current stage:** exploring the data (EDA). No preprocessing or models yet.

## Setup (once)

```bash
git clone https://github.com/RohaanAli763/TerrainSegmentation.git
cd TerrainSegmentation
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer is needed.

## Data (once, about 10 GB)

```bash
git clone --depth 1 https://github.com/RIVeR-Lab/hyper_drive_data.git data/raw/Hyper-Drive
```

Already have it? Move it to `data/raw/Hyper-Drive` instead. Check that `data/raw/Hyper-Drive/VNIR_RAW` exists. If your copy is somewhere else, set the environment variable `HYPERDRIVE_ROOT` to its path.

Do not use the Hugging Face copy: it has a different format. The dataset is ignored by git, and our code only reads it.

## Run the notebooks

1. Open the `TerrainSegmentation` folder in VS Code (Python and Jupyter extensions installed).
2. Open a notebook, choose the `.venv` kernel and click **Run All**.

| Notebook | What you learn |
|---|---|
| `01_dataset_overview` | Folders, shapes, sessions, what one frame looks like |
| `02_labels_and_classes` | The 16 classes, how common they are, mask noise, the 8-class grouping |
| `03_bands_and_light` | The 33 bands, which are similar, lighting differences |
| `04_alignment_and_class_spectra` | Whether RGB and HSI line up; spectrum of each terrain |

`FRAMES_PER_SESSION` at the top of each notebook sets how much data is used: a small number is quick, `None` uses all 72 frames per session.

## Files

| Path | Purpose |
|---|---|
| `src/hyperdrive.py` | Loading code shared by the notebooks |
| `reference/wavelengths.json` | Band and solar wavelengths, with sources |
| `CLAUDE.md` | Project context for Claude Code |

## Working together

- Run `git pull` before you start.
- Work on a branch and open a pull request; do not push to `main` directly.
- Use **Clear All Outputs** before committing a notebook.
