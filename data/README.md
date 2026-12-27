# Data

PinkScan ships the few images it needs to run the app and the tests straight after cloning.
The full dataset is downloaded separately and is never committed.

| Path | Contents | Used by |
|---|---|---|
| `samples/` | 6 test-set images (PNG) | *Try the model* page, tests |
| `samples/samples.json` | file names, dataset labels, source files, credits | app, tests |
| `curated_busi/` | full dataset from `scripts/download_data.py` (git-ignored) | training |

## Sample images

The samples were drawn at random (fixed seed) from PinkScan's test split, one per lesion group,
by `scripts/export_assets.py`. The model never saw them during training. They were not chosen
to flatter it: the model gets 1 of the 6 wrong at its operating threshold.

| File | Dataset label | Model output | Model score | Source file |
|---|---|---|---|---|
| `samples/benign_01.png` | benign | benign | 0.017 | `Curated BUSI/images/benign_id_357.png` |
| `samples/benign_02.png` | benign | benign | 0.261 | `Curated BUSI/images/benign_id_343.png` |
| `samples/benign_03.png` | benign | benign | 0.289 | `Curated BUSI/images/benign_id_388.png` |
| `samples/malignant_01.png` | malignant | benign | 0.062 | `Curated BUSI/images/malignant_id_148.png` |
| `samples/malignant_02.png` | malignant | malignant | 0.801 | `Curated BUSI/images/malignant_id_84.png` |
| `samples/malignant_03.png` | malignant | malignant | 0.760 | `Curated BUSI/images/malignant_id_108.png` |

Changes from the source: renamed and converted to 8-bit RGB PNG. Pixel content is otherwise
unchanged.

## Licence and citation

The images in `samples/` and the ultrasound images in `docs/images/` are redistributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use them, cite both
datasets:

- **Curated BUSI.** Aumente-Maestro C., Díez J., Remeseiro B.
  [doi:10.5281/zenodo.19047974](https://doi.org/10.5281/zenodo.19047974). Curation method described in
  Comput. Methods Programs Biomed. 260:108540 (2025),
  [doi:10.1016/j.cmpb.2024.108540](https://doi.org/10.1016/j.cmpb.2024.108540).
- **BUSI.** Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. Dataset of breast ultrasound images.
  Data in Brief 28:104863 (2020),
  [doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863).

## Full dataset

```bash
uv run python scripts/download_data.py
```

This downloads Curated BUSI from Zenodo into `data/curated_busi/` and checks every file
against its published checksum. You need it only to retrain the model or regenerate the samples
and figures; the app and the test suite run without it.
