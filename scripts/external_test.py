"""Test the shipped model on BUS-BRA, a dataset from another country, without changing it.

BUS-BRA (Gómez-Flores et al. 2024) holds 1,875 breast ultrasound images of 1,064 patients
from Brazil, with biopsy-proven labels. PinkScan never saw them in training, validation or
threshold selection. The model and its threshold are used exactly as the app uses them.

The images are read from the archive in memory and are not redistributed.

Usage:
  uv run python scripts/external_test.py
"""

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import EVALUATION_PATH, EXTERNAL_TEST_PATH  # noqa: E402
from pinkscan.core.imaging import load_image, to_model_input  # noqa: E402
from pinkscan.core.inference import load_model, score_batch  # noqa: E402
from pinkscan.training import metrics  # noqa: E402
from scripts.download_data import download, fetch_json  # noqa: E402

RECORD = 8231412
CITATION = (
    "Gómez-Flores W., Gregorio-Calas M. J., Pereira W. C. A. (2024). BUS-BRA: A Breast "
    "Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems. Medical Physics "
    "51:3110-3123. doi:10.1002/mp.16812"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "bus_bra" / "BUSBRA.zip")
    parser.add_argument("--output", type=Path, default=EXTERNAL_TEST_PATH)
    args = parser.parse_args()
    if not args.archive.is_file():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        entry = fetch_json(f"https://zenodo.org/api/records/{RECORD}")["files"][0]
        download(entry["links"]["self"], args.archive, entry["checksum"])

    with zipfile.ZipFile(args.archive) as archive:
        table = io.StringIO(archive.read("BUSBRA/bus_data.csv").decode("utf-8-sig"))
        rows = list(csv.DictReader(table))
        pixels = np.stack(
            [
                to_model_input(load_image(archive.read(f"BUSBRA/Images/{row['ID']}.png")))
                for row in rows
            ]
        )
    labels = np.array([row["Pathology"] == "malignant" for row in rows], dtype=int)
    patients = np.array([int(row["Case"]) for row in rows])

    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    threshold = evaluation["threshold"]["value"]
    scores = score_batch(load_model(), pixels)
    report = {
        "dataset": {
            "name": "BUS-BRA",
            "doi": f"10.5281/zenodo.{RECORD}",
            "license": "CC BY 4.0",
            "citation": CITATION,
        },
        "images": len(rows),
        "patients": len(np.unique(patients)),
        **metrics.screening_metrics(labels, scores, threshold),
        "auc": metrics.roc_summary(labels, scores, patients)["auc"],
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
