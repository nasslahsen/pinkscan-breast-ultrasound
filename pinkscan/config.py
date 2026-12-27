"""Paths and constants shared by the app, the training script and the tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "pinkscan_mobilenetv2.keras"
EVALUATION_PATH = MODELS_DIR / "evaluation.json"
CROSS_VALIDATION_PATH = MODELS_DIR / "cross_validation.json"
EXTERNAL_TEST_PATH = MODELS_DIR / "external_test.json"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

SAMPLES_DIR = ROOT / "data" / "samples"
SAMPLES_INDEX_PATH = SAMPLES_DIR / "samples.json"

DATASET = {
    "name": "Curated BUSI",
    "curators": "Aumente-Maestro C., Díez J., Remeseiro B.",
    "curation_paper": "Comput. Methods Programs Biomed. 260:108540 (2025)",
    "curation_doi": "10.1016/j.cmpb.2024.108540",
    "doi": "10.5281/zenodo.19047974",
    "url": "https://doi.org/10.5281/zenodo.19047974",
    "license": "CC BY 4.0",
    "source_dataset": "BUSI (Al-Dhabyani et al., Data in Brief 28:104863, 2020)",
    "source_doi": "10.1016/j.dib.2019.104863",
}

IMAGE_SIZE = (224, 224)
UPLOAD_TYPES = ("png", "jpg", "jpeg")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
MIN_IMAGE_SIDE = 64

# Layer names fixed by the training script; Grad-CAM relies on them.
BACKBONE_LAYER = "backbone"
RESCALE_LAYER = "rescale"
POOL_LAYER = "pool"
CLASSIFIER_LAYER = "classifier"
