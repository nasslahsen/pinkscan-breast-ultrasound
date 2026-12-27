"""Cross-validate the PinkScan recipe over every image, for one or more backbones.

The shipped model is tested on 57 images, which leaves wide intervals. Here the lesion
groups are divided into five folds. Each fold is the test set once, the next fold is its
validation set, and the other three train a fresh model with the recipe of
``scripts/train.py``. The threshold of each fold comes from its own validation set.

Every backbone sees the same folds and the same settings: none is tuned, and nothing is
chosen from these results. A finished fold is kept in ``--work-dir``, so an interrupted
run continues where it stopped.

Usage:
  uv run python scripts/cross_validate.py
"""

import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import CROSS_VALIDATION_PATH  # noqa: E402
from pinkscan.core.imaging import load_image_file, to_model_input  # noqa: E402
from pinkscan.core.inference import apply_threshold, score_batch  # noqa: E402
from pinkscan.training import grouping, metrics  # noqa: E402
from pinkscan.training.data import discover_images  # noqa: E402
from pinkscan.training.model import (  # noqa: E402
    ARCHITECTURES,
    augmentation,
    build_model,
    compile_model,
    unfreeze_top,
)
from pinkscan.training.splitting import grouped_stratified_parts  # noqa: E402
from scripts.train import fit, make_dataset  # noqa: E402

FOLDS = 5
MIN_SENSITIVITY = 0.90
HEAD_EPOCHS, FINETUNE_EPOCHS, FINETUNE_LAYERS, BATCH_SIZE = 20, 20, 40, 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES)
    )
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(FOLDS)))
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "cross_validation")
    parser.add_argument("--output", type=Path, default=CROSS_VALIDATION_PATH)
    return parser.parse_args()


def run_fold(architecture: str, pixels, labels, folds, fold: int, seed: int) -> dict:
    """Train on three folds, choose the threshold on one, score the one left out."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed + fold)
    test = np.flatnonzero(folds == fold)
    validation = np.flatnonzero(folds == (fold + 1) % FOLDS)
    train = np.setdiff1d(np.arange(len(labels)), np.concatenate([test, validation]))

    counts = np.bincount(labels[train], minlength=2)
    class_weight = {c: float(counts.sum() / (2 * counts[c])) for c in range(2)}
    train_ds = make_dataset(
        pixels[train], labels[train], BATCH_SIZE, seed, augment=augmentation(seed)
    )
    val_ds = make_dataset(pixels[validation], labels[validation], BATCH_SIZE, seed)
    model = build_model(architecture=architecture)
    compile_model(model, 1e-3)
    fit(model, train_ds, val_ds, HEAD_EPOCHS, class_weight)
    unfreeze_top(model, FINETUNE_LAYERS)
    compile_model(model, 1e-5)
    fit(model, train_ds, val_ds, FINETUNE_EPOCHS, class_weight)

    threshold = metrics.select_threshold(
        labels[validation], score_batch(model, pixels[validation]), MIN_SENSITIVITY
    )
    return {
        "threshold": threshold,
        "test": test.tolist(),
        "scores": [float(score) for score in score_batch(model, pixels[test])],
    }


def summarise(folds: list[dict], labels: np.ndarray, groups: np.ndarray) -> dict:
    """Pool the decisions over all images; average the AUC over folds.

    Scores of different models are not on one scale, so the AUC is computed inside each
    fold. Decisions use each fold's own threshold, so they can be pooled.
    """
    decisions = np.zeros(len(labels))
    aucs = []
    for fold in folds:
        test, scores = np.array(fold["test"]), np.array(fold["scores"])
        decisions[test] = apply_threshold(scores, fold["threshold"])
        aucs.append(float(roc_auc_score(labels[test], scores)))
    pooled = metrics.screening_metrics(labels, decisions, 0.5)
    del pooled["threshold"]
    return {
        **pooled,
        "auc": {"mean": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1)), "folds": aucs},
        "thresholds": [fold["threshold"] for fold in folds],
    }


def main() -> int:
    args = parse_args()
    records = discover_images(args.data)
    if not records:
        print(f"No benign/malignant images found under {args.data}. Run scripts/download_data.py.")
        return 1
    labels = np.array([r.label for r in records])
    images = [load_image_file(r.path) for r in records]
    similarity = grouping.similarity_matrix(
        np.stack([grouping.thumbnail_vector(im) for im in images])
    )
    groups = grouping.connected_groups(similarity, grouping.DEFAULT_NCC_THRESHOLD, labels)
    folds = grouped_stratified_parts(labels, groups, [1 / FOLDS] * FOLDS, args.seed)
    pixels = np.stack([to_model_input(im) for im in images])

    args.work_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for architecture in args.architectures:
        done = []
        for fold in args.folds:
            path = args.work_dir / f"{architecture}_seed{args.seed}_fold{fold}.json"
            if not path.is_file():
                result = run_fold(architecture, pixels, labels, folds, fold, args.seed)
                path.write_text(json.dumps(result), encoding="utf-8")
            done.append(json.loads(path.read_text(encoding="utf-8")))
            print(f"{architecture}: fold {fold} done", flush=True)
        if len(done) == FOLDS:
            results[architecture] = summarise(done, labels, groups)
    if len(results) < len(args.architectures) or len(args.folds) < FOLDS:
        return 0

    report = {
        "images": len(labels),
        "lesion_groups": len(np.unique(groups)),
        "folds": FOLDS,
        "seed": args.seed,
        "min_sensitivity": MIN_SENSITIVITY,
        "models": results,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, result in results.items():
        print(
            f"{name}: AUC {result['auc']['mean']:.3f} (SD {result['auc']['sd']:.3f}), "
            f"sensitivity {result['sensitivity']['value']:.3f}, "
            f"specificity {result['specificity']['value']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
