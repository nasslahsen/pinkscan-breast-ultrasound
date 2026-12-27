"""Train and evaluate the PinkScan classifier with a leakage-aware split.

Pipeline:
  1. discover benign/malignant images (masks and "normal" excluded);
  2. group near-identical frames (pinkscan.training.grouping);
  3. split whole groups 70/15/15, stratified by class;
  4. train the head, then fine-tune the top of MobileNetV2 (early stopping on
     validation AUC);
  5. pick the operating threshold on the validation set only;
  6. evaluate once on the untouched test set with the app's decision rule.

Usage:
  uv run python scripts/train.py --data data/curated_busi
"""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import (  # noqa: E402
    DATASET,
    EVALUATION_PATH,
    MODEL_PATH,
    TEST_PREDICTIONS_PATH,
    TRAINING_HISTORY_PATH,
)
from pinkscan.core.imaging import load_image_file, to_model_input  # noqa: E402
from pinkscan.core.inference import load_model, score_batch  # noqa: E402
from pinkscan.training import grouping, metrics  # noqa: E402
from pinkscan.training.data import discover_images  # noqa: E402
from pinkscan.training.model import (  # noqa: E402
    augmentation,
    build_model,
    compile_model,
    unfreeze_top,
)
from pinkscan.training.splitting import SPLITS, grouped_stratified_split  # noqa: E402

CLASS_NAMES = ("benign", "malignant")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ncc-threshold", type=float, default=grouping.DEFAULT_NCC_THRESHOLD)
    parser.add_argument(
        "--min-sensitivity",
        type=float,
        default=0.90,
        help="validation sensitivity the operating threshold must reach",
    )
    parser.add_argument("--head-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--finetune-layers", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="stop after grouping and splitting")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="write artefacts here instead of models/ (for experiments)",
    )
    return parser.parse_args()


def split_summary(labels, groups, splits) -> dict:
    summary = {}
    for split in SPLITS:
        in_split = splits == split
        summary[split] = {
            name: {
                "images": int(np.sum(in_split & (labels == cls))),
                "groups": len(np.unique(groups[in_split & (labels == cls)])),
            }
            for cls, name in enumerate(CLASS_NAMES)
        }
    return summary


def make_dataset(images, labels, batch_size, seed, augment=None):
    ds = tf.data.Dataset.from_tensor_slices((images, labels.astype("float32")))
    if augment is not None:
        ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augment is not None:
        ds = ds.map(
            lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def fit(model, train_ds, val_ds, epochs, class_weight):
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=6, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.3, patience=3),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        shuffle=False,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def main() -> int:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    records = discover_images(args.data)
    if not records:
        print(f"No benign/malignant images found under {args.data}. Run scripts/download_data.py.")
        return 1
    labels = np.array([r.label for r in records])
    pil_images = [load_image_file(r.path) for r in records]

    similarity = grouping.similarity_matrix(
        np.stack([grouping.thumbnail_vector(im) for im in pil_images])
    )
    groups = grouping.connected_groups(similarity, args.ncc_threshold, labels)
    splits = grouped_stratified_split(labels, groups, seed=args.seed)
    summary = split_summary(labels, groups, splits)
    group_sizes = np.bincount(groups)
    print(
        f"{len(records)} images, {len(group_sizes)} groups "
        f"({int(np.sum(group_sizes > 1))} with >1 image, largest {group_sizes.max()})"
    )
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0

    out_dir = args.output_dir or MODEL_PATH.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pixels = np.stack([to_model_input(im) for im in pil_images])
    idx = {s: np.flatnonzero(splits == s) for s in SPLITS}

    counts = np.bincount(labels[idx["train"]], minlength=2)
    class_weight = {c: float(counts.sum() / (2 * counts[c])) for c in range(2)}
    train_ds = make_dataset(
        pixels[idx["train"]],
        labels[idx["train"]],
        args.batch_size,
        args.seed,
        augment=augmentation(args.seed),
    )
    val_ds = make_dataset(
        pixels[idx["validation"]], labels[idx["validation"]], args.batch_size, args.seed
    )

    model = build_model()
    compile_model(model, 1e-3)
    history = {"head": fit(model, train_ds, val_ds, args.head_epochs, class_weight)}
    unfreeze_top(model, args.finetune_layers)
    compile_model(model, 1e-5)
    history["finetune"] = fit(model, train_ds, val_ds, args.finetune_epochs, class_weight)
    # Save weights in a fresh, uncompiled copy so the file holds no optimizer state.
    exported = build_model(pretrained=False)
    exported.set_weights(model.get_weights())
    exported.save(out_dir / MODEL_PATH.name)

    # Score with the file as the app loads it, so the metrics describe the shipped model.
    shipped = load_model(out_dir / MODEL_PATH.name)
    scores = {s: score_batch(shipped, pixels[i]) for s, i in idx.items()}
    y = {s: labels[i] for s, i in idx.items()}
    threshold = metrics.select_threshold(
        y["validation"], scores["validation"], args.min_sensitivity
    )
    nearest_train = grouping.nearest_neighbour_similarity(similarity, idx["test"], idx["train"])

    evaluation = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": {
            "file": MODEL_PATH.name,
            "architecture": "MobileNetV2 (ImageNet weights) + global average pooling + "
            "dropout + sigmoid unit",
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "score": "sigmoid output trained with class weights; not a calibrated probability",
        },
        "dataset": {
            **DATASET,
            "images": len(records),
            "by_class": {n: int(np.sum(labels == c)) for c, n in enumerate(CLASS_NAMES)},
        },
        "grouping": {
            "method": "connected components of same-class pairs with NCC >= threshold "
            "on 16x16 grayscale thumbnails",
            "ncc_threshold": args.ncc_threshold,
            "groups": len(group_sizes),
            "multi_image_groups": int(np.sum(group_sizes > 1)),
            "images_in_multi_image_groups": int(group_sizes[group_sizes > 1].sum()),
            "largest_group": int(group_sizes.max()),
            "cross_class_pairs_not_linked": grouping.cross_class_pairs(
                similarity, args.ncc_threshold, labels
            ),
        },
        "split": {"seed": args.seed, "fractions": [0.70, 0.15, 0.15], "counts": summary},
        "training": {
            "head_epochs_run": len(history["head"]["loss"]),
            "finetune_epochs_run": len(history["finetune"]["loss"]),
            "finetune_layers": args.finetune_layers,
            "batch_size": args.batch_size,
            "class_weight": class_weight,
        },
        "threshold": {
            "value": threshold,
            "rule": f"highest threshold with validation sensitivity >= {args.min_sensitivity:.2f}",
            "min_sensitivity": args.min_sensitivity,
            "validation": metrics.screening_metrics(
                y["validation"], scores["validation"], threshold
            ),
        },
        "test": {
            **metrics.screening_metrics(y["test"], scores["test"], threshold),
            **metrics.roc_summary(y["test"], scores["test"], groups[idx["test"]]),
            "n_images": len(idx["test"]),
            "n_groups": len(np.unique(groups[idx["test"]])),
        },
        "leakage_audit": {
            "description": "highest thumbnail NCC between each test image and any training image",
            "max": float(nearest_train.max()),
            "median": float(np.median(nearest_train)),
            "test_images_above_0.90": int(np.sum(nearest_train >= 0.90)),
        },
    }
    (out_dir / EVALUATION_PATH.name).write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (out_dir / TRAINING_HISTORY_PATH.name).write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    with open(out_dir / TEST_PREDICTIONS_PATH.name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "group", "score"])
        for i, score in zip(idx["test"], scores["test"], strict=True):
            writer.writerow(
                [records[i].relative_path, CLASS_NAMES[labels[i]], groups[i], f"{score:.6f}"]
            )

    test = evaluation["test"]
    print(
        f"Threshold {threshold:.3f} | test sensitivity {test['sensitivity']['value']:.3f} "
        f"specificity {test['specificity']['value']:.3f} AUC {test['auc']['value']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
