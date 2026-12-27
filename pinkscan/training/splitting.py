"""Group-aware, class-stratified splits: train/validation/test, and cross-validation folds."""

from collections.abc import Sequence

import numpy as np

SPLITS = ("train", "validation", "test")


def grouped_stratified_split(
    labels: np.ndarray,
    groups: np.ndarray,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> np.ndarray:
    """Assign every image to a split so that whole groups stay together.

    Groups are shuffled, then placed largest-first into the split whose image
    count for that group's class is furthest below its target. Each group takes
    the label of its first image; groups containing both classes are rejected
    because that means the grouping merged unrelated images.

    Returns an array of split names aligned with ``labels``.
    """
    return np.array(SPLITS)[grouped_stratified_parts(labels, groups, fractions, seed)]


def grouped_stratified_parts(
    labels: np.ndarray, groups: np.ndarray, fractions: Sequence[float], seed: int
) -> np.ndarray:
    """The part (0 to ``len(fractions) - 1``) of each image, for parts of any number and size."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)

    group_ids = rng.permutation(np.unique(groups))
    members = {g: np.flatnonzero(groups == g) for g in group_ids}
    for g, idx in members.items():
        if len(np.unique(labels[idx])) > 1:
            raise ValueError(f"group {g} mixes classes; raise the NCC threshold")
    # Stable sort keeps the random order among groups of equal size.
    ordered = sorted(group_ids, key=lambda g: -len(members[g]))

    targets = {cls: np.array(fractions) * np.sum(labels == cls) for cls in np.unique(labels)}
    filled = {cls: np.zeros(len(fractions)) for cls in targets}
    assignment = np.empty(len(labels), dtype=int)
    for g in ordered:
        idx = members[g]
        cls = labels[idx[0]]
        split = int(np.argmax(targets[cls] - filled[cls]))
        assignment[idx] = split
        filled[cls][split] += len(idx)
    return assignment
