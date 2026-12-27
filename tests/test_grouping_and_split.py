import numpy as np
import pytest
from PIL import Image, ImageEnhance

from pinkscan.training.grouping import (
    DEFAULT_NCC_THRESHOLD,
    connected_groups,
    cross_class_pairs,
    similarity_matrix,
    thumbnail_vector,
)
from pinkscan.training.splitting import (
    SPLITS,
    grouped_stratified_parts,
    grouped_stratified_split,
)


def random_scan(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 255, size=(12, 16)).astype(np.uint8)
    return Image.fromarray(coarse, mode="L").resize((320, 240), Image.Resampling.BICUBIC)


def test_near_identical_frames_are_grouped_and_different_images_are_not():
    scan = random_scan(0)
    brighter = ImageEnhance.Brightness(scan).enhance(1.15)
    shifted = Image.fromarray(np.roll(np.asarray(scan), 3, axis=1))
    others = [random_scan(seed) for seed in range(1, 6)]
    vectors = np.stack([thumbnail_vector(im) for im in [scan, brighter, shifted, *others]])
    groups = connected_groups(similarity_matrix(vectors), DEFAULT_NCC_THRESHOLD)
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups[3:])) == 5
    assert groups[0] not in groups[3:]


def test_grouping_is_transitive():
    similarity = np.eye(4)
    similarity[0, 1] = similarity[1, 0] = 0.99
    similarity[1, 2] = similarity[2, 1] = 0.99
    groups = connected_groups(similarity, 0.93)
    assert groups[0] == groups[1] == groups[2] != groups[3]


def make_dataset(seed: int = 0):
    rng = np.random.default_rng(seed)
    labels, groups = [], []
    for group in range(120):
        size = rng.choice([1, 1, 1, 2, 3, 6])
        label = int(rng.random() < 0.35)
        labels += [label] * size
        groups += [group] * size
    return np.array(labels), np.array(groups)


def test_split_never_puts_a_group_in_two_sets():
    labels, groups = make_dataset()
    splits = grouped_stratified_split(labels, groups)
    for group in np.unique(groups):
        assert len(set(splits[groups == group])) == 1


def test_folds_are_equal_and_keep_groups_whole():
    labels, groups = make_dataset()
    folds = grouped_stratified_parts(labels, groups, [0.2] * 5, seed=42)
    for group in np.unique(groups):
        assert len(set(folds[groups == group])) == 1
    for fold in range(5):
        assert np.mean(folds == fold) == pytest.approx(0.2, abs=0.04)
        assert np.mean(labels[folds == fold]) == pytest.approx(np.mean(labels), abs=0.08)


def test_split_is_stratified_and_close_to_target_fractions():
    labels, groups = make_dataset()
    splits = grouped_stratified_split(labels, groups)
    for cls in (0, 1):
        n = np.sum(labels == cls)
        for split, target in zip(SPLITS, (0.70, 0.15, 0.15), strict=True):
            share = np.sum((labels == cls) & (splits == split)) / n
            assert share == pytest.approx(target, abs=0.06)


def test_split_is_deterministic_for_a_seed():
    labels, groups = make_dataset()
    first = grouped_stratified_split(labels, groups, seed=3)
    assert (first == grouped_stratified_split(labels, groups, seed=3)).all()
    assert (first != grouped_stratified_split(labels, groups, seed=4)).any()


def test_split_rejects_groups_that_mix_classes():
    with pytest.raises(ValueError, match="mixes classes"):
        grouped_stratified_split(np.array([0, 1, 0]), np.array([0, 0, 1]))


def test_discover_images_reads_labels_from_folders_or_file_prefixes(tmp_path):
    from pinkscan.training.data import discover_images

    files = [
        "busi/benign/benign (1).png",
        "busi/malignant/malignant (1).png",
        "busi/benign/benign (1)_mask.png",
        "curated/images/benign_id_7.png",
        "curated/images/malignant_id_9.png",
        "curated/images/normal_id_3.png",
        "curated/masks/benign_id_7_mask.png",
    ]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    found = {(r.relative_path, r.label) for r in discover_images(tmp_path)}
    assert found == {
        ("busi/benign/benign (1).png", 0),
        ("busi/malignant/malignant (1).png", 1),
        ("curated/images/benign_id_7.png", 0),
        ("curated/images/malignant_id_9.png", 1),
    }


def test_grouping_links_only_within_a_class():
    similarity = np.full((3, 3), 0.99)
    labels = np.array([0, 0, 1])
    groups = connected_groups(similarity, 0.93, labels)
    assert groups[0] == groups[1] != groups[2]
    assert cross_class_pairs(similarity, 0.93, labels) == 2
