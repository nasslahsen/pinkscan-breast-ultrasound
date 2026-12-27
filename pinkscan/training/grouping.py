"""Group near-identical ultrasound frames so they can never be split across sets.

Similarity is the normalised cross-correlation (NCC) of 16x16 grayscale
thumbnails. Frames captured in the same session of the same lesion score close
to 1. Images with the same class label are linked when NCC >= the threshold,
and groups are the connected components of that graph.

Why same-class only: on Curated BUSI, visually confirmed repeat frames score as
low as ~0.93, while a few unrelated benign/malignant pairs that merely share a
bright-top, dark-bottom layout reach ~0.94. No single threshold separates the
two, but linking within a class only keeps every repeat frame together (the
point of grouping) without merging unrelated lesions across classes. Linking
too much within a class costs split flexibility, never leakage.

Limitation: this finds near-identical frames. Different views of the same
lesion (other angle, zoom or framing) can score low and stay in separate
groups. The dataset has no patient identifiers, so that residual risk cannot be
removed; it is measured instead (see ``nearest_neighbour_similarity``).
"""

import numpy as np
from PIL import Image

THUMBNAIL_SIDE = 16
DEFAULT_NCC_THRESHOLD = 0.93


def thumbnail_vector(image: Image.Image) -> np.ndarray:
    """Zero-mean, unit-norm 16x16 grayscale thumbnail, flattened."""
    thumb = image.convert("L").resize((THUMBNAIL_SIDE, THUMBNAIL_SIDE), Image.Resampling.BOX)
    vector = np.asarray(thumb, dtype=np.float64).ravel()
    vector -= vector.mean()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    return vectors @ vectors.T


def link_matrix(
    similarity: np.ndarray, threshold: float, labels: np.ndarray | None = None
) -> np.ndarray:
    """Upper-triangular boolean matrix of linked pairs (same label, if labels are given)."""
    links = np.triu(similarity >= threshold, k=1)
    if labels is not None:
        labels = np.asarray(labels)
        links &= labels[:, None] == labels[None, :]
    return links


def cross_class_pairs(similarity: np.ndarray, threshold: float, labels: np.ndarray) -> int:
    """Number of different-label pairs at or above the threshold (reported, never linked)."""
    return int(
        np.sum(link_matrix(similarity, threshold))
        - np.sum(link_matrix(similarity, threshold, labels))
    )


def connected_groups(
    similarity: np.ndarray, threshold: float, labels: np.ndarray | None = None
) -> np.ndarray:
    """Index of each image's connected component (union-find over linked pairs)."""
    parent = np.arange(len(similarity))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows, cols = np.nonzero(link_matrix(similarity, threshold, labels))
    for a, b in zip(rows, cols, strict=True):
        parent[root(a)] = root(b)

    roots = np.array([root(i) for i in range(len(similarity))])
    _, components = np.unique(roots, return_inverse=True)
    return components


def nearest_neighbour_similarity(
    similarity: np.ndarray, query: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """For each query index, the highest similarity to any reference index."""
    return similarity[np.ix_(query, reference)].max(axis=1)
