"""Discover labelled images in a dataset folder."""

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
CLASS_TO_LABEL = {"benign": 0, "malignant": 1}


@dataclass(frozen=True)
class LabelledImage:
    path: Path
    relative_path: str
    label: int


def discover_images(root: Path) -> list[LabelledImage]:
    """Find benign/malignant images under ``root``.

    The class comes from a folder name (original BUSI: ``benign/benign (1).png``)
    or from the file-name prefix (Curated BUSI: ``images/benign_id_1.png``).
    Segmentation masks (``*_mask*``) and the ``normal`` class are skipped: the
    model is a binary benign-vs-malignant classifier of images with a lesion.
    Paths are stored relative to ``root`` so reports never contain local paths.
    """
    found = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or "_mask" in path.stem.lower():
            continue
        folders = {part.lower() for part in path.relative_to(root).parts[:-1]}
        prefix = path.stem.lower().split("_", 1)[0]
        classes = (folders | {prefix}) & CLASS_TO_LABEL.keys()
        if len(classes) == 1:
            relative = path.relative_to(root).as_posix()
            found.append(LabelledImage(path, relative, CLASS_TO_LABEL[classes.pop()]))
    return found
