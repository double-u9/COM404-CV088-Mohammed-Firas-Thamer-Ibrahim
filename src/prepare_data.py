"""Load PathMNIST and make deterministic, stratified retrieval splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CLASS_NAMES = {
    0: "adipose",
    1: "background",
    2: "debris",
    3: "lymphocytes",
    4: "mucus",
    5: "smooth muscle",
    6: "normal colon mucosa",
    7: "cancer-associated stroma",
    8: "colorectal adenocarcinoma epithelium",
}


def load_pathmnist(path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate the official PathMNIST NPZ arrays."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"PathMNIST was not found at {path}. Run `python data/download_pathmnist.py` first."
        )
    with np.load(path, allow_pickle=False) as dataset:
        required = {
            "train_images", "train_labels", "test_images", "test_labels",
        }
        missing = required.difference(dataset.files)
        if missing:
            raise ValueError(f"Dataset is missing required arrays: {sorted(missing)}")
        arrays = {name: dataset[name] for name in required}
    for split in ("train", "test"):
        images = arrays[f"{split}_images"]
        labels = arrays[f"{split}_labels"].reshape(-1)
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"{split}_images must have shape (N, H, W, 3), got {images.shape}.")
        if len(images) != len(labels):
            raise ValueError(f"Image and label counts do not match for {split}.")
        if not np.isin(labels, list(CLASS_NAMES)).all():
            raise ValueError(f"Unexpected class labels in {split}.")
        arrays[f"{split}_labels"] = labels.astype(np.int64)
    return arrays


def stratified_indices(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Choose a reproducible, class-balanced sample of source indices."""
    labels = np.asarray(labels).reshape(-1)
    classes = np.unique(labels)
    if count <= 0 or count > len(labels):
        raise ValueError("count must be between 1 and the number of available labels.")
    base, remainder = divmod(count, len(classes))
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for position, label in enumerate(classes):
        available = np.flatnonzero(labels == label)
        needed = base + (1 if position < remainder else 0)
        if len(available) < needed:
            raise ValueError(f"Class {label} has {len(available)} items; {needed} are required.")
        selected.append(rng.choice(available, size=needed, replace=False))
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices.astype(np.int64)


def select_retrieval_split(
    arrays: dict[str, np.ndarray],
    gallery_size: int = 5000,
    query_size: int = 500,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Sample gallery from official train and queries from official test."""
    gallery_indices = stratified_indices(arrays["train_labels"], gallery_size, seed)
    query_indices = stratified_indices(arrays["test_labels"], query_size, seed + 1)
    return {
        "gallery_images": arrays["train_images"][gallery_indices],
        "gallery_labels": arrays["train_labels"][gallery_indices],
        "gallery_indices": gallery_indices,
        "query_images": arrays["test_images"][query_indices],
        "query_labels": arrays["test_labels"][query_indices],
        "query_indices": query_indices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PathMNIST splits and class counts.")
    parser.add_argument("--data-path", type=Path, default=Path("data/pathmnist.npz"))
    args = parser.parse_args()
    arrays = load_pathmnist(args.data_path)
    for split in ("train", "test"):
        labels, counts = np.unique(arrays[f"{split}_labels"], return_counts=True)
        print(f"{split}: {len(labels)} classes, {len(arrays[f'{split}_labels']):,} images")
        for label, count in zip(labels, counts, strict=True):
            print(f"  {label}: {CLASS_NAMES[int(label)]}: {count:,}")


if __name__ == "__main__":
    main()
