"""Retrieval metrics with class labels defining relevance."""

from __future__ import annotations

import numpy as np


def retrieval_metrics(
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    ranking: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """Calculate macro Precision@k and mean Average Precision.

    A gallery image is relevant when its PathMNIST tissue label equals the
    query label. AP is normalized by the number of relevant gallery images for
    that query, following standard information-retrieval evaluation.
    """
    query_labels = np.asarray(query_labels).reshape(-1)
    gallery_labels = np.asarray(gallery_labels).reshape(-1)
    ranking = np.asarray(ranking)
    if ranking.ndim != 2 or ranking.shape != (len(query_labels), len(gallery_labels)):
        raise ValueError("ranking must contain a full ordering of the gallery for every query.")
    if k < 1 or k > len(gallery_labels):
        raise ValueError("k must be between 1 and the gallery size.")
    if np.any(ranking < 0) or np.any(ranking >= len(gallery_labels)):
        raise ValueError("ranking contains an invalid gallery index.")

    precisions: list[float] = []
    average_precisions: list[float] = []
    ranks = np.arange(1, len(gallery_labels) + 1, dtype=np.float64)
    for label, order in zip(query_labels, ranking, strict=True):
        relevant = gallery_labels[order] == label
        precisions.append(float(relevant[:k].sum() / k))
        relevant_count = int(np.count_nonzero(gallery_labels == label))
        if relevant_count == 0:
            raise ValueError(f"Query label {label} has no relevant images in the gallery.")
        cumulative = np.cumsum(relevant, dtype=np.float64)
        average_precisions.append(float(np.sum((cumulative / ranks) * relevant) / relevant_count))
    return {
        f"precision@{k}": float(np.mean(precisions)),
        "map": float(np.mean(average_precisions)),
    }
