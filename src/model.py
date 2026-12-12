"""PCA and distance calculations for k-nearest-neighbour retrieval."""

from __future__ import annotations

import numpy as np


class PCAProjector:
    """PCA using the course-note covariance definition with 1/N scaling."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, features: np.ndarray) -> "PCAProjector":
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] < 1:
            raise ValueError("PCA expects a 2-D feature matrix with at least two rows.")
        self.mean_ = features.mean(axis=0)
        centered = features - self.mean_
        covariance = (centered.T @ centered) / features.shape[0]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        total_variance = float(eigenvalues.sum())
        if total_variance <= np.finfo(np.float64).eps:
            raise ValueError("PCA cannot be fit because all feature values are constant.")
        self.eigenvalues_ = eigenvalues
        self.components_ = eigenvectors.T
        self.explained_variance_ratio_ = eigenvalues / total_variance
        return self

    def transform(self, features: np.ndarray, n_components: int) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Fit PCA before transforming features.")
        if n_components < 1 or n_components > self.components_.shape[0]:
            raise ValueError(f"n_components must be in [1, {self.components_.shape[0]}].")
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.mean_.shape[0]:
            raise ValueError("Feature width does not match the fitted PCA model.")
        return (features - self.mean_) @ self.components_[:n_components].T


def pairwise_euclidean(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Return query-by-gallery Euclidean distances with round-off clamped."""
    queries = np.asarray(queries, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)
    if queries.ndim != 2 or gallery.ndim != 2 or queries.shape[1] != gallery.shape[1]:
        raise ValueError("queries and gallery must be 2-D matrices with equal feature widths.")
    q_norm = np.einsum("ij,ij->i", queries, queries)
    g_norm = np.einsum("ij,ij->i", gallery, gallery)
    squared = q_norm[:, None] + g_norm[None, :] - 2.0 * (queries @ gallery.T)
    np.maximum(squared, 0.0, out=squared)
    return np.sqrt(squared)


def pairwise_chi_square(queries: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Return the course-note χ² histogram distance (without a 1/2 factor)."""
    queries = np.asarray(queries, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)
    if queries.ndim != 2 or gallery.ndim != 2 or queries.shape[1] != gallery.shape[1]:
        raise ValueError("queries and gallery must be 2-D matrices with equal feature widths.")
    if np.any(queries < 0) or np.any(gallery < 0):
        raise ValueError("χ² distance requires nonnegative histogram features.")
    distances = np.empty((len(queries), len(gallery)), dtype=np.float64)
    for query_index, query in enumerate(queries):
        denominator = gallery + query
        numerator = (gallery - query) ** 2
        terms = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
        distances[query_index] = terms.sum(axis=1)
    return distances


def rank_gallery(distances: np.ndarray) -> np.ndarray:
    """Return gallery indices ordered from nearest to farthest for each query."""
    distances = np.asarray(distances)
    if distances.ndim != 2 or not np.isfinite(distances).all():
        raise ValueError("distances must be a finite 2-D matrix.")
    return np.argsort(distances, axis=1, kind="stable")
