import numpy as np
import pytest

from src.evaluate import retrieval_metrics
from src.model import PCAProjector, pairwise_chi_square, pairwise_euclidean, rank_gallery


def test_euclidean_distance_matrix_matches_known_values():
    queries = np.array([[0.0, 0.0], [1.0, 1.0]])
    gallery = np.array([[0.0, 0.0], [3.0, 4.0]])
    actual = pairwise_euclidean(queries, gallery)
    np.testing.assert_allclose(actual, [[0.0, 5.0], [np.sqrt(2.0), np.sqrt(13.0)]])


def test_chi_square_distance_is_symmetric_and_skips_empty_bins():
    features = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    distances = pairwise_chi_square(features, features)
    np.testing.assert_allclose(distances, distances.T)
    np.testing.assert_allclose(np.diag(distances), 0.0)
    assert distances[0, 1] == pytest.approx(2.0 / 3.0)
    with pytest.raises(ValueError, match="nonnegative"):
        pairwise_chi_square(np.array([[-1.0, 2.0]]), np.array([[0.0, 1.0]]))


def test_pca_uses_orthonormal_components_and_preserves_total_variance():
    features = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 3.0], [3.0, 4.0, 2.0], [4.0, 3.0, 4.0]])
    pca = PCAProjector().fit(features)
    np.testing.assert_allclose(pca.components_ @ pca.components_.T, np.eye(3), atol=1e-10)
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert pca.transform(features, 2).shape == (4, 2)
    with pytest.raises(ValueError, match="n_components"):
        pca.transform(features, 4)


def test_precision_at_k_and_map_for_hand_computed_ranking():
    result = retrieval_metrics(
        query_labels=np.array([1]),
        gallery_labels=np.array([1, 2, 1, 1]),
        ranking=np.array([[0, 1, 2, 3]]),
        k=2,
    )
    assert result["precision@2"] == pytest.approx(0.5)
    assert result["map"] == pytest.approx((1.0 + 2.0 / 3.0 + 3.0 / 4.0) / 3.0)


def test_rank_is_stable_for_tied_distances():
    distances = np.array([[1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(rank_gallery(distances), [[1, 2, 0]])
