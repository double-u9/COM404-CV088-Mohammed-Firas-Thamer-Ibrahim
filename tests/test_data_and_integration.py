import json

import numpy as np

from src.prepare_data import stratified_indices
from src.train import run_experiment


def test_stratified_indices_are_reproducible_and_balanced():
    labels = np.repeat(np.arange(4), 20)
    first = stratified_indices(labels, count=12, seed=17)
    second = stratified_indices(labels, count=12, seed=17)
    np.testing.assert_array_equal(first, second)
    assert len(np.unique(first)) == 12
    values, counts = np.unique(labels[first], return_counts=True)
    np.testing.assert_array_equal(values, np.arange(4))
    np.testing.assert_array_equal(counts, np.full(4, 3))


def test_end_to_end_synthetic_fixture_writes_real_outputs(tmp_path):
    """Synthetic pixels here are only a software fixture, never report data."""
    rng = np.random.default_rng(9)
    train_labels = np.repeat(np.array([0, 1]), 20).reshape(-1, 1)
    test_labels = np.repeat(np.array([0, 1]), 10).reshape(-1, 1)
    train_images = rng.integers(0, 256, size=(40, 28, 28, 3), dtype=np.uint8)
    test_images = rng.integers(0, 256, size=(20, 28, 28, 3), dtype=np.uint8)
    train_images[train_labels[:, 0] == 0, :, :, 0] = 220
    train_images[train_labels[:, 0] == 1, :, :, 2] = 220
    test_images[test_labels[:, 0] == 0, :, :, 0] = 220
    test_images[test_labels[:, 0] == 1, :, :, 2] = 220
    dataset_path = tmp_path / "pathmnist_fixture.npz"
    np.savez_compressed(
        dataset_path,
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
    )
    output = tmp_path / "results"
    rows = run_experiment(
        dataset_path,
        output,
        seed=3,
        gallery_size=16,
        query_size=8,
        pca_dims=(2, 5),
    )
    assert len(rows) == 4
    assert (output / "retrieval_metrics.csv").is_file()
    assert (output / "pca_dimension_effect.png").is_file()
    assert (output / "example_queries.png").is_file()
    assert (output / "example_rankings.csv").is_file()
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["sample_counts"] == {"gallery": 16, "queries": 8}
