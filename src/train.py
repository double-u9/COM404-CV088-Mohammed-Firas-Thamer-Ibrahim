"""Run the CV-088 descriptor retrieval experiment from end to end."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import __version__ as pillow_version

from src.evaluate import retrieval_metrics
from src.features import DESCRIPTOR_SIZE, extract_descriptors
from src.model import PCAProjector, pairwise_chi_square, pairwise_euclidean, rank_gallery
from src.prepare_data import CLASS_NAMES, load_pathmnist, select_retrieval_split

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIMS = (2, 4, 8, 16, 32, 48, 58)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate_method(
    name: str,
    distances: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    metrics_rows: list[dict[str, object]],
    k: int,
) -> np.ndarray:
    ranking = rank_gallery(distances)
    scores = retrieval_metrics(query_labels, gallery_labels, ranking, k=k)
    metrics_rows.append(
        {
            "method": name,
            "precision_at_10": scores[f"precision@{k}"],
            "map": scores["map"],
        }
    )
    print(f"{name}: P@{k}={scores[f'precision@{k}']:.4f}, mAP={scores['map']:.4f}")
    return ranking


def _plot_pca_effect(
    dims: list[int],
    rows: list[dict[str, object]],
    output: Path,
    k: int,
) -> None:
    by_name = {str(row["method"]): row for row in rows}
    chi = by_name[f"Chi-square (histogram)"]
    raw_euclidean = by_name[f"Euclidean (histogram)"]
    pca_rows = [by_name[f"PCA Euclidean (M={dim})"] for dim in dims]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    measures = (("precision_at_10", f"Precision@{k}"), ("map", "Mean average precision"))
    for axis, (field, title) in zip(axes, measures, strict=True):
        axis.plot(dims, [float(row[field]) for row in pca_rows], marker="o", linewidth=2,
                  label="PCA + Euclidean")
        axis.axhline(float(chi[field]), color="#287a64", linestyle="--", linewidth=1.5,
                     label="χ² histogram")
        axis.axhline(float(raw_euclidean[field]), color="#c77d19", linestyle=":", linewidth=1.6,
                     label="Raw Euclidean")
        axis.set_title(title)
        axis.set_xlabel("PCA dimensions (M)")
        axis.set_ylabel("Score")
        axis.set_xticks(dims)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("PathMNIST retrieval: effect of PCA dimension", fontsize=13, y=1.02)
    figure.tight_layout(rect=(0, 0.1, 1, 0.97))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_examples(
    query_images: np.ndarray,
    query_labels: np.ndarray,
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    ranking: np.ndarray,
    output: Path,
) -> list[int]:
    # Pick the first query from each of the first three observed classes so
    # the illustration does not depend on retrieval scores.
    example_positions: list[int] = []
    for label in np.unique(query_labels):
        match = np.flatnonzero(query_labels == label)
        if len(match):
            example_positions.append(int(match[0]))
        if len(example_positions) == 3:
            break
    figure, axes = plt.subplots(len(example_positions), 6, figsize=(12.0, 6.3), squeeze=False)
    for row_index, query_position in enumerate(example_positions):
        query_label = int(query_labels[query_position])
        axes[row_index, 0].imshow(query_images[query_position])
        axes[row_index, 0].set_title(f"Query\n{CLASS_NAMES[query_label]}", fontsize=8)
        axes[row_index, 0].axis("off")
        for rank in range(5):
            gallery_index = int(ranking[query_position, rank])
            result_label = int(gallery_labels[gallery_index])
            axis = axes[row_index, rank + 1]
            axis.imshow(gallery_images[gallery_index])
            axis.set_title(f"#{rank + 1}: {CLASS_NAMES[result_label]}", fontsize=7, wrap=True)
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(2.0)
                spine.set_edgecolor("#228b22" if result_label == query_label else "#c0392b")
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle("Example χ² nearest-neighbour results\nGreen frame: same tissue label; red: different label",
                    fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return example_positions


def run_experiment(
    data_path: Path,
    output_dir: Path,
    seed: int = 42,
    gallery_size: int = 5000,
    query_size: int = 500,
    pca_dims: tuple[int, ...] = DEFAULT_DIMS,
) -> list[dict[str, object]]:
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if gallery_size != 5000 or query_size != 500:
        print(f"Using configured sizes: gallery={gallery_size}, queries={query_size}")

    print(f"Loading official PathMNIST arrays from {data_path}")
    arrays = load_pathmnist(data_path)
    split = select_retrieval_split(arrays, gallery_size, query_size, seed)
    print(f"Extracting features: {gallery_size:,} gallery + {query_size:,} queries")
    start = time.perf_counter()
    gallery_features = extract_descriptors(split["gallery_images"])
    query_features = extract_descriptors(split["query_images"])
    print(f"Feature extraction completed in {time.perf_counter() - start:.1f} s")
    if gallery_features.shape[1] != DESCRIPTOR_SIZE:
        raise RuntimeError("Descriptor size changed unexpectedly.")

    metric_rows: list[dict[str, object]] = []
    k = 10
    raw_euclidean_rank = _evaluate_method(
        "Euclidean (histogram)",
        pairwise_euclidean(query_features, gallery_features),
        split["query_labels"], split["gallery_labels"], metric_rows, k,
    )
    chi_square_rank = _evaluate_method(
        "Chi-square (histogram)",
        pairwise_chi_square(query_features, gallery_features),
        split["query_labels"], split["gallery_labels"], metric_rows, k,
    )

    pca = PCAProjector().fit(gallery_features)
    max_dim = gallery_features.shape[1]
    dims = tuple(dict.fromkeys(pca_dims))
    if not dims or any(dim < 1 or dim > max_dim for dim in dims):
        raise ValueError(f"All PCA dimensions must be between 1 and {max_dim}.")
    pca_rankings: dict[int, np.ndarray] = {}
    for dim in dims:
        gallery_projected = pca.transform(gallery_features, dim)
        query_projected = pca.transform(query_features, dim)
        distances = pairwise_euclidean(query_projected, gallery_projected)
        ranking = _evaluate_method(
            f"PCA Euclidean (M={dim})", distances,
            split["query_labels"], split["gallery_labels"], metric_rows, k,
        )
        pca_rankings[dim] = ranking

    metric_fields = ["method", "precision_at_10", "map"]
    _write_csv(output_dir / "retrieval_metrics.csv", metric_fields, metric_rows)

    evr_rows = [
        {
            "component": index + 1,
            "explained_variance_ratio": float(pca.explained_variance_ratio_[index]),
            "cumulative_explained_variance": float(pca.explained_variance_ratio_[: index + 1].sum()),
        }
        for index in range(max_dim)
    ]
    _write_csv(
        output_dir / "pca_explained_variance.csv",
        ["component", "explained_variance_ratio", "cumulative_explained_variance"],
        evr_rows,
    )

    distribution_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []
    for split_name, labels, indices in (
        ("gallery_train", split["gallery_labels"], split["gallery_indices"]),
        ("query_test", split["query_labels"], split["query_indices"]),
    ):
        classes, counts = np.unique(labels, return_counts=True)
        for label, count in zip(classes, counts, strict=True):
            distribution_rows.append(
                {"split": split_name, "class_id": int(label), "class_name": CLASS_NAMES[int(label)],
                 "count": int(count)}
            )
        sample_rows.extend(
            {"split": split_name, "source_index": int(source_index), "class_id": int(label),
             "class_name": CLASS_NAMES[int(label)]}
            for source_index, label in zip(indices, labels, strict=True)
        )
    _write_csv(output_dir / "class_distribution.csv",
               ["split", "class_id", "class_name", "count"], distribution_rows)
    _write_csv(output_dir / "selected_samples.csv",
               ["split", "source_index", "class_id", "class_name"], sample_rows)

    _plot_pca_effect(list(dims), metric_rows, output_dir / "pca_dimension_effect.png", k)
    example_positions = _plot_examples(
        split["query_images"], split["query_labels"], split["gallery_images"],
        split["gallery_labels"], chi_square_rank, output_dir / "example_queries.png",
    )
    top_results = []
    for query_position in example_positions:
        query_label = int(split["query_labels"][query_position])
        for method, ranking in (("chi_square", chi_square_rank), (f"pca_m{dims[0]}", pca_rankings[dims[0]])):
            for rank, gallery_position in enumerate(ranking[query_position, :10], start=1):
                gallery_position = int(gallery_position)
                top_results.append(
                    {
                        "query_position": query_position,
                        "query_source_index": int(split["query_indices"][query_position]),
                        "query_class_id": query_label,
                        "query_class_name": CLASS_NAMES[query_label],
                        "method": method,
                        "rank": rank,
                        "gallery_position": gallery_position,
                        "gallery_source_index": int(split["gallery_indices"][gallery_position]),
                        "gallery_class_id": int(split["gallery_labels"][gallery_position]),
                        "gallery_class_name": CLASS_NAMES[int(split["gallery_labels"][gallery_position])],
                        "distance": float(
                            pairwise_chi_square(query_features[query_position:query_position + 1],
                                                gallery_features[gallery_position:gallery_position + 1])[0, 0]
                            if method == "chi_square"
                            else pairwise_euclidean(
                                pca.transform(query_features[query_position:query_position + 1], dims[0]),
                                pca.transform(gallery_features[gallery_position:gallery_position + 1], dims[0]),
                            )[0, 0]
                        ),
                    }
                )
    _write_csv(
        output_dir / "example_rankings.csv",
        ["query_position", "query_source_index", "query_class_id", "query_class_name", "method",
         "rank", "gallery_position", "gallery_source_index", "gallery_class_id", "gallery_class_name", "distance"],
        top_results,
    )

    metadata = {
        "project_code": "CV-088",
        "dataset": "PathMNIST (MedMNIST v2, 28x28 RGB)",
        "dataset_url": "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1",
        "dataset_md5": _md5(data_path),
        "dataset_file_bytes": data_path.stat().st_size,
        "official_splits": {"gallery_source": "train", "query_source": "test"},
        "sample_counts": {"gallery": int(gallery_size), "queries": int(query_size)},
        "sampling": "class-stratified without replacement within each official split",
        "seed_gallery": int(seed),
        "seed_query": int(seed + 1),
        "gallery_source_indices": split["gallery_indices"].tolist(),
        "query_source_indices": split["query_indices"].tolist(),
        "classes": {str(key): value for key, value in CLASS_NAMES.items()},
        "descriptor": {
            "dimension": int(DESCRIPTOR_SIZE),
            "lbp": "LBP^riu2_(8,1), grayscale intensity, bilinear circular samples, 10-bin normalized histogram",
            "color": "three independently normalized 16-bin RGB histograms",
        },
        "pca_dimensions_evaluated": list(map(int, dims)),
        "pca_fit_data": "gallery features only",
        "retrieval_k": k,
        "relevance_rule": "same PathMNIST tissue class",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": pillow_version,
            "matplotlib": matplotlib.__version__,
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Saved metrics and figures to {output_dir.resolve()}")
    return metric_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_ROOT / "data" / "pathmnist.npz")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gallery-size", type=int, default=5000)
    parser.add_argument("--query-size", type=int, default=500)
    parser.add_argument("--pca-dims", type=int, nargs="+", default=list(DEFAULT_DIMS))
    args = parser.parse_args()
    run_experiment(args.data_path, args.output_dir, args.seed, args.gallery_size,
                   args.query_size, tuple(args.pca_dims))


if __name__ == "__main__":
    main()
