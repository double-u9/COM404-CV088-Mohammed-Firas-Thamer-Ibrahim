# Medical Image Retrieval with Texture Descriptors

**Student:** Mohammed Firas Thamer Ibrahim  
**Course:** COM404 Computer Vision  
**Project:** CV-088

## Problem

Given a small PathMNIST tissue image, retrieve visually similar examples from a gallery. The project uses the PathMNIST tissue label as the relevance judgement and evaluates the first ten results and the complete ranked gallery.

## Data

The project card specifies PathMNIST (MedMNIST v2), 5,000 gallery images and 500 query images. The experiment samples the gallery from the official `train` split and the queries from the official `test` split, with balanced class counts and fixed seeds. PathMNIST contains 28 × 28 RGB colon histology patches from nine tissue classes. The source reports 89,996 train, 10,004 validation and 7,180 test images; the verified archive used here is 196.1 MiB.

- Dataset page: [MedMNIST v2](https://medmnist.com/v2)
- Official archive: [PathMNIST NPZ on Zenodo](https://zenodo.org/records/10519652/files/pathmnist.npz?download=1)
- Dataset paper: [Yang et al., MedMNIST v2, Scientific Data (2023)](https://doi.org/10.1038/s41597-022-01721-8)
- License: CC BY 4.0, as stated by the [official MedMNIST repository](https://github.com/MedMNIST/MedMNIST#license-and-citation).

The download script verifies the published MD5 before accepting the file. The dataset is ignored by Git and must not be uploaded to the repository; only the downloader is committed.

## Method

1. Convert each RGB patch to grayscale intensity and compute circular `LBP^riu2_(8,1)` with bilinear interpolation. Count its ten labels in a normalized histogram.
2. Compute three independently normalized 16-bin RGB histograms. Concatenate them with the LBP histogram to form a 58-dimensional nonnegative descriptor.
3. Use the course-note χ² histogram distance and Euclidean distance as retrieval comparisons. Fit PCA to gallery descriptors only, then evaluate Euclidean rankings at `M = 2, 4, 8, 16, 32, 48, 58` dimensions.
4. Rank all 5,000 gallery images for each query. A gallery image is relevant when its tissue class matches the query class.
5. Report macro Precision@10 and mean average precision (mAP), plus example queries and the PCA-dimension study.

![Diagram of the CV-088 feature extraction and retrieval pipeline](results/method_pipeline.png)

## Setup and run

Python 3.10 or later is required. From this project directory:

```powershell
python -m pip install -r requirements.txt
python data/download_pathmnist.py
python -m src.prepare_data
python -m src.train
```

The downloader stores `data/pathmnist.npz` locally and checks its checksum. The full archive is not tracked by Git. A normal run writes actual metrics, selected official split indices, class counts, example rankings and figures to `results/`.

Run the automated unit and software-workflow tests with:

```powershell
python -m pytest -q
```

The tests include a clearly labeled synthetic fixture for checking software behavior. Synthetic data are not used for project metrics or report results. In the current environment, all 11 tests passed and the full data run completed in about 8.5 seconds.

## Results

Measured on one deterministic, class-balanced subset (seed 42), the table reports macro Precision@10 and mAP. The mAP ranking uses all 5,000 gallery images; relevance is the same tissue label.

| Method | Dimensions | Precision@10 | mAP |
|---|---:|---:|---:|
| Euclidean histogram | 58 | 0.5518 | 0.2749 |
| χ² histogram | 58 | **0.5738** | **0.2972** |
| PCA + Euclidean | 2 | 0.3442 | 0.2623 |
| PCA + Euclidean | 4 | 0.3994 | 0.2475 |
| PCA + Euclidean | 8 | 0.4752 | 0.2675 |
| PCA + Euclidean | 16 | 0.5182 | 0.2710 |
| PCA + Euclidean | 32 | 0.5540 | 0.2746 |
| PCA + Euclidean | 48 | 0.5518 | 0.2749 |
| PCA + Euclidean | 58 | 0.5518 | 0.2749 |

The report at [`report/report.pdf`](report/report.pdf) contains the measured values and a short analysis. The CSV is the source of truth; rerunning the experiment overwrites the result files.

![Measured retrieval scores versus PCA dimension](results/pca_dimension_effect.png)

![Example query and the five nearest χ² gallery results](results/example_queries.png)

## Software design

- `src/features.py`: LBP and RGB histograms.
- `src/model.py`: PCA, χ²/Euclidean distances and gallery ranking.
- `src/evaluate.py`: Precision@k and mAP.
- `src/prepare_data.py`: archive validation and deterministic, class-stratified sampling.
- `src/train.py`: end-to-end experiment, CSV tables, metadata and figures.
- `data/download_pathmnist.py`: official download and checksum verification.
- `docs/`: assignment specification, implementation plan, traceability, course alignment and demo outline.
- `tests/`: unit tests and a synthetic integration fixture.

**Technologies:** Python 3.14.4, NumPy 2.4.6, Pillow 12.2.0, Matplotlib 3.11.2, and pytest. The run is CPU-only; no GPU is required. Exact run metadata and selected source indices are recorded in `results/run_metadata.json` and `results/selected_samples.csv`.

For the requirement-by-requirement audit, see [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md). The full project definition and assumptions are in [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md); course equations and lecture locations are in [`docs/COURSE_ALIGNMENT.md`](docs/COURSE_ALIGNMENT.md).

## Limits

PathMNIST images are downsampled 28 × 28 patches, and relevance is defined by the dataset tissue label. A class match is an educational retrieval proxy; these results do not establish clinical usefulness or diagnostic performance. The experiment uses a reproducible subset rather than the complete official split.

## Sources and integrity

The LBP, χ², PCA and k-NN methods are implemented from the supplied COM404 lecture notes and slides; no external implementation code is copied. See [`docs/COURSE_ALIGNMENT.md`](docs/COURSE_ALIGNMENT.md) for the exact equations and lecture locations. Dataset attribution and license are linked above.

**AI assistance:** OpenAI Codex assisted with requirements analysis, implementation, debugging, and report drafting. The student should review and be able to explain the code and verify all submitted results. No experimental result is asserted unless it was generated by this project.

## Submission notes

The email names the public repository `COM404-<project-code>-<student-name>`, while the assignment PDF shows `cv-<code>-<short-name>`. Following the supplied requirements hierarchy, this project uses the email pattern: `COM404-CV088-Mohammed-Firas-Thamer-Ibrahim`. The traceability document records both formats. A public GitHub repository and Al-Farabi platform submission are not created by this local project run.
