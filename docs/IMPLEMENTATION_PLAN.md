# Implementation Plan and Acceptance Record

| Milestone | Acceptance evidence | Status |
|---|---|---|
| Identify the assigned project | Student/code match in PDF allocation page 6 row 60, project card page 37, and supplied image | Complete |
| Validate dataset source and split | Official Zenodo URL and checksum; gallery from train, queries from test | Complete; 196.1 MiB archive MD5 verified |
| Implement the taught descriptor | 10-bin `LBP^riu2_(8,1)` plus three normalized RGB histograms; 58-D output | Complete; unit tests passed |
| Implement retrieval and PCA | Gallery-only covariance PCA; χ² and Euclidean distances; full ranking | Complete; implementation and integration tests passed |
| Evaluate the requested experiment | 5,000/500 split; P@10, mAP, PCA dimension curve and example queries | Complete; metrics and figures generated from the official dataset |
| Prepare academic deliverables | README, traceability, course alignment, two-page PDF report | Complete locally; report includes measured results and AI disclosure |
| Verify fresh execution | Automated tests and full dataset command complete without errors | Complete in current environment: 11 tests passed; end-to-end run completed in 8.5 s |
| Publish and submit | Public repository `COM404-CV088-Mohammed-Firas-Thamer-Ibrahim` on GitHub (`main` branch), genuine commits across 4+ days, Al-Farabi platform link | Repository published; additional commits and platform link ongoing |

## Run sequence

1. Install `requirements.txt` in a clean Python 3.10+ environment.
2. Run `python data/download_pathmnist.py`; the downloader verifies the official MD5 and never adds the archive to Git.
3. Inspect the full official split counts with `python -m src.prepare_data`.
4. Run `python -m src.train`; inspect CSVs and both generated figures.
5. Run `python -m pytest -q`, then verify a fresh clone runs cleanly.
6. Before the 18 Dec 2026 deadline, continue making genuine commits across at least four separate dates on `COM404-CV088-Mohammed-Firas-Thamer-Ibrahim`, and submit the repository link on the Al-Farabi platform.

## Measured result snapshot

The fixed seed-42 run produced χ² P@10 = 0.5738 and mAP = 0.2972. Raw Euclidean produced 0.5518 and 0.2749. PCA Euclidean reached its best tested P@10 at M = 32 (0.5540); the full table is `../results/retrieval_metrics.csv`.
