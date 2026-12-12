"""Download the official 28x28 PathMNIST archive from Zenodo."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

DATASET_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
EXPECTED_MD5 = "a8b06965200029087d5bd730944a56c1"
DEFAULT_PATH = Path(__file__).resolve().with_name("pathmnist.npz")


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(path: Path = DEFAULT_PATH, force: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        current = md5_file(path)
        if current == EXPECTED_MD5:
            print(f"Verified existing dataset: {path}")
            return path
        raise ValueError(
            f"Existing file failed the official MD5 check ({current}); "
            "remove it or rerun with --force to download again."
        )

    partial = path.with_name(path.name + ".part")
    request = Request(DATASET_URL, headers={"User-Agent": "COM404-CV088-course-project/1.0"})
    print(f"Downloading official PathMNIST from {DATASET_URL}")
    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as destination:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                destination.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"  {downloaded / total:.0%}", end="\r", flush=True)
        checksum = md5_file(partial)
        if checksum != EXPECTED_MD5:
            raise ValueError(f"MD5 mismatch: expected {EXPECTED_MD5}, got {checksum}.")
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\nVerified {path} ({size_mb:.1f} MiB, MD5 {EXPECTED_MD5})")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--force", action="store_true", help="redownload even if a verified file exists")
    args = parser.parse_args()
    download(args.output, args.force)


if __name__ == "__main__":
    main()
