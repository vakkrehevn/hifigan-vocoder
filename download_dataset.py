"""Download and unpack the evaluation ZIP from a public Yandex Disk URL."""

import argparse

from src.datasets.public_download import download_yandex_zip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output-dir", default="data/external")
    parser.add_argument("--sha256", default=None)
    args = parser.parse_args()
    root = download_yandex_zip(args.url, args.output_dir, args.sha256)
    print(root)
