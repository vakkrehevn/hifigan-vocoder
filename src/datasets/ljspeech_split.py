"""Create and save a reproducible LJSpeech split without downloading audio."""

import argparse

from src.datasets.ljspeech import create_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="directory containing metadata.csv and wavs")
    parser.add_argument("--output", required=True, help="writable path for split JSON")
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split = create_split(args.root, args.output, args.val_count, args.seed)
    print(f"Saved {len(split['train'])} train and {len(split['val'])} val IDs to {args.output}")


if __name__ == "__main__":
    main()
