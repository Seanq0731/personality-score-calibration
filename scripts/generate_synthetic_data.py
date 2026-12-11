"""Create toy inputs locally. Never reads an external dataset."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import generate_synthetic
from src.settings import SEED, SafeError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/synthetic")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        directory = generate_synthetic(args.output_dir, seed=args.seed)
    except SafeError as error:
        raise SystemExit(str(error)) from None
    print(f"Generated entirely fictional inputs in {directory}")


if __name__ == "__main__":
    main()
