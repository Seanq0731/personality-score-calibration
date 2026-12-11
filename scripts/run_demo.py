"""Convenience entry point for the synthetic benchmark."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_score_mappings import main
from src.settings import SafeError

if __name__ == "__main__":
    try:
        main()
    except (SafeError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None
