"""Scan data/raw and write stratified train/val/test splits to data/processed.

Usage: python prepare_data.py [--config configs/config.yaml]
"""

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main(["prepare", *sys.argv[1:]]))
