"""Classify chest X-ray images with the trained model.

Usage: python predict.py IMAGE [IMAGE ...] [--checkpoint models/best_model.pth] [--json]
"""

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main(["predict", *sys.argv[1:]]))
