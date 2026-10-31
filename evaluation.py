"""Evaluate the trained model on the test split.

Usage: python evaluation.py [--checkpoint models/best_model.pth] [--config configs/config.yaml]
Writes evaluation/metrics.json, classification_report.txt, confusion_matrix.png and roc_curves.png.
"""

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main(["evaluate", *sys.argv[1:]]))
