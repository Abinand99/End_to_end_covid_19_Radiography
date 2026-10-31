"""Train the classifier.

Usage: python train.py [--config configs/config.yaml] [--set training.num_epochs=5]
Creates data/processed/*.csv first if they don't exist yet.
"""

import sys

from src.main import main

if __name__ == "__main__":
    sys.exit(main(["train", *sys.argv[1:]]))
