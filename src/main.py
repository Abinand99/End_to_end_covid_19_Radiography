"""Command-line interface for the whole pipeline.

Examples (run from the repository root)::

    python -m src.main prepare                       # scan data/raw and write split CSVs
    python -m src.main train                         # train, saves models/best_model.pth
    python -m src.main evaluate                      # test-set metrics -> evaluation/
    python -m src.main all                           # prepare + train + evaluate
    python -m src.main predict path/to/xray.png      # classify one or more images
    python -m src.main serve --port 8000             # start the REST API

Any config value can be overridden, e.g. ``--set training.num_epochs=5 --set device=cpu``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def _common_options() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="Path to the YAML config (default: configs/config.yaml)")
    common.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set training.num_epochs=5 (repeatable)",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_options()
    parser = argparse.ArgumentParser(
        prog="python -m src.main", description="COVID-19 chest X-ray classification pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", parents=[common], help="Scan the raw dataset and write train/val/test CSVs")
    sub.add_parser("train", parents=[common], help="Train the model")

    evaluate = sub.add_parser("evaluate", parents=[common], help="Evaluate a checkpoint on the test split")
    evaluate.add_argument("--checkpoint", default=None, help="Checkpoint to evaluate (default: paths.best_model)")

    sub.add_parser("all", parents=[common], help="Run prepare, train and evaluate")

    predict = sub.add_parser("predict", parents=[common], help="Classify one or more images")
    predict.add_argument("images", nargs="+", help="Image file(s) to classify")
    predict.add_argument("--checkpoint", default=None, help="Checkpoint to use (default: paths.best_model)")
    predict.add_argument("--json", action="store_true", help="Print results as JSON")

    serve = sub.add_parser("serve", parents=[common], help="Start the REST API with uvicorn")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--checkpoint", default=None, help="Checkpoint to serve (default: paths.best_model)")
    return parser


def _predict(config: dict, images: List[str], checkpoint: Optional[str], as_json: bool) -> None:
    from src.deployment.predict import Predictor

    predictor = Predictor(checkpoint or config["paths"]["best_model"], config=config)
    results = []
    for image_path in images:
        result = {"image": image_path, **predictor.predict(image_path)}
        results.append(result)
        if not as_json:
            probs = ", ".join(f"{name}: {p:.3f}" for name, p in result["probabilities"].items())
            print(f"{image_path}: {result['label']} ({result['confidence']:.2%})  [{probs}]")
    if as_json:
        print(json.dumps(results, indent=2))


def _serve(args) -> None:
    import uvicorn

    from src.deployment.app import create_app

    app = create_app(model_path=args.checkpoint, config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "serve":
        _serve(args)
        return 0

    from src.utils.config import load_config

    config = load_config(args.config, args.overrides)

    if args.command in ("prepare", "all"):
        from src.data_preprocessing.dataset import prepare_splits

        prepare_splits(config)

    if args.command in ("train", "all"):
        from src.training.train import run_training

        run_training(config)

    if args.command in ("evaluate", "all"):
        from src.evaluation.evaluate import run_evaluation

        run_evaluation(config, checkpoint_path=getattr(args, "checkpoint", None))

    if args.command == "predict":
        _predict(config, args.images, args.checkpoint, args.json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
