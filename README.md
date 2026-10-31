# End-to-End COVID-19 Radiography Classification

An end-to-end deep learning pipeline that classifies chest X-rays into four classes:
**COVID**, **Lung_Opacity**, **Normal** and **Viral Pneumonia**.

It covers the full lifecycle:

- **Data versioning** with DVC (raw images stored in an S3 remote)
- **Reproducible pipeline** (`dvc repro`): prepare → train → evaluate
- **Transfer learning** with an ImageNet-pretrained EfficientNet, class-weighted loss, LR scheduling and early stopping
- **Evaluation**: accuracy, per-class precision/recall/F1, one-vs-rest ROC-AUC, confusion matrix
- **Deployment**: CLI predictions, a FastAPI REST service with a small web UI, and a Docker image
- **Quality**: pytest suite (runs on synthetic data, no download needed), ruff linting, GitHub Actions CI

> **Disclaimer:** this project is for research and education only. It is not a medical device
> and must not be used for diagnosis.

---

## Dataset

[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
(Kaggle): 21,165 chest X-ray PNGs (299×299) with lung masks.

| Class           | Images |
|-----------------|-------:|
| COVID           |  3,616 |
| Lung_Opacity    |  6,012 |
| Normal          | 10,192 |
| Viral Pneumonia |  1,345 |

The classes are imbalanced, so training uses inverse-frequency class weights in the loss, and
the splits are stratified (70% train / 15% validation / 15% test by default).

The data is tracked by DVC as `data/raw` (see `data/raw.dvc`) with this layout:

```
data/raw/
├── COVID/            ├── images/*.png   └── masks/*.png
├── Lung_Opacity/     ├── images/        └── masks/
├── Normal/           ├── images/        └── masks/
└── Viral Pneumonia/  ├── images/        └── masks/
```

## Project structure

```
├── configs/config.yaml          # all hyper-parameters and paths
├── dvc.yaml                     # pipeline: prepare -> train -> evaluate
├── data/raw.dvc                 # DVC pointer to the raw dataset (S3 remote)
├── prepare_data.py              # stage 1: scan data/raw, write stratified split CSVs
├── train.py                     # stage 2: train, save models/best_model.pth
├── evaluation.py                # stage 3: test-set metrics and plots -> evaluation/
├── predict.py                   # classify images from the command line
├── src/
│   ├── main.py                  # unified CLI (prepare | train | evaluate | all | predict | serve)
│   ├── data_preprocessing/      # dataset discovery, splitting, Dataset class, transforms
│   ├── models/                  # EfficientNet classifier, checkpoint save/load
│   ├── training/                # training loop, early stopping, seeding, device selection
│   ├── evaluation/              # metrics, plots, evaluation runner
│   ├── deployment/              # Predictor class and FastAPI app
│   └── utils/config.py          # YAML loading, validation, CLI overrides
├── tests/                       # pytest suite on a synthetic dataset
├── Dockerfile                   # CPU inference image for the API
└── .github/workflows/ci.yml     # lint + tests on every push / PR
```

## Setup

Python 3.9+ is required.

```bash
git clone https://github.com/Abinand99/End_to_end_covid_19_Radiography.git
```

```bash
cd End_to_end_covid_19_Radiography
```

```bash
python -m venv .venv && source .venv/bin/activate
```

Install PyTorch for your hardware first ([pytorch.org/get-started](https://pytorch.org/get-started/locally/)),
for example CPU-only:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then the rest of the dependencies (add `-dev` for tests and linting):

```bash
pip install -r requirements-dev.txt
```

## Getting the data

**Option A: DVC (S3 remote).** Configure AWS credentials with read access to `s3://x-ray-image-classifier`, then:

```bash
pip install "dvc[s3]"
```

```bash
dvc pull
```

**Option B: Kaggle.** Download the dataset and copy the four class folders from
`COVID-19_Radiography_Dataset/` into `data/raw/`, or point `data.base_path` in
`configs/config.yaml` at the extracted folder.

## Running the pipeline

All commands are run from the repository root.

### With DVC (recommended)

```bash
dvc repro
```

DVC only re-runs stages whose inputs changed (code, data or the relevant config section). Then:

```bash
dvc metrics show
```

```bash
dvc plots show
```

After a run, commit `dvc.lock` and the metrics files, and `dvc push` the model checkpoint.

### Step by step

```bash
python prepare_data.py     # -> data/processed/{train,val,test}.csv
```

```bash
python train.py            # -> models/best_model.pth, history.csv, train_metrics.json, training_history.png
```

```bash
python evaluation.py       # -> evaluation/metrics.json, classification_report.txt, confusion_matrix.png, roc_curves.png
```

Or everything at once:

```bash
python -m src.main all
```

### Configuration

Everything lives in [`configs/config.yaml`](configs/config.yaml): data paths and split sizes, batch size,
epochs, learning rate, weight decay, scheduler, early stopping, model variant (`efficientnet_b0` … `b7`),
how many backbone blocks to fine-tune, augmentations, output paths and device (`auto`, `cuda`, `mps`, `cpu`).

Any value can be overridden from the command line without editing the file:

```bash
python train.py --set training.num_epochs=10 --set training.batch_size=64 --set model.name=efficientnet_b2
```

Use `--config path/to/other.yaml` to switch config files.

## Inference

### Command line

```bash
python predict.py path/to/xray.png another.png
```

Example output:

```
path/to/xray.png: COVID (97.31%)  [COVID: 0.973, Lung_Opacity: 0.015, Normal: 0.009, Viral Pneumonia: 0.003]
```

Add `--json` for machine-readable output and `--checkpoint` to use a different model.

### Python

```python
from src.deployment.predict import Predictor

predictor = Predictor("models/best_model.pth")
result = predictor.predict("path/to/xray.png")
# {'label': 'COVID', 'confidence': 0.97, 'probabilities': {'COVID': 0.97, ...}}
```

Checkpoints are self-describing: they store the class names, model settings and preprocessing, so
inference doesn't depend on the training config.

### REST API

```bash
python -m src.main serve --port 8000
```

or equivalently `uvicorn src.deployment.app:app --port 8000`. Then open <http://localhost:8000> for
the upload page or <http://localhost:8000/docs> for the interactive API docs.

| Method | Path       | Description                                      |
|--------|------------|--------------------------------------------------|
| GET    | `/`        | Web page to upload an X-ray and view the result  |
| GET    | `/health`  | Service status and whether the model is loaded   |
| GET    | `/classes` | Class names the model predicts                   |
| POST   | `/predict` | Multipart upload (`file`): label, confidence, per-class probabilities |

```bash
curl -F "file=@path/to/xray.png" http://localhost:8000/predict
```

Environment variables: `MODEL_PATH` (checkpoint), `CONFIG_PATH` (config file), `DEVICE` (e.g. `cpu`).

### Docker

```bash
docker build -t covid-xray-api .
```

```bash
docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" covid-xray-api
```

The image installs CPU-only PyTorch. If `models/best_model.pth` exists at build time it is baked in;
otherwise mount it as shown above.

## Testing

```bash
pytest
```

```bash
ruff check . && ruff format --check .
```

The test suite builds a tiny synthetic dataset with the same folder layout as the real one, then runs
the complete pipeline (prepare → train → evaluate → predict → API) on the CPU in about 15 seconds.
No dataset download or pretrained weights are needed. CI runs the same checks on every push and pull request.

## Results

Metrics from the latest `dvc repro` are written to `evaluation/metrics.json` (accuracy, macro/weighted F1,
macro ROC-AUC and per-class precision/recall/F1/AUC), with plots in `evaluation/`. Compare experiments with
`dvc metrics diff` and `dvc plots diff`.

## License

[MIT](LICENSE)
