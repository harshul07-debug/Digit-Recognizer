# Interactive Handwritten Digit Recognizer

A small feed-forward neural network (PyTorch) that classifies handwritten digits 0–9, served through Flask. You can pick a held-out sample image or draw a digit in the browser and get a prediction with per-class probabilities.

**Stack:** Python, PyTorch, NumPy, scikit-learn, Flask

## How it works

- **Data:** the 1,797 8×8 grayscale images bundled with scikit-learn (`load_digits`). Pixels are integers 0–16.
- **Split:** stratified 70 / 15 / 15 → 1,257 train, 270 validation, 270 test. The test set is used once, after model selection.
- **Preprocessing:** pixels divided by 16 so inputs lie in 0–1.
- **Model:** 64 → 128 → 64 → 10, ReLU activations, 0.2 dropout.
- **Training:** cross-entropy loss, Adam, batch size 64, up to 200 epochs with early stopping (patience 25).
- **Selection:** learning rates 0.001, 0.003, 0.01 and 0.03 are tried. For each, the epoch with the lowest validation loss is kept as its checkpoint, and the learning rate with the lowest validation loss wins.

## Results (seed 42)

| Metric | Value |
|---|---|
| Selected learning rate | 0.001 (checkpoint at epoch 137) |
| Validation loss | 0.056 |
| Held-out test accuracy | 98.1% (265 of 270) |

Exact numbers can differ slightly across PyTorch versions and hardware. Full per-class metrics and the confusion matrix are written to `artifacts/metrics.json`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

Writes `artifacts/model.pt` (weights, chosen learning rate, test-set indices) and `artifacts/metrics.json`. A pre-trained model is already included, so you can skip this step.

## Serve locally

```bash
python app.py
```

Open http://127.0.0.1:5000.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Web UI |
| `/api/samples` | GET | 24 held-out test images with true labels |
| `/api/predict` | POST | Body `{"pixels": [64 numbers, 0–16]}` → digit, confidence, probabilities |
| `/health` | GET | Liveness check |

Example:

```bash
curl -X POST localhost:5000/api/predict -H 'Content-Type: application/json' \
  -d '{"pixels": [0,0,5,13,9,1,0,0, 0,0,13,15,10,15,5,0, 0,3,15,2,0,11,8,0, 0,4,12,0,0,8,8,0, 0,5,8,0,0,9,8,0, 0,4,11,0,1,12,7,0, 0,2,14,5,10,12,0,0, 0,0,6,13,10,0,0,0]}'
```

## Input checks

`/api/predict` returns **400** with a plain-language message for a missing `pixels` field, a list that is not 64 long, non-numeric, boolean or non-finite values, values outside 0–16, or an all-zero (blank) image. It returns **415** for non-JSON requests and **413** for bodies over 10 KB.

## Logging

Every request is logged as method, path, status code and latency in ms, to the console and to `logs/requests.log` (rotating, 1 MB × 3 files).

## Tests

```bash
pytest -q
```

Trains a tiny model in a temp folder and checks the API, prediction output and every input-validation case.

## Limitations

- **Tiny images.** The model sees only 8×8 pixels. It is not MNIST-grade and will not read photos or real handwriting at normal resolution.
- **Drawn digits differ from the dataset.** The dataset was written by 43 people on a specific device. The browser crops your drawing, centres it, shrinks it to 8×8 and rescales brightness to mimic the dataset, but this is approximate. Large, clear, single-stroke-width digits work best. Unusual styles (a slashed 7, a looped 1) are often misread.
- **Always picks a digit.** Softmax outputs always sum to 1, so scribbles still get an answer. Confidence below 50% is flagged in the UI, but high confidence does not guarantee correctness.
- **Small test set.** 270 images means one error moves accuracy by about 0.4 points. The best learning rate sits at the edge of the search grid, so a lower one might do slightly better.
- **Prototype server.** Flask's built-in server is for local use only. There is no authentication or rate limiting. For deployment, use gunicorn behind a proxy.
- **Not for real decisions.** This is a learning project.
