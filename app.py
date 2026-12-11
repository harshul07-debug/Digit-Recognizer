"""Flask server for the digit recognizer.

Usage:  python app.py        (after python train.py)
"""
import logging
import math
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import torch
from flask import Flask, g, jsonify, render_template, request

from model import DigitNet, N_PIXELS, PIXEL_MAX, make_splits, normalise

BASE = Path(__file__).parent
LOW_CONFIDENCE = 0.5
N_SAMPLES = 24


def setup_logging(app, log_dir):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_h = RotatingFileHandler(Path(log_dir) / "requests.log", maxBytes=1_000_000, backupCount=3)
    file_h.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    app.logger.handlers = [file_h, console]
    app.logger.setLevel(logging.INFO)


def validate_pixels(payload):
    """Return (pixels, error). Pixels are 64 finite numbers in 0..16."""
    if not isinstance(payload, dict) or "pixels" not in payload:
        return None, "Request body must be JSON with a 'pixels' field."
    px = payload["pixels"]
    if not isinstance(px, list) or len(px) != N_PIXELS:
        return None, f"'pixels' must be a list of {N_PIXELS} numbers (an 8x8 image)."
    for v in px:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None, "Every pixel must be a finite number."
        if v < 0 or v > PIXEL_MAX:
            return None, f"Pixel values must be between 0 and {int(PIXEL_MAX)}."
    if max(px) == 0:
        return None, "The image is blank. Draw a digit first."
    return px, None


def create_app(model_path=None, log_dir=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024  # 8x8 image payloads are tiny
    setup_logging(app, log_dir or BASE / "logs")

    model_path = Path(model_path or BASE / "artifacts" / "model.pt")
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run `python train.py` first.")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    model = DigitNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    data, _, _, test_idx = make_splits()
    sample_ids = [int(i) for i in ckpt["test_indices"]][:N_SAMPLES]
    samples = [{"id": i, "label": int(data.target[i]), "pixels": data.data[i].tolist()}
               for i in sample_ids]

    @app.before_request
    def start_timer():
        g.t0 = time.perf_counter()

    @app.after_request
    def log_request(resp):
        ms = (time.perf_counter() - g.get("t0", time.perf_counter())) * 1000
        app.logger.info("%s %s -> %d in %.1f ms", request.method, request.path, resp.status_code, ms)
        return resp

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Request body is too large."), 413

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(error="Not found."), 404

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", lr=ckpt["lr"], epoch=ckpt["epoch"])

    @app.get("/api/samples")
    def get_samples():
        return jsonify(samples=samples)

    @app.post("/api/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json."), 415
        payload = request.get_json(silent=True)
        px, err = validate_pixels(payload)
        if err:
            return jsonify(error=err), 400
        x = torch.from_numpy(normalise(px))
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].numpy()
        digit = int(np.argmax(probs))
        conf = float(probs[digit])
        return jsonify(
            digit=digit,
            confidence=conf,
            probabilities=[float(p) for p in probs],
            low_confidence=conf < LOW_CONFIDENCE,
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
