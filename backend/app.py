from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from model_pipeline import EXPECTED_CLASSES, load_model, predict_image_bytes

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
HISTORY_PATH = ROOT / "backend" / "prediction_history.json"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


def _read_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _write_history(entries: list[dict]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")


@app.get("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()})


@app.get("/api/classes")
def classes():
    return jsonify({"classes": EXPECTED_CLASSES})


@app.get("/api/model")
def model_info():
    payload = load_model()
    return jsonify({
        "source": payload["source"],
        "accuracy": round(payload["accuracy"] * 100, 2),
    })


@app.get("/api/history")
def history():
    return jsonify({"history": _read_history()})


@app.post("/api/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded."}), 400

    image_bytes = file.read()
    try:
        result = predict_image_bytes(image_bytes)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": file.filename,
        "prediction": result,
    }

    history = _read_history()
    history.insert(0, entry)
    _write_history(history[:10])
    return jsonify({"result": result, "history": history[:10]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
