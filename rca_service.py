"""
Layer 2 GNN Root Cause Analysis HTTP API & periodic background detector.
Runs under Gunicorn with 1 worker + multiple threads so the model lock
and background scheduler stay in a single process with low memory usage.
"""

import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify

import detect_anomalies
import train_gnn

MODEL_PATH = os.getenv("MODEL_PATH", "/data/trained_gnn_model.pt")
BASELINE_PATH = os.getenv("BASELINE_PATH", "/data/normal_baseline.pkl")
REPORT_PATH = os.getenv("REPORT_PATH", "/data/latest_rca_report.json")
SEED_DIR = Path(os.getenv("SEED_DIR", "/app/seed"))
AUTO_DETECT_INTERVAL = int(os.getenv("AUTO_DETECT_INTERVAL_SECONDS", "60"))

# Ensure imported modules point at the configured paths
detect_anomalies.MODEL_PATH = MODEL_PATH
detect_anomalies.BASELINE_PATH = BASELINE_PATH
detect_anomalies.REPORT_PATH = REPORT_PATH
train_gnn.MODEL_PATH = MODEL_PATH
train_gnn.BASELINE_PATH = BASELINE_PATH

app = Flask(__name__)

_lock = threading.Lock()
_detector = None
_latest_report = None
_last_error = None
_last_run_at = None
_scheduler_started = False


def _ensure_parent_dirs():
    for path in (MODEL_PATH, BASELINE_PATH, REPORT_PATH):
        parent = Path(path).parent
        parent.mkdir(parents=True, exist_ok=True)


def _seed_defaults_if_missing():
    """Copy baked-in model/baseline into persistent volume on first boot."""
    _ensure_parent_dirs()
    seed_model = SEED_DIR / "trained_gnn_model.pt"
    seed_baseline = SEED_DIR / "normal_baseline.pkl"
    if not Path(MODEL_PATH).exists() and seed_model.exists():
        shutil.copy2(seed_model, MODEL_PATH)
    if not Path(BASELINE_PATH).exists() and seed_baseline.exists():
        shutil.copy2(seed_baseline, BASELINE_PATH)


def _load_detector():
    global _detector
    if Path(MODEL_PATH).exists() and Path(BASELINE_PATH).exists():
        _detector = detect_anomalies.RCADetector(MODEL_PATH, BASELINE_PATH)
        return True
    _detector = None
    return False


def _save_report_atomic(report):
    tmp_path = f"{REPORT_PATH}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, REPORT_PATH)


def _run_analysis():
    global _latest_report, _last_error, _last_run_at
    with _lock:
        if _detector is None and not _load_detector():
            _last_error = "Model not loaded yet; call POST /train once traces exist."
            return None, _last_error
        try:
            report = _detector.detect_anomalies()
            _last_run_at = datetime.now().isoformat()
            if report is None:
                _last_error = "No recent traces found in Jaeger."
                return None, _last_error
            _save_report_atomic(report)
            _latest_report = report
            _last_error = None
            return report, None
        except Exception as exc:
            _last_error = str(exc)
            return None, _last_error


def _background_loop():
    # Give Jaeger & microservices a moment on cold start
    time.sleep(10)
    while True:
        _run_analysis()
        time.sleep(max(AUTO_DETECT_INTERVAL, 10))


def _init_app():
    global _latest_report, _scheduler_started
    _seed_defaults_if_missing()
    _load_detector()
    if Path(REPORT_PATH).exists():
        try:
            with open(REPORT_PATH, "r") as f:
                _latest_report = json.load(f)
        except Exception:
            pass
    if AUTO_DETECT_INTERVAL > 0 and not _scheduler_started:
        _scheduler_started = True
        t = threading.Thread(target=_background_loop, daemon=True)
        t.start()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "rca-service",
        "model_loaded": _detector is not None,
        "jaeger_url": detect_anomalies.JAEGER_URL,
        "auto_detect_interval_seconds": AUTO_DETECT_INTERVAL,
        "last_run_at": _last_run_at,
        "last_error": _last_error,
    })


@app.route("/report", methods=["GET"])
def get_report():
    if _latest_report is None:
        return jsonify({
            "status": "pending",
            "message": _last_error or "No RCA report generated yet. Trigger POST /analyze or wait for the next cycle.",
        }), 404
    return jsonify(_latest_report)


@app.route("/analyze", methods=["POST"])
def analyze():
    report, err = _run_analysis()
    if err and report is None:
        status_code = 503 if "Model not loaded" in err else 404 if "No recent traces" in err else 500
        return jsonify({"status": "error", "error": err}), status_code
    return jsonify(report)


@app.route("/train", methods=["POST"])
def train():
    global _last_error
    with _lock:
        try:
            ok = train_gnn.train_gnn()
            if not ok:
                _last_error = "Training failed: no traces found in Jaeger."
                return jsonify({"status": "error", "error": _last_error}), 404
            _load_detector()
            _last_error = None
            return jsonify({
                "status": "trained",
                "model_path": MODEL_PATH,
                "baseline_path": BASELINE_PATH,
                "trained_at": datetime.now().isoformat(),
            })
        except Exception as exc:
            _last_error = str(exc)
            return jsonify({"status": "error", "error": _last_error}), 500


_init_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
