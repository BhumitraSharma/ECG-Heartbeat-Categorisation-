"""Local Flask interface for the Beat by Beat inference pipeline.

The web layer is a thin presentation and transport layer.  All model loading,
input validation beyond JSON typing, feature extraction and prediction are
delegated to the existing :class:`predict.ECGClassifier` API.  No model is
trained, fitted or modified here.

Launch locally with::

    python app.py

The server binds to ``127.0.0.1`` with debug mode and the reloader disabled.
It is an academic demonstration tool, not a clinical service.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from predict import ECGClassifier, load_heartbeat_file

PROJECT_ROOT = Path(__file__).resolve().parent

EXAMPLES = {
    "MIT-BIH": PROJECT_ROOT / "examples" / "mitbih_heartbeat.json",
    "PTB": PROJECT_ROOT / "examples" / "ptb_heartbeat.csv",
}

SUPPORTED_TASKS = ("MIT-BIH", "PTB")

MODEL_SELECTIONS = {
    "both": SUPPORTED_TASKS,
    "mit-bih": ("MIT-BIH",),
    "ptb": ("PTB",),
}

N_SAMPLES = 187
SAMPLING_RATE_HZ = 125
MAX_REQUEST_BYTES = 64 * 1024

# Loaded once per Python process and reused for every request.  Flask's
# development reloader is deliberately disabled in __main__ so the models are
# not loaded twice during a normal demonstration run.
_CLASSIFIERS: dict[str, ECGClassifier] = {}
_MODEL_LOCK = threading.Lock()
_MODEL_LOAD_ATTEMPTED = False


def _load_models_once() -> None:
    """Attempt to load each saved classifier exactly once."""

    global _MODEL_LOAD_ATTEMPTED

    if _MODEL_LOAD_ATTEMPTED:
        return

    with _MODEL_LOCK:
        if _MODEL_LOAD_ATTEMPTED:
            return

        for task in SUPPORTED_TASKS:
            try:
                _CLASSIFIERS[task] = ECGClassifier(task)
            except Exception:
                # The failure detail is intentionally not exposed; it can
                # contain absolute filesystem paths.
                pass

        _MODEL_LOAD_ATTEMPTED = True


def model_status() -> dict:
    """Return the actual readiness of both classifiers."""

    _load_models_once()

    models = {
        task: ("loaded" if task in _CLASSIFIERS else "error")
        for task in SUPPORTED_TASKS
    }
    loaded_count = sum(value == "loaded" for value in models.values())

    if loaded_count == len(SUPPORTED_TASKS):
        status = "ready"
    elif loaded_count:
        status = "degraded"
    else:
        status = "unavailable"

    return {"status": status, "models": models}


def _json_error(message: str, status_code: int):
    return jsonify({"status": "error", "error": message}), status_code


def _validate_ecg_values(values: Any) -> list[float]:
    """Validate JSON typing, shape and finiteness.

    Range and constant-waveform checks remain in the existing
    ``ECGClassifier.predict`` implementation, which is the authoritative
    validator.  Booleans are rejected here because Python treats ``bool`` as
    a subclass of ``int``.
    """

    if not isinstance(values, list):
        raise ValueError(
            "ecg_values must be a JSON array of exactly 187 numbers."
        )

    if len(values) != N_SAMPLES:
        raise ValueError(
            f"ecg_values must contain exactly {N_SAMPLES} values; "
            f"received {len(values)}."
        )

    cleaned: list[float] = []

    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"ecg_values[{index}] must be a number, not a boolean, "
                "string, list or null."
            )

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"ecg_values[{index}] must be a finite number."
            ) from exc

        if not math.isfinite(number):
            raise ValueError(
                f"ecg_values[{index}] must be a finite number; "
                "NaN and infinity are not allowed."
            )

        cleaned.append(number)

    return cleaned


def _selected_tasks(payload: dict) -> tuple[str, ...]:
    selection = payload.get("model", "both")

    if not isinstance(selection, str):
        raise ValueError(
            "model must be one of: both, MIT-BIH, PTB."
        )

    key = selection.strip().lower()

    if key not in MODEL_SELECTIONS:
        raise ValueError(
            "model must be one of: both, MIT-BIH, PTB."
        )

    return MODEL_SELECTIONS[key]


def create_app(test_config: dict | None = None) -> Flask:
    """Create the local Flask application."""

    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
        JSON_SORT_KEYS=False,
    )

    if test_config:
        app.config.update(test_config)

    app.json.sort_keys = False

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def api_health():
        return jsonify(model_status())

    @app.get("/api/examples/<example_id>")
    def api_example(example_id: str):
        normalised = example_id.strip().lower()
        task = {"mitbih": "MIT-BIH", "ptb": "PTB"}.get(normalised)

        if task is None:
            return _json_error("Unknown example identifier.", 404)

        try:
            values = load_heartbeat_file(EXAMPLES[task])
            cleaned = _validate_ecg_values(values)
        except Exception:
            return _json_error(
                "The requested example input is unavailable.",
                500,
            )

        return jsonify(
            {
                "status": "success",
                "example_id": normalised,
                "task": task,
                "ecg_values": cleaned,
                "sample_count": len(cleaned),
                "sampling_rate_hz": SAMPLING_RATE_HZ,
            }
        )

    @app.post("/api/predict")
    def api_predict():
        if not request.is_json:
            return _json_error(
                "Content-Type must be application/json.",
                415,
            )

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return _json_error(
                "Request body must be a valid JSON object.",
                400,
            )

        if "ecg_values" not in payload:
            return _json_error(
                "Request body must include an ecg_values array.",
                400,
            )

        try:
            selected_tasks = _selected_tasks(payload)
            values = _validate_ecg_values(payload["ecg_values"])
        except ValueError as exc:
            return _json_error(str(exc), 400)

        _load_models_once()

        started = time.perf_counter()
        results: dict[str, dict] = {}
        errors: dict[str, str] = {}

        for task in selected_tasks:
            classifier = _CLASSIFIERS.get(task)

            if classifier is None:
                message = f"{task} classifier is unavailable."
                errors[task] = message
                results[task] = {"status": "error", "error": message}
                continue

            try:
                results[task] = classifier.predict(values)
            except ValueError as exc:
                # Input validation errors from the existing inference API.
                message = str(exc)
                errors[task] = message
                results[task] = {"status": "error", "error": message}
            except Exception:
                message = "Classification failed for this classifier."
                errors[task] = message
                results[task] = {"status": "error", "error": message}

        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        successful = [
            result for result in results.values()
            if "predicted_class" in result
        ]

        if successful:
            body = {
                "status": "partial" if errors else "success",
                "input": {
                    "sample_count": len(values),
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                },
                "results": results,
                "total_processing_time_ms": total_ms,
            }

            if errors:
                body["errors"] = errors

            return jsonify(body)

        unavailable = bool(errors) and all(
            "unavailable" in message for message in errors.values()
        )
        unexpected = bool(errors) and all(
            message == "Classification failed for this classifier."
            for message in errors.values()
        )

        first_error = next(
            iter(errors.values()),
            "Classification could not be completed.",
        )

        if unavailable:
            status_code = 503
        elif unexpected:
            status_code = 500
        else:
            status_code = 400

        return jsonify(
            {
                "status": "error",
                "error": first_error,
                "errors": errors,
            }
        ), status_code

    @app.errorhandler(413)
    def request_too_large(_error):
        return _json_error(
            "Request body must be 64 KiB or smaller.",
            413,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException):
        if request.path.startswith("/api/"):
            return _json_error(
                error.description or "The request could not be completed.",
                error.code or 500,
            )

        return error

    @app.errorhandler(500)
    def handle_internal_error(_error):
        if request.path.startswith("/api/"):
            # The exception detail is deliberately not returned; it can
            # contain absolute filesystem paths or implementation details.
            return _json_error("An unexpected server error occurred.", 500)

        return "Internal Server Error", 500

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; "
            "style-src 'self'; script-src 'self'; "
            "connect-src 'self'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'",
        )

        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"

        return response

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
    )
