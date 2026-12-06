"""Standalone inference for the Beat by Beat ECG classifiers.

The trained research models are loaded from ``models/`` and reused for every
prediction.  No model is fitted, refitted or modified here.

Typical use::

    from predict import ECGClassifier

    classifier = ECGClassifier("MIT-BIH")
    result = classifier.predict(ecg_values)

The input must be one already-preprocessed heartbeat: a one-dimensional array
of exactly 187 numeric values, normalized to ``[0, 1]``, with trailing zero
padding consistent with the training data.

This is an academic research prototype, not a clinically validated diagnostic
system.  Model probabilities are not clinically calibrated confidence scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from features import (
    COMBINED_FEATURE_COUNT,
    ENGINEERED_FEATURE_COUNT,
    N_FEATURES,
    SAMPLING_RATE,
    build_combined_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
METADATA_PATH = MODELS_DIR / "metadata.json"

MODEL_FILES = {
    "MIT-BIH": "mit-bih_classifier.joblib",
    "PTB": "ptb_classifier.joblib",
}

# Friendly names for the saved configurations.  The PTB metadata stores the
# abbreviation "HistGB" for scikit-learn's HistGradientBoostingClassifier.
MODEL_DISPLAY_NAMES = {
    "XGBoost": "XGBoost",
    "HistGB": "HistGradientBoosting",
}

TASK_ALIASES = {
    "MIT-BIH": "MIT-BIH",
    "MITBIH": "MIT-BIH",
    "MIT_BIH": "MIT-BIH",
    "MIT BIH": "MIT-BIH",
    "PTB": "PTB",
}


def _load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Required model metadata is missing: "
            f"{METADATA_PATH}."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_task_name(task: str) -> str:
    """Return the canonical task name or raise ``ValueError``."""

    if not isinstance(task, str):
        raise ValueError(
            "Classification task must be a string such as 'MIT-BIH' or 'PTB'."
        )

    key = task.strip().upper()
    canonical = TASK_ALIASES.get(key)

    if canonical is None:
        supported = ", ".join(MODEL_FILES)
        raise ValueError(
            f"Unsupported classification task: {task!r}. "
            f"Supported tasks: {supported}."
        )

    return canonical


class ECGClassifier:
    """Load one saved ECG classifier and run heartbeat inference.

    Parameters
    ----------
    task : str
        ``"MIT-BIH"`` for five-class classification or ``"PTB"`` for binary
        classification.
    """

    def __init__(self, task: str):
        self.dataset = normalize_task_name(task)
        self._metadata = _load_metadata()

        dataset_metadata = self._metadata.get("datasets", {}).get(self.dataset)

        if dataset_metadata is None:
            raise ValueError(
                f"Saved metadata does not define the {self.dataset!r} task."
            )

        classes = dataset_metadata.get("classes")
        if not isinstance(classes, dict) or not classes:
            raise ValueError(
                f"Saved metadata does not define class names for {self.dataset}."
            )

        self.class_names = {
            int(label): str(name)
            for label, name in classes.items()
        }

        configuration = dataset_metadata.get("configuration", {})
        self.configuration = configuration
        configured_model = str(
            configuration.get("model", "")
        ).strip()
        self.classifier_name = MODEL_DISPLAY_NAMES.get(
            configured_model,
            configured_model or "Classifier",
        )

        model_path = MODELS_DIR / MODEL_FILES[self.dataset]

        if not model_path.exists():
            raise FileNotFoundError(
                "Required trained model artifact is missing: "
                f"{model_path}."
            )

        self.model_path = model_path
        try:
            self.model = joblib.load(model_path)
        except ImportError as exc:
            raise ImportError(
                f"Could not deserialize {model_path.name}: {exc}. "
                "Install the dependency versions listed in requirements.txt."
            ) from exc

        expected_features = getattr(self.model, "n_features_in_", None)
        if expected_features is not None and int(expected_features) != (
            COMBINED_FEATURE_COUNT
        ):
            raise ValueError(
                f"Model {model_path.name} expects {expected_features} "
                f"features, but the inference pipeline builds "
                f"{COMBINED_FEATURE_COUNT}."
            )

        model_classes = getattr(self.model, "classes_", None)
        if model_classes is None:
            raise ValueError(
                f"Model {model_path.name} does not expose classes_."
            )

        missing_classes = [
            int(label) for label in model_classes
            if int(label) not in self.class_names
        ]
        if missing_classes:
            raise ValueError(
                f"Model {model_path.name} contains labels without class "
                f"names in metadata: {missing_classes}."
            )

        self.model_classes = np.asarray(model_classes)
        self.expected_features = COMBINED_FEATURE_COUNT

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_signal(ecg_values: Any) -> np.ndarray:
        """Validate one heartbeat and return it as ``float32`` shape (187,)."""

        try:
            raw = np.asarray(ecg_values)
        except Exception as exc:  # pragma: no cover - defensive conversion
            raise ValueError(
                "ECG input could not be interpreted as an array."
            ) from exc

        if raw.dtype.kind not in "biuf":
            raise ValueError(
                "ECG input must contain numeric values only."
            )

        if raw.ndim != 1:
            raise ValueError(
                "ECG input must be a one-dimensional heartbeat array; "
                f"received {raw.ndim} dimensions."
            )

        if raw.size != N_FEATURES:
            raise ValueError(
                f"ECG input must contain exactly {N_FEATURES} values; "
                f"received {raw.size}."
            )

        try:
            signal = raw.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ECG input must contain numeric values only."
            ) from exc

        if np.isnan(signal).any():
            raise ValueError("ECG input contains NaN values.")

        if np.isinf(signal).any():
            raise ValueError("ECG input contains infinite values.")

        if not np.isfinite(signal).all():
            raise ValueError("ECG input contains non-finite values.")

        if signal.min() < 0 or signal.max() > 1:
            raise ValueError(
                "Expected normalized ECG values in [0, 1]."
            )

        if float(np.ptp(signal)) == 0.0:
            raise ValueError("Constant or empty ECG signal.")

        return signal

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, ecg_values: Any) -> dict:
        """Classify one 187-sample heartbeat.

        Returns a JSON-serializable dictionary containing the predicted label,
        class name, model probability, full probability distribution and
        measured inference time.  Initial model loading and any figure
        generation are excluded from the timing.
        """

        started = time.perf_counter()

        signal = self._validate_signal(ecg_values)
        combined = build_combined_features(signal.reshape(1, -1))

        if combined.shape != (1, self.expected_features):
            raise RuntimeError(
                "Inference pipeline produced shape "
                f"{combined.shape}; expected (1, {self.expected_features})."
            )

        probabilities = np.asarray(
            self.model.predict_proba(combined)[0],
            dtype=np.float64,
        )

        if probabilities.shape[0] != len(self.model_classes):
            raise RuntimeError(
                "Model returned a probability vector with unexpected length."
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Model returned non-finite probabilities."
            )

        best_index = int(np.argmax(probabilities))
        predicted_label = int(self.model_classes[best_index])

        if predicted_label not in self.class_names:
            raise ValueError(
                f"Predicted label {predicted_label} has no class name in "
                "saved metadata."
            )

        probability_map = {
            self.class_names[int(label)]: float(probability)
            for label, probability in zip(
                self.model_classes, probabilities
            )
        }

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return {
            "dataset": self.dataset,
            "classifier": self.classifier_name,
            "classifier_class": type(self.model).__name__,
            "predicted_label": predicted_label,
            "predicted_class": self.class_names[predicted_label],
            "model_score": float(probabilities[best_index]),
            "probabilities": probability_map,
            "input_samples": int(signal.size),
            "engineered_features": int(ENGINEERED_FEATURE_COUNT),
            "total_features": int(combined.shape[1]),
            "sampling_rate_hz": int(SAMPLING_RATE),
            "inference_time_ms": float(round(elapsed_ms, 3)),
        }


# ----------------------------------------------------------------------
# Input loading helpers (shared with demo.py)
# ----------------------------------------------------------------------

def parse_heartbeat_json(text: str) -> list:
    """Parse a JSON array containing exactly one heartbeat."""

    try:
        values = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input: {exc}") from exc

    if not isinstance(values, list):
        raise ValueError(
            "JSON input must be a flat array of 187 numeric values."
        )

    return values


def load_heartbeat_file(path: str | Path) -> list:
    """Load one heartbeat from a JSON array or a headerless CSV file.

    CSV files may store the heartbeat as one row of 187 values or as one
    column of 187 values.
    """

    input_path = Path(path).expanduser()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()

    if suffix == ".json":
        with input_path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)

        if not isinstance(values, list):
            raise ValueError(
                "JSON file must contain a flat array of 187 numeric values."
            )

        return values

    rows: list[list[float]] = []

    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)

        for line_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue

            try:
                rows.append([float(cell) for cell in row])
            except ValueError as exc:
                raise ValueError(
                    f"CSV input contains a non-numeric value on line "
                    f"{line_number}."
                ) from exc

    if not rows:
        raise ValueError("CSV input is empty.")

    if len(rows) == 1:
        return rows[0]

    if all(len(row) == 1 for row in rows):
        return [row[0] for row in rows]

    raise ValueError(
        "CSV input must contain exactly one heartbeat as one row of 187 "
        "values or one column of 187 values."
    )


# ----------------------------------------------------------------------
# Command-line interface
# ----------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Classify one preprocessed 187-sample ECG heartbeat using a "
            "saved Beat by Beat model."
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Classification task: MIT-BIH or PTB.",
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input",
        help=(
            "Path to a JSON array or a headerless CSV file containing one "
            "187-value heartbeat."
        ),
    )
    source.add_argument(
        "--values",
        help="A JSON array of 187 numeric values supplied directly.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        classifier = ECGClassifier(args.model)

        if args.input is not None:
            values = load_heartbeat_file(args.input)
        else:
            values = parse_heartbeat_json(args.values)

        result = classifier.predict(values)

    except (
        ValueError,
        FileNotFoundError,
        IsADirectoryError,
        PermissionError,
        OSError,
        json.JSONDecodeError,
        ImportError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
