"""Integration tests for the saved Beat by Beat inference pipeline.

No model is retrained and the research notebook is never executed.  Tests use
small deterministic samples from the existing feature cache.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)

from demo import visualize_prediction  # noqa: E402
from predict import ECGClassifier  # noqa: E402

CACHE_DIR = PROJECT_ROOT / "cache"
MODELS_DIR = PROJECT_ROOT / "models"

SAMPLE_INDICES = {
    "MIT-BIH": 0,
    "PTB": 0,
}

EXPECTED_RESULT_KEYS = {
    "dataset",
    "classifier",
    "predicted_label",
    "predicted_class",
    "model_score",
    "probabilities",
    "input_samples",
    "engineered_features",
    "total_features",
    "sampling_rate_hz",
    "inference_time_ms",
}


def _load_sample(dataset: str, index: int = 0) -> np.ndarray:
    path = CACHE_DIR / f"{dataset.lower()}_features.npz"

    if not path.exists():
        raise unittest.SkipTest(
            f"Required feature cache is missing: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        return data["Raw"][index].astype(np.float32)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifiers = {
            task: ECGClassifier(task)
            for task in ("MIT-BIH", "PTB")
        }
        cls.samples = {
            task: _load_sample(task, index)
            for task, index in SAMPLE_INDICES.items()
        }

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def test_both_saved_classifiers_load(self):
        expected_files = {
            "MIT-BIH": "mit-bih_classifier.joblib",
            "PTB": "ptb_classifier.joblib",
        }

        for task, classifier in self.classifiers.items():
            with self.subTest(dataset=task):
                self.assertTrue(classifier.model_path.exists())
                self.assertEqual(
                    classifier.model_path.name,
                    expected_files[task],
                )
                self.assertEqual(classifier.expected_features, 259)
                self.assertEqual(
                    int(classifier.model.n_features_in_),
                    259,
                )
                self.assertEqual(
                    set(classifier.class_names),
                    set(int(label) for label in classifier.model_classes),
                )

    def test_metadata_is_loaded(self):
        path = MODELS_DIR / "metadata.json"
        self.assertTrue(path.exists())

        with path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        for task in ("MIT-BIH", "PTB"):
            with self.subTest(dataset=task):
                self.assertIn(task, metadata["datasets"])
                self.assertEqual(
                    self.classifiers[task].class_names,
                    {
                        int(label): name
                        for label, name in
                        metadata["datasets"][task]["classes"].items()
                    },
                )

    # ------------------------------------------------------------------
    # Valid inference
    # ------------------------------------------------------------------
    def test_predictions_have_expected_structure(self):
        for task, classifier in self.classifiers.items():
            with self.subTest(dataset=task):
                result = classifier.predict(self.samples[task])

                self.assertTrue(
                    EXPECTED_RESULT_KEYS.issubset(result.keys())
                )
                self.assertEqual(result["dataset"], task)
                self.assertEqual(result["input_samples"], 187)
                self.assertEqual(result["engineered_features"], 72)
                self.assertEqual(result["total_features"], 259)
                self.assertEqual(result["sampling_rate_hz"], 125)
                self.assertGreaterEqual(result["inference_time_ms"], 0.0)
                self.assertTrue(
                    np.isfinite(result["inference_time_ms"])
                )

                self.assertIn(
                    result["predicted_label"],
                    classifier.class_names,
                )
                self.assertEqual(
                    result["predicted_class"],
                    classifier.class_names[result["predicted_label"]],
                )
                self.assertEqual(
                    set(result["probabilities"]),
                    set(classifier.class_names.values()),
                )
                self.assertTrue(
                    all(
                        np.isfinite(value)
                        for value in result["probabilities"].values()
                    )
                )
                self.assertAlmostEqual(
                    sum(result["probabilities"].values()),
                    1.0,
                    delta=1e-6,
                )

                self.assertGreaterEqual(result["model_score"], 0.0)
                self.assertLessEqual(result["model_score"], 1.0)
                self.assertAlmostEqual(
                    result["model_score"],
                    max(result["probabilities"].values()),
                    places=12,
                )

                highest_class = max(
                    result["probabilities"],
                    key=result["probabilities"].get,
                )
                self.assertEqual(
                    result["predicted_class"],
                    highest_class,
                )

    def test_repeated_inference_is_consistent(self):
        for task, classifier in self.classifiers.items():
            with self.subTest(dataset=task):
                first = classifier.predict(self.samples[task])
                second = classifier.predict(self.samples[task])

                self.assertEqual(
                    first["predicted_label"],
                    second["predicted_label"],
                )
                self.assertEqual(
                    first["predicted_class"],
                    second["predicted_class"],
                )

                for class_name in first["probabilities"]:
                    self.assertAlmostEqual(
                        first["probabilities"][class_name],
                        second["probabilities"][class_name],
                        places=12,
                    )

    def test_different_classes_are_supported(self):
        expected = {
            "MIT-BIH": {
                0, 1, 2, 3, 4,
            },
            "PTB": {0, 1},
        }

        for task, classifier in self.classifiers.items():
            with self.subTest(dataset=task):
                self.assertEqual(
                    set(classifier.class_names),
                    expected[task],
                )

    # ------------------------------------------------------------------
    # Invalid input
    # ------------------------------------------------------------------
    def test_all_six_previously_tested_invalid_inputs_are_rejected(self):
        classifier = self.classifiers["MIT-BIH"]

        invalid_inputs = {
            "Incorrect length": np.ones(100, dtype=np.float32),
            "Empty waveform": np.zeros(187, dtype=np.float32),
            "Constant waveform": np.full(187, 0.5, dtype=np.float32),
            "Missing values": np.full(187, np.nan, dtype=np.float32),
            "Infinite values": np.full(187, np.inf, dtype=np.float32),
            "Invalid amplitude": np.linspace(0, 2, 187, dtype=np.float32),
        }

        for name, signal in invalid_inputs.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    classifier.predict(signal)

    def test_incorrect_dimensionality_is_rejected(self):
        classifier = self.classifiers["PTB"]

        with self.assertRaises(ValueError):
            classifier.predict(np.ones((1, 187), dtype=np.float32))

        with self.assertRaises(ValueError):
            classifier.predict(np.ones((187, 1), dtype=np.float32))

        with self.assertRaises(ValueError):
            classifier.predict(np.ones((1, 1, 187), dtype=np.float32))

    def test_non_numeric_input_is_rejected(self):
        classifier = self.classifiers["MIT-BIH"]

        with self.assertRaises(ValueError):
            classifier.predict(["not-a-number"] * 187)

    def test_empty_array_is_rejected(self):
        classifier = self.classifiers["MIT-BIH"]

        with self.assertRaises(ValueError):
            classifier.predict(np.array([], dtype=np.float32))

    def test_unsupported_task_is_rejected(self):
        for task in ("PTB-XL", "CINC", "", None, 123):
            with self.subTest(task=task):
                with self.assertRaises(ValueError):
                    ECGClassifier(task)

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def test_visual_report_can_be_generated_without_a_window(self):
        for task, classifier in self.classifiers.items():
            with self.subTest(dataset=task):
                with tempfile.TemporaryDirectory() as directory:
                    output_path = Path(directory) / f"{task}.png"

                    result = visualize_prediction(
                        self.samples[task],
                        classifier=classifier,
                        output_path=output_path,
                        show=False,
                    )

                    self.assertTrue(output_path.exists())
                    self.assertGreater(output_path.stat().st_size, 0)
                    self.assertEqual(
                        Path(result["output_path"]),
                        output_path,
                    )
                    self.assertIn("predicted_class", result)
                    self.assertIn("probabilities", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
