"""Integration tests for the local Flask presentation layer.

The tests use Flask's test client and the existing example heartbeats.  No
model is trained, no notebook is executed and the existing inference tests are
left untouched.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as web_app_module  # noqa: E402
from app import create_app  # noqa: E402
from predict import ECGClassifier, load_heartbeat_file  # noqa: E402

MITBIH_EXAMPLE = PROJECT_ROOT / "examples" / "mitbih_heartbeat.json"
PTB_EXAMPLE = PROJECT_ROOT / "examples" / "ptb_heartbeat.csv"


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()

        cls.examples = {
            "MIT-BIH": load_heartbeat_file(MITBIH_EXAMPLE),
            "PTB": load_heartbeat_file(PTB_EXAMPLE),
        }

        # Used only to compare the web response with the direct public API.
        cls.direct_classifiers = {
            task: ECGClassifier(task) for task in ("MIT-BIH", "PTB")
        }

    def post_prediction(self, values, model="both"):
        return self.client.post(
            "/api/predict",
            json={"ecg_values": values, "model": model},
        )

    # ------------------------------------------------------------------
    # Page and readiness
    # ------------------------------------------------------------------
    def test_main_page_returns_http_200(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Beat by Beat", response.data)
        self.assertIn(b"Analyze ECG", response.data)

    def test_health_endpoint_reports_actual_readiness(self):
        response = self.client.get("/api/health")
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(
            payload["models"],
            {"MIT-BIH": "loaded", "PTB": "loaded"},
        )

    # ------------------------------------------------------------------
    # Valid inference and direct-API equivalence
    # ------------------------------------------------------------------
    def test_valid_ecg_produces_predictions_for_both_models(self):
        response = self.post_prediction(self.examples["MIT-BIH"])
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "success")
        self.assertEqual(set(payload["results"]), {"MIT-BIH", "PTB"})
        self.assertEqual(payload["input"]["sample_count"], 187)
        self.assertEqual(payload["input"]["sampling_rate_hz"], 125)
        self.assertTrue(
            math.isfinite(payload["total_processing_time_ms"])
        )
        self.assertGreaterEqual(payload["total_processing_time_ms"], 0.0)

    def test_web_predictions_match_direct_classifier_calls(self):
        for task, values in self.examples.items():
            with self.subTest(dataset=task):
                response = self.post_prediction(values, model=task)
                self.assertEqual(response.status_code, 200)

                api_result = response.get_json()["results"][task]
                direct_result = self.direct_classifiers[task].predict(values)

                self.assertEqual(
                    api_result["predicted_label"],
                    direct_result["predicted_label"],
                )
                self.assertEqual(
                    api_result["predicted_class"],
                    direct_result["predicted_class"],
                )
                self.assertAlmostEqual(
                    api_result["model_score"],
                    direct_result["model_score"],
                    places=12,
                )
                self.assertEqual(
                    set(api_result["probabilities"]),
                    set(direct_result["probabilities"]),
                )

                for class_name, probability in direct_result[
                    "probabilities"
                ].items():
                    self.assertAlmostEqual(
                        api_result["probabilities"][class_name],
                        probability,
                        places=12,
                    )

    def test_mitbih_only_selection(self):
        response = self.post_prediction(
            self.examples["MIT-BIH"], model="MIT-BIH"
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(payload["results"]), {"MIT-BIH"})

    def test_ptb_only_selection(self):
        response = self.post_prediction(
            self.examples["PTB"], model="PTB"
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(payload["results"]), {"PTB"})

    def test_one_model_failure_preserves_the_other_result(self):
        self.client.get("/api/health")
        original = web_app_module._CLASSIFIERS["PTB"]

        class BrokenClassifier:
            def predict(self, values):
                raise RuntimeError("simulated failure")

        try:
            web_app_module._CLASSIFIERS["PTB"] = BrokenClassifier()
            response = self.post_prediction(
                self.examples["MIT-BIH"], model="both"
            )
        finally:
            web_app_module._CLASSIFIERS["PTB"] = original

        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "partial")
        self.assertIn("predicted_class", payload["results"]["MIT-BIH"])
        self.assertEqual(payload["results"]["PTB"]["status"], "error")
        self.assertNotIn("Traceback", payload["results"]["PTB"]["error"])

    def test_probability_distributions_are_finite_and_normalised(self):
        response = self.post_prediction(self.examples["PTB"])
        results = response.get_json()["results"]

        for task, result in results.items():
            with self.subTest(dataset=task):
                probabilities = result["probabilities"]

                self.assertTrue(
                    all(math.isfinite(value) for value in probabilities.values())
                )
                self.assertAlmostEqual(
                    sum(probabilities.values()), 1.0, delta=1e-6
                )
                self.assertEqual(
                    result["predicted_class"],
                    max(probabilities, key=probabilities.get),
                )
                self.assertAlmostEqual(
                    result["model_score"],
                    probabilities[result["predicted_class"]],
                    places=12,
                )

    # ------------------------------------------------------------------
    # Invalid requests
    # ------------------------------------------------------------------
    def test_incorrect_input_length_is_rejected(self):
        response = self.post_prediction([0.1] * 186)

        self.assertEqual(response.status_code, 400)
        self.assertIn("187", response.get_json()["error"])

    def test_missing_array_is_rejected(self):
        response = self.client.post("/api/predict", json={"model": "PTB"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("ecg_values", response.get_json()["error"])

    def test_multidimensional_array_is_rejected(self):
        response = self.post_prediction([[0.1] * 187], model="PTB")

        self.assertEqual(response.status_code, 400)

    def test_oversized_request_body_is_rejected(self):
        payload = json.dumps(
            {
                "ecg_values": [0.5] * 187,
                "model": "PTB",
                "padding": "x" * (70 * 1024),
            }
        )

        response = self.client.post(
            "/api/predict",
            data=payload,
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 413)

    def test_invalid_json_is_rejected(self):
        response = self.client.post(
            "/api/predict",
            data="{not valid json",
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_non_numeric_values_are_rejected(self):
        values = list(self.examples["MIT-BIH"])
        values[0] = "0.5"

        response = self.post_prediction(values)

        self.assertEqual(response.status_code, 400)

    def test_boolean_values_are_rejected(self):
        response = self.post_prediction([True] * 187, model="PTB")

        self.assertEqual(response.status_code, 400)

    def test_out_of_range_values_are_rejected(self):
        values = np.linspace(0.0, 2.0, 187, dtype=np.float32).tolist()

        response = self.post_prediction(values)

        self.assertEqual(response.status_code, 400)

    def test_constant_waveforms_are_rejected(self):
        response = self.post_prediction([0.5] * 187, model="PTB")

        self.assertEqual(response.status_code, 400)

    def test_unsupported_model_selection_is_rejected(self):
        response = self.post_prediction(
            self.examples["MIT-BIH"], model="PTB-XL"
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("model", response.get_json()["error"])

    def test_wrong_content_type_is_rejected(self):
        response = self.client.post(
            "/api/predict",
            data=json.dumps({"ecg_values": self.examples["PTB"]}),
            content_type="text/plain",
        )

        self.assertEqual(response.status_code, 415)

    def test_non_finite_values_are_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                payload = json.dumps(
                    {"ecg_values": [value] * 187, "model": "PTB"}
                )

                response = self.client.post(
                    "/api/predict",
                    data=payload,
                    content_type="application/json",
                )

                self.assertEqual(response.status_code, 400)

    # ------------------------------------------------------------------
    # Examples
    # ------------------------------------------------------------------
    def test_unknown_api_routes_return_json_errors(self):
        for path in ("/api/unknown", "/api/examples/unknown"):
            with self.subTest(path=path):
                response = self.client.get(path)
                payload = response.get_json()

                self.assertEqual(response.status_code, 404)
                self.assertEqual(payload["status"], "error")
                self.assertNotIn("Traceback", payload["error"])

    def test_example_endpoints_return_valid_187_value_arrays(self):
        expected = {
            "mitbih": ("MIT-BIH", MITBIH_EXAMPLE),
            "ptb": ("PTB", PTB_EXAMPLE),
        }

        for endpoint, (task, path) in expected.items():
            with self.subTest(endpoint=endpoint):
                response = self.client.get(f"/api/examples/{endpoint}")
                payload = response.get_json()

                self.assertEqual(response.status_code, 200)
                self.assertEqual(payload["task"], task)
                self.assertEqual(payload["sample_count"], 187)
                self.assertEqual(len(payload["ecg_values"]), 187)
                self.assertTrue(
                    all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        for value in payload["ecg_values"]
                    )
                )
                self.assertTrue(
                    all(0.0 <= value <= 1.0 for value in payload["ecg_values"])
                )
                self.assertEqual(
                    payload["ecg_values"],
                    load_heartbeat_file(path),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
