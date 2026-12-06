"""Unit tests for the standalone ECG feature extraction pipeline.

These tests compare the standalone implementation with the feature cache
produced by the research notebook.  The notebook is never executed and no
model is trained.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features import (  # noqa: E402
    COMBINED_FEATURE_COUNT,
    COMBINED_FEATURE_NAMES,
    ENGINEERED_FEATURE_COUNT,
    ENGINEERED_FEATURE_NAMES,
    N_FEATURES,
    build_combined_features,
    calculate_effective_length,
    extract_engineered_features,
)

CACHE_DIR = PROJECT_ROOT / "cache"
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

CACHED_SAMPLE_INDICES = {
    "MIT-BIH": [0, 1, 100, 1000, 5000],
    "PTB": [0, 1, 100, 1000, 5000],
}

RTOL = 1e-5
ATOL = 1e-6


class FeatureExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cached = {}

        for dataset, indices in CACHED_SAMPLE_INDICES.items():
            path = CACHE_DIR / f"{dataset.lower()}_features.npz"

            if not path.exists():
                cls.cached[dataset] = None
                continue

            with np.load(path, allow_pickle=False) as data:
                available = [
                    index for index in indices
                    if index < data["Raw"].shape[0]
                ]
                cls.cached[dataset] = {
                    "indices": available,
                    "raw": data["Raw"][available].astype(np.float32),
                    "engineered": data["Engineered"][available].astype(
                        np.float32
                    ),
                    "combined": data["Combined"][available].astype(np.float32),
                }

    # ------------------------------------------------------------------
    # Schema and shape
    # ------------------------------------------------------------------
    def test_engineered_feature_schema(self):
        self.assertEqual(len(ENGINEERED_FEATURE_NAMES), 72)
        self.assertEqual(
            len(ENGINEERED_FEATURE_NAMES),
            ENGINEERED_FEATURE_COUNT,
        )
        self.assertEqual(
            len(set(ENGINEERED_FEATURE_NAMES)),
            len(ENGINEERED_FEATURE_NAMES),
        )

        with METADATA_PATH.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        self.assertEqual(
            list(ENGINEERED_FEATURE_NAMES),
            metadata["engineered_features"],
        )
        self.assertEqual(
            list(COMBINED_FEATURE_NAMES),
            metadata["combined_features"],
        )

        expected_raw_names = [
            f"signal_{index:03d}" for index in range(N_FEATURES)
        ]
        self.assertEqual(
            list(COMBINED_FEATURE_NAMES[:N_FEATURES]),
            expected_raw_names,
        )
        self.assertEqual(
            list(COMBINED_FEATURE_NAMES[N_FEATURES:]),
            list(ENGINEERED_FEATURE_NAMES),
        )

    def test_input_shape_validation(self):
        invalid_inputs = [
            np.zeros(N_FEATURES, dtype=np.float32),
            np.zeros((2, N_FEATURES - 1), dtype=np.float32),
            np.zeros((2, N_FEATURES + 1), dtype=np.float32),
            np.zeros((2, 2, N_FEATURES), dtype=np.float32),
        ]

        for invalid in invalid_inputs:
            with self.subTest(shape=invalid.shape):
                with self.assertRaises(ValueError):
                    extract_engineered_features(invalid)

        non_finite = np.ones((2, N_FEATURES), dtype=np.float32)
        non_finite[0, 0] = np.nan
        with self.assertRaises(ValueError):
            extract_engineered_features(non_finite)

        empty_waveform = np.zeros((2, N_FEATURES), dtype=np.float32)
        with self.assertRaises(ValueError):
            extract_engineered_features(empty_waveform)

    def test_engineered_output_shape_and_dtype(self):
        sample = self._sample_raw("MIT-BIH", count=3)
        features = extract_engineered_features(sample)

        self.assertEqual(
            features.shape,
            (3, ENGINEERED_FEATURE_COUNT),
        )
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())

    def test_combined_output_shape_and_raw_preservation(self):
        sample = self._sample_raw("MIT-BIH", count=3)
        engineered = extract_engineered_features(sample)
        combined = build_combined_features(sample)

        self.assertEqual(
            combined.shape,
            (3, COMBINED_FEATURE_COUNT),
        )
        self.assertEqual(combined.dtype, np.float32)
        self.assertTrue(np.isfinite(combined).all())

        # The first 187 columns must be the untouched raw waveform.
        np.testing.assert_array_equal(combined[:, :N_FEATURES], sample)
        np.testing.assert_array_equal(
            combined[:, N_FEATURES:],
            engineered,
        )

    def test_deterministic_output(self):
        sample = self._sample_raw("PTB", count=4)

        first = extract_engineered_features(sample)
        second = extract_engineered_features(sample)

        np.testing.assert_array_equal(first, second)

    def test_effective_length_uses_last_nonzero_sample(self):
        signal = np.zeros((2, N_FEATURES), dtype=np.float32)
        signal[0, :37] = 0.5
        signal[1, :120] = 0.25

        lengths = calculate_effective_length(signal)
        np.testing.assert_array_equal(lengths, np.array([37, 120]))

    # ------------------------------------------------------------------
    # Numerical equivalence with the notebook feature cache
    # ------------------------------------------------------------------
    def test_matches_cached_engineered_features(self):
        checked = 0

        for dataset, cached in self.cached.items():
            if cached is None:
                self.skipTest(
                    f"Feature cache for {dataset} is missing; equivalence "
                    "test cannot run."
                )
                continue

            with self.subTest(dataset=dataset):
                actual = extract_engineered_features(cached["raw"])

                np.testing.assert_allclose(
                    actual,
                    cached["engineered"],
                    rtol=RTOL,
                    atol=ATOL,
                    err_msg=(
                        f"{dataset}: standalone engineered features differ "
                        "from the verified notebook cache."
                    ),
                )
                checked += 1

        self.assertGreater(checked, 0)

    def test_matches_cached_combined_features(self):
        checked = 0

        for dataset, cached in self.cached.items():
            if cached is None:
                continue

            with self.subTest(dataset=dataset):
                actual = build_combined_features(cached["raw"])

                np.testing.assert_allclose(
                    actual,
                    cached["combined"],
                    rtol=RTOL,
                    atol=ATOL,
                    err_msg=(
                        f"{dataset}: combined representation differs from "
                        "the verified notebook cache."
                    ),
                )
                checked += 1

        if checked == 0:
            self.skipTest("No feature caches are available.")

    # ------------------------------------------------------------------
    @staticmethod
    def _sample_raw(dataset: str, count: int) -> np.ndarray:
        path = CACHE_DIR / f"{dataset.lower()}_features.npz"

        with np.load(path, allow_pickle=False) as data:
            return data["Raw"][:count].astype(np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
