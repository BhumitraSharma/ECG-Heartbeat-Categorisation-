"""Standalone ECG feature extraction for the Beat by Beat project.

This module is a faithful extraction of the feature-engineering pipeline
implemented in ``ECG Hearbeat Categorization.ipynb``.  The mathematical
operations, constants, column ordering and float32 conversion behaviour are
preserved.  The notebook is *not* imported or executed.

Public API
----------
``extract_engineered_features(X)``
    Return the ordered 72 engineered features as a ``float32`` array of shape
    ``(n_samples, 72)``.

``build_combined_features(X)``
    Return the model input as a ``float32`` array of shape
    ``(n_samples, 259)``: the original 187 signal samples followed by the 72
    engineered features.

The expected feature names are read from ``models/metadata.json`` so that the
schema cannot drift silently from the saved research artifacts.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy.signal import find_peaks, peak_widths, welch
from scipy.stats import kurtosis, skew

# ---------------------------------------------------------------------------
# Constants (verbatim from the notebook)
# ---------------------------------------------------------------------------

N_FEATURES = 187
SAMPLING_RATE = 125

FREQUENCY_BANDS = {
    "0_5_hz": (0, 5),
    "5_15_hz": (5, 15),
    "15_25_hz": (15, 25),
    "25_40_hz": (25, 40),
    "40_62_5_hz": (40, SAMPLING_RATE / 2),
}

N_FFT = 256

WAVELET = "db4"
WAVELET_LEVEL = 3
RESAMPLED_LENGTH = 128

ENGINEERED_FEATURE_COUNT = 72
COMBINED_FEATURE_COUNT = N_FEATURES + ENGINEERED_FEATURE_COUNT

PROJECT_ROOT = Path(__file__).resolve().parent
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"


# ---------------------------------------------------------------------------
# Feature schema loaded from the saved metadata
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Required model metadata is missing: "
            f"{METADATA_PATH}. The engineered feature schema cannot be "
            "validated without it."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def get_engineered_feature_names() -> tuple[str, ...]:
    """Return the ordered engineered feature names from saved metadata."""

    metadata = _load_metadata()
    names = tuple(metadata["engineered_features"])

    if len(names) != ENGINEERED_FEATURE_COUNT:
        raise ValueError(
            "Saved metadata contains "
            f"{len(names)} engineered feature names; expected "
            f"{ENGINEERED_FEATURE_COUNT}."
        )

    if len(set(names)) != len(names):
        raise ValueError(
            "Saved metadata contains duplicate engineered feature names."
        )

    return names


@lru_cache(maxsize=1)
def get_combined_feature_names() -> tuple[str, ...]:
    """Return the ordered 259 combined feature names from saved metadata."""

    metadata = _load_metadata()
    names = tuple(metadata["combined_features"])
    expected_raw = tuple(f"signal_{index:03d}" for index in range(N_FEATURES))

    if len(names) != COMBINED_FEATURE_COUNT:
        raise ValueError(
            "Saved metadata contains "
            f"{len(names)} combined feature names; expected "
            f"{COMBINED_FEATURE_COUNT}."
        )

    if names[:N_FEATURES] != expected_raw:
        raise ValueError(
            "Saved combined feature metadata does not begin with the "
            "expected raw signal columns."
        )

    if names[N_FEATURES:] != get_engineered_feature_names():
        raise ValueError(
            "Saved combined feature metadata does not append the engineered "
            "features in the expected order."
        )

    return names


ENGINEERED_FEATURE_NAMES = get_engineered_feature_names()
COMBINED_FEATURE_NAMES = get_combined_feature_names()


# ---------------------------------------------------------------------------
# Signal length and statistics
# ---------------------------------------------------------------------------

def calculate_effective_length(X: np.ndarray) -> np.ndarray:
    """Estimate signal length using the last non-zero sample."""

    positions = np.arange(1, X.shape[1] + 1)

    return np.where(
        X != 0,
        positions,
        0
    ).max(axis=1)


def compute_signal_statistics(X: np.ndarray) -> pd.DataFrame:
    """Calculate statistics over estimated unpadded signals."""

    lengths = calculate_effective_length(X)
    records = []

    for signal, length in zip(X, lengths):

        beat = signal[:length].astype(np.float64)
        derivative = np.diff(beat) * SAMPLING_RATE

        records.append({
            "mean": np.mean(beat),
            "std": np.std(beat),
            "median": np.median(beat),
            "peak_to_peak": np.ptp(beat),
            "rms": np.sqrt(np.mean(beat ** 2)),
            "energy": np.sum(beat ** 2),
            "iqr": (
                np.percentile(beat, 75)
                - np.percentile(beat, 25)
            ),
            "skewness": skew(beat),
            "kurtosis": kurtosis(beat),
            "mean_abs_slope": np.mean(np.abs(derivative)),
            "max_abs_slope": np.max(np.abs(derivative))
        })

    return pd.DataFrame(records)


def compute_roughness_features(X: np.ndarray) -> pd.DataFrame:
    """Measure local variation in unpadded ECG signals."""

    lengths = calculate_effective_length(X)

    records = []

    for signal, length in zip(X, lengths):

        beat = signal[:length].astype(np.float64)

        first_diff = np.diff(beat)
        second_diff = np.diff(beat, n=2)

        records.append({
            "first_diff_rms": np.sqrt(
                np.mean(first_diff ** 2)
            ),
            "second_diff_rms": np.sqrt(
                np.mean(second_diff ** 2)
            ),
            "mean_abs_second_diff": np.mean(
                np.abs(second_diff)
            ),
            "max_abs_second_diff": np.max(
                np.abs(second_diff)
            )
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Frequency-domain features
# ---------------------------------------------------------------------------

def estimate_psd(beat: np.ndarray):
    """Estimate power spectral density using Welch's method."""

    return welch(
        beat,
        fs=SAMPLING_RATE,
        window="hann",
        nperseg=min(64, len(beat)),
        nfft=N_FFT,
        detrend="constant",
        scaling="density"
    )


def compute_frequency_features(
    X: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract spectral statistics from unpadded ECG signals."""

    lengths = calculate_effective_length(X)

    records = []
    normalized_psds = []

    for signal, length in zip(X, lengths):

        beat = signal[:length].astype(np.float64)
        frequencies, power = estimate_psd(beat)

        # Exclude DC power
        power[0] = 0
        total_power = power.sum()

        relative_power = (
            power / total_power
            if total_power > 0
            else np.zeros_like(power)
        )

        valid = relative_power > 0

        entropy = -np.sum(
            relative_power[valid]
            * np.log2(relative_power[valid])
        ) / np.log2(len(relative_power) - 1)

        record = {
            "dominant_frequency": (
                frequencies[np.argmax(relative_power)]
                if total_power > 0 else 0.0
            ),
            "spectral_centroid": np.sum(
                frequencies * relative_power
            ),
            "spectral_entropy": entropy
        }

        for band_name, (low, high) in FREQUENCY_BANDS.items():

            if high == SAMPLING_RATE / 2:
                mask = (
                    (frequencies >= low)
                    & (frequencies <= high)
                )
            else:
                mask = (
                    (frequencies >= low)
                    & (frequencies < high)
                )

            record[f"power_{band_name}"] = (
                relative_power[mask].sum()
            )

        records.append(record)
        normalized_psds.append(relative_power)

    return (
        pd.DataFrame(records),
        frequencies,
        np.asarray(normalized_psds)
    )


# ---------------------------------------------------------------------------
# Morphological and segment features
# ---------------------------------------------------------------------------

def extract_morphological_features(beat: np.ndarray) -> dict:
    """Describe local peaks, troughs and waveform shape."""

    peaks, properties = find_peaks(
        beat, prominence=0.05, distance=5
    )

    troughs, _ = find_peaks(
        -beat, prominence=0.05, distance=5
    )

    widths = peak_widths(beat, peaks)[0] if len(peaks) else []

    return {
        "initial_amplitude": beat[0],
        "initial_mean": beat[:5].mean(),
        "peak_position": np.argmax(beat) / (len(beat) - 1),
        "trough_position": np.argmin(beat) / (len(beat) - 1),
        "peak_count": len(peaks),
        "trough_count": len(troughs),
        "mean_peak_prominence": (
            properties["prominences"].mean() if len(peaks) else 0
        ),
        "max_peak_prominence": (
            properties["prominences"].max() if len(peaks) else 0
        ),
        "mean_peak_width": np.mean(widths) if len(widths) else 0,
        "max_peak_width": np.max(widths) if len(widths) else 0
    }


def extract_segment_features(beat: np.ndarray) -> dict:
    """Calculate local statistics across three signal regions."""

    features = {}
    segments = np.array_split(beat, 3)

    for name, segment in zip(["early", "middle", "late"], segments):

        features.update({
            f"{name}_mean": segment.mean(),
            f"{name}_std": segment.std(),
            f"{name}_rms": np.sqrt(np.mean(segment ** 2)),
            f"{name}_max": segment.max(),
            f"{name}_min": segment.min(),
            f"{name}_energy": np.mean(segment ** 2)
        })

    features["early_late_ratio"] = (
        features["early_mean"] / (features["late_mean"] + 1e-8)
    )

    return features


def extract_shape_features(X: np.ndarray) -> pd.DataFrame:
    """Extract morphological and segment features."""

    records = []

    for signal, length in zip(X, calculate_effective_length(X)):

        beat = signal[:length].astype(np.float64)

        records.append({
            **extract_morphological_features(beat),
            **extract_segment_features(beat)
        })

    return pd.DataFrame(records)


def refine_shape_features(features: pd.DataFrame) -> pd.DataFrame:
    """Remove redundant features and transform skewed ratios."""

    features = features.drop(
        columns=["early_energy", "middle_energy", "late_energy"]
    ).copy()

    features["early_late_ratio"] = np.log1p(
        features["early_late_ratio"]
    )

    return features


# ---------------------------------------------------------------------------
# Wavelet and Hjorth features
# ---------------------------------------------------------------------------

def resample_beat(
    beat: np.ndarray,
    target_length: int = RESAMPLED_LENGTH
) -> np.ndarray:
    """Interpolate a waveform to a fixed number of samples."""

    return np.interp(
        np.linspace(0, 1, target_length),
        np.linspace(0, 1, len(beat)),
        beat
    )


def extract_wavelet_features(beat: np.ndarray) -> dict:
    """Extract statistics from wavelet coefficient groups."""

    signal = resample_beat(beat)

    coefficients = pywt.wavedec(
        signal, WAVELET, level=WAVELET_LEVEL
    )

    energies = np.array([
        np.sum(c ** 2) for c in coefficients
    ])

    total_energy = energies.sum()
    features = {}

    for name, c, energy in zip(
        ["A3", "D3", "D2", "D1"],
        coefficients,
        energies
    ):
        p = c ** 2 / max(energy, 1e-12)
        p = p[p > 0]

        features.update({
            f"wavelet_{name}_mean_abs": np.abs(c).mean(),
            f"wavelet_{name}_std": c.std(),
            f"wavelet_{name}_relative_energy":
                energy / max(total_energy, 1e-12),
            f"wavelet_{name}_entropy": -np.sum(p * np.log2(p)),
            f"wavelet_{name}_max_abs": np.abs(c).max()
        })

    return features


def extract_hjorth_features(beat: np.ndarray) -> dict:
    """Calculate Hjorth mobility and complexity."""

    d1 = np.diff(beat)
    d2 = np.diff(d1)

    eps = 1e-12

    mobility = np.sqrt(
        np.var(d1) / (np.var(beat) + eps)
    )

    derivative_mobility = np.sqrt(
        np.var(d2) / (np.var(d1) + eps)
    )

    return {
        "hjorth_mobility": mobility,
        "hjorth_complexity":
            derivative_mobility / (mobility + eps)
    }


def extract_advanced_features(X: np.ndarray) -> pd.DataFrame:
    """Extract wavelet and Hjorth features from ECG signals."""

    records = []

    for signal, length in zip(X, calculate_effective_length(X)):

        beat = signal[:length].astype(np.float64)

        records.append({
            **extract_wavelet_features(beat),
            **extract_hjorth_features(beat)
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Public pipeline
# ---------------------------------------------------------------------------

def _schema_mismatch_message(actual: list[str], expected: tuple[str, ...]) -> str:
    missing = [name for name in expected if name not in actual]
    unexpected = [name for name in actual if name not in expected]

    first_difference = None
    for index, (left, right) in enumerate(zip(actual, expected)):
        if left != right:
            first_difference = (index, left, right)
            break

    details = []
    if first_difference is not None:
        index, left, right = first_difference
        details.append(
            f"first difference at position {index}: got {left!r}, "
            f"expected {right!r}"
        )
    if missing:
        details.append(f"missing: {missing}")
    if unexpected:
        details.append(f"unexpected: {unexpected}")

    return "Engineered feature schema mismatch; " + "; ".join(details)


def extract_engineered_dataframe(X) -> pd.DataFrame:
    """Return engineered features as a named ``float32`` DataFrame.

    This mirrors the notebook's internal representation and is useful for
    schema inspection.  The public inference API is
    :func:`extract_engineered_features`.
    """

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected input shape (n_samples, {N_FEATURES})."
        )

    if not np.isfinite(X).all():
        raise ValueError("Input contains non-finite values.")

    lengths = calculate_effective_length(X)

    if np.any(lengths == 0):
        raise ValueError("Empty ECG waveform detected.")

    statistics = compute_signal_statistics(X)

    length_features = pd.DataFrame({
        "effective_length": lengths
    })

    roughness = compute_roughness_features(X)

    frequency, _, _ = compute_frequency_features(X)

    shape = refine_shape_features(
        extract_shape_features(X)
    )

    advanced = extract_advanced_features(X)

    groups = [
        statistics, length_features, roughness,
        frequency, shape, advanced
    ]

    features = pd.concat(
        [group.reset_index(drop=True) for group in groups],
        axis=1
    ).astype(np.float32)

    expected_columns = ENGINEERED_FEATURE_NAMES

    if not features.columns.equals(pd.Index(expected_columns)):
        raise ValueError(
            _schema_mismatch_message(
                list(features.columns),
                expected_columns
            )
        )

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            "Feature extraction produced invalid values."
        )

    return features


def extract_engineered_features(X) -> np.ndarray:
    """Extract the 72 handcrafted features from ECG signals.

    Parameters
    ----------
    X : array-like
        Array of shape ``(n_samples, 187)`` containing preprocessed,
        normalized, zero-padded ECG heartbeats.

    Returns
    -------
    numpy.ndarray
        ``float32`` array of shape ``(n_samples, 72)`` in the exact column
        order recorded in ``models/metadata.json``.
    """

    return extract_engineered_dataframe(X).to_numpy(dtype=np.float32)


def build_combined_features(X) -> np.ndarray:
    """Build the 259-dimensional model input.

    The original 187 signal samples are preserved in the first 187 columns,
    followed by the 72 engineered features in their notebook order.
    """

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected input shape (n_samples, {N_FEATURES})."
        )

    if not np.isfinite(X).all():
        raise ValueError("Input contains non-finite values.")

    engineered = extract_engineered_features(X)

    combined = np.hstack([X, engineered]).astype(np.float32)

    if combined.shape[1] != COMBINED_FEATURE_COUNT:
        raise ValueError(
            "Combined feature matrix has "
            f"{combined.shape[1]} columns; expected "
            f"{COMBINED_FEATURE_COUNT}."
        )

    if not np.isfinite(combined).all():
        raise ValueError(
            "Combined feature matrix contains non-finite values."
        )

    return combined
