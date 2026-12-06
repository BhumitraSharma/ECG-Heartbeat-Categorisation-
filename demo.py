"""Presentation-ready visual prediction report for Beat by Beat.

``visualize_prediction`` runs a real heartbeat through the saved classifier and
renders the actual input waveform, the actual class-probability distribution and
the measured inference time.  It reuses :mod:`predict` for all model loading,
validation and feature extraction; no research code is duplicated here.

This is an academic research prototype, not a clinical diagnostic tool.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from features import SAMPLING_RATE, calculate_effective_length
from predict import ECGClassifier, load_heartbeat_file

# Restrained presentation palette.
INK = "#14213D"
MUTED = "#5C677D"
LIGHT_TEXT = "#D9E2EC"
PAGE_BG = "#F7F9FB"
PANEL_BG = "#FFFFFF"
PANEL_BORDER = "#DCE3EA"
GRID_MAJOR = "#EBCFD3"
GRID_MINOR = "#F6E9EB"
WAVEFORM = "#1D3557"
ACCENT = "#2A7F7A"
HIGHLIGHT = "#C8553D"
BAR_OTHER = "#C9D6DF"

TASK_DESCRIPTIONS = {
    "MIT-BIH": "Five-class heartbeat classification",
    "PTB": "Binary heartbeat classification",
}

DATASET_NOTES = {
    "MIT-BIH": (
        "MIT-BIH classes follow the dataset-specific five-class mapping."
    ),
    "PTB": (
        "PTB 'Abnormal' is dataset-specific and is not a general detector "
        "of all cardiac abnormalities."
    ),
}


def _prediction_context(classifier: ECGClassifier):
    if isinstance(classifier, ECGClassifier):
        return classifier

    if isinstance(classifier, str):
        return ECGClassifier(classifier)

    raise TypeError(
        "classifier must be an ECGClassifier instance or a supported task name."
    )


def _draw_header(fig, dataset: str, classifier_name: str) -> None:
    header = fig.add_axes([0.0, 0.905, 1.0, 0.095])
    header.set_facecolor(INK)
    header.set_xticks([])
    header.set_yticks([])
    for spine in header.spines.values():
        spine.set_visible(False)

    header.text(
        0.045, 0.63, "Beat by Beat",
        color="white", fontsize=30, fontweight="bold",
        va="center", ha="left", transform=header.transAxes,
    )
    header.text(
        0.046, 0.24, "ECG Heartbeat Classification",
        color=LIGHT_TEXT, fontsize=12.5,
        va="center", ha="left", transform=header.transAxes,
    )
    header.text(
        0.955, 0.66, f"{dataset}  |  {TASK_DESCRIPTIONS[dataset]}",
        color="white", fontsize=13.5, fontweight="bold",
        va="center", ha="right", transform=header.transAxes,
    )
    header.text(
        0.955, 0.27, f"Selected classifier: {classifier_name}",
        color=LIGHT_TEXT, fontsize=10.5,
        va="center", ha="right", transform=header.transAxes,
    )
    header.axhline(0.0, color=ACCENT, linewidth=2.5)


def _draw_waveform(fig, signal: np.ndarray, effective_length: int):
    axis = fig.add_axes([0.065, 0.400, 0.540, 0.420])
    axis.set_facecolor(PANEL_BG)

    duration = effective_length / SAMPLING_RATE
    time = np.arange(effective_length) / SAMPLING_RATE
    waveform = signal[:effective_length]

    axis.fill_between(
        time, waveform, color=WAVEFORM, alpha=0.07, zorder=2,
    )
    axis.plot(
        time, waveform, color=WAVEFORM, linewidth=1.9,
        solid_capstyle="round", zorder=3,
    )

    axis.set_axisbelow(True)
    axis.grid(True, which="major", color=GRID_MAJOR, linewidth=0.85)
    axis.minorticks_on()
    axis.grid(True, which="minor", color=GRID_MINOR, linewidth=0.45)

    axis.set_xlim(0.0, max(duration, 0.01))
    axis.set_ylim(-0.03, 1.03)
    axis.set_xlabel("Time (seconds)", fontsize=10, color=MUTED)
    axis.set_ylabel("Normalized amplitude", fontsize=10, color=MUTED)

    axis.text(
        0.0, 1.060, "Input ECG waveform",
        transform=axis.transAxes, fontsize=14, fontweight="bold",
        color=INK, ha="left", va="bottom",
    )
    axis.text(
        0.0, 1.012,
        (
            f"Unpadded segment: {effective_length} of 187 samples  |  "
            f"{SAMPLING_RATE} Hz  |  no smoothing or resampling for display"
        ),
        transform=axis.transAxes, fontsize=8.7, color=MUTED,
        ha="left", va="bottom",
    )

    axis.tick_params(axis="both", labelsize=9, colors=MUTED, length=3)
    for spine in axis.spines.values():
        spine.set_color(PANEL_BORDER)
        spine.set_linewidth(1.0)

    return axis


def _draw_probabilities(fig, result: dict):
    probabilities = result["probabilities"]
    class_names = list(probabilities)
    values = np.asarray(
        [probabilities[name] for name in class_names],
        dtype=np.float64,
    )

    axis = fig.add_axes([0.685, 0.400, 0.270, 0.310])
    axis.set_facecolor(PANEL_BG)

    positions = np.arange(len(class_names))
    colors = [
        HIGHLIGHT if name == result["predicted_class"] else BAR_OTHER
        for name in class_names
    ]

    axis.barh(
        positions, values, height=0.58, color=colors,
        edgecolor="none", zorder=3,
    )

    for position, value, name in zip(positions, values, class_names):
        is_predicted = name == result["predicted_class"]
        axis.text(
            min(value + 0.022, 1.10), position,
            f"{value:.1%}",
            va="center", ha="left",
            fontsize=9.2,
            fontweight="bold" if is_predicted else "normal",
            color=HIGHLIGHT if is_predicted else MUTED,
            zorder=4,
        )

    axis.set_yticks(positions)
    axis.set_yticklabels(class_names, fontsize=9.8, color=INK)
    axis.invert_yaxis()

    axis.set_xlim(0.0, 1.15)
    axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    axis.set_xlabel("Model probability", fontsize=9.5, color=MUTED)
    axis.tick_params(axis="both", labelsize=9, colors=MUTED, length=3)

    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID_MAJOR, linewidth=0.75)
    axis.grid(axis="y", visible=False)

    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(PANEL_BORDER)

    axis.text(
        0.0, 1.040, "Class probability distribution",
        transform=axis.transAxes, fontsize=11, fontweight="bold",
        color=INK, ha="left", va="bottom",
    )

    fig.text(
        0.685, 0.855, "PREDICTED HEARTBEAT CLASS",
        fontsize=8.4, color=MUTED, fontweight="bold",
        ha="left", va="bottom",
    )
    fig.text(
        0.685, 0.812, result["predicted_class"],
        fontsize=22, color=HIGHLIGHT, fontweight="bold",
        ha="left", va="bottom",
    )
    fig.text(
        0.685, 0.785,
        f"{result['model_score']:.1%} highest model probability",
        fontsize=10.2, color=INK,
        ha="left", va="bottom",
    )

    return axis


def _draw_technical_summary(fig, result: dict) -> None:
    axis = fig.add_axes([0.065, 0.155, 0.870, 0.135])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    cards = [
        ("INPUT SAMPLES", f"{result['input_samples']}"),
        ("ENGINEERED FEATURES", f"{result['engineered_features']}"),
        ("COMBINED MODEL INPUT", f"{result['total_features']}"),
        ("SAMPLING RATE", f"{result['sampling_rate_hz']} Hz"),
        ("INFERENCE TIME", f"{result['inference_time_ms']:.2f} ms"),
    ]

    card_width = 0.184
    gap = 0.015
    left = 0.005

    for index, (label, value) in enumerate(cards):
        x_position = left + index * (card_width + gap)
        card = FancyBboxPatch(
            (x_position, 0.10), card_width, 0.78,
            boxstyle="round,pad=0.012,rounding_size=0.03",
            transform=axis.transAxes,
            facecolor=PANEL_BG,
            edgecolor=PANEL_BORDER,
            linewidth=1.0,
            clip_on=False,
        )
        axis.add_patch(card)
        axis.text(
            x_position + card_width / 2, 0.62, label,
            transform=axis.transAxes,
            fontsize=7.6, color=MUTED, fontweight="bold",
            ha="center", va="center",
        )
        axis.text(
            x_position + card_width / 2, 0.33, value,
            transform=axis.transAxes,
            fontsize=14.5 if label != "INFERENCE TIME" else 12.8,
            color=INK, fontweight="bold",
            ha="center", va="center",
        )

    fig.text(
        0.065, 0.307, "TECHNICAL SUMMARY",
        fontsize=8.4, color=MUTED, fontweight="bold",
        ha="left", va="bottom",
    )


def _draw_footer(fig, dataset: str) -> None:
    fig.text(
        0.065, 0.108,
        "Academic research prototype. Not intended for clinical diagnosis.",
        fontsize=9.4, color=INK, fontweight="bold",
        ha="left", va="bottom",
    )
    fig.text(
        0.065, 0.082,
        "Model probabilities are not clinically calibrated confidence estimates.",
        fontsize=8.6, color=MUTED,
        ha="left", va="bottom",
    )
    fig.text(
        0.065, 0.057,
        (
            f"{DATASET_NOTES[dataset]} Input must already be a segmented, "
            "normalized, zero-padded 187-sample heartbeat."
        ),
        fontsize=8.2, color=MUTED,
        ha="left", va="bottom",
    )
    fig.text(
        0.935, 0.082, "Beat by Beat  |  AI 594",
        fontsize=8.4, color=MUTED,
        ha="right", va="bottom",
    )


def visualize_prediction(
    ecg_values: Any,
    classifier: ECGClassifier | str,
    output_path: str | Path = "outputs/ecg_prediction.png",
    show: bool = True,
) -> dict:
    """Classify one heartbeat and save a visual prediction report.

    Parameters
    ----------
    ecg_values : array-like
        One preprocessed heartbeat with exactly 187 normalized values.
    classifier : ECGClassifier or str
        A loaded classifier instance, or ``"MIT-BIH"`` / ``"PTB"``.
    output_path : str or pathlib.Path
        Destination PNG path.  Parent directories are created as needed.
    show : bool
        If ``True``, open the interactive Matplotlib window.  If ``False``,
        only save the PNG and close the figure.

    Returns
    -------
    dict
        The prediction dictionary returned by :meth:`ECGClassifier.predict`,
        extended with the saved ``output_path``.
    """

    active_classifier = _prediction_context(classifier)
    result = active_classifier.predict(ecg_values)

    signal = np.asarray(ecg_values, dtype=np.float32).reshape(-1)
    effective_length = int(
        calculate_effective_length(signal.reshape(1, -1))[0]
    )

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica", "Arial", "DejaVu Sans", "sans-serif"
        ],
        "axes.edgecolor": PANEL_BORDER,
        "axes.labelcolor": MUTED,
        "text.color": INK,
    })

    fig = plt.figure(figsize=(13.5, 9.0), facecolor=PAGE_BG)

    _draw_header(
        fig,
        result["dataset"],
        result["classifier"],
    )
    _draw_waveform(fig, signal, effective_length)
    _draw_probabilities(fig, result)
    _draw_technical_summary(fig, result)
    _draw_footer(fig, result["dataset"])

    fig.savefig(
        destination,
        dpi=240,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
    )

    if show:
        plt.show()
    else:
        plt.close(fig)

    visual_result = dict(result)
    visual_result["output_path"] = str(destination)

    return visual_result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Classify one preprocessed ECG heartbeat and save a visual "
            "prediction report."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Classification task: MIT-BIH or PTB.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to a JSON array or headerless CSV containing one "
            "187-value heartbeat."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Destination PNG path. Defaults to "
            "outputs/<task>_prediction.png."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the interactive Matplotlib window after saving.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        classifier = ECGClassifier(args.model)
        values = load_heartbeat_file(args.input)

        output_path = args.output
        if output_path is None:
            output_path = (
                f"outputs/{classifier.dataset.lower()}_prediction.png"
            )

        result = visualize_prediction(
            values,
            classifier=classifier,
            output_path=output_path,
            show=args.show,
        )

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
