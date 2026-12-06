"""End-to-end demonstration of the Beat by Beat inference application.

The script selects one reproducible held-out heartbeat from each dataset,
removes the label before inference, runs the saved classifier and writes a
visual prediction report.  It then prints the actual dataset label beside the
model prediction.  Samples are chosen by fixed index, never by whether the
model classified them correctly.

The examples come from the project's public research datasets.  They are not
independently collected clinical recordings, and the output is not a clinical
diagnosis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import ECGClassifier  # noqa: E402
from demo import visualize_prediction  # noqa: E402

SEED = 37
MITBIH_HELDOUT_INDEX = 0
PTB_HELDOUT_INDEX = 1


def load_mitbih_heldout() -> tuple[np.ndarray, int]:
    """Return a fixed row from the predefined MIT-BIH test partition.

    Only a handful of rows are read from the large CSV file.  Row 0 is chosen
    deterministically and is not selected using model correctness.
    """

    path = PROJECT_ROOT / "mitbih_test.csv"
    if not path.exists():
        raise FileNotFoundError(f"MIT-BIH test dataset not found: {path}")

    frame = pd.read_csv(
        path,
        header=None,
        nrows=MITBIH_HELDOUT_INDEX + 5,
        dtype=np.float32,
    )
    row = frame.iloc[MITBIH_HELDOUT_INDEX]

    signal = row.iloc[:187].to_numpy(dtype=np.float32)
    label = int(row.iloc[187])

    return signal, label


def load_ptb_heldout() -> tuple[np.ndarray, int]:
    """Return a fixed row from the notebook's PTB held-out split.

    The documented split is reproduced exactly: concatenate the normal and
    abnormal files, remove duplicate rows, then perform a stratified 80/20
    split with ``random_state=37``.  A fixed held-out index is used, independent
    of model correctness.  The full PTB files are small; no copy is written to
    disk.
    """

    normal_path = PROJECT_ROOT / "ptbdb_normal.csv"
    abnormal_path = PROJECT_ROOT / "ptbdb_abnormal.csv"

    for path in (normal_path, abnormal_path):
        if not path.exists():
            raise FileNotFoundError(f"PTB dataset not found: {path}")

    combined = pd.concat(
        [
            pd.read_csv(normal_path, header=None, dtype=np.float32),
            pd.read_csv(abnormal_path, header=None, dtype=np.float32),
        ],
        ignore_index=True,
    ).drop_duplicates().reset_index(drop=True)

    signals = combined.iloc[:, :187].to_numpy(dtype=np.float32)
    labels = combined.iloc[:, 187].to_numpy(dtype=np.int64)

    _, X_test, _, y_test = train_test_split(
        signals,
        labels,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    return (
        X_test[PTB_HELDOUT_INDEX].astype(np.float32),
        int(y_test[PTB_HELDOUT_INDEX]),
    )


def run_demo(
    task: str,
    signal: np.ndarray,
    actual_label: int,
    output_path: Path,
    show: bool,
) -> dict:
    classifier = ECGClassifier(task)

    # The label is deliberately kept outside the array passed to the model.
    result = visualize_prediction(
        signal,
        classifier=classifier,
        output_path=output_path,
        show=show,
    )

    actual_class = classifier.class_names[actual_label]

    print(f"\n{'=' * 72}")
    print(f"{task} demonstration")
    print(f"{'=' * 72}")
    print(f"Actual dataset label : {actual_class} (label {actual_label})")
    print(
        "Model prediction    : "
        f"{result['predicted_class']} (label {result['predicted_label']})"
    )
    print(f"Highest probability : {result['model_score']:.1%}")
    print(f"Report saved to     : {result['output_path']}")
    print("\nFull prediction dictionary:")
    print(json.dumps(result, indent=2))
    print(
        "\nNote: the sample was chosen by fixed index, not because the model "
        "classified it correctly."
    )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Beat by Beat inference application on reproducible "
            "held-out heartbeat examples."
        )
    )
    parser.add_argument(
        "--task",
        choices=["all", "MIT-BIH", "PTB"],
        default="all",
        help="Which demonstration to run (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs"),
        help="Directory for generated PNG reports.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open each Matplotlib window after saving.",
    )

    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.task in ("all", "MIT-BIH"):
        signal, label = load_mitbih_heldout()
        run_demo(
            "MIT-BIH",
            signal,
            label,
            output_dir / "example_mit-bih.png",
            args.show,
        )

    if args.task in ("all", "PTB"):
        signal, label = load_ptb_heldout()
        run_demo(
            "PTB",
            signal,
            label,
            output_dir / "example_ptb.png",
            args.show,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
