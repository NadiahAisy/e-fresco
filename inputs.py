
"""Satu-satunya pemuat masukan Tahap 3."""

import json
from pathlib import Path

import numpy as np


def load_inputs(uci: str, cal: str):
    """Kembalikan (y_train, subject_train, calibration)."""
    root = Path(uci)
    y_train = np.loadtxt(
        root / "train" / "y_train.txt",
        dtype=int,
    ) - 1
    subject_train = np.loadtxt(
        root / "train" / "subject_train.txt",
        dtype=int,
    )
    calibration = json.loads(
        Path(cal).read_text(encoding="utf-8")
    )
    return y_train, subject_train, calibration
