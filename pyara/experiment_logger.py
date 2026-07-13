"""Simple CSV logger for training and evaluation experiments."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class CSVExperimentLogger:
    """Append experiment metrics to a CSV file.

    Example:
        logger = CSVExperimentLogger("runs/train_metrics.csv")
        logger.log(epoch=1, split="train", loss=0.42, accuracy=0.91)
    """

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames: list[str] | None = None

    def log(self, **metrics: Any) -> None:
        row = {key: metrics[key] for key in metrics}
        write_header = not self.csv_path.exists()

        if self.fieldnames is None:
            self.fieldnames = list(row.keys())

        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
