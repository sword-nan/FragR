"""Mass spectrometry file type input/output operations."""
import csv
from pathlib import Path

import numpy as np


class CsvWriter:
    """
    Export evaluation results to a CSV file.

    Parameters
    ----------
    filename : str
        The name of the CSV file.
    """

    def __init__(self, filename: str):
        self.filename = filename
        self.rows = []

    def add(
        self,
        spectrum_id,
        charge: int,
        precursor_mz: float,
        gt: str,
        pred: str,
        peptide_score: float,
        aa_scores: np.ndarray,
    ) -> None:
        """Add a PSM to the CSV."""
        if isinstance(spectrum_id, (tuple, list)):
            spectrum_id = f"{spectrum_id[0]}:{spectrum_id[1]}"
        self.rows.append(
            {
                "spectrum_id": spectrum_id,
                "charge": charge,
                "precursor_mz": precursor_mz,
                "gt": gt,
                "pred": pred,
                "peptide_score": peptide_score,
                "aa_scores": ",".join(list(map("{:.5f}".format, aa_scores))),
            }
        )

    def save(self) -> None:
        """Export the results to the CSV file."""
        Path(self.filename).parent.mkdir(parents=True, exist_ok=True)
        with open(self.filename, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "spectrum_id",
                    "charge",
                    "precursor_mz",
                    "gt",
                    "pred",
                    "peptide_score",
                    "aa_scores",
                ],
            )
            writer.writeheader()
            writer.writerows(self.rows)
