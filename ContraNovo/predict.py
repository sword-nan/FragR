import os
import time
import csv
import uuid
import tempfile
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ContraNovo.config import Config
from ContraNovo.denovo.db_dataloader import DeNovoDataModule
from ContraNovo.denovo.model import Spec2Pep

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
        charge: int,
        precursor_mz: float,
        gt: str,
        pred: str,
        peptide_score: float,
        aa_scores: np.ndarray,
    ) -> None:
        """Add a PSM to the CSV."""
        row = {
                "charge": charge,
                "precursor_mz": precursor_mz,
                "gt": gt,
                "pred": pred,
                "peptide_score": peptide_score,
                "aa_scores": "[]" if isinstance(aa_scores, str) else ",".join(list(map("{:.5f}".format, aa_scores))),
            }

        self.rows.append(row)

    def save(self) -> None:
        """Export the results to the CSV file."""
        Path(self.filename).parent.mkdir(parents=True, exist_ok=True)
        with open(self.filename, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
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

logger = logging.getLogger("contranovo")

def _predict(
    config: Config,
    peak_filenames: list[str],
    model_filename: str,
    output_csv: str = None,
    history_csv: str = None,
):
    model = Spec2Pep.load_from_checkpoint(
        model_filename,
        dim_model=config["dim_model"],
        n_head=config["n_head"],
        dim_feedforward=config["dim_feedforward"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        dim_intensity=config["dim_intensity"],
        custom_encoder=config["custom_encoder"],
        max_length=config["max_length"],
        min_length=config["min_length"],
        temperature=config._params.get("temperature", 1.0),
        residues=config["residues"],
        max_charge=config["max_charge"],
        precursor_mass_tol=config["precursor_mass_tol"],
        isotope_error_range=config["isotope_error_range"],
        n_beams=config["n_beams"],
        n_log=config["n_log"],
        map_location="cpu"
    )
    model.eval()
    model = model.cuda()
    device = model.device

    peak_is_not_index = any(
        [os.path.splitext(fn)[1] in (".mgf", ".mzxml", ".mzml") for fn in peak_filenames])
    
    tmp_dir = tempfile.TemporaryDirectory()
    if peak_is_not_index:
        index_path = [os.path.join(tmp_dir.name, f"eval_{uuid.uuid4().hex}")]
    else:
        index_path = peak_filenames
        peak_filenames = None
    
    print("is peak not index?, ", peak_is_not_index)
    
    valid_charge = np.arange(1, config["max_charge"] + 1)
    dataloader_params = dict(
        batch_size=config["predict_batch_size"],
        n_peaks=config["n_peaks"],
        min_mz=config["min_mz"],
        max_mz=config["max_mz"],
        min_intensity=config["min_intensity"],
        remove_precursor_tol=config["remove_precursor_tol"],
        n_workers=config["n_workers"],
        train_filenames = None,
        val_filenames = None,
        test_filenames = peak_filenames,
        train_index_path = None, #always a list, either a list containing one index path file or a list containing multiple db files 
        val_index_path = None,
        test_index_path = index_path,
        annotated = True,
        valid_charge = valid_charge , 
        mode = "test"
    )
    dataModule = DeNovoDataModule(**dataloader_params)
    dataModule.prepare_data()
    dataModule.setup(stage="test")
    test_dataloader = dataModule.test_dataloader()

    N = len(test_dataloader)
    total_spectra = 0
    total_model_time = 0.0
    loop_start = time.time()

    dump_mode = history_csv is not None
    if dump_mode:
        model.collect_analysis = True
        history_path = Path(history_csv)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        # Stream batch-wise into a temporary file and atomically rename on
        # completion, so a crashed run never leaves a partial file that looks
        # finished.
        partial_path = Path(str(history_csv) + ".partial")
        for p in (history_path, partial_path):
            if p.exists():
                p.unlink()
    # The top-1 CSV is written independently of the history dump, streamed
    # batch-wise into a .partial file with an atomic rename on completion
    # (same crash-safety as the history dump).
    import csv as _csv
    top1_partial = None
    top1_fh = None
    top1_writer = None
    if output_csv:
        top1_path = Path(output_csv)
        top1_path.parent.mkdir(parents=True, exist_ok=True)
        top1_partial = Path(str(output_csv) + ".partial")
        if top1_partial.exists():
            top1_partial.unlink()
        top1_fh = open(top1_partial, "w", newline="")
        top1_writer = _csv.DictWriter(
            top1_fh,
            fieldnames=["charge", "precursor_mz", "gt", "pred",
                        "peptide_score", "aa_scores"],
        )
        top1_writer.writeheader()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader)):
            start = time.time()
            spectra = batch[0].to(device)
            precursors = batch[1].to(device)
            spectrum_ids = batch[2]
            peptides_true = batch[3]
            t0 = time.time()
            results = model(spectra, precursors)
            total_spectra += spectra.shape[0]

            if dump_mode:
                records = model.drain_analysis_records()
                if records:
                    for rec in records:
                        i = rec.pop("batch_i")
                        rec["spectrum_id"] = str(spectrum_ids[i])
                        if rec["record"] == "spectrum":
                            gt = peptides_true[i]
                            rec["gt"] = gt if isinstance(gt, str) else ""
                    df = pd.DataFrame(records)
                    # Spectrum rows lack cand/beam_slot/step; the
                    # resulting NaN would upcast them to float64 and
                    # write "410.0" — keep them nullable int instead.
                    for col in ("cand", "beam_slot", "step"):
                        if col in df.columns:
                            df[col] = df[col].astype("Int64")
                    df.to_csv(
                        partial_path,
                        mode="a",
                        header=not partial_path.exists(),
                        index=False,
                    )
            if top1_writer is not None:
                rows = []
                for i, (result, peptide_true) in enumerate(
                    zip(results, peptides_true)
                ):
                    gt = peptide_true if isinstance(peptide_true, str) else ""
                    if len(result) == 0:
                        rows.append({
                            "charge": int(precursors[i, 1].item()),
                            "precursor_mz": precursors[i, 2].item(),
                            "gt": gt, "pred": "", "peptide_score": None,
                            "aa_scores": ""})
                        continue
                    peptide_score, aa_scores, pred_peptide = result[0]
                    rows.append({
                        "charge": int(precursors[i, 1].item()),
                        "precursor_mz": precursors[i, 2].item(),
                        "gt": gt, "pred": pred_peptide,
                        "peptide_score": peptide_score,
                        "aa_scores": "" if isinstance(aa_scores, str)
                        else ",".join(map("{:.5f}".format, aa_scores))})
                top1_writer.writerows(rows)
            
            total_model_time += time.time() - t0
            end = time.time()
            logger.debug(f"[{batch_idx + 1}/{N}] batch: {end - start:.2f} s")
    
    loop_elapsed = time.time() - loop_start
    logger.info(
        "Evaluation timing: total_spectra=%d, loop_time=%.2fs, "
        "model_time=%.2fs, loop_throughput=%.2f spectra/s, "
        "model_throughput=%.2f spectra/s",
        total_spectra,
        loop_elapsed,
        total_model_time,
        total_spectra / loop_elapsed if loop_elapsed > 0 else 0,
        total_spectra / total_model_time if total_model_time > 0 else 0,
    )
    if top1_writer is not None:
        top1_fh.close()
        os.replace(top1_partial, output_csv)
        logger.info("Top-1 results written to %s", output_csv)
    if dump_mode:
        model.collect_analysis = False
        if partial_path.exists():
            os.replace(partial_path, history_path)
        else:
            logger.warning(
                "No analysis records collected; history CSV %s not written",
                history_csv,
            )