"""Stage-2 post-processing: apply the baseline top-1 selection rule to a
history dump.

Reads a full candidate-pool history CSV produced by ``dump_history.py``
(stage 1) and writes the final prediction CSV (columns: spectrum_id, charge,
precursor_mz, gt, pred, peptide_score, aa_scores).

Selection rule:
  --rule baseline   argmax of the penalized model score (score_raw minus the
                    binary -1 mass-fit penalty); the classic ContraNovo rule.
                    It is currently the only rule; the fragment-evidence
                    rescoring lives in predict_async.py.

Usage:
    # single file
    python postprocess_history.py run.history.csv out.csv --rule baseline
    # batch over a directory tree of dumps, mirroring its structure under
    # <out>/baseline/ (metrics are left to downstream tools)
    python postprocess_history.py analysis_outputs/dumps analysis_outputs/final \
        --rule baseline
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ContraNovo.config import Config
from ContraNovo.denovo.evaluate import aa_match_batch, aa_match_metrics

logger = logging.getLogger("postprocess")


PROTON_MASS_DA = 1.00727646688
ISOTOPE_GAP_DA = 1.00335


def load_history(path: Path):
    df = pd.read_csv(path)
    sp = df[df.record == "spectrum"].set_index("spectrum_id")
    cd = df[df.record == "candidate"].copy()
    return sp, cd


def select_picks(cd: pd.DataFrame, rule: str = "baseline"):
    """Return the picked candidate row per spectrum (indexed by spectrum_id).

    Only the baseline rule is supported: argmax of the penalized model score
    (score_raw - 1[nonfits]).
    """
    if rule != "baseline":
        raise ValueError(f"Unknown selection rule: {rule!r} "
                         "(only 'baseline' is supported)")
    cd = cd.copy()
    cd["score_pen"] = cd["score_raw"] - (~cd["fits_precursor"].astype(bool))
    cd["_sel"] = cd["score_pen"]
    idx = cd.groupby("spectrum_id")["_sel"].idxmax()
    return cd.loc[idx].set_index("spectrum_id")


def format_aa_scores(token_scores: str, peptide_score: float) -> str:
    """(token_prob + peptide_score)/2 per token, matching CsvWriter output."""
    if not isinstance(token_scores, str) or not token_scores:
        return ""
    vals = [(float(t) + peptide_score) / 2 for t in token_scores.split(",")]
    return ",".join(f"{v:.5f}" for v in vals)


AA_MOD_MAP = {
    "M(+15.99)": "M+15.995",
    "N(+.98)": "N+0.984",
    "C(+57.02)": "C+57.021",
    "Q(+.98)": "Q+0.984",
}


def normalize_gt(peptide: str) -> str:
    """Normalize gt modification notation, mirroring compute_metrics_dir.py."""
    for key, value in AA_MOD_MAP.items():
        peptide = peptide.replace(key, value)
    return peptide


def result_tag(rule: str) -> str:
    """Folder tag for the selection rule."""
    if rule != "baseline":
        raise ValueError(f"Unknown selection rule: {rule!r}")
    return "baseline"


def run_one(
    history_csv: Path,
    output_csv: Path,
    rule: str = "baseline",
    gt_csv: Optional[Path] = None,
    compute_metrics: bool = True,
    config: Path = Path("ContraNovo/config.yaml"),
) -> int:
    """Apply the selection rule to one history file and write final CSV."""
    sp, cd = load_history(history_csv)
    picks = select_picks(cd, rule)

    out = pd.DataFrame(index=sp.index)
    out["charge"] = sp["charge"]
    out["precursor_mz"] = sp["precursor_mz"]
    if "gt" in sp.columns:
        out["gt"] = sp["gt"].fillna("")
    elif gt_csv is not None:
        gt_ext = pd.read_csv(gt_csv).set_index("spectrum_id")["gt"]
        out["gt"] = gt_ext.reindex(sp.index).fillna("")
    else:
        out["gt"] = ""

    out["pred"] = picks["peptide"].reindex(sp.index).fillna("")
    has_pick = picks["peptide"].reindex(sp.index).notna()
    out["peptide_score"] = picks["score_pen"].reindex(sp.index)
    out["aa_scores"] = [
        format_aa_scores(ts, sc) if ok else ""
        for ts, sc, ok in zip(
            picks["token_scores"].reindex(sp.index),
            out["peptide_score"],
            has_pick,
        )
    ]
    out.loc[~has_pick, "peptide_score"] = np.nan

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_csv.with_name(output_csv.name + ".partial")
    out.to_csv(tmp_path, index_label="spectrum_id")
    os.replace(tmp_path, output_csv)

    if compute_metrics and out["gt"].astype(str).str.len().gt(0).any():
        residues = Config(str(config))["residues"]
        matches, n_aa_true, n_aa_pred = aa_match_batch(
            [normalize_gt(str(gt)) for gt in out["gt"]],
            out["pred"].tolist(), residues, mode="best",
        )
        aa_prec, aa_rec, pep_rec = aa_match_metrics(
            matches, n_aa_true, n_aa_pred
        )
        metrics = {
            "rule": rule,
            "n": len(out), "aa_precision": aa_prec,
            "aa_recall": aa_rec, "peptide_recall": pep_rec,
        }
        logger.info(
            "Metrics for %s: aa_precision=%.4f aa_recall=%.4f "
            "peptide_recall=%.4f",
            history_csv, aa_prec, aa_rec, pep_rec,
        )
        metrics_path = output_csv.with_suffix(".metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
    return len(out)


def _batch_worker(task):
    history_path, out_path, rule = task
    try:
        n = run_one(history_path, out_path, rule, compute_metrics=False)
        return (str(history_path), n, None)
    except Exception as exc:  # noqa: BLE001 - report and continue batch
        return (str(history_path), 0, str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path,
        help="A history CSV file, or a directory tree containing history "
        "dumps (*.history.csv) to process in batch.",
    )
    parser.add_argument(
        "output", type=Path,
        help="Output CSV (single-file mode) or output root directory "
        "(batch mode).",
    )
    parser.add_argument("--rule", choices=["baseline"], default="baseline")
    parser.add_argument("--gt-csv", type=Path, default=None,
                        help="Optional CSV with spectrum_id/gt columns, used "
                        "when the history dump lacks ground truth (older "
                        "dumps) — enables metric computation (single-file "
                        "mode only).")
    parser.add_argument("--config", type=Path,
                        default=Path("ContraNovo/config.yaml"))
    parser.add_argument("--workers", type=int,
                        default=max(4, mp.cpu_count() // 2),
                        help="Parallel workers in batch mode.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.input.is_dir():
        # Single-file mode.
        n = run_one(
            args.input, args.output, args.rule, gt_csv=args.gt_csv,
            compute_metrics=True, config=args.config,
        )
        logger.info("Wrote %d predictions to %s", n, args.output)
        return

    # Batch mode: freely discover history dumps under the input directory and
    # mirror the directory structure under <output>/baseline/.
    history_files: list[Path] = sorted(args.input.rglob("*.history.csv"))
    if not history_files:
        logger.error("No *.history.csv found under %s", args.input)
        return

    out_root = args.output / result_tag(args.rule)
    tasks = []
    for hf in history_files:
        rel = hf.relative_to(args.input)
        out_path: Path = out_root / rel.parent / rel.name.replace(
            ".history.csv", ".csv"
        )
        if out_path.exists():
            logger.info("Skipping %s (output exists)", rel)
            continue
        tasks.append((hf, out_path, args.rule))

    logger.info(
        "Batch post-processing: %d history files (%d to do) -> %s "
        "[rule=%s, workers=%d]",
        len(history_files), len(tasks), out_root, args.rule, args.workers,
    )
    failures = []
    with mp.Pool(args.workers) as pool:
        for path, n, err in pool.imap_unordered(_batch_worker, tasks):
            if err is not None:
                failures.append((path, err))
                logger.error("Failed %s: %s", path, err)
            else:
                logger.info("Done %s (%d spectra)", path, n)
    if failures:
        logger.error("%d files failed", len(failures))
        sys.exit(1)
    logger.info("Batch complete: %d files written under %s",
                len(tasks), out_root)


if __name__ == "__main__":
    main()
