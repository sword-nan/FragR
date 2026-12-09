"""Stage-2 post-processing: apply the baseline top-1 selection rule to a
history dump.

Reads a full candidate-pool history CSV produced by ``dump_history.py``
(stage 1) and writes the final prediction CSV (columns: spectrum_id, charge,
precursor_mz, gt, pred, peptide_score, token_scores).

Score conventions (InstaNovo):
  score_raw     summed token log-probability including the final EOS step
                (negative; the classic InstaNovo log-prob sum).
  model score   geometric-mean token probability exp(score_raw / (step + 1)),
                where step is the history slot's completion step (so step + 1
                is the number of scored positions, matching the online
                selector's seq_lens).
  ppm_error     neutral peptide mass vs neutral precursor mass, no isotope
                minimisation (same convention as the online selector).

Selection rule:
  --rule baseline   argmax of fits_precursor * 1e6 + score_raw — the
                    lexicographic (mass-fit, log-prob) hard-veto rule used by
                    the online decoder. It is currently the only rule; the
                    fragment-evidence rescoring lives in predict_async.py.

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

from casanovo_evaluate import aa_match_batch, aa_match_metrics

logger = logging.getLogger("postprocess")


def load_history(path: Path):
    df = pd.read_csv(path)
    sp = df[df.record == "spectrum"].set_index("spectrum_id")
    cd = df[df.record == "candidate"].copy()
    return sp, cd


def select_picks(cd: pd.DataFrame) -> pd.DataFrame:
    """Return the picked candidate row per spectrum (indexed by spectrum_id).

    baseline: lexicographic (fits, sum-log-prob) hard veto, exactly as
    online."""
    cd = cd.copy()
    fits = cd["fits_precursor"].astype(bool)
    cd["_sel"] = fits.astype(float) * 1e6 + cd["score_raw"]
    idx = cd.groupby("spectrum_id")["_sel"].idxmax()
    return cd.loc[idx].set_index("spectrum_id")


def result_tag() -> str:
    """Folder tag of the selection rule."""
    return "baseline"


def run_one(
    history_csv: Path,
    output_csv: Path,
    gt_csv: Optional[Path] = None,
    compute_metrics: bool = True,
    model: Path = Path("instanovo-v1.1.0.ckpt"),
) -> int:
    """Apply the selection rule to one history file and write final CSV."""
    sp, cd = load_history(history_csv)
    picks = select_picks(cd)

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
    out["peptide_score"] = picks["score_raw"].reindex(sp.index)
    out["token_scores"] = picks["token_scores"].reindex(sp.index).fillna("")
    out.loc[~has_pick, "peptide_score"] = np.nan

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_csv.with_name(output_csv.name + ".partial")
    out.to_csv(tmp_path, index_label="spectrum_id")
    os.replace(tmp_path, output_csv)

    if compute_metrics and out["gt"].astype(str).str.len().gt(0).any():
        from instanovo.transformer.model import InstaNovo

        model_obj, _ = InstaNovo.load(str(model))
        residue_set = model_obj.residue_set
        aa_dict = {
            r: float(residue_set.get_mass(r))
            for r in residue_set.residue_masses.keys()
        }
        pred_tokens = [residue_set.tokenize(p) for p in out["pred"].tolist()]
        target_tokens = [residue_set.tokenize(t) for t in out["gt"].tolist()]
        matches, n_aa_true, n_aa_pred = aa_match_batch(
            target_tokens, pred_tokens, aa_dict, mode="best",
        )
        aa_prec, aa_rec, pep_rec = aa_match_metrics(
            matches, n_aa_true, n_aa_pred
        )
        metrics = {
            "rule": "baseline",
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
    history_path, out_path = task
    try:
        n = run_one(history_path, out_path, compute_metrics=False)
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
    parser.add_argument("--rule", choices=["baseline"], default="baseline",
                        help="selection rule (only 'baseline' is supported; "
                             "the fragment-evidence rescoring lives in "
                             "predict_async.py)")
    parser.add_argument("--gt-csv", type=Path, default=None,
                        help="Optional CSV with spectrum_id/gt columns, used "
                        "when the history dump lacks ground truth (older "
                        "dumps) — enables metric computation (single-file "
                        "mode only).")
    parser.add_argument("--model", type=Path,
                        default=Path("instanovo-v1.1.0.ckpt"),
                        help="Model checkpoint, used to build the residue set "
                        "for metric computation (single-file mode only).")
    parser.add_argument("--workers", type=int,
                        default=max(4, mp.cpu_count() // 2),
                        help="Parallel workers in batch mode.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.input.is_dir():
        # Single-file mode.
        n = run_one(
            args.input, args.output, gt_csv=args.gt_csv,
            compute_metrics=True, model=args.model,
        )
        logger.info("Wrote %d predictions to %s", n, args.output)
        return

    # Batch mode: freely discover history dumps under the input directory and
    # mirror the directory structure under <output>/baseline/.
    history_files: list[Path] = sorted(args.input.rglob("*.history.csv"))
    if not history_files:
        logger.error("No *.history.csv found under %s", args.input)
        return

    out_root = args.output / result_tag()
    tasks = []
    for hf in history_files:
        rel = hf.relative_to(args.input)
        out_path: Path = out_root / rel.parent / rel.name.replace(
            ".history.csv", ".csv"
        )
        if out_path.exists():
            logger.info("Skipping %s (output exists)", rel)
            continue

        tasks.append((hf, out_path))

    logger.info(
        "Batch post-processing: %d history files (%d to do) -> %s "
        "[rule=baseline, workers=%d]",
        len(history_files), len(tasks), out_root, args.workers,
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
