#!/usr/bin/env python3
"""Stage-1 inference for InstaNovo v1.3.0: decode at a temperature and write the candidate pool.

Runs ``instanovo==1.3.0`` from PyPI, with the decoding temperature applied to the model as
``temperature.apply_temperature`` describes, and writes two files next to each other:

- ``<prefix>.csv``, InstaNovo's own prediction table, and
- ``<prefix>.history.csv``, the candidate pool in the long format ``postprocess_history.py`` reads.

What the pool holds differs from the InstaNovo-1.2.0 directory. That one patches beam search to record every
history slot it could have stopped at. Released 1.3.0 exposes the beams it finished with, so this file holds
``--n-beams`` candidates per spectrum rather than every slot. The columns are the same, and the selection rules
in ``postprocess_history.py`` and the rescoring in ``predict_async.py`` read it unchanged.

Usage:
    python dump_history.py spectra.mgf outputs/run --n-beams 5 --temperature 1.8
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import click
import pandas as pd
from instanovo.constants import H2O_MASS, PROTON_MASS_AMU
from instanovo.inference.interfaces import Decoder
from instanovo.transformer.model import InstaNovo
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.cli_utils import compose_inference_config

from temperature import apply_temperature

# The mass a single 13C adds, used to allow the precursor to have been picked at an isotope peak.
ISOTOPE_MASS = 1.00335


class TemperaturePredictor(TransformerPredictor):
    """``TransformerPredictor`` that scales every model's logits before decoding with it."""

    def __init__(self, config: Any, temperature: float = 1.0) -> None:
        # Set before the base class runs: its __init__ loads the model and builds the decoder.
        self.temperature = temperature
        super().__init__(config)

    def _build_decoder(self, model: InstaNovo) -> Decoder:
        apply_temperature(model, self.temperature)
        # Kept so the caller can read the residue masses off the same model it decoded with.
        self.decoded_model = model
        return super()._build_decoder(model)


def _tokens(value: Any) -> list[str]:
    """The residues of one prediction, from a column InstaNovo writes as ``L, A, H``."""
    if isinstance(value, list):
        return [str(token) for token in value]
    if not isinstance(value, str) or not value.strip():
        return []
    text = value.strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return []
        return [str(token) for token in parsed] if isinstance(parsed, list) else []
    return [token.strip() for token in text.split(",") if token.strip()]


def _scores(value: Any) -> list[float]:
    """The per-token log probabilities of one prediction."""
    return [float(score) for score in _tokens(value)]


def _peptide(tokens: list[str]) -> str:
    """The residues as one string, with an N-terminal modification kept separate, as FragR writes them."""
    if len(tokens) > 1 and not tokens[0][0].isalpha():
        return tokens[0] + "-" + "".join(tokens[1:])
    return "".join(tokens)


def _mass(tokens: list[str], model: InstaNovo) -> float | None:
    """The neutral mass of a peptide, or None if a residue has no mass."""
    residue_set = model.residue_set
    total = H2O_MASS
    for token in tokens:
        if token not in residue_set.residue_masses:
            return None
        total += float(residue_set.get_mass(token))
    return total


def _ppm_error(mass: float, precursor_mz: float, charge: int) -> float:
    """How far a peptide's mass is from the precursor's, in ppm, without allowing for isotopes."""
    neutral = (precursor_mz - PROTON_MASS_AMU) * charge
    return (mass - neutral) / max(neutral, 1e-8) * 1e6


def _fits_precursor(mass: float, precursor_mz: float, charge: int, tolerance_ppm: float, max_isotope: int) -> bool:
    """Whether the peptide matches the precursor, allowing it to have been picked at an isotope peak."""
    neutral = (precursor_mz - PROTON_MASS_AMU) * charge
    for isotope in range(max_isotope + 1):
        target = neutral - isotope * ISOTOPE_MASS
        if abs(mass - target) / max(target, 1e-8) * 1e6 <= tolerance_ppm:
            return True
    return False


def write_history(
    predictions: pd.DataFrame,
    model: InstaNovo,
    history_csv: Path,
    n_beams: int,
    tolerance_ppm: float,
    max_isotope: int,
) -> int:
    """Turn InstaNovo's prediction table into the long candidate-pool CSV, and return the rows written."""
    records: list[dict[str, Any]] = []
    for position, row in enumerate(predictions.to_dict("records")):
        spectrum_id = row.get("spectrum_id", row.get("scan_number", position))
        precursor_mz = float(row["precursor_mz"])
        charge = int(row["precursor_charge"])
        records.append(
            {
                "record": "spectrum",
                "spectrum_id": spectrum_id,
                "charge": float(charge),
                "precursor_mz": precursor_mz,
                "gt": row.get("targets", "") or "",
            }
        )
        for beam in range(n_beams):
            column = f"predictions_tokenised_beam_{beam}"
            if column not in row:
                continue
            tokens = _tokens(row[column])
            if not tokens:
                continue
            token_scores = _scores(row.get(f"predictions_token_log_probabilities_beam_{beam}", ""))
            mass = _mass(tokens, model)
            records.append(
                {
                    "record": "candidate",
                    "spectrum_id": spectrum_id,
                    "cand": beam,
                    "beam_slot": beam,
                    # The scored positions are the residues plus the end-of-sequence step, so step is their count.
                    "step": len(tokens),
                    "peptide": _peptide(tokens),
                    "has_stop": True,
                    "fits_precursor": (
                        False if mass is None else _fits_precursor(mass, precursor_mz, charge, tolerance_ppm, max_isotope)
                    ),
                    "score_raw": float(row[f"predictions_log_probability_beam_{beam}"]),
                    "ppm_error": float("nan") if mass is None else _ppm_error(mass, precursor_mz, charge),
                    "token_scores": ",".join(f"{score:.8g}" for score in token_scores),
                }
            )

    frame = pd.DataFrame(records)
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    partial = history_csv.with_name(history_csv.name + ".partial")
    frame.to_csv(partial, index=False)
    partial.replace(history_csv)
    return len(frame)


@click.command()
@click.argument("mgf", type=click.Path(exists=True, dir_okay=False))
@click.argument("prefix", type=click.Path(dir_okay=False))
@click.option("-m", "--model", default="instanovo-v1.3.0", show_default=True, help="model id from InstaNovo, or a path to a .ckpt file")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True)
@click.option("--knapsack/--no-knapsack", default=False, show_default=True, help="decode with knapsack beam search")
@click.option("--batch-size", type=int, default=64, show_default=True)
@click.option("--device", default="auto", show_default=True, help="auto, cuda or cpu")
@click.option("--annotated/--denovo", default=True, show_default=True, help="whether the MGF carries SEQ headers to score against")
def main(
    mgf: str,
    prefix: str,
    model: str,
    n_beams: int,
    temperature: float,
    knapsack: bool,
    batch_size: int,
    device: str,
    annotated: bool,
) -> None:
    """Decode MGF at a temperature and write PREFIX.csv and PREFIX.history.csv."""
    if n_beams < 2:
        raise click.ClickException("temperature only changes a prediction when beams compete, so use at least 2 beams.")
    prediction_csv = Path(f"{prefix}.csv")
    history_csv = Path(f"{prefix}.history.csv")
    prediction_csv.parent.mkdir(parents=True, exist_ok=True)

    config = compose_inference_config(
        config_name="v1.3.0",
        overrides=[
            f"data_path={mgf}",
            f"output_path={prediction_csv}",
            f"instanovo_model={model}",
            f"num_beams={n_beams}",
            f"use_knapsack={knapsack}",
            f"batch_size={batch_size}",
            f"device={device}",
            f"denovo={not annotated}",
            "save_all_predictions=True",
            "mlflow_enabled=False",
            "refine=False",
        ],
    )

    predictor = TemperaturePredictor(config, temperature=temperature)
    click.echo(f"[RUN] mgf={mgf} beams={n_beams} temperature={temperature} knapsack={knapsack}")
    predictor.predict()

    predictions = pd.read_csv(prediction_csv)
    rows = write_history(
        predictions,
        predictor.decoded_model,
        history_csv,
        n_beams,
        float(config["precursor_tolerance_ppm"]),
        max(config["isotope_error_range"]),
    )
    click.echo(f"[DONE] {prediction_csv} and {history_csv} ({rows} rows)")


if __name__ == "__main__":
    main()
