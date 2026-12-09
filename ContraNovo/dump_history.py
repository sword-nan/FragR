#!/usr/bin/env python3
"""Stage-1 sync inference: dump the full beam-search candidate history.

The decoder emits softmax(preds / T), so temperature changes the beam
trajectory and the candidate pool itself; dumps are produced per
temperature. Top-1 selection is applied offline by postprocess_history.
"""
import logging
import os
import sys
from pathlib import Path

import click
from pytorch_lightning import seed_everything

from ContraNovo.config import Config
from predict import _predict

logger = logging.getLogger("contranovo")


def _setup_logging(output: str):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr),
                  logging.FileHandler(Path(output).with_suffix(".log"))],
        force=True)
    for name in ("depthcharge", "fsspec", "github", "h5py", "numba",
                 "pytorch_lightning", "torch", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


@click.command()
@click.argument("mgf", type=click.Path(exists=True))
@click.argument("history_csv", type=click.Path())
@click.option("-m", "--model",
              default=str(Path(__file__).resolve().parent / "ControNovo.ckpt"),
              show_default=True, help="model checkpoint")
@click.option("-c", "--config", type=click.Path(), default=None,
              help="YAML config; defaults to the package config")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True,
              help="affects the beam trajectory and the pool itself")
@click.option("--predict-batch-size", type=int, default=8,
              show_default=True)
@click.option("--gpu", type=int, default=0, show_default=True)
@click.option("--n-workers", type=int, default=4, show_default=True)
@click.option("--min-length", type=int, default=5, show_default=True)
@click.option("--no-history", is_flag=True,
              help="write only the top-1 CSV")
@click.option("--output-csv", type=click.Path(), default=None,
              help="top-1 CSV path; defaults to <history stem>.csv")
def main(mgf, history_csv, model, config, n_beams, temperature,
         predict_batch_size, gpu, n_workers, min_length, no_history,
         output_csv):
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _setup_logging(history_csv)

    if config is not None and Path(config).exists():
        config = Config(config)
    else:
        config = Config()
    config._params.update(
        n_beams=n_beams, top_match=1, temperature=temperature,
        predict_batch_size=predict_batch_size, accelerator="gpu",
        devices=1, n_workers=n_workers, min_length=min_length)
    seed_everything(seed=config["random_seed"], workers=True)

    logger.info("ContraNovo history dump (stage 1)")
    logger.info("MGF: %s | beams: %d | temperature: %.2f",
                mgf, n_beams, temperature)

    if output_csv is None:
        hp = Path(history_csv)
        name = hp.name
        name = (name[:-len(".history.csv")] + ".csv"
                if name.endswith(".history.csv") else hp.stem + ".csv")
        output_csv = str(hp.parent / name)
    _predict(config, [mgf], model,
             output_csv=output_csv,
             history_csv=None if no_history else history_csv)
    logger.info("DONE!")


if __name__ == "__main__":
    main()
