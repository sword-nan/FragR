#!/usr/bin/env python3
"""Stage-1 sync inference: dump the full beam-search candidate history."""
import logging
import os
import sys
from pathlib import Path

import click
from lightning.pytorch import seed_everything

from casanovo.config import Config
from casanovo.denovo import ModelRunner


def _setup_logging(output: str):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr),
                  logging.FileHandler(Path(output).with_suffix(".log"))],
        force=True)


@click.command()
@click.argument("mgf", type=click.Path(exists=True))
@click.argument("history_csv", type=click.Path())
@click.option("-m", "--model", default="casanovo_massivekb.ckpt",
              show_default=True, help="model checkpoint")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True,
              help="softmax temperature; affects dumped scores only")
@click.option("--predict-batch-size", type=int, default=8,
              show_default=True)
@click.option("--gpu", type=int, default=0, show_default=True)
@click.option("--n-workers", type=int, default=4, show_default=True)
@click.option("--min-peptide-len", type=int, default=5, show_default=True)
@click.option("--no-history", is_flag=True,
              help="write only the top-1 CSV")
@click.option("--output-csv", type=click.Path(), default=None,
              help="top-1 CSV path; defaults to <history stem>.csv")
def main(mgf, history_csv, model, n_beams, temperature,
         predict_batch_size, gpu, n_workers, min_peptide_len, no_history,
         output_csv):
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _setup_logging(history_csv)

    config = Config()
    config._params.update(
        n_beams=n_beams, top_match=1, temperature=temperature,
        predict_batch_size=predict_batch_size, accelerator="gpu",
        devices=1, n_workers=n_workers,
        min_peptide_len=min_peptide_len)
    seed_everything(seed=config["random_seed"], workers=True)

    logging.info("Casanovo history dump (stage 1)")
    logging.info("MGF: %s | beams: %d | temperature: %.2f",
                 mgf, n_beams, temperature)

    if output_csv is None:
        hp = Path(history_csv)
        name = hp.name
        name = (name[:-len(".history.csv")] + ".csv"
                if name.endswith(".history.csv") else hp.stem + ".csv")
        output_csv = str(hp.parent / name)

    with ModelRunner(config, model) as runner:
        runner.dump_history([mgf], history_csv,
                            write_history=not no_history,
                            top1_csv=output_csv)
    logging.info("DONE!")


if __name__ == "__main__":
    main()
