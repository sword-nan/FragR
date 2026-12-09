#!/usr/bin/env python3
"""Stage-1 sync inference: dump the full beam-search candidate history
via the InstaNovo predict CLI (`+history_csv=...`). The wide-table
prediction CSV written next to it is a by-product, not used downstream."""
import os
import subprocess
import sys
from pathlib import Path

import click

BASE = Path(__file__).resolve().parent
MODEL = "instanovo-v1.1.0.ckpt"
KNAPSACK_PATH = "/tmp/instanovo_knapsack"


@click.command()
@click.argument("mgf", type=click.Path(exists=True))
@click.argument("history_csv", type=click.Path())
@click.option("-m", "--model", default=str(BASE / MODEL),
              show_default=True, help="model checkpoint")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True)
@click.option("--predict-batch-size", type=int, default=400,
              show_default=True)
@click.option("--gpu", type=int, default=0, show_default=True)
def main(mgf, history_csv, model, n_beams, temperature,
         predict_batch_size, gpu):
    history_csv = Path(history_csv)
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path = history_csv.with_suffix(".log")

    name = history_csv.name
    name = (name[:-len(".history.csv")] + ".csv"
            if name.endswith(".history.csv") else history_csv.stem + ".csv")
    output_csv = history_csv.parent / name

    env = os.environ.copy()
    if "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # accelerate >= 1.10 refuses RTX 4000-series P2P unless disabled;
    # single-process inference does not use NCCL anyway
    env.setdefault("NCCL_P2P_DISABLE", "1")
    env.setdefault("NCCL_IB_DISABLE", "1")

    # Runs in the environment of the interpreter that launched this script.
    # Quotes must survive bash and reach Hydra: dump paths contain '='
    # (T=...), which Hydra's override grammar rejects unquoted
    cmd = (
        "set -euo pipefail && "
        f'"{sys.executable}" -m instanovo.cli predict '
        f"--data-path {mgf} "
        f"--instanovo-model {model} "
        f"--no-refinement "
        f"--output-path {output_csv} "
        "denovo=False "
        f"num_beams={n_beams} "
        "use_knapsack=True "
        "+use_fast_beam_search=True "
        f"knapsack_path={KNAPSACK_PATH} "
        f"batch_size={predict_batch_size} "
        "num_workers=8 "
        "force_cpu=False "
        "max_length=40 "
        "max_charge=10 "
        "force_fp32=False "
        f"+temperature={temperature} "
        f'+history_csv=\\"{history_csv}\\" '
        f"2>&1 | tee {log_path}"
    )
    print(f"[RUN] mgf={mgf} history={history_csv} beams={n_beams} "
          f"batch={predict_batch_size} gpu={gpu} "
          f"temperature={temperature}", flush=True)
    subprocess.run(["bash", "-c", cmd], env=env, check=True, cwd=str(BASE))
    print(f"[DONE] {history_csv}", flush=True)


if __name__ == "__main__":
    main()
