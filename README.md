# FragR: Training-Free Candidate Rescoring for De Novo Peptide Sequencing

Official implementation of **Temperature Scaling as a Free Lunch for De Novo Peptide Sequencing: Further Gains from Training-Free Candidate Rescoring** (Xiong et al., bioRxiv 2026).
[Paper](https://doi.org/10.64898/2026.11.23.768748) · [Citation](#citation)

FragR (**Frag**ment-based **R**escoring) is a training-free post-processing step for autoregressive de novo peptide sequencing models. FragR reranks the whole candidate pool with fragment evidence computed from the raw spectral peaks (b/y-ion ladder evidence and intensity-weighted fragment coverage), plus a precursor-mass check. Rescoring runs in a CPU process alongside GPU decoding.

This repository contains the modified inference code of three models. Each directory is self-contained and provides the same three scripts.

| Directory | Model | Upstream code |
|---|---|---|
| `casanovo-4.0.0/` | Casanovo | [Noble-Lab/casanovo](https://github.com/Noble-Lab/casanovo), v4.0.0 |
| `InstaNovo-1.2.0/` | InstaNovo | [instadeepai/InstaNovo](https://github.com/instadeepai/InstaNovo), 1.2.0 |
| `ContraNovo/` | ContraNovo | [BEAM-Labs/ContraNovo](https://github.com/BEAM-Labs/ContraNovo) |

| Script | Purpose | GPU |
|---|---|---|
| `predict_async.py` | **Recommended.** Sequencing in one step: GPU decoding and CPU FragR rescoring run in parallel, and the rescored top-1 prediction of every spectrum is written out | Yes |
| `dump_history.py` | Runs the model and exports the full beam-search candidate pool to a history CSV | Yes |
| `postprocess_history.py` | Reads a history CSV and writes the top-1 predictions picked by the model's own rule | No |

## Model weights

The checkpoints are not tracked by git. Download them into the corresponding directory, keeping the file names below (they are the default values of `--model`).

| Directory | File name | Download |
|---|---|---|
| `casanovo-4.0.0/` | `casanovo_massivekb.ckpt` | [Casanovo v4.0.0 release](https://github.com/Noble-Lab/casanovo/releases/download/v4.0.0/casanovo_massivekb.ckpt) |
| `InstaNovo-1.2.0/` | `instanovo-v1.1.0.ckpt` | [InstaNovo 1.1.0 release](https://github.com/instadeepai/InstaNovo/releases/download/1.1.0/instanovo-v1.1.0.ckpt) |
| `ContraNovo/` | `ControNovo.ckpt` | [Google Drive](https://drive.google.com/file/d/1knNUqSwPf98j388Ds2E6bG8tAXx8voWR/view) |

## Usage

Run the scripts from inside the model directory, with the environment of that model active. The commands below are identical for the three backends.

```bash
cd casanovo-4.0.0   # or InstaNovo-1.2.0, ContraNovo
```

`<input.mgf>` is one MGF file in which every spectrum has `SEQ`, `PEPMASS` and `CHARGE` headers.

### 1. Sequencing with FragR rescoring: `predict_async.py`

```bash
python predict_async.py <input.mgf> <output_prefix> \
    --rule iso --n-beams 10 --temperature 1.8
```

This writes `<output_prefix>.csv` with one rescored prediction per spectrum.

- `--rule iso` (default) applies FragR rescoring: the model score is combined with the two fragment-evidence terms, and candidates that violate the precursor-mass tolerance are vetoed.
- `--rule baseline` keeps the model score and the veto only, without fragment evidence.
- `--dump-history <file.history.csv>` additionally exports the candidate pool.

### 2. Exporting the candidate pool: `dump_history.py`

```bash
python dump_history.py <input.mgf> outputs/demo.history.csv \
    --n-beams 10 --temperature 1.8
```

This writes the candidate pool to `outputs/demo.history.csv`, the predictions of the model's own decoder to `outputs/demo.csv`, and a log to `outputs/demo.history.log`. Always name the history file `*.history.csv`; the other two file names are derived from it.

### 3. Selecting top-1 from a candidate pool: `postprocess_history.py`

```bash
# One history file
python postprocess_history.py outputs/demo.history.csv outputs/demo.baseline.csv

# Every *.history.csv under a directory, mirrored under <out_root>/baseline/
python postprocess_history.py outputs/dumps outputs/final
```

Only the model's own top-1 rule is available here. FragR rescoring is done by `predict_async.py`.

### Options

| Option | Default | Description |
|---|---|---|
| `--rule` | `iso` | `predict_async.py` only. `iso` enables FragR rescoring, `baseline` disables it |
| `--n-beams` | 5 | Beam width |
| `--temperature` | 1.0 | Decoding temperature |
| `--predict-batch-size` | 8 (400 for InstaNovo) | Spectra per batch |
| `--gpu` | 0 | GPU index, used when `CUDA_VISIBLE_DEVICES` is not set |
| `-m, --model` | checkpoint in the model directory | Model weights |
| `--n-workers` | 4 | Data-loader workers (not available for InstaNovo) |
| `--min-peptide-len` / `--min-length` | 5 | Minimum peptide length, for Casanovo and ContraNovo respectively |

The experiments in the paper use a beam width of 10 and a temperature of 1.8, so pass `--n-beams 10 --temperature 1.8` to reproduce that setting.

`dump_history.py` also accepts `--no-history` (write only the prediction CSV) and `--output-csv`, and `postprocess_history.py` accepts `--gt-csv` (ground truth for history files without a `gt` column), `--config` or `--model` (residue masses used for the evaluation), and `--workers` (batch mode).

## Output files

| File | Written by | Content |
|---|---|---|
| `<output_prefix>.csv` | `predict_async.py` | Rescored top-1 prediction per spectrum: `spectrum_id, charge, precursor_mz, gt, pred, peptide_score, iso_total` |
| `*.history.csv` | `dump_history.py`, `predict_async.py --dump-history` | Full candidate pool: one `spectrum` row per spectrum, followed by its `candidate` rows |
| `<stem>.csv` | `dump_history.py` | Predictions of the model's own decoder |
| `<out>.csv` | `postprocess_history.py` | The same, computed from a history CSV |
| `<out>.metrics.json` | `postprocess_history.py`, single-file mode | Evaluation numbers, when the input has ground truth |

## Citation

If you use FragR or this code in your research, please cite:

```bibtex
@article {Xiong2026.11.23.768748,
    author = {Xiong, Peng and Wang, Yining and Zhang, Ruidi and Wang, Kai and Xu, Hongtao and Wu, Weiqi and Zhao, Weizun and Wang, Xugang and Tang, Zheng},
    title = {Temperature Scaling as a Free Lunch for De Novo Peptide Sequencing: Further Gains from Training-Free Candidate Rescoring},
    elocation-id = {2026.11.23.768748},
    year = {2026},
    doi = {10.64898/2026.11.23.768748},
    publisher = {Cold Spring Harbor Laboratory},
    URL = {https://www.biorxiv.org/content/early/2026/11/27/2026.11.23.768748},
    eprint = {https://www.biorxiv.org/content/early/2026/11/27/2026.11.23.768748.full.pdf},
    journal = {bioRxiv}
}
```
