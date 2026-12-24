# InstaNovo 1.3.0 with decoding temperature

Temperature scaling for InstaNovo v1.3.0, the current release, so the FragR experiments can be repeated on a
newer checkpoint than the v1.1.0 weights the paper used.

Unlike `InstaNovo-1.2.0/`, this directory holds no copy of InstaNovo. It installs `instanovo==1.3.0` from PyPI
and applies the temperature from the outside, so there is nothing here to keep in step when InstaNovo changes.

## What it gives on v1.3.0

The temperature was swept over sixteen held-out test sets, at two beam widths, with the released
`instanovo-v1.3.0` checkpoint. Eight are the v1.3.0 test sets, 558,391 spectra; eight are biological sets,
174,160 spectra. Mean peptide recall over the eight sets of each corpus:

| corpus | beams | T=1.0 | T=1.2 | T=1.4 | T=1.6 | T=1.8 | T=2.0 |
|---|---|---|---|---|---|---|---|
| v1.3.0 test | 5 | 0.7607 | 0.7625 | 0.7640 | 0.7652 | 0.7663 | 0.7667 |
| v1.3.0 test | 10 | 0.7651 | 0.7671 | 0.7688 | 0.7701 | 0.7714 | 0.7721 |
| biological | 5 | 0.6457 | 0.6474 | 0.6481 | 0.6492 | 0.6503 | 0.6499 |
| biological | 10 | 0.6507 | 0.6527 | 0.6539 | 0.6551 | 0.6564 | 0.6563 |

As gains over the temperature 1.0 baseline:

| corpus | beams | T=1.2 | T=1.4 | T=1.6 | T=1.8 | T=2.0 |
|---|---|---|---|---|---|---|
| v1.3.0 test | 5 | +0.0018 | +0.0033 | +0.0045 | +0.0056 | +0.0059 |
| v1.3.0 test | 10 | +0.0020 | +0.0037 | +0.0050 | +0.0063 | +0.0070 |
| biological | 5 | +0.0017 | +0.0024 | +0.0035 | +0.0046 | +0.0042 |
| biological | 10 | +0.0020 | +0.0032 | +0.0044 | +0.0058 | +0.0056 |

Three things stand out. The gain is larger at ten beams than at five in every corpus and at every temperature,
which is what a reordering effect on beam search should do. At temperature 1.8 with ten beams, fifteen of the
sixteen sets improve and the sixteenth, `bio_immuno`, is unchanged at 0.8252, so nothing regresses. And the two
corpora peak in different places: the v1.3.0 test sets are still improving at 2.0 while the biological sets
turn down slightly after 1.8, which makes 1.8 the value that is safe across both. That is the temperature the
paper reports.

Recall at 1% FDR moves further, around +0.024 on the v1.3.0 sets at temperature 1.8 and ten beams, but it is
the weaker evidence. The temperature changes the confidence scores themselves, so it shifts the FDR threshold
at the same time as it changes the predictions, and the per-set spread runs from +0.12 to -0.02.

Every per-spectrum prediction and every metric behind these tables is at
<https://huggingface.co/datasets/BioGeek/instanovo-v1.3.0-decoding-temperature>.

## Install

```bash
pip install -r requirements.txt
```

The checkpoint is downloaded on first use, so no `.ckpt` file is needed next to these scripts. `instanovo-v1.3.0`
is the released model, and a path to a `.ckpt` works in its place.

## Dump the candidate pool

```bash
python dump_history.py spectra.mgf outputs/run --n-beams 5 --temperature 1.8
```

This writes `outputs/run.csv`, InstaNovo's own prediction table, and `outputs/run.history.csv`, the candidate
pool in the long format the other directories use. Pass `--denovo` for an MGF without `SEQ` headers, and
`--knapsack` to decode with knapsack beam search.

The history CSV carries the columns `postprocess_history.py` reads, so the baseline selection rule works on it
unchanged:

```bash
python ../InstaNovo-1.2.0/postprocess_history.py outputs/run.history.csv outputs/run.final.csv --rule baseline
```

## How the temperature is applied

Temperature scaling divides the residue logits by `T` before the softmax. Every path by which InstaNovo's
transformer turns a hidden state into log-probabilities ends in the same `nn.Linear`, `model.head`: the first
decoding step, the step beam search scores with and without its key/value cache, and whole-peptide scoring.
`temperature.py` wraps `head`, which therefore scales all of them at once, and matches dividing the logits
inside each. The wrapper is for prediction only, since training reads the same head.

InstaNovo v1.3.0 decodes from a key/value cache by default, which v1.2.0 did not. Scaling the head covers that
path too, so `use_kv_cache` makes no difference to the result.

## Two things worth knowing

**Beam search is what temperature changes.** Dividing by `T` is monotonic within one step, so greedy decoding
predicts the same peptide whatever the temperature and only its reported confidence moves. Sums over several
steps are not ordered the same way, so the prediction can change once beams compete. `dump_history.py` asks for
at least two beams for that reason.

**The pool is smaller than the one in `InstaNovo-1.2.0/`.** That directory patches beam search to record every
history slot it could have stopped at. Released 1.3.0 exposes the beams it finished with, so this file holds
`--n-beams` candidates per spectrum. The columns are the same and the rules read it the same way, but a run
here reranks fewer candidates than the equivalent run there.

## Columns of the history CSV

One `record=spectrum` row per spectrum, then one `record=candidate` row per beam.

| column | meaning |
|---|---|
| `spectrum_id`, `charge`, `precursor_mz`, `gt` | on the spectrum row, the ground truth empty under `--denovo` |
| `peptide` | the candidate, an N-terminal modification separated by `-` |
| `score_raw` | summed token log-probability, end-of-sequence step included |
| `token_scores` | per-token log-probabilities, N to C, without the end-of-sequence step |
| `step` | number of residues, so `step + 1` is the number of scored positions |
| `fits_precursor` | whether the peptide matches the precursor within the config's ppm tolerance, allowing it to have been picked at a 13C isotope peak |
| `ppm_error` | peptide mass against precursor mass, no isotope allowance |
| `cand`, `beam_slot` | the beam the candidate came from |
| `has_stop` | always true here, since only finished beams are reported |
