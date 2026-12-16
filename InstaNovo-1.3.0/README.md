# InstaNovo 1.3.0 with decoding temperature

Temperature scaling for InstaNovo v1.3.0, the current release, so the FragR experiments can be repeated on a
newer checkpoint than the v1.1.0 weights the paper used.

Unlike `InstaNovo-1.2.0/`, this directory holds no copy of InstaNovo. It installs `instanovo==1.3.0` from PyPI
and applies the temperature from the outside, so there is nothing here to keep in step when InstaNovo changes.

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
