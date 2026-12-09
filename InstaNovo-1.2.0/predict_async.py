#!/usr/bin/env python3
"""Two-process InstaNovo pipeline: GPU beam search + streaming FragR
rescoring (total = model + W_LADDER*A + W_INT*C_nl - VETO*nonfits)."""
import ctypes
import csv
import io
import logging
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import torch
from numba import njit

from instanovo.constants import (
    CARBON_MASS_DELTA,
    DEFAULT_INFERENCE_CONFIG_NAME,
    DEFAULT_INFERENCE_CONFIG_PATH,
    H2O_MASS,
    PROTON_MASS_AMU,
)
from instanovo.transformer.predict import TransformerPredictor
from instanovo.utils.cli_utils import compose_config

ISOTOPE_GAP_DA = CARBON_MASS_DELTA
TOL_PPM = 20.0
ISO_TOL = 50.0
ISO_MAX = 1
W_LADDER = 0.25
W_INT = 0.25
VETO = 1e6
N_SLOTS = 3
SLOT_BYTES = 160 * 1024 * 1024
KNAPSACK_PATH = "/tmp/instanovo_knapsack"
MAX_LENGTH = 40
MAX_CHARGE = 10
HISTORY_HEADER = ("record,charge,precursor_mz,spectrum_id,gt,cand,beam_slot,"
                  "step,peptide,has_stop,fits_precursor,score_raw,ppm_error,"
                  "token_scores\n")
TOP1_HEADER = ["spectrum_id", "charge", "precursor_mz", "gt", "pred",
               "peptide_score", "iso_total"]

BASE = Path(__file__).resolve().parent
logger = logging.getLogger("predict_async")


# ---------------------------------------------------------------------------
# data contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SpectrumPayload:
    sid: str
    spec_row: np.ndarray           # preprocessed (n_peaks, 2), sqrt-scaled
    mask_row: np.ndarray           # True = padding
    charge: float
    precursor_mz: float
    precursor_mass: float          # model-side target; ppm column only
    cand_idx: np.ndarray
    tokens: np.ndarray             # selected candidate rows (n, L) int16
    steps: np.ndarray              # full flat rows, indexed by cand_idx
    fits: np.ndarray
    logp: np.ndarray
    gt_row: object
    max_steps: int                 # L; beam_slot = cand // max_steps
    raw_row: np.ndarray = None     # raw (n, 2) float64 peaks
    raw_n: int = 0
    tok_scores: object = None      # selected score rows, dump only


@dataclass(frozen=True, slots=True)
class CandidateRec:
    cand: int
    peptide: str
    score_raw: float
    step: int
    fits_dump: bool


@dataclass(frozen=True, slots=True)
class SpectrumResult:
    sid: str
    gt: str
    peptides: list[str]
    score_raws: np.ndarray
    model: np.ndarray              # exp(logp / (step + 1))
    fits_re: np.ndarray
    ev_a: np.ndarray
    ev_c: np.ndarray
    history_block: str = ""


# ---------------------------------------------------------------------------
# fragment kernels (offline-pipeline semantics, mono-only matching)
# ---------------------------------------------------------------------------

@njit(cache=True)
def match_ions(ions: np.ndarray, peaks_mz: np.ndarray, tol_ppm: float):
    """Per-ion match flag and matched peak index (-1 if none)."""
    n = len(ions)
    matched = np.zeros(n, dtype=np.bool_)
    pk_idx = np.full(n, -1, dtype=np.int64)
    if len(peaks_mz) == 0 or n == 0:
        return matched, pk_idx
    tol = ions * tol_ppm * 1e-6
    pos = np.searchsorted(peaks_mz, ions)
    for j in range(n):
        i = ions[j]
        best, best_d = -1, tol[j]
        if pos[j] < len(peaks_mz):
            d = peaks_mz[pos[j]] - i
            if d <= best_d:
                best, best_d = pos[j], d
        if pos[j] > 0:
            d = i - peaks_mz[pos[j] - 1]
            if d <= best_d:
                best = pos[j] - 1
        if best >= 0:
            matched[j] = True
            pk_idx[j] = best
    return matched, pk_idx


@njit(cache=True)
def frag_features(masses, mz, rel, sq_sum, max_charge):
    """Return (nb_pos, ny_pos, c_nl, n_pos) on raw peaks.

    A cleavage position counts once when matched at any charge state;
    c_nl sums sqrt(rel) over the distinct matched peaks.
    """
    L = len(masses)
    nb = L - 1
    n_ions = 2 * nb * max_charge
    ions = np.empty(n_ions, dtype=np.float64)
    ipos = np.empty(n_ions, dtype=np.int64)
    cum = np.cumsum(masses)
    total = cum[L - 1]
    for c in range(1, max_charge + 1):
        base = (c - 1) * 2 * nb
        for k in range(nb):
            ions[base + k] = (cum[k] + c * PROTON_MASS_AMU) / c
            ipos[base + k] = k
            ions[base + nb + k] = (total - cum[k] + H2O_MASS
                                   + c * PROTON_MASS_AMU) / c
            ipos[base + nb + k] = nb + k

    matched, pk_idx = match_ions(ions, mz, TOL_PPM)
    pos_m = np.zeros(2 * nb, dtype=np.bool_)
    hit_pk = np.zeros(len(mz), dtype=np.bool_)
    for i in range(n_ions):
        if matched[i]:
            pos_m[ipos[i]] = True
            hit_pk[pk_idx[i]] = True
    nb_pos = 0
    ny_pos = 0
    for k in range(nb):
        if pos_m[k]:
            nb_pos += 1
        if pos_m[nb + k]:
            ny_pos += 1
    num = 0.0
    for j in range(len(mz)):
        if hit_pk[j]:
            num += np.sqrt(rel[j])
    c_nl = num / sq_sum if sq_sum > 0.0 else 0.0
    return (nb_pos, ny_pos, c_nl, 2 * nb)


# ---------------------------------------------------------------------------
# consumer-side per-spectrum work
# ---------------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(residue_set) -> None:
    rs = residue_set
    masses = np.zeros(len(rs), dtype=np.float64)
    for i, r in enumerate(rs.vocab):
        if r in rs.special_tokens:
            continue
        try:
            masses[i] = rs.get_mass(r)
        except KeyError:
            masses[i] = 0.0
    _WORKER.update(rs=rs, masses=masses)
    # numba warmup so the first real batch is not JIT-bound
    frag_features(np.array([100.0, 100.0, 100.0]), np.array([100.0, 200.0]),
                  np.array([1.0, 0.5]), 0.75, 1)


def _decode_tokens(tokens) -> str:
    rs = _WORKER["rs"]
    decoded = rs.decode(np.asarray(tokens), reverse=True)
    if len(decoded) > 1 and not decoded[0][0].isalpha():
        return decoded[0] + "-" + "".join(decoded[1:])
    return "".join(decoded)


def _spectrum_peaks(p: SpectrumPayload) -> tuple[np.ndarray, np.ndarray]:
    if p.raw_row is not None and p.raw_n > 0:
        rows = np.asarray(p.raw_row[: p.raw_n], dtype=np.float64)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        rel = rows[:, 1]
        if len(rel) and rel.max() > 0:
            return rows[:, 0], rel / rel.max()
    else:
        valid = ~p.mask_row.astype(bool)  # mask True = padding
        rows = p.spec_row[valid]
        rows = rows[np.argsort(rows[:, 0])]
        rel = rows[:, 1] * rows[:, 1]  # sqrt-scaled -> relative intensity
        if len(rel) and rel.max() > 0:
            return rows[:, 0], rel / rel.max()
    return np.empty(0), np.empty(0)


def _history_block(p: SpectrumPayload, records: list[CandidateRec],
                   tokens: np.ndarray, gt: str) -> str:
    if p.tok_scores is None:
        return ""
    rs = _WORKER["rs"]
    eos = rs.EOS_INDEX
    tok_masses = _WORKER["masses"]
    active = ((tokens != rs.PAD_INDEX) & (tokens != eos)
              & (tokens != rs.SOS_INDEX))
    pep_masses = (tok_masses[tokens] * active).sum(axis=-1) + H2O_MASS
    pmass = max(float(p.precursor_mass), 1e-8)
    ppm = np.abs(pep_masses - p.precursor_mass) / pmass * 1e6

    buf = io.StringIO()
    hw = csv.writer(buf, lineterminator="\n")
    hw.writerow(["spectrum", p.charge, p.precursor_mz, p.sid, gt]
                + [""] * 9)
    for i, rec in enumerate(records):
        has_stop = bool(tokens[i, rec.step] == eos)
        aa_len = rec.step + 1 + (0 if has_stop else 1)
        tok_sc = ",".join(f"{v:.8g}"
                          for v in p.tok_scores[i, :aa_len][:-1])
        hw.writerow(["candidate", "", "", p.sid, "", rec.cand,
                     rec.cand // p.max_steps, rec.step, rec.peptide,
                     has_stop, rec.fits_dump, float(rec.score_raw),
                     float(ppm[i]), tok_sc])
    return buf.getvalue()


def score_spectrum(p: SpectrumPayload) -> SpectrumResult:
    rs = _WORKER["rs"]
    gt = _decode_tokens(p.gt_row) if p.gt_row is not None else ""
    idx = p.cand_idx
    n = len(idx)
    tokens = p.tokens
    steps, fits, logp = p.steps[idx], p.fits[idx], p.logp[idx]
    records = [CandidateRec(int(idx[i]), _decode_tokens(tokens[i]),
                            float(logp[i]), int(steps[i]), bool(fits[i]))
               for i in range(n)]

    mz, rel = _spectrum_peaks(p)
    max_fchg = max(1, int(round(p.charge)) - 1)
    sq_sum = float(np.sqrt(rel).sum()) if len(rel) else 0.0
    tgt = (p.precursor_mz - PROTON_MASS_AMU) * p.charge
    gap = ISOTOPE_GAP_DA / tgt * 1e6

    models = np.zeros(n)
    fits_re = np.zeros(n, dtype=bool)
    ev_a = np.zeros(n)
    ev_c = np.zeros(n)
    mass_cache: dict = {}
    for i, rec in enumerate(records):
        models[i] = math.exp(rec.score_raw / (rec.step + 1))
        pep = rec.peptide
        if pep not in mass_cache:
            mass_cache[pep] = _residue_masses(pep, rs)
        mm = mass_cache[pep]
        if mm is None:
            fits_re[i] = rec.fits_dump
            continue
        signed = (float(mm.sum()) + H2O_MASS - tgt) / tgt * 1e6
        fits_re[i] = min(abs(signed), abs(signed + gap)) <= ISO_TOL
        if len(mz) and len(mm) >= 2:
            nb_pos, ny_pos, c_nl, npos = frag_features(
                mm, mz, rel, sq_sum, max_fchg)
            ev_a[i] = 2.0 * math.sqrt(nb_pos * ny_pos) / npos
            ev_c[i] = c_nl

    return SpectrumResult(
        sid=p.sid, gt=gt, peptides=[r.peptide for r in records],
        score_raws=np.array([r.score_raw for r in records]),
        model=models, fits_re=fits_re, ev_a=ev_a, ev_c=ev_c,
        history_block=_history_block(p, records, tokens, gt))


def _residue_masses(peptide: str, residue_set):
    """Per-residue masses; an N-terminal modification folds into position 0."""
    if not isinstance(peptide, str) or not peptide:
        return None
    toks = residue_set.tokenize(peptide)
    if not toks:
        return None
    try:
        masses = [residue_set.get_mass(t) for t in toks]
    except KeyError:
        return None
    if toks[0][0] in "[(":
        if len(masses) < 2:
            return None
        nterm = masses[0]
        masses = masses[1:]
        masses[0] += nterm
    return np.asarray(masses, dtype=np.float64)


# ---------------------------------------------------------------------------
# shared-memory transport
# ---------------------------------------------------------------------------

def pack_slot(slot: np.ndarray, arrays: dict) -> dict:
    off = 0
    layout = {}
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        nb = arr.nbytes
        if off + nb > slot.nbytes:
            raise RuntimeError(
                f"slot overflow packing {name} ({nb} bytes at {off})")
        slot[off:off + nb] = arr.reshape(-1).view(np.uint8)
        layout[name] = (str(arr.dtype), arr.shape, off, nb)
        off += nb
    return layout


def unpack_slot(view: np.ndarray, layout: dict) -> dict:
    arrays = {}
    for name, (dt, shape, off, nb) in layout.items():
        dtype = np.dtype(dt)
        arrays[name] = np.frombuffer(
            view, dtype=dtype, count=nb // dtype.itemsize,
            offset=off).reshape(shape)
    return arrays


# ---------------------------------------------------------------------------
# consumer process
# ---------------------------------------------------------------------------

def run_consumer(ctrl_q, free_q, done_q, slots, out_prefix, rule,
                 residue_set, id_to_spectrum, dump_history=None,
                 n_beams=5):
    _init_worker(residue_set)
    views = [np.frombuffer(s, dtype=np.uint8) for s in slots]

    top1_path = Path(str(out_prefix) + ".csv")
    top1_path.parent.mkdir(parents=True, exist_ok=True)
    top1_partial = Path(str(top1_path) + ".partial")
    hist_partial = Path(str(dump_history) + ".partial") if dump_history \
        else None

    def pick_row(res: SpectrumResult, meta) -> list:
        sid, charge, pmz, gt = meta
        if rule == "iso":
            total = (res.model + W_LADDER * res.ev_a + W_INT * res.ev_c
                     - VETO * (~res.fits_re))
        else:
            total = res.model - VETO * (~res.fits_re)
        j = int(np.argmax(total))
        iso_total = f"{total[j]:.6g}" if rule == "iso" else ""
        return [sid, charge, pmz, gt, res.peptides[j],
                f"{res.score_raws[j]:.6g}", iso_total]

    n_spec = n_cand = 0
    t_proc = t_emit = 0.0
    th = open(top1_partial, "w", newline="")
    hh = open(hist_partial, "w", newline="") if hist_partial \
        else io.StringIO()
    try:
        tw = csv.writer(th, lineterminator="\n")
        tw.writerow(TOP1_HEADER)
        if hist_partial is not None:
            hh.write(HISTORY_HEADER)
        while True:
            msg = ctrl_q.get()
            if msg is None:
                break
            if isinstance(msg, tuple) and msg and msg[0] == "error":
                raise RuntimeError(f"producer failed:\n{msg[1]}")
            slot_id, layout, pids, targets = msg
            t0 = time.perf_counter()
            arrs = unpack_slot(views[slot_id], layout)
            spectra, mask = arrs["spectra"], arrs["mask"]
            ft, fstep = arrs["ft"], arrs["fstep"]
            ffits, flogp, fmask = arrs["ffits"], arrs["flogp"], arrs["fmask"]
            fprec, fpmass = arrs["fprec"], arrs["fpmass"]
            fs = arrs.get("fscores")
            rawp, rawn = arrs.get("rawp"), arrs.get("rawn")
            max_steps = ft.shape[1] // n_beams  # flat width = beam * L

            metas: dict[str, tuple] = {}
            results: dict[str, SpectrumResult] = {}
            for b in range(spectra.shape[0]):
                sid = id_to_spectrum.get(pids[b], str(pids[b]))
                charge = float(fprec[b, 1])
                pmz = float(fprec[b, 2])
                gt_row = targets[b] if targets is not None else None
                idx = np.nonzero(fmask[b])[0]
                gt = _decode_tokens(gt_row) if gt_row is not None else ""
                metas[sid] = (sid, charge, pmz, gt)
                if len(idx) == 0:
                    n_spec += 1
                    continue
                res = score_spectrum(SpectrumPayload(
                    sid=sid, spec_row=spectra[b], mask_row=mask[b],
                    charge=charge, precursor_mz=pmz,
                    precursor_mass=float(fpmass[b]), cand_idx=idx,
                    tokens=ft[b, idx], steps=fstep[b], fits=ffits[b],
                    logp=flogp[b], gt_row=gt_row, max_steps=max_steps,
                    raw_row=(rawp[b] if rawp is not None else None),
                    raw_n=(int(rawn[b]) if rawn is not None else 0),
                    tok_scores=(fs[b, idx] if fs is not None else None)))
                if hist_partial is not None:
                    hh.write(res.history_block)
                results[sid] = res
                n_cand += len(idx)
                n_spec += 1
            t_proc += time.perf_counter() - t0

            t1 = time.perf_counter()
            for sid, meta in metas.items():
                res = results.get(sid)
                tw.writerow(pick_row(res, meta) if res
                            else list(meta) + ["", "", ""])
            t_emit += time.perf_counter() - t1
            free_q.put(slot_id)
        th.close()
        hh.close()
        os.replace(top1_partial, top1_path)
        if hist_partial is not None:
            os.replace(hist_partial, dump_history)
        done_q.put(("ok", n_spec, n_cand, t_proc, t_emit))
    except Exception:
        import traceback
        done_q.put(("error", traceback.format_exc(), None, None, None))
        raise


# ---------------------------------------------------------------------------
# producer (GPU thread) + entry point
# ---------------------------------------------------------------------------

class AsyncPredictor(TransformerPredictor):
    def __init__(self, config, out_prefix: str, rule: str,
                 dump_history=None):
        super().__init__(config)
        self.out_prefix = out_prefix
        self.rule = rule
        self.dump_history = dump_history
        ds = self.test_dataset.to_pandas()
        self.id_to_spectrum = (
            dict(zip(ds["prediction_id"], ds["spectrum_id"]))
            if "spectrum_id" in ds.columns else {})
        self.decoder.collect_analysis = True
        self.decoder._async_flat = None

        def _capture(**kwargs):
            if kwargs.get("precursors") is not None:
                p = kwargs["precursors"]
                kwargs["precursors"] = p.cpu() if p.is_cuda else p
            self.decoder._async_flat = kwargs

        self.decoder._collect_analysis_records = _capture

    def predict(self):
        ctx = mp.get_context("fork")
        slots = [ctx.RawArray(ctypes.c_uint8, SLOT_BYTES)
                 for _ in range(N_SLOTS)]
        slot_views = [np.frombuffer(s, dtype=np.uint8) for s in slots]
        free_q: mp.Queue = ctx.Queue()
        ctrl_q: mp.Queue = ctx.Queue()
        done_q: mp.Queue = ctx.Queue()
        for i in range(N_SLOTS):
            free_q.put(i)
        consumer = ctx.Process(
            target=run_consumer,
            args=(ctrl_q, free_q, done_q, slots, self.out_prefix,
                  self.rule, self.residue_set, self.id_to_spectrum,
                  self.dump_history, self.config["num_beams"]),
            daemon=True)
        consumer.start()

        stats = {"gpu": 0.0, "publish": 0.0}
        t_wall0 = time.perf_counter()

        def producer():
            try:
                for batch in self.test_dataloader:
                    t0 = time.perf_counter()
                    with torch.no_grad(), self.accelerator.autocast():
                        self.get_predictions(batch)
                    stats["gpu"] += time.perf_counter() - t0

                    t_pub = time.perf_counter()
                    flat = self.decoder._async_flat
                    if flat is None:
                        continue
                    pids = self._pids(batch)
                    targets = batch.get("peptides")
                    arrays = {
                        "spectra": batch["spectra"].cpu().numpy(),
                        "mask": batch["spectra_mask"].cpu().numpy(),
                        "ft": flat["flat_tokens"].numpy()
                            .astype(np.int16),
                        "fstep": flat["flat_step"].numpy(),
                        "ffits": flat["flat_fits"].numpy(),
                        "flogp": flat["flat_log_probs"].numpy(),
                        "fmask": flat["flat_mask"].numpy(),
                        "fprec": flat["precursors"].numpy(),
                        "fpmass": flat["precursor_mass"].numpy(),
                    }
                    if self.dump_history:
                        arrays["fscores"] = flat["flat_scores"].numpy()
                    if "_raw_peaks" in batch:
                        arrays["rawp"] = np.ascontiguousarray(
                            batch["_raw_peaks"])
                        arrays["rawn"] = np.asarray(
                            batch["_raw_n"], dtype=np.int32)
                    slot_id = free_q.get()
                    layout = pack_slot(slot_views[slot_id], arrays)
                    ctrl_q.put((slot_id, layout, pids,
                                targets.cpu().numpy()
                                if targets is not None else None))
                    stats["publish"] += time.perf_counter() - t_pub
                ctrl_q.put(None)
            except Exception:
                import traceback
                ctrl_q.put(("error", traceback.format_exc()))

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        th.join()

        msg = done_q.get()
        if msg[0] == "error":
            raise RuntimeError(f"consumer failed:\n{msg[1]}")
        _, n_spec, n_cand, t_proc, t_emit = msg
        consumer.join(timeout=30)
        logger.info(
            "async2 predict done: %d spectra, %d candidates | wall=%.1fs "
            "gpu=%.1fs publish=%.1fs consumer_proc=%.1fs "
            "consumer_emit=%.1fs",
            n_spec, n_cand, time.perf_counter() - t_wall0, stats["gpu"],
            stats["publish"], t_proc, t_emit)

    @staticmethod
    def _pids(batch) -> list[int]:
        pid = batch["prediction_id"]
        try:
            return pid.cpu().tolist()
        except AttributeError:
            return [x.item() if hasattr(x, "item") else int(x) for x in pid]


def run(mgf, out_prefix, model_path, n_beams, temperature, batch_size,
        gpu, rule, dump_history):
    if n_beams <= 0:
        raise ValueError("n_beams must be > 0")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")
    overrides = [
        f"data_path={mgf}",
        f"instanovo_model={model_path}",
        "denovo=False",
        f"num_beams={n_beams}",
        "use_knapsack=True",
        "+use_fast_beam_search=True",
        f"knapsack_path={KNAPSACK_PATH}",
        f"batch_size={batch_size}",
        "num_workers=8",
        "force_cpu=False",
        f"max_length={MAX_LENGTH}",
        f"max_charge={MAX_CHARGE}",
        "force_fp32=False",
        f"+temperature={temperature}",
    ]
    config = compose_config(
        config_path=DEFAULT_INFERENCE_CONFIG_PATH,
        config_name=DEFAULT_INFERENCE_CONFIG_NAME,
        overrides=overrides)

    from instanovo.transformer.data import return_raw_peaks
    return_raw_peaks(True)

    logger.info("InstaNovo async inference (stage 1 + streaming rescoring)")
    logger.info("MGF: %s", mgf)
    logger.info("Beams: %d, temperature: %.2f, batch: %d",
                n_beams, temperature, batch_size)

    t0 = time.perf_counter()
    predictor = AsyncPredictor(config, str(out_prefix), rule, dump_history)
    logger.info("setup (model+data) took %.1fs", time.perf_counter() - t0)
    predictor.predict()
    logger.info("done")


@click.command()
@click.argument("mgf", type=click.Path(exists=True))
@click.argument("out_prefix", type=click.Path())
@click.option("-m", "--model", default=str(BASE / "instanovo-v1.1.0.ckpt"),
              show_default=True, help="model checkpoint")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True)
@click.option("--predict-batch-size", type=int, default=400,
              show_default=True)
@click.option("--gpu", type=int, default=0, show_default=True)
@click.option("--rule", type=click.Choice(["iso", "baseline"]),
              default="iso", show_default=True)
@click.option("--dump-history", type=click.Path(), default=None,
              help="also stream the candidate-pool history CSV here")
def main(mgf, out_prefix, model, n_beams, temperature, predict_batch_size,
         gpu, rule, dump_history):
    run(mgf, str(out_prefix), model, n_beams, temperature,
        predict_batch_size, gpu, rule, dump_history)


if __name__ == "__main__":
    main()
