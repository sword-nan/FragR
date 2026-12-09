#!/usr/bin/env python3
"""Two-process ContraNovo pipeline: GPU beam search + streaming FragR
rescoring (total = model + W_LADDER*A + W_INT*C_nl - VETO*nonfits)."""
import ctypes
import csv
import io
import logging
import math
import multiprocessing as mp
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
import torch
from numba import njit
from pytorch_lightning import seed_everything

from ContraNovo.config import Config
from ContraNovo.denovo.db_dataloader import DeNovoDataModule
from ContraNovo.denovo.model import Spec2Pep
from postprocess_history import ISOTOPE_GAP_DA, PROTON_MASS_DA

H2O_DA = 18.010565
TOL_PPM = 20.0
ISO_TOL = 50.0
W_LADDER = 0.25
W_INT = 0.25
VETO = 1e6
# flat_tokens is quadratic in max peptide length: the slot must hold
# batch x beam x max_len^2 tokens plus the ragged score prefixes
N_SLOTS = 3
SLOT_BYTES = 160 * 1024 * 1024
HISTORY_HEADER = ("record,charge,precursor_mz,spectrum_id,gt,cand,beam_slot,"
                  "step,peptide,has_stop,fits_precursor,score_raw,ppm_error,"
                  "token_scores\n")
TOP1_HEADER = ["spectrum_id", "charge", "precursor_mz", "gt", "pred",
               "peptide_score", "iso_total"]

logger = logging.getLogger("contranovo")


# ---------------------------------------------------------------------------
# data contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SpectrumPayload:
    sid: str
    spec_row: np.ndarray           # preprocessed (n_peaks, 2), sqrt-scaled
    charge: float
    precursor_mz: float
    precursor_mass: float          # model-side target; ppm column only
    cand_idx: np.ndarray
    tokens: np.ndarray             # (beam*L, L) int16
    steps: np.ndarray
    fits: np.ndarray
    scores: np.ndarray
    stops: np.ndarray
    gt: str
    raw_row: np.ndarray = None     # raw (n, 2) float64 peaks
    raw_n: int = 0
    tok_scores: object = None      # per-candidate score prefixes, dump only
    sid_dump: str = None
    flat_len: int = 0              # L; beam_slot = cand // flat_len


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
    fits_re: np.ndarray
    ev_a: np.ndarray
    ev_c: np.ndarray
    history_block: str = ""


@dataclass(frozen=True, slots=True)
class SpectrumPick:
    peptides: list[str]
    score_raws: np.ndarray
    fits_re: np.ndarray
    ev_a: np.ndarray
    ev_c: np.ndarray
    gt: str


# ---------------------------------------------------------------------------
# fragment kernels (offline-pipeline semantics, mono-only matching)
# ---------------------------------------------------------------------------

_SPLIT_RE = re.compile(r"(?<=.)(?=[A-Z])")


def residue_masses(seq: str, residues: dict):
    """Per-residue masses; an N-terminal modification folds into position 0."""
    if not isinstance(seq, str) or not seq:
        return None
    toks = _SPLIT_RE.split(seq)
    try:
        masses = [residues[t] for t in toks]
    except KeyError:
        return None
    if not toks[0][0].isupper():
        if len(masses) < 2:
            return None
        nterm = masses[0]
        masses = masses[1:]
        masses[0] += nterm
    return np.asarray(masses, dtype=np.float64)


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
            ions[base + k] = (cum[k] + c * PROTON_MASS_DA) / c
            ipos[base + k] = k
            ions[base + nb + k] = (total - cum[k] + H2O_DA
                                   + c * PROTON_MASS_DA) / c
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


def isotope_gate(nmass: np.ndarray, target_neutral: np.ndarray,
                 iso_max: int, iso_tol: float):
    """Return (e_best, fits, iso_off) from signed mass deltas."""
    tgt = np.clip(target_neutral, 1e-8, None)
    gap_ppm = ISOTOPE_GAP_DA / tgt * 1e6
    signed_ppm = (nmass - target_neutral) / tgt * 1e6
    err = np.abs(signed_ppm[:, None]
                 + np.arange(iso_max + 1)[None, :] * gap_ppm[:, None])
    e_best = err.argmin(axis=1)
    fits = err[np.arange(len(nmass)), e_best] <= iso_tol
    return e_best, fits, fits & (e_best > 0)


# ---------------------------------------------------------------------------
# consumer-side per-spectrum work
# ---------------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(decoder, stop_token, residues, iso_max, iso_tol):
    _WORKER.update(decoder=decoder, stop_token=stop_token,
                   residues=residues, iso_max=iso_max, iso_tol=iso_tol)
    # numba warmup so the first real batch is not JIT-bound
    frag_features(np.array([100.0, 100.0, 100.0]), np.array([100.0, 200.0]),
                  np.array([1.0, 0.5]), 0.75, 1)


def _decode_peptide(tok_row: np.ndarray) -> str:
    decoder = _WORKER["decoder"]
    if len(tok_row) and tok_row[-1] == _WORKER["stop_token"]:
        tok_row = tok_row[:-1]
    return "".join(decoder.detokenize(torch.as_tensor(tok_row)))


def _spectrum_peaks(p: SpectrumPayload) -> tuple[np.ndarray, np.ndarray]:
    if p.raw_row is not None and p.raw_n > 0:
        rows = np.asarray(p.raw_row[: p.raw_n], dtype=np.float64)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        rel = rows[:, 1]
        if len(rel) and rel.max() > 0:
            return rows[:, 0], rel / rel.max()
    else:
        rows = p.spec_row[p.spec_row[:, 0] != 0]  # zero rows = padding
        rows = rows[np.argsort(rows[:, 0])]
        rel = rows[:, 1] * rows[:, 1]  # sqrt-scaled -> relative intensity
        if len(rel) and rel.max() > 0:
            return rows[:, 0], rel / rel.max()
    return np.empty(0), np.empty(0)


def _history_block(p: SpectrumPayload, records: list[CandidateRec],
                   nmass: np.ndarray) -> str:
    if p.tok_scores is None:
        return ""
    pmass = max(float(p.precursor_mass), 1e-8)
    sid = p.sid_dump or p.sid
    buf = io.StringIO()
    hw = csv.writer(buf, lineterminator="\n")
    hw.writerow(["spectrum", float(p.charge), float(p.precursor_mz),
                 sid, p.gt] + [""] * 9)
    for i, rec in enumerate(records):
        ppm = (abs(float(nmass[i]) - pmass) / pmass * 1e6
               if not np.isnan(nmass[i]) else 0.0)
        ts = p.tok_scores[i]
        aa_len = rec.step + 1 + (0 if p.stops[i] else 1)
        tok_sc = ",".join(f"{v:.8g}" for v in ts[:aa_len][:-1])
        hw.writerow(["candidate", "", "", sid, "", rec.cand,
                     rec.cand // p.flat_len, rec.step, rec.peptide,
                     bool(p.stops[i]), rec.fits_dump, float(rec.score_raw),
                     float(ppm), tok_sc])
    return buf.getvalue()


def score_spectrum(p: SpectrumPayload) -> SpectrumResult:
    residues = _WORKER["residues"]
    idx = p.cand_idx
    n = len(idx)
    tokens, steps = p.tokens[idx], p.steps[idx]
    stops, fits_dump, scores = p.stops[idx], p.fits[idx], p.scores[idx]
    records = [CandidateRec(int(idx[i]),
                            _decode_peptide(tokens[i, : steps[i] + 1]),
                            float(scores[i]), int(steps[i]),
                            bool(fits_dump[i]))
               for i in range(n)]

    mz, rel = _spectrum_peaks(p)
    max_fchg = max(1, int(round(p.charge)) - 1)
    sq_sum = float(np.sqrt(rel).sum()) if len(rel) else 0.0

    nmass = np.full(n, np.nan)
    feats: list = [None] * n
    mass_cache: dict = {}
    for i, rec in enumerate(records):
        pep = rec.peptide
        if pep not in mass_cache:
            mm = residue_masses(pep, residues)
            mass_cache[pep] = ((float(mm.sum()) + H2O_DA, mm)
                               if mm is not None else (None, None))
        nm, mm = mass_cache[pep]
        if nm is None or len(mm) < 2:
            continue
        nmass[i] = nm
        if len(mz):
            feats[i] = frag_features(mm, mz, rel, sq_sum, max_fchg)

    # gate target recomputed in float64: the model-side precursor neutral
    # mass is float32 and flips +-50 ppm boundary calls
    if n and not np.isnan(nmass).all():
        tgt64 = (p.precursor_mz - PROTON_MASS_DA) * p.charge
        _, fits_re, _ = isotope_gate(
            np.nan_to_num(nmass, nan=0.0), np.full(n, tgt64),
            _WORKER["iso_max"], _WORKER["iso_tol"])
        fits_re = fits_re & ~np.isnan(nmass)
    else:
        fits_re = np.zeros(n, dtype=bool)

    ev_a = np.zeros(n)
    ev_c = np.zeros(n)
    for i, f in enumerate(feats):
        if f is not None:
            nb_pos, ny_pos, c_nl, npos = f
            ev_a[i] = 2.0 * math.sqrt(nb_pos * ny_pos) / npos
            ev_c[i] = c_nl

    return SpectrumResult(
        sid=p.sid, gt=p.gt, peptides=[r.peptide for r in records],
        score_raws=np.array([r.score_raw for r in records]),
        fits_re=fits_re, ev_a=ev_a, ev_c=ev_c,
        history_block=_history_block(p, records, nmass))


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


def compact_token_scores(flat_raw: torch.Tensor,
                         flat_step: torch.Tensor) -> dict:
    """Ragged (step+2)-prefixes of the (B, R, L) token-score matrix:
    only the prefixes the history dump reads; the full matrix is
    quadratic in L and would overflow the slot."""
    L = int(flat_raw.shape[-1])
    lens = (flat_step.reshape(-1).long() + 2).clamp(max=L)
    keep = (torch.arange(L, device=flat_raw.device).unsqueeze(0)
            < lens.unsqueeze(1))
    return {
        "frawx": flat_raw.reshape(-1, L)[keep].to(torch.float32)
                 .cpu().numpy(),
        "frawoff": torch.cat([lens.new_zeros(1), lens.cumsum(0)])
                    .cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# consumer process
# ---------------------------------------------------------------------------

def run_consumer(ctrl_q, free_q, done_q, slots, out_prefix, rule,
                 decoder, stop_token, residues, iso_max, iso_tol,
                 dump_history=None):
    _init_worker(decoder, stop_token, residues, iso_max, iso_tol)
    views = [np.frombuffer(s, dtype=np.uint8) for s in slots]

    top1_path = Path(str(out_prefix) + ".csv")
    top1_path.parent.mkdir(parents=True, exist_ok=True)
    top1_partial = Path(str(top1_path) + ".partial")
    hist_partial = Path(str(dump_history) + ".partial") if dump_history \
        else None

    def pick_row(pick: SpectrumPick, meta) -> list:
        sid, charge, pmz, gt = meta
        if rule == "iso":
            total = (pick.score_raws + W_LADDER * pick.ev_a
                     + W_INT * pick.ev_c - VETO * (~pick.fits_re))
        else:
            total = pick.score_raws - VETO * (~pick.fits_re)
        j = int(np.argmax(total))
        iso_total = f"{total[j]:.6g}" if rule == "iso" else ""
        return [sid, charge, pmz, gt, pick.peptides[j],
                f"{pick.score_raws[j]:.6g}", iso_total]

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
            slot_id, layout, spectrum_ids, peptides = msg
            t0 = time.perf_counter()
            arrs = unpack_slot(views[slot_id], layout)
            spectra = arrs["spectra"]
            precursors = arrs["precursors"]
            ft, fstep = arrs["ft"], arrs["fstep"]
            ffits, fmask = arrs["ffits"], arrs["fmask"]
            fscores, fstops = arrs["fscores"], arrs["fstops"]
            frawx, frawoff = arrs.get("frawx"), arrs.get("frawoff")
            rawp, rawn = arrs.get("rawp"), arrs.get("rawn")
            R = ft.shape[1]  # beam * length

            metas: dict[str, tuple] = {}
            picks: dict[str, SpectrumPick] = {}
            for b in range(spectra.shape[0]):
                sid = str(spectrum_ids[b])
                charge = float(precursors[b, 1])
                pmz = float(precursors[b, 2])
                pmass = float(precursors[b, 0])
                gt = peptides[b] if isinstance(peptides[b], str) else ""
                idx = np.nonzero(fmask[b])[0]
                if len(idx) == 0:
                    metas[sid] = (sid, charge, pmz, gt)
                    n_spec += 1
                    continue
                res = score_spectrum(SpectrumPayload(
                    sid=sid, spec_row=spectra[b], charge=charge,
                    precursor_mz=pmz, precursor_mass=pmass,
                    cand_idx=idx, tokens=ft[b], steps=fstep[b],
                    fits=ffits[b], scores=fscores[b], stops=fstops[b],
                    gt=gt,
                    raw_row=(rawp[b] if rawp is not None else None),
                    raw_n=(int(rawn[b]) if rawn is not None else 0),
                    tok_scores=(
                        [frawx[frawoff[b * R + r]:frawoff[b * R + r + 1]]
                         for r in idx]
                        if frawx is not None else None),
                    sid_dump=sid, flat_len=int(ft[b].shape[1])))
                if hist_partial is not None:
                    hh.write(res.history_block)
                picks[sid] = SpectrumPick(
                    peptides=res.peptides, score_raws=res.score_raws,
                    fits_re=res.fits_re, ev_a=res.ev_a, ev_c=res.ev_c,
                    gt=res.gt)
                metas[sid] = (sid, charge, pmz, gt)
                n_cand += len(idx)
                n_spec += 1
            t_proc += time.perf_counter() - t0

            t1 = time.perf_counter()
            for sid, meta in metas.items():
                pick = picks.get(sid)
                tw.writerow(pick_row(pick, meta) if pick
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

def _capture_history(model):
    def _capture(flat_tokens, flat_step, flat_raw, flat_mask, flat_fits,
                 has_stop, raw_mean_scores, precursors):
        if precursors.is_cuda:
            precursors = precursors.cpu()
        model._async_flat = dict(
            flat_tokens=flat_tokens, flat_step=flat_step,
            flat_raw=flat_raw, flat_fits=flat_fits, flat_mask=flat_mask,
            has_stop=has_stop, raw_mean_scores=raw_mean_scores,
            precursors=precursors)
    model.collect_analysis = True
    model._collect_analysis_records = _capture


def _load_model(config: Config, model_path: str) -> Spec2Pep:
    return Spec2Pep.load_from_checkpoint(
        model_path,
        dim_model=config["dim_model"],
        n_head=config["n_head"],
        dim_feedforward=config["dim_feedforward"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        dim_intensity=config["dim_intensity"],
        custom_encoder=config["custom_encoder"],
        max_length=config["max_length"],
        min_length=config["min_length"],
        temperature=config._params.get("temperature", 1.0),
        residues=config["residues"],
        max_charge=config["max_charge"],
        precursor_mass_tol=config["precursor_mass_tol"],
        isotope_error_range=config["isotope_error_range"],
        n_beams=config["n_beams"],
        n_log=config["n_log"],
        map_location="cpu",
    )


def _test_dataloader(config: Config, mgf: str):
    peak_is_not_index = os.path.splitext(mgf)[1] in (".mgf", ".mzxml",
                                                     ".mzml")
    tmp_dir = tempfile.TemporaryDirectory()
    if peak_is_not_index:
        index_path = [os.path.join(tmp_dir.name, f"eval_{uuid.uuid4().hex}")]
        peak_filenames = [mgf]
    else:
        index_path = [mgf]
        peak_filenames = None

    data_module = DeNovoDataModule(
        batch_size=config["predict_batch_size"],
        n_peaks=config["n_peaks"],
        min_mz=config["min_mz"],
        max_mz=config["max_mz"],
        min_intensity=config["min_intensity"],
        remove_precursor_tol=config["remove_precursor_tol"],
        n_workers=config["n_workers"],
        train_filenames=None,
        val_filenames=None,
        test_filenames=peak_filenames,
        train_index_path=None,
        val_index_path=None,
        test_index_path=index_path,
        annotated=True,
        valid_charge=np.arange(1, config["max_charge"] + 1),
        mode="test",
    )
    data_module.prepare_data()
    data_module.setup(stage="test")
    from ContraNovo.denovo.db_dataset import return_raw_peaks
    return_raw_peaks(True)
    return data_module.test_dataloader()


def run(mgf, out_prefix, model_path, n_beams, temperature, batch_size,
        gpu, n_workers, min_length, rule, dump_history):
    if n_beams <= 0:
        raise ValueError("n_beams must be > 0")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")
    config = Config()
    config._params.update(
        n_beams=n_beams, top_match=1, temperature=temperature,
        predict_batch_size=batch_size, accelerator="gpu", devices=1,
        n_workers=n_workers, min_length=min_length)
    seed_everything(seed=config["random_seed"], workers=True)

    logger.info("ContraNovo async inference (stage 1 + streaming rescoring)")
    logger.info("MGF: %s", mgf)
    logger.info("Beams: %d, temperature: %.2f, batch: %d",
                n_beams, temperature, batch_size)

    iso_max = int(config["isotope_error_range"][-1])
    model = _load_model(config, model_path).cuda()
    model.eval()
    device = model.device
    test_dataloader = _test_dataloader(config, mgf)
    _capture_history(model)
    residues = dict(config["residues"])

    ctx = mp.get_context("fork")
    slots = [ctx.RawArray(ctypes.c_uint8, SLOT_BYTES) for _ in range(N_SLOTS)]
    slot_views = [np.frombuffer(s, dtype=np.uint8) for s in slots]
    free_q: mp.Queue = ctx.Queue()
    ctrl_q: mp.Queue = ctx.Queue()
    done_q: mp.Queue = ctx.Queue()
    for i in range(N_SLOTS):
        free_q.put(i)
    consumer = ctx.Process(
        target=run_consumer,
        args=(ctrl_q, free_q, done_q, slots, out_prefix, rule,
              model.decoder, model.stop_token, residues, iso_max,
              ISO_TOL, dump_history),
        daemon=True)
    consumer.start()

    stats = {"gpu": 0.0, "publish": 0.0}
    t_wall0 = time.perf_counter()

    def producer():
        try:
            with torch.no_grad():
                for batch in test_dataloader:
                    t0 = time.perf_counter()
                    raw_peaks = batch[4] if len(batch) > 4 else None
                    raw_n = batch[5] if len(batch) > 5 else None
                    spectra = batch[0].to(device)
                    precursors = batch[1].to(device)
                    spectrum_ids = batch[2]
                    peptides_true = batch[3]
                    model(spectra, precursors)
                    stats["gpu"] += time.perf_counter() - t0

                    t_pub = time.perf_counter()
                    flat = model._async_flat
                    spectra_cpu = batch[0]
                    arrays = {
                        "spectra": spectra_cpu.numpy(),
                        "precursors": flat["precursors"].numpy(),
                        "ft": flat["flat_tokens"].to(torch.int16)
                            .cpu().numpy(),
                        "fstep": flat["flat_step"].to(torch.int16)
                            .cpu().numpy(),
                        "ffits": flat["flat_fits"].cpu().numpy(),
                        "fmask": flat["flat_mask"].cpu().numpy(),
                        "fscores": flat["raw_mean_scores"].cpu()
                            .numpy().astype(np.float32),
                        "fstops": flat["has_stop"].cpu().numpy(),
                    }
                    if dump_history:
                        arrays.update(
                            compact_token_scores(flat["flat_raw"],
                                                 flat["flat_step"]))
                    if raw_peaks is not None:
                        arrays["rawp"] = np.ascontiguousarray(raw_peaks)
                        arrays["rawn"] = np.asarray(raw_n, dtype=np.int32)
                    slot_id = free_q.get()
                    layout = pack_slot(slot_views[slot_id], arrays)
                    ctrl_q.put((slot_id, layout,
                                [str(s) for s in spectrum_ids],
                                [p if isinstance(p, str) else ""
                                 for p in peptides_true]))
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
        "gpu=%.1fs publish=%.1fs consumer_proc=%.1fs consumer_emit=%.1fs",
        n_spec, n_cand, time.perf_counter() - t_wall0, stats["gpu"],
        stats["publish"], t_proc, t_emit)


@click.command()
@click.argument("mgf", type=click.Path(exists=True))
@click.argument("out_prefix", type=click.Path())
@click.option("-m", "--model",
              default=str(Path(__file__).resolve().parent / "ControNovo.ckpt"),
              show_default=True, help="model checkpoint")
@click.option("--n-beams", type=int, default=5, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True)
@click.option("--predict-batch-size", type=int, default=8,
              show_default=True)
@click.option("--gpu", type=int, default=0, show_default=True)
@click.option("--n-workers", type=int, default=4, show_default=True)
@click.option("--min-length", type=int, default=5, show_default=True)
@click.option("--rule", type=click.Choice(["iso", "baseline"]),
              default="iso", show_default=True)
@click.option("--dump-history", type=click.Path(), default=None,
              help="also stream the candidate-pool history CSV here")
def main(mgf, out_prefix, model, n_beams, temperature, predict_batch_size,
         gpu, n_workers, min_length, rule, dump_history):
    run(mgf, str(out_prefix), model, n_beams, temperature,
        predict_batch_size, gpu, n_workers, min_length, rule, dump_history)


if __name__ == "__main__":
    main()
