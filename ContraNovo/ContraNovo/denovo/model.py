"""A de novo peptide sequencing model."""
import logging
import random
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .. import masses
import einops
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.tensorboard import SummaryWriter
# from depthcharge.components import ModelMixin, PeptideDecoder, SpectrumEncoder

from ..components import ModelMixin, PeptideDecoder, SpectrumEncoder
import torch.nn.functional as F
from . import evaluate
from ..denovo.clipmodel import PeptideEncoder


logger = logging.getLogger("ContraNovo")

class Spec2Pep(pl.LightningModule, ModelMixin):
    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        dropout: float = 0.0,
        dim_intensity: Optional[int] = None,
        custom_encoder: Optional[SpectrumEncoder] = None,
        max_length: int = 100,
        min_length: int = 6,
        residues: Union[Dict[str, float], str] = "canonical",
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        n_beams: int = 5,
        temperature: float = 1.0,
        n_log: int = 10,
        tb_summarywriter: Optional[
            torch.utils.tensorboard.SummaryWriter] = None,
        warmup_iters: int = 100_000,
        max_iters: int = 600_000,
        out_writer = None,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Build the model.
        # if custom_encoder is not None:
        #     self.encoder = custom_encoder
        # else:
        #     self.encoder = SpectrumEncoder(
        #         dim_model=dim_model,
        #         n_head=n_head,
        #         dim_feedforward=dim_feedforward,
        #         n_layers=n_layers,
        #         dropout=dropout,
        #         dim_intensity=dim_intensity,
        #     )

        self.encoder = SpectrumEncoder(
                dim_model=dim_model,
                n_head=n_head,
                dim_feedforward=dim_feedforward,
                n_layers=9,
                dropout=dropout,
                dim_intensity=dim_intensity,
            )
        
        self.pepEncoder = PeptideEncoder(max_len=max_length,
                                         residues=residues,
                                         ptransformer_width=dim_model,
                                         ptransformer_heads=8,
                                         ptransformer_layers=9,
                                         dropout=0.18)
        
        self.global_peptide = torch.nn.Parameter(torch.randn(1,1,dim_model))
        # Which be used to calc the global feature vector for spectrum.
        self.global_spectrum = torch.nn.Parameter(torch.randn(1,1,dim_model))

        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
        # pre_state_dict = torch.load('/mnt/workspace/jinzhi/MyClip/clip/spectrumEncoder/Encoder.pth')
        # self.encoder.load_state_dict(pre_state_dict)

        self.decoder = PeptideDecoder(
            temperature=temperature,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            residues=residues,
            max_charge=max_charge,
        )
        self.softmax = torch.nn.Softmax(2)
        self.celoss = torch.nn.CrossEntropyLoss(ignore_index=0)
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.opt_kwargs = kwargs

        # Data properties.
        self.min_length = min_length
        self.max_length = max_length
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.n_beams = n_beams
        self.temperature = temperature

        self.peptide_mass_calculator = masses.PeptideMass(
            self.residues)
        self.stop_token = self.decoder._aa2idx["$"]

        # Precompute token-level information to speed up beam search validation.
        self._init_beam_search_helpers()

        # Logging.
        self.n_log = n_log
        self._history = []
        if tb_summarywriter is not None:
            self.tb_summarywriter = SummaryWriter(tb_summarywriter)
        else:
            self.tb_summarywriter = tb_summarywriter

        # Output writer during predicting.
        self.out_writer = out_writer

        # Offline-analysis record collection. Enabled programmatically by the
        # inference driver (history dump channel); not a constructor argument.
        self.collect_analysis = False
        self.analysis_records: List[Dict] = []

    def _init_beam_search_helpers(self) -> None:
        """Precompute token masses and flags used during beam search."""
        vocab_size = self.decoder.vocab_size + 1

        self.idx2masses = self.decoder._idx2mass.clone()

        self.is_aa_neg_token = torch.zeros(vocab_size, dtype=torch.bool)
        for aa, mass in self.decoder._peptide_mass.masses.items():
            if mass < 0:
                self.is_aa_neg_token[self.decoder._aa2idx[aa]] = True

        self.is_n_term_token = torch.zeros(vocab_size, dtype=torch.bool)
        for aa in self.decoder._peptide_mass.masses:
            if aa.startswith(("+", "-")):
                self.is_n_term_token[self.decoder._aa2idx[aa]] = True

    def forward(
            self, spectra: torch.Tensor,
            precursors: torch.Tensor) -> Tuple[List[List[str]], torch.Tensor]:
        """
        Predict peptide sequences for a batch of MS/MS spectra.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all of the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.

        Returns
        -------
        predictions : list of list of tuple
            For each spectrum, a list holding at most one
            ``(peptide_score, aa_scores, pred_peptide)`` tuple, or an empty
            list when no valid candidate was found.
        """
        return self.beam_search_decode(
            spectra.to(self.encoder.device),
            precursors.to(self.decoder.device),
        )

    def beam_search_decode(
            self, spectra: torch.Tensor,
            precursors: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Beam search decoding of the spectrum predictions.

        Return the highest scoring peptide, within the precursor m/z tolerance
        whenever possible.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all of the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.

        Returns
        -------
        predictions : list of list of tuple
            For each spectrum, a list holding at most one
            ``(peptide_score, aa_scores, pred_peptide)`` tuple, or an empty
            list when no valid candidate was found.
        """
        memories, mem_masks = self.encoder(spectra,precursors)

        # Sizes.
        batch = spectra.shape[0]  # B
        length = self.max_length + 1  # L
        vocab = self.decoder.vocab_size + 1  # V
        beam = self.n_beams  # S

        # Initialize scores and tokens.
        device = self.encoder.device
        self.idx2masses = self.idx2masses.to(device)
        self.is_n_term_token = self.is_n_term_token.to(device)
        self.is_aa_neg_token = self.is_aa_neg_token.to(device)

        scores = torch.full(
            size=(batch, length, vocab, beam),
            fill_value=torch.nan
        )
        scores = scores.type_as(spectra)
        tokens = torch.zeros(
            batch,
            length,
            beam,
            dtype=torch.long,
            device=device
        )

        history_tokens = torch.full(
            (batch, beam, length, length),
            0,
            dtype=torch.long,
            device=device
        )
        history_raw_scores = torch.full(
            (batch, beam, length, length),
            0.0,
            dtype=torch.float32,
            device=device
        )
        history_mass_fits = torch.zeros(
            (batch, beam, length),
            dtype=torch.bool,
            device=device
        )
        history_mask = torch.zeros(
            (batch, beam, length),
            dtype=torch.bool,
            device=device
        )

        # Get the first prediction.
        pred, _ = self.decoder(None, precursors, memories, mem_masks)
        tokens[:, 0, :] = torch.topk(pred[:, 0, :], beam, dim=1)[1]
        scores[:, :1, :, :] = einops.repeat(pred, "B L V -> B L V S", S=beam)

        # Keep original precursors for the final selection (per spectrum).
        original_precursors = precursors.clone()

        # Make all tensors the right shape for decoding.
        precursors = einops.repeat(precursors, "B L -> (B S) L", S=beam)
        mem_masks = einops.repeat(mem_masks, "B L -> (B S) L", S=beam)
        memories = einops.repeat(memories, "B L V -> (B S) L V", S=beam)
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")
        tokens = einops.rearrange(tokens, "B L S -> (B S) L")

        # The main decoding loop. This keeps the original ContraNovo step
        # indexing (step i processes the token selected at position i-1 and may
        # terminate at position i) but uses the casanovo-style finished-beam
        # mask in `_get_topk_beams` to prevent finished beams from persisting.
        for step in range(0, self.max_length):
            (
                finished_beams,
                beam_fits_prec_tol,
                discarded_beams,
            ) = self._finish_beams(tokens, precursors, step)
            # Cache peptide predictions from the finished beams (but not the
            # discarded beams) into fixed-size history tensors.
            self._write_history(
                tokens,
                scores,
                step,
                finished_beams & ~discarded_beams,
                beam_fits_prec_tol,
                history_tokens,
                history_raw_scores,
                history_mass_fits,
                history_mask,
                batch,
                beam,
            )

            # Stop decoding when all current beams have been finished or discarded.
            finished_beams |= discarded_beams
            if finished_beams.all():
                break

            # print(f"step {step} before: {scores[:, step]}, {finished_beams}, {tokens}")
            # Update the scores on active beams only.
            scores[~finished_beams, : step + 2, :], _ = self.decoder(
                tokens[~finished_beams, : step + 1],
                precursors[~finished_beams, :],
                memories[~finished_beams, :, :],
                mem_masks[~finished_beams, :],
            )
            tokens, scores = self._get_topk_beams(
                tokens,
                scores,
                finished_beams,
                batch,
                step + 1
            )
            # print(f"step {step} after: {scores[:, step], scores[:, step + 1]}, {tokens[:, step + 1]}")

        # Return the peptide with the highest confidence score, within the
        # precursor m/z tolerance if possible.
        return list(
            self._get_top_peptide_from_history(
                history_tokens,
                history_raw_scores,
                history_mass_fits,
                history_mask,
                original_precursors
            )
        )

    def _finish_beams(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        step: int,
    ):
        device = tokens.device
        n_beams_total = tokens.shape[0]
        stop_token = self.stop_token
        
        ends_stop_token = tokens[:, step] == stop_token
        finished_beams = ends_stop_token.clone()

        discarded_beams = tokens[:, step] == 0

        if step > 1:
            if self.decoder.reverse:
                col = torch.full(
                    (n_beams_total,),
                    step,
                    device=self.device
                )
                col[finished_beams] = step - 1
                row = torch.arange(n_beams_total, device=self.device)

                is_n_term_last = self.is_n_term_token[
                    tokens[row, col]
                ]
                is_n_term_last_prev = self.is_n_term_token[
                    tokens[row, col - 1]
                ]
                multiple_n_term = is_n_term_last & is_n_term_last_prev
                mask = torch.arange(self.max_length + 1, device=self.device)[None, :] < col[:, None]
                internal_n_term = self.is_n_term_token[tokens] & mask
                internal_n_term = internal_n_term.any(dim=1)

                discarded_beams |= (multiple_n_term | internal_n_term)
            else:
                final_pos = torch.full(
                    (n_beams_total,),
                    step,
                    dtype=torch.long,
                    device=device
                )
                final_pos[ends_stop_token] = step - 1
                beam_idx = torch.arange(n_beams_total, device=device)
                # Multiple N-terminal modifications.
                multiple_mods = self.is_n_term_token[
                    tokens[beam_idx, final_pos]
                ] & self.is_n_term_token[tokens[beam_idx, final_pos - 1]]
                # N-terminal modifications occur at an internal position.
                mask = torch.arange(tokens.shape[1], device=device)[None, :] <= (
                    final_pos[:, None] - 1
                )
                internal_mods = (
                    self._is_n_term[tokens] & mask
                ).any(dim=1)
                discarded_beams |= (multiple_mods | internal_mods)
        
        prefix = tokens[:, : step + 1]
        active_mask = (prefix != stop_token) & (prefix != 0)
        peptide_len = active_mask.sum(dim=1)
        peptide_masses = (
            self.idx2masses[prefix] * active_mask
        ).sum(dim=1) + self.peptide_mass_calculator.h2o

        discarded_beams |= ends_stop_token & (peptide_len < self.min_length) # min peptide length

        considered = ~discarded_beams
        if not considered.any():
            beam_fits_precursor = torch.zeros(
                n_beams_total,
                dtype=torch.bool,
                device=device
            )
            return finished_beams, beam_fits_precursor, discarded_beams

        precursor_charge = precursors[considered, 1].to(torch.long)
        precursor_mz = precursors[considered, 2]
        isotope_offsets = (
            torch.arange(
                self.isotope_error_range[0],
                self.isotope_error_range[1] + 1,
                dtype=torch.float64,
                device=device,
            )
            * 1.00335
            / precursor_charge[:, None]
        )
        target_mz = precursor_mz[:, None] - isotope_offsets
        considered_masses = peptide_masses[considered]
        calc_mz = considered_masses / precursor_charge + self.peptide_mass_calculator.proton
        delta_ppm = (calc_mz[:, None] - target_mz) / precursor_mz[:, None] * 1e6
        matches_current = (delta_ppm.abs() < self.precursor_mass_tol).any(dim=1)
        beam_fits_precursor = torch.zeros(
            n_beams_total, dtype=torch.bool, device=device
        )
        stop_considered = ends_stop_token & considered
        beam_fits_precursor[stop_considered] = matches_current[stop_considered[considered]]

        active = considered & ~ends_stop_token
        if active.any():
            active_masses = peptide_masses[active]
            active_charge = precursors[active, 1].to(torch.long)
            active_mz = precursors[active, 2]
            active_isotope_offsets = (
                torch.arange(
                    self.isotope_error_range[0],
                    self.isotope_error_range[1] + 1,
                    dtype=torch.float64,
                    device=device,
                )
                * 1.00335
                / active_charge[:, None]
            )
            active_target_mz = active_mz[:, None] - active_isotope_offsets
            neg_masses = active_masses[:, None] + self.idx2masses[self.is_aa_neg_token][None, :]
            neg_calc_mz = neg_masses / active_charge[:, None] + self.peptide_mass_calculator.proton
            neg_delta_ppm = (
                neg_calc_mz[:, :, None] - active_target_mz[:, None, :]
            ) / active_mz[:, None, None] * 1e6
            exceeds_neg = (neg_delta_ppm > self.precursor_mass_tol).all(dim=2)
            finish_from_exceed = exceeds_neg.any(dim=1)
            finished_beams[active] |= finish_from_exceed

        return finished_beams, beam_fits_precursor, discarded_beams

    def _write_history(
        self,
        tokens: torch.Tensor,
        scores: torch.Tensor,
        step: int,
        beams_to_cache: torch.Tensor,
        beam_fits_precursor: torch.Tensor,
        history_tokens: torch.Tensor,
        history_raw_scores: torch.Tensor,
        history_mass_fits: torch.Tensor,
        history_mask: torch.Tensor,
        batch: int,
        beam: int,
    ) -> None:
        vocab = scores.shape[-1]
        tokens_bsl = tokens.view(batch, beam, -1)[:, :, : step + 1]
        raw_scores = scores[:, :step + 1, :].view(batch, beam, step + 1, vocab)
        raw_scores = raw_scores.gather(
            3,
            tokens_bsl.unsqueeze(-1)
        ).squeeze(-1)

        write_mask = beams_to_cache.view(batch, beam, 1)
        history_tokens[:, :, step, : step + 1] = torch.where(
            write_mask,
            tokens_bsl,
            history_tokens[:, :, step, : step + 1],
        )
        history_raw_scores[:, :, step, : step + 1] = torch.where(
            write_mask,
            raw_scores,
            history_raw_scores[:, :, step, : step + 1],
        )
        history_mass_fits[:, :, step] = torch.where(
            beams_to_cache.view(batch, beam),
            beam_fits_precursor.view(batch, beam),
            history_mass_fits[:, :, step],
        )
        history_mask[:, :, step] = torch.where(
            beams_to_cache.view(batch, beam),
            torch.ones_like(history_mask[:, :, step]),
            history_mask[:, :, step],
        )

    def _get_top_peptide_from_history(
        self,
        history_tokens: torch.Tensor,
        history_raw_scores: torch.Tensor,
        history_mass_fits: torch.Tensor,
        history_mask: torch.Tensor,
        precursors: torch.Tensor
    ):
        batch, beam, length, _ = history_tokens.shape
        device = history_tokens.device

        # Flatten history over beams and decoding steps.
        flat_tokens = history_tokens.view(batch, beam * length, length)
        flat_raw = history_raw_scores.view(batch, beam * length, length)
        flat_fits = history_mass_fits.view(batch, beam * length)
        flat_mask = history_mask.view(batch, beam * length)

        # Decoding step index for each history slot.
        step_idx = torch.arange(length, device=device).view(1, 1, length)
        flat_step = step_idx.expand(batch, beam, length).reshape(batch, beam * length)
        
        # The last real token is at position `step`.
        last_token = flat_tokens.gather(2, flat_step.unsqueeze(-1)).squeeze(-1)
        has_stop = last_token == self.stop_token

        # Peptide score: mean of raw token scores. If no stop token was
        # predicted, include an explicit 0 (the padded position beyond `step`).
        denom = flat_step + 1 + (~has_stop).long()
        raw_sum = flat_raw.sum(dim=-1)
        model_scores = raw_sum / denom.float()
        # Apply the original precursor-mass-fit penalty.
        raw_mean_scores = model_scores.clone()
        model_scores = model_scores - (~flat_fits).float()
        model_scores = model_scores.masked_fill(~flat_mask, -1e9)

        best_idx = model_scores.argmax(dim=1)

        if self.collect_analysis:
            self._collect_analysis_records(
                flat_tokens,
                flat_step,
                flat_raw,
                flat_mask,
                flat_fits,
                has_stop,
                raw_mean_scores,
                precursors,
            )

        for i in range(batch):
            idx = best_idx[i].item()
            if not flat_mask[i, idx]:
                yield []
                continue

            step = flat_step[i, idx].item()
            stop = has_stop[i, idx].item()
            # aa_input length is `step+1` when a stop token was emitted and
            # `step+2` otherwise (the extra 0 is already padded in raw scores).
            aa_len = step + 1 + (0 if stop else 1)
            aa_input = flat_raw[i, idx, :aa_len]
            peptide_score = model_scores[i, idx].item()
            aa_scores = ((aa_input + model_scores[i, idx]) / 2).cpu().numpy()
            # Drop the trailing stop token or the explicit appended 0.
            aa_scores = aa_scores[:-1]

            pred_tokens = flat_tokens[i, idx, : step + 1]
            if stop:
                pred_tokens = pred_tokens[:-1]

            pred_peptide = "".join(self.decoder.detokenize(pred_tokens))
            if self.decoder.reverse:
                aa_scores = aa_scores[::-1]

            yield [
                (
                    peptide_score,
                    aa_scores,
                    pred_peptide,
                )
            ]

    def _collect_analysis_records(
        self,
        flat_tokens: torch.Tensor,
        flat_step: torch.Tensor,
        flat_raw: torch.Tensor,
        flat_mask: torch.Tensor,
        flat_fits: torch.Tensor,
        has_stop: torch.Tensor,
        raw_mean_scores: torch.Tensor,
        precursors: torch.Tensor,
    ) -> None:
        """
        Buffer the full beam-search candidate history for offline analysis.

        For every spectrum, one "spectrum"-level record is stored (precursor
        charge and m/z; ground truth and spectrum id are attached by the
        caller), plus one "candidate"-level record per finished beam in the
        history: peptide sequence, raw model score (mean per-token softmax
        probability), precursor-fit flag, ppm error, and per-token
        probabilities. Only raw quantities are stored; pool statistics and
        selection-rule scores are derived offline. Records carry the
        batch-local spectrum index in ``batch_i``; the caller is responsible
        for mapping it to spectrum identifiers. Selection is unaffected.
        """
        batch = raw_mean_scores.shape[0]
        length = flat_tokens.shape[-1]

        # Per-candidate precursor mass error, computed from token masses.
        active_mask = (flat_tokens != 0) & (flat_tokens != self.stop_token)
        peptide_masses = (
            self.idx2masses[flat_tokens] * active_mask
        ).sum(dim=-1) + self.peptide_mass_calculator.h2o
        precursor_charge = precursors[:, 1].to(torch.long).unsqueeze(1)
        precursor_mz = precursors[:, 2].unsqueeze(1)
        target_mass = (
            precursor_mz - self.decoder._peptide_mass.proton
        ) * precursor_charge
        ppm_errors = (
            torch.abs(peptide_masses - target_mass)
            / target_mass.clamp_min(1e-8)
            * 1e6
        )

        for i in range(batch):
            self.analysis_records.append(
                {
                    "record": "spectrum",
                    "batch_i": i,
                    "charge": float(precursors[i, 1].item()),
                    "precursor_mz": float(precursors[i, 2].item()),
                }
            )

            sel = flat_mask[i].nonzero().squeeze(-1)
            if sel.numel() == 0:
                continue
            sel_np = sel.cpu().numpy()
            toks = flat_tokens[i, sel].cpu().numpy()
            raw_toks = flat_raw[i, sel].cpu().numpy()
            steps = flat_step[i, sel].cpu().numpy()
            stops = has_stop[i, sel].cpu().numpy()
            fits = flat_fits[i, sel].cpu().numpy()
            raw = raw_mean_scores[i, sel].cpu().numpy()
            ppm = ppm_errors[i, sel].float().cpu().numpy()
            for r in range(len(sel)):
                step = int(steps[r])
                tok_row = toks[r, : step + 1]
                if stops[r]:
                    tok_row = tok_row[:-1]
                peptide = "".join(
                    self.decoder.detokenize(torch.as_tensor(tok_row))
                )
                # Per-token probabilities, excluding the trailing stop token
                # or the explicit padded 0 for mass-terminated candidates.
                aa_len = step + 1 + (0 if stops[r] else 1)
                score_row = raw_toks[r, :aa_len][:-1]
                # Match detokenize (and the legacy aa_scores convention):
                # report scores in N->C peptide order for a reverse decoder.
                if self.decoder.reverse:
                    score_row = score_row[::-1]
                tok_scores = ",".join(
                    map("{:.8g}".format, score_row)
                )
                cand = int(sel_np[r])
                self.analysis_records.append(
                    {
                        "record": "candidate",
                        "batch_i": i,
                        "cand": cand,
                        "beam_slot": cand // length,
                        "step": step,
                        "peptide": peptide,
                        "has_stop": bool(stops[r]),
                        "fits_precursor": bool(fits[r]),
                        "score_raw": float(raw[r]),
                        "ppm_error": float(ppm[r]),
                        "token_scores": tok_scores,
                    }
                )

    def drain_analysis_records(self) -> List[Dict]:
        """Return and clear the buffered analysis records."""
        records = self.analysis_records
        self.analysis_records = []
        return records

    def _get_topk_beams(
        self,
        tokens: torch.tensor,
        scores: torch.tensor,
        finished_beams: torch.tensor,
        batch: int,
        step: int
    ):
        beam = self.n_beams  # S
        vocab = self.decoder.vocab_size + 1  # V

        tokens = einops.rearrange(
            tokens,
            "(B S) L -> B L S",
            S=beam
        )
        scores = einops.rearrange(
            scores,
            "(B S) L V -> B L V S",
            S=beam
        )
        # 
        prev_tokens = einops.repeat(
            tokens[:, :step, :],
            "B L S -> B L V S",
            V=vocab
        )

        # Get the previous tokens and scores.
        prev_scores = torch.gather(
            scores[:, :step, :, :],
            dim=2,
            index=prev_tokens
        )
        prev_scores = einops.repeat(
            prev_scores[:, :, 0, :],
            "B L S -> B L (V S)",
            V=vocab
        )

        # Get scores for all possible beams at this step.
        step_scores = torch.zeros(batch, step + 1, beam * vocab).type_as(scores)
        step_scores[:, :step, :] = prev_scores
        step_scores[:, step, :] = einops.rearrange(
            scores[:, step, :, :],
            "B V S -> B (V S)"
        )

        finished_mask = einops.repeat(
            finished_beams,
            "(B S) -> B (V S)",
            S=beam,
            V=vocab
        ).clone()

        finished_mask[:, :beam] = True
        _, top_idx = torch.topk(
            step_scores.nanmean(dim=1) * (~finished_mask).float(),
            beam
        )
        device = tokens.device
        v_idx = (top_idx // beam).to(torch.long)
        s_idx = (top_idx % beam).to(torch.long)
        s_idx_flat = einops.rearrange(s_idx, "B S -> (B S)")
        b_idx = einops.repeat(
            torch.arange(batch, device=device),
            "B -> (B S)",
            S=beam
        )
        tokens[:, :step, :] = einops.rearrange(
            prev_tokens[b_idx, :, 0, s_idx_flat],
            "(B S) L -> B L S",
            S=beam
        )
        tokens[:, step, :] = v_idx
        scores[:, : step + 1, :, :] = einops.rearrange(
            scores[b_idx, : step + 1, :, s_idx_flat],
            "(B S) L V -> B L V S",
            S=beam
        )
        scores = einops.rearrange(
            scores,
            "B L V S -> (B S) L V"
        )
        tokens = einops.rearrange(
            tokens,
            "B L S -> (B S) L"
        )
        return tokens, scores

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The forward learning step.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all of the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.
        sequences : List[str] of length n_spectra
            The partial peptide sequences to predict.

        Returns
        -------
        scores : torch.Tensor of shape (n_spectra, length, n_amino_acids)
            The individual amino acid scores for each prediction.
        tokens : torch.Tensor of shape (n_spectra, length)
            The predicted tokens for each spectrum.
        """
        clipSpectEncoderOutput,masks = self.encoder(spectra,precursors)
        clipPepEncoderOutput = self.pepEncoder(sequences,precursors)
        return self.decoder(sequences, precursors, clipSpectEncoderOutput,masks),clipSpectEncoderOutput,clipPepEncoderOutput

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        *args,
        mode: str = "train",
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences as torch Tensors.
        mode : str
            Logging key to describe the current stage.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        predAndtruth , clipSpectEncoderOutput, clipPepEncoderOutput = self._forward_step(*batch)
        pred,truth = predAndtruth

        pkt = clipSpectEncoderOutput
        tgt = clipPepEncoderOutput

        pkt = torch.transpose(pkt,1,2)
        ratiospkt = torch.matmul(self.global_spectrum, pkt)
        ratiospkt = torch.softmax(ratiospkt,dim = 2)
        pkt = torch.transpose(pkt,1,2)
        pkt = torch.matmul(ratiospkt,pkt)
        pkt_features = pkt.squeeze(1)

        tgt = torch.transpose(tgt,1,2)
        ratiostgt = torch.matmul(self.global_peptide, tgt)
        ratiostgt = torch.softmax(ratiostgt,dim = 2)
        tgt = torch.transpose(tgt,1,2)
        tgt = torch.matmul(ratiostgt,tgt)
        tgt_features = tgt.squeeze(1)

        pkt_features = pkt_features / pkt_features.norm(dim = -1, keepdim = True)
        tgt_features = tgt_features / tgt_features.norm(dim = -1, keepdim = True)

        logit_scale = self.logit_scale.exp()
        logits_per_spec = logit_scale * pkt_features @ tgt_features.t()
        logits_per_tgt = logits_per_spec.t()

        labels = torch.arange(logits_per_tgt.size(0)).to(self.device)
        spec_loss = F.cross_entropy(logits_per_spec,labels)
        tgt_loss = F.cross_entropy(logits_per_tgt,labels)

        loss_clip = (spec_loss + tgt_loss) / 2


        # Compute AA recall, AA precision and Pep recall in training step
        # Author: Sheng Xu
        # Date: 20230220
        tokens = torch.argmax(pred, axis=2)
        peptides_pred = []
        peptides_true = []
        for idx in range(tokens.size()[0]):
            tokens_true = truth[idx,:]
            tokens_true = self.decoder.detokenize(tokens_true)[1:]
            peptides_true.append(''.join(tokens_true))

            tokens_pred = tokens[idx,:]
            tokens_pred = self.decoder.detokenize(tokens_pred)
            if tokens_pred[0] == "$":
                    tokens_pred = tokens_pred[1:]  # Remove stop token.
            peptides_pred.append(tokens_pred)

        aa_precision, aa_recall, pep_recall = evaluate.aa_match_metrics(
            *evaluate.aa_match_batch(peptides_pred, peptides_true,
                                     self.decoder._peptide_mass.masses))
        rand = random.random()
        sampling_factor=0.8
        if(mode == "train"):
            sampling_factor=0.3
        if (rand < sampling_factor):
            peptides_pred_sample = []
            for tokenlist in peptides_pred:
                peptides_pred_sample.append(''.join(tokenlist))
            peptides_true_sample = peptides_true
            peptides_pair_list = list(zip(batch[1].cpu().numpy().tolist(),peptides_true_sample, peptides_pred_sample))
            peptides_pair = random.choices(peptides_pair_list, k=15)
            # print("peptides_pred",peptides_pred_sample)
            # print("peptides_true",peptides_true_sample)
            # print(aa_precision, aa_recall, pep_recall)
            if(not self.logger==None):
                self.logger.experiment[mode+"/peptides_pair"].append("Epoch: "+str(self.trainer.current_epoch)+str(peptides_pair))

            # self.log(mode+"/peptides_true", str(peptides_true_sample))
            # self.log(mode+"/peptides_pred", str(peptides_pred_sample))
        if (mode == "train"):
            log_args = dict(on_step=False, on_epoch=True, sync_dist=True, add_dataloader_idx=False)
            self.log("train/aa_precision", aa_precision, **log_args)
            self.log("train/aa_recall", aa_recall, **log_args)
            self.log("train/pep_recall", pep_recall, **log_args)
        if (mode == "valid" and self.n_beams==0):
            log_args = dict(on_step=False, on_epoch=True, sync_dist=True, add_dataloader_idx=False)
            self.log("valid/aa_precision", aa_precision, **log_args)
            self.log("valid/aa_recall", aa_recall, **log_args)
            self.log("valid/pep_recall", pep_recall, **log_args)
        if (mode == "test" and self.n_beams==0):
            log_args = dict(on_step=False, on_epoch=True, sync_dist=True, add_dataloader_idx=False)
            self.log("test/aa_precision", aa_precision, **log_args)
            self.log("test/aa_recall", aa_recall, **log_args)
            self.log("test/pep_recall", pep_recall, **log_args)
            

        pred = pred[:, :-1, :].reshape(-1, self.decoder.vocab_size + 1)
        loss = self.celoss(pred, truth.flatten())

        
        if (mode == "train"):
            if(not self.logger==None):
                self.logger.experiment["train_CELoss_step"].append(loss.detach())
                self.logger.experiment["train_CLIPCELoss_step"].append(loss_clip.detach())
            self.log(
                "train/CELoss",
                loss.detach(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                add_dataloader_idx=False
            )
        if loss_clip < 0.1 :
            return loss + 0 * loss_clip
        return 0.9 * loss + 0.1 * loss_clip

    def validation_step(self, batch, batch_idx=None, dataloader_idx=None) -> torch.Tensor:
        """
        A single validation step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        
        if (dataloader_idx==None): dataloader_idx=0
        key = "valid" if dataloader_idx==0 else "test"
        # Record the loss.
        loss = self.training_step(batch, mode=key)
        self.log(
            "valid/CELoss" if dataloader_idx==0 else "test/CELoss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            add_dataloader_idx=False
        )

        # Calculate and log amino acid and peptide match evaluation metrics from
        # the predicted peptides.

        if(self.n_beams>0):
            peptides_pred_raw, aa_scores = self.forward(batch[0], batch[1])

            aa_scores = aa_scores.max(dim=2).values
            # aa_scores = torch.nanmean(aa_scores,dim=1)

            # FIXME: Temporary fix to skip predictions with multiple stop tokens.
            peptides_pred, peptides_true = [], []
            for peptide_pred, peptide_true in zip(peptides_pred_raw, batch[2]):
                if len(peptide_pred) > 0:
                    if peptide_pred[0] == "$":
                        peptide_pred = peptide_pred[1:]  # Remove stop token.
                    if "$" not in peptide_pred and len(peptide_pred) > 0:
                        peptides_pred.append(peptide_pred)
                        peptides_true.append(peptide_true)

            import re

            # char = "M+15.995"
            # numChar = 0.0000000000001
            # numTrue = 0
            # numMO = 0

            # for i in range(len(peptides_pred)):
            #     pred = peptides_pred[i]
            #     true = peptides_true[i]
            #     if isinstance(peptides_pred[i], str):
            #         pred = re.split(r"(?<=.)(?=[A-Z])", peptides_pred[i])
            #     if isinstance(peptides_true[i], str):
            #         true = re.split(r"(?<=.)(?=[A-Z])", peptides_true[i])

            #     matches,_ = evaluate.aa_match(pred,true,self.decoder._peptide_mass.masses)
            #     with open("./matches2.txt",'a') as f:
            #         # for x in range(len(pred)):
            #         f.write(str(float(_)) + "\n")
                        # if not torch.isnan(aa_scores[i][x]):
                        #     f.write(str(float(matches[x])) + " " + str(aa_scores[i][x].item()) + "\n")

            
            #     for j, c in enumerate(true):
            #         if c == char:
            #             numChar += 1
            #             if j < len(pred):
            #                 if(pred[j] == char):
            #                     numTrue += 1
            #                 if(pred[j] == "F"):
            #                     numMO += 1

            # F_precision = numTrue / numChar
            # F2M_prob = numMO / numChar

            aa_precision, aa_recall, pep_recall = evaluate.aa_match_metrics(
                *evaluate.aa_match_batch(peptides_pred, peptides_true,
                                         self.decoder._peptide_mass.masses))
            log_args = dict(on_step=False, on_epoch=True, sync_dist=True, add_dataloader_idx=False)
            # self.log("{}/M_precision".format(key), F_precision, **log_args)
            # self.log("{}/M2Fprob".format(key), F2M_prob, **log_args)
            self.log("{}/aa_precision".format(key), aa_precision, **log_args)
            self.log("{}/aa_recall".format(key), aa_recall, **log_args)
            self.log("{}/pep_recall".format(key), pep_recall, **log_args)

        return loss

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]], torch.Tensor]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        spectrum_idx : torch.Tensor
            The spectrum identifiers.
        precursors : torch.Tensor
            Precursor information for each spectrum.
        peptides : List[List[str]]
            The predicted peptide sequences for each spectrum.
        aa_scores : torch.Tensor of shape (n_spectra, length, n_amino_acids)
            The individual amino acid scores for each prediction.
        """
        peptides, aa_scores = self.forward(batch[0], batch[1])
        # with open("./mouse_layer1.txt",'a') as f:
        #     for i,pep in enumerate(peptides):
        #         # print(batch[2][i],":",''.join(pep[1:])+"\n")
        #         # f.write(str(batch[2][i])+":"+''.join(pep[1:])+"\n")
        #         for x in batch[0][0,:,0]:
        #             f.write(str(float(x))+" ")
        #         f.write("\n")
                # f.write(str() + "\n")
                # print(batch[2][i],":",''.join(pep[1:]))
        return batch[2], batch[1], peptides, aa_scores

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        train_loss = self.trainer.callback_metrics["train/CELoss"].detach()

        self._history[-1]["train"] = train_loss
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics
        logger.info(callback_metrics)
        # metrics = {
        #     "epoch": self.trainer.current_epoch,
        #     "valid": callback_metrics["valid/CELoss"].detach(),
        #     "valid_aa_precision":
        #     callback_metrics["valid/aa_precision"].detach(),
        #     "valid_aa_recall": callback_metrics["valid/aa_recall"].detach(),
        #     "valid_pep_recall": callback_metrics["valid/pep_recall"].detach(),
        #     "test": callback_metrics["test/CELoss"].detach(),
        #     "test_aa_precision":
        #     callback_metrics["test/aa_precision"].detach(),
        #     "test_aa_recall": callback_metrics["test/aa_recall"].detach(),
        #     "test_pep_recall": callback_metrics["test/pep_recall"].detach(),
        # }
        # self._history.append(metrics)
        # self._log_history()

    def on_predict_epoch_end(
        self, results: List[List[Tuple[np.ndarray, List[str],
                                       torch.Tensor]]]) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        if self.out_writer is None:
            return
        for batch in results:
            for step in batch:
                for spectrum_i, precursor, aa_tokens, aa_scores in zip(*step):
                    # Get peptide sequence, amino acid and peptide-level
                    # confidence scores to write to output file.
                    (
                        peptide,
                        aa_tokens,
                        peptide_score,
                        aa_scores,
                    ) = self._get_output_peptide_and_scores(
                        aa_tokens, aa_scores)
                    # Compare the experimental vs calculated precursor m/z.
                    _, precursor_charge, precursor_mz = precursor
                    precursor_charge = int(precursor_charge.item())
                    precursor_mz = precursor_mz.item()
                    try:
                        calc_mz = self.peptide_mass_calculator.mass(
                            aa_tokens, precursor_charge)
                        delta_mass_ppm = [
                            _calc_mass_error(
                                calc_mz,
                                precursor_mz,
                                precursor_charge,
                                isotope,
                            ) for isotope in range(
                                self.isotope_error_range[0],
                                self.isotope_error_range[1] + 1,
                            )
                        ]
                        is_within_precursor_mz_tol = any(
                            abs(d) < self.precursor_mass_tol
                            for d in delta_mass_ppm)
                    except KeyError:
                        calc_mz, is_within_precursor_mz_tol = np.nan, False
                    # Subtract one if the precursor m/z tolerance is violated.
                    if not is_within_precursor_mz_tol:
                        peptide_score -= 1

                    self.out_writer.psms.append((
                        peptide,
                        spectrum_i,
                        peptide_score,
                        precursor_charge,
                        precursor_mz,
                        calc_mz,
                        aa_scores,
                    ), )

    def _format_prediction(
            self, aa_tokens: List[str],
            aa_scores: torch.Tensor,
            precursor: torch.Tensor) -> Tuple[str, float, np.ndarray]:
        """
        Format a single prediction into peptide string, peptide score, and aa scores.

        Applies the same precursor m/z tolerance penalty as during prediction.
        """
        # Omit stop token.
        aa_tokens = aa_tokens[1:] if self.decoder.reverse else aa_tokens[:-1]
        peptide = "".join(aa_tokens)

        if len(peptide) == 0:
            return "", np.nan, np.array([])

        step = -1 if self.decoder.reverse else 1
        top_aa_scores = [
            aa_score[self.decoder._aa2idx[aa_token]].item()
            for aa_score, aa_token in zip(aa_scores, aa_tokens[::step])
        ][::step]

        peptide_score = _aa_to_pep_score(top_aa_scores)

        # Compare the experimental vs calculated precursor m/z.
        _, precursor_charge, precursor_mz = precursor
        precursor_charge = int(precursor_charge.item())
        precursor_mz = precursor_mz.item()
        try:
            calc_mz = self.peptide_mass_calculator.mass(
                aa_tokens, precursor_charge)
            delta_mass_ppm = [
                _calc_mass_error(
                    calc_mz,
                    precursor_mz,
                    precursor_charge,
                    isotope,
                ) for isotope in range(
                    self.isotope_error_range[0],
                    self.isotope_error_range[1] + 1,
                )
            ]
            is_within_precursor_mz_tol = any(
                abs(d) < self.precursor_mass_tol
                for d in delta_mass_ppm)
        except KeyError:
            is_within_precursor_mz_tol = False
        if not is_within_precursor_mz_tol:
            peptide_score -= 1

        return peptide, peptide_score, np.array(top_aa_scores)

    def _get_output_peptide_and_scores(
            self, aa_tokens: List[str],
            aa_scores: torch.Tensor) -> Tuple[str, List[str], float, str]:
        """
        Get peptide to output, amino acid and peptide-level confidence scores.

        Parameters
        ----------
        aa_tokens : List[str]
            Amino acid tokens of the peptide sequence.
        aa_scores : torch.Tensor
            Amino acid-level confidence scores for the predicted sequence.

        Returns
        -------
        peptide : str
            Peptide sequence.
        aa_tokens : List[str]
            Amino acid tokens of the peptide sequence.
        peptide_score : str
            Peptide-level confidence score.
        aa_scores : str
            Amino acid-level confidence scores for the predicted sequence.
        """
        # Omit stop token.
        aa_tokens = aa_tokens[1:] if self.decoder.reverse else aa_tokens[:-1]
        peptide = "".join(aa_tokens)

        # If this is a non-finished beam (after exceeding `max_length`), return
        # a dummy (empty) peptide and NaN scores.
        if len(peptide) == 0:
            aa_tokens = []

        # Take scores corresponding to the predicted amino acids. Reverse tokens
        # to correspond with correct amino acids as needed.
        step = -1 if self.decoder.reverse else 1
        top_aa_scores = [
            aa_score[self.decoder._aa2idx[aa_token]].item()
            for aa_score, aa_token in zip(aa_scores, aa_tokens[::step])
        ][::step]

        # Get peptide-level score from amino acid-level scores.
        peptide_score = _aa_to_pep_score(top_aa_scores)
        aa_scores = ",".join(list(map("{:.5f}".format, top_aa_scores)))
        return peptide, aa_tokens, peptide_score, aa_scores

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) > 0 and len(self._history[-1]) == 6:
            if len(self._history) == 1:
                logger.info(
                    "Epoch\tTrain loss\tValid loss\tAA precision\tAA recall\t"
                    "Peptide recall")
            metrics = self._history[-1]
            if metrics["epoch"] % self.n_log == 0:
                logger.info(
                    "%i\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f",
                    metrics["epoch"] + 1,
                    metrics.get("train", np.nan),
                    metrics.get("valid", np.nan),
                    metrics.get("valid_aa_precision", np.nan),
                    metrics.get("valid_aa_recall", np.nan),
                    metrics.get("valid_pep_recall", np.nan),
                )
                if self.tb_summarywriter is not None:
                    for descr, key in [
                        ("loss/train_crossentropy_loss", "train"),
                        ("loss/dev_crossentropy_loss", "valid"),
                        ("eval/dev_aa_precision", "valid_aa_precision"),
                        ("eval/dev_aa_recall", "valid_aa_recall"),
                        ("eval/dev_pep_recall", "valid_pep_recall"),
                    ]:
                        self.tb_summarywriter.add_scalar(
                            descr,
                            metrics.get(key, np.nan),
                            metrics["epoch"] + 1,
                        )

    def configure_optimizers(
        self, ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)

        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(optimizer,
                                             warmup=self.warmup_iters,
                                             max_iters=self.max_iters)
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def on_before_optimizer_step(self, optimizer, optimizer_idx):
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        # if(total_norm > 1000):
        #     self.zero_grad()
        if(not self.logger==None):
            self.logger.experiment["/grad_norm_before_clip"].append(total_norm)
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        total_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        if(not self.logger==None):
            self.logger.experiment["/grad_norm_after_clip"].append(total_norm)
            
    def on_after_backward(self) -> None:
        valid_gradients = True
        for name, param in self.named_parameters():
            if param.grad is not None:
                valid_gradients = not (torch.isnan(param.grad).any() or torch.isinf(param.grad).any())
                if not valid_gradients:
                    break

        if not valid_gradients:
            logger.warning(f'detected inf or nan values in gradients. not updating model parameters')
            self.zero_grad()

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm up followed by cosine shaped decay.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup : int
        The number of warm up iterations.
    max_iters : torch.optim
        The total number of iterations.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup: int,
                 max_iters: int):
        self.warmup, self.max_iters = warmup, max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):

        # Cosine annealing after a constant period
        # Author: Sheng Xu
        # Date: 20230214

        decay=self.warmup/self.max_iters
        if epoch <= self.warmup:
            lr_factor = 1 * (epoch / self.warmup)
        else:
            lr_factor = 0.5 * (1 + np.cos(np.pi * (
                (epoch - (decay * self.max_iters)) / ((1-decay) * self.max_iters))))


        return lr_factor


def _calc_mass_error(calc_mz: float,
                     obs_mz: float,
                     charge: int,
                     isotope: int = 0) -> float:
    """
    Calculate the mass error in ppm between the theoretical m/z and the observed
    m/z, optionally accounting for an isotopologue mismatch.

    Parameters
    ----------
    calc_mz : float
        The theoretical m/z.
    obs_mz : float
        The observed m/z.
    charge : int
        The charge.
    isotope : int
        Correct for the given number of C13 isotopes (default: 0).

    Returns
    -------
    float
        The mass error in ppm.
    """
    return (calc_mz - (obs_mz - isotope * 1.00335 / charge)) / obs_mz * 10**6


def _aa_to_pep_score(aa_scores: List[float]) -> float:
    """
    Calculate peptide-level confidence score from amino acid level scores.

    Parameters
    ----------
    aa_scores : List[float]
        Amino acid level confidence scores.

    Returns
    -------
    float
        Peptide confidence score.
    """
    return np.mean(aa_scores)
