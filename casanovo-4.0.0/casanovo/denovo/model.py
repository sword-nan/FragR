"""A de novo peptide sequencing model."""
import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import depthcharge.masses
import einops
import torch
import numpy as np
import lightning.pytorch as pl
from torch.utils.tensorboard import SummaryWriter
from depthcharge.components import ModelMixin, PeptideDecoder, SpectrumEncoder

from . import evaluate
from ..data import ms_io

logger = logging.getLogger("casanovo")

class Spec2Pep(pl.LightningModule, ModelMixin):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    max_length : int
        The maximum peptide length to decode.
    residues: Union[Dict[str, float], str]
        The amino acid dictionary and their masses. By default ("canonical) this
        is only the 20 canonical amino acids, with cysteine carbamidomethylated.
        If "massivekb", this dictionary will include the modifications found in
        MassIVE-KB. Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams: int
        Number of beams used during beam search decoding.
    top_match: int
        Number of PSMs to return for each spectrum.
    n_log : int
        The number of epochs to wait between logging messages.
    tb_summarywriter: Optional[str]
        Folder path to record performance metrics during training. If ``None``,
        don't use a ``SummaryWriter``.
    train_label_smoothing: float
        Smoothing factor when calculating the training loss.
    warmup_iters: int
        The number of warm up iterations for the learning rate scheduler.
    max_iters: int
        The total number of iterations for the learning rate scheduler.
    out_writer: Optional[str]
        The output writer for the prediction results.
    calculate_precision: bool
        Calculate the validation set precision during training.
        This is expensive.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        dropout: float = 0.0,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        residues: Union[Dict[str, float], str] = "canonical",
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_match: int = 1,
        temperature: float = 1.0,
        n_log: int = 10,
        tb_summarywriter: Optional[
            torch.utils.tensorboard.SummaryWriter
        ] = None,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        max_iters: int = 600_000,
        out_writer: Optional[ms_io.MztabWriter] = None,
        calculate_precision: bool = False,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Build the model.
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            residues=residues,
            max_charge=max_charge,
        )
        self.softmax = torch.nn.Softmax(2)
        self.celoss = torch.nn.CrossEntropyLoss(
            ignore_index=0, label_smoothing=train_label_smoothing
        )
        self.val_celoss = torch.nn.CrossEntropyLoss(ignore_index=0)
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.opt_kwargs = kwargs

        # Data properties.
        self.max_length = max_length
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.n_beams = n_beams
        self.top_match = top_match
        self.temperature = temperature
        # History-dump switch, enabled programmatically by the runner when a
        # dump path is requested (not a config-level parameter).
        self.collect_analysis = False
        self.analysis_records: List[Dict] = []

        self.peptide_mass_calculator = depthcharge.masses.PeptideMass(
            self.residues
        )
        self.stop_token = self.decoder._aa2idx["$"]

        # Precompute token-level information to speed up beam search validation.
        self._init_beam_search_helpers()

        # Logging.
        self.calculate_precision = calculate_precision
        self.n_log = n_log
        self._history = []
        if tb_summarywriter is not None:
            self.tb_summarywriter = SummaryWriter(tb_summarywriter)
        else:
            self.tb_summarywriter = tb_summarywriter

        # Output writer during predicting.
        self.out_writer = out_writer

    def _init_beam_search_helpers(self) -> None:
        """Precompute token masses and flags used during beam search."""
        device = self.encoder.device
        vocab_size = self.decoder.vocab_size + 1

        # Token mass lookup. Padding (0) and stop token ($) have zero mass.
        token_masses = torch.zeros(vocab_size, dtype=torch.float64, device=device)
        for aa, idx in self.decoder._aa2idx.items():
            if aa != "$":
                token_masses[idx] = self.peptide_mass_calculator.masses[aa]
        self.register_buffer("_token_masses", token_masses, persistent=False)

        # N-terminal modification tokens start with '+' or '-'.
        is_n_term = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        for aa, idx in self.decoder._aa2idx.items():
            if aa.startswith(("+", "-")):
                is_n_term[idx] = True
        self.register_buffer("_is_n_term", is_n_term, persistent=False)

        # Negative-mass tokens (excluding padding and stop).
        neg_masses = []
        neg_indices = []
        for aa, idx in self.decoder._aa2idx.items():
            if aa == "$":
                continue
            mass = self.peptide_mass_calculator.masses[aa]
            if mass < 0:
                neg_masses.append(mass)
                neg_indices.append(idx)
        self.register_buffer(
            "_neg_token_masses",
            torch.tensor(neg_masses, dtype=torch.float64, device=device)
            if neg_masses
            else torch.zeros(0, dtype=torch.float64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_neg_token_indices",
            torch.tensor(neg_indices, dtype=torch.long, device=device)
            if neg_indices
            else torch.zeros(0, dtype=torch.long, device=device),
            persistent=False,
        )

    def forward(
        self, spectra: torch.Tensor, precursors: torch.Tensor
    ) -> List[List[Tuple[float, np.ndarray, str, float]]]:
        """
        Predict peptide sequences for a batch of MS/MS spectra.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.

        Returns
        -------
        pred_peptides : List[List[Tuple[float, np.ndarray, str]]]
            For each spectrum, a list with the top peptide predictions. A
            peptide prediction consists of a tuple with the peptide score,
            the amino acid scores, and the predicted peptide sequence.
        """
        return self.beam_search_decode(
            spectra.to(self.encoder.device),
            precursors.to(self.decoder.device),
        )

    def beam_search_decode(
        self, spectra: torch.Tensor, precursors: torch.Tensor
    ) -> List[List[Tuple[float, np.ndarray, str, float]]]:
        """
        Beam search decoding of the spectrum predictions.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.

        Returns
        -------
        pred_peptides : List[List[Tuple[float, np.ndarray, str]]]
            For each spectrum, a list with the top peptide prediction(s). A
            peptide prediction consists of a tuple with the peptide score,
            the amino acid scores, and the predicted peptide sequence.
        """
        memories, mem_masks = self.encoder(spectra)

        # Sizes.
        batch = spectra.shape[0]  # B
        length = self.max_length + 1  # L
        vocab = self.decoder.vocab_size + 1  # V
        beam = self.n_beams  # S

        # Initialize scores and tokens.
        device = self.encoder.device
        scores = torch.full(
            size=(batch, length, vocab, beam), fill_value=torch.nan
        )
        scores = scores.type_as(spectra)
        tokens = torch.zeros(batch, length, beam, dtype=torch.long, device=device)

        # Create fixed-size history tensors for finished beams (similar to
        # RocNovo). Storing candidates as tensors allows vectorized final
        # selection and avoids per-step Python list growth.
        history_tokens = torch.full(
            (batch, beam, length, length), 0, dtype=torch.long, device=device
        )
        history_raw_scores = torch.full(
            (batch, beam, length, length), 0.0, dtype=torch.float32, device=device
        )
        history_mass_fits = torch.zeros(
            (batch, beam, length), dtype=torch.bool, device=device
        )
        history_mask = torch.zeros(
            (batch, beam, length), dtype=torch.bool, device=device
        )

        # Get the first prediction.
        pred, _ = self.decoder(None, precursors, memories, mem_masks)
        pred = pred / self.temperature
        tokens[:, 0, :] = torch.topk(pred[:, 0, :], beam, dim=1)[1]
        scores[:, :1, :, :] = einops.repeat(pred, "B L V -> B L V S", S=beam)

        # Keep the un-replicated precursors for final selection and for the
        # history dump (per spectrum).
        original_precursors = precursors.clone()

        # Make all tensors the right shape for decoding.
        precursors = einops.repeat(precursors, "B L -> (B S) L", S=beam)
        mem_masks = einops.repeat(mem_masks, "B L -> (B S) L", S=beam)
        memories = einops.repeat(memories, "B L V -> (B S) L V", S=beam)
        tokens = einops.rearrange(tokens, "B L S -> (B S) L")
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")

        # The main decoding loop.
        for step in range(0, self.max_length):
            # Terminate beams exceeding the precursor m/z tolerance and track
            # all finished beams (either terminated or stop token predicted).
            (
                finished_beams,
                beam_fits_precursor,
                discarded_beams,
            ) = self._finish_beams(tokens, precursors, step)
            # Cache peptide predictions from the finished beams (but not the
            # discarded beams) into fixed-size history tensors.
            self._write_history(
                tokens,
                scores,
                step,
                finished_beams & ~discarded_beams,
                beam_fits_precursor,
                history_tokens,
                history_raw_scores,
                history_mass_fits,
                history_mask,
                batch,
                beam,
            )

            # Stop decoding when all current beams have been finished.
            # Continue with beams that have not been finished and not discarded.
            finished_beams |= discarded_beams
            if finished_beams.all():
                break

            # Update the scores.
            scores[~finished_beams, : step + 2, :], _ = self.decoder(
                tokens[~finished_beams, : step + 1],
                precursors[~finished_beams, :],
                memories[~finished_beams, :, :],
                mem_masks[~finished_beams, :],
            )
            scores[~finished_beams, : step + 2, :] = (
                scores[~finished_beams, : step + 2, :] / self.temperature
            )
            # Find the top-k beams with the highest scores and continue decoding
            # those.
            tokens, scores = self._get_topk_beams(
                tokens,
                scores,
                finished_beams,
                batch,
                step + 1
            )

        # Return the peptide with the highest confidence score, within the
        # precursor m/z tolerance if possible.
        return list(
            self._get_top_peptide_from_history(
                history_tokens,
                history_raw_scores,
                history_mass_fits,
                history_mask,
                original_precursors,
            )
        )

    def _finish_beams(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Track all beams that have been finished, either by predicting the stop
        token or because they were terminated due to exceeding the precursor
        m/z tolerance.

        This implementation is fully vectorized over all beams to avoid the
        costly Python loop of the original implementation.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_spectra * n_beams, max_length)
            Predicted amino acid tokens for all beams and all spectra.
        precursors : torch.Tensor of shape (n_spectra * n_beams, 3)
            Precursor information for all beams.
        step : int
            Index of the current decoding step.

        Returns
        -------
        finished_beams : torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating whether the current beams have been
            finished.
        beam_fits_precursor: torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating if current beams are within precursor m/z
            tolerance.
        discarded_beams : torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating whether the current beams should be
            discarded.
        """
        device = tokens.device
        n_beams = tokens.shape[0]
        stop_token = self.stop_token

        # Beams with a stop token predicted in the current step can be finished.
        ends_stop_token = tokens[:, step] == stop_token
        finished_beams = ends_stop_token.clone()
        # Beams with a dummy token predicted in the current step can be
        # discarded.
        discarded_beams = tokens[:, step] == 0

        # Discard beams with invalid modification combinations (i.e. N-terminal
        # modifications occur multiple times or in internal positions).
        if step > 1:
            final_pos = torch.full(
                (n_beams,), step, dtype=torch.long, device=device
            )
            final_pos[ends_stop_token] = step - 1
            beam_idx = torch.arange(n_beams, device=device)
            # Multiple N-terminal modifications.
            multiple_mods = self._is_n_term[
                tokens[beam_idx, final_pos]
            ] & self._is_n_term[tokens[beam_idx, final_pos - 1]]
            # N-terminal modifications occur at an internal position.
            mask = torch.arange(tokens.shape[1], device=device)[None, :] <= (
                final_pos[:, None] - 1
            )
            internal_mods = (
                self._is_n_term[tokens] & mask
            ).any(dim=1)
            discarded_beams |= multiple_mods | internal_mods

        # Compute peptide lengths and masses for all beams in parallel.
        # Active tokens are non-padding and non-stop tokens up to the current
        # step. Peptide mass is invariant to the decoding direction.
        prefix = tokens[:, : step + 1]
        active_mask = (prefix != stop_token) & (prefix != 0)
        peptide_len = active_mask.sum(dim=1)
        peptide_masses = (
            self._token_masses[prefix] * active_mask
        ).sum(dim=1) + self.peptide_mass_calculator.h2o

        # Discard stop-token beams that don't meet the minimum peptide length.
        discarded_beams |= ends_stop_token & (
            peptide_len < self.min_peptide_len
        )

        # Compute precursor m/z tolerance for all beams that are not discarded.
        considered = ~discarded_beams
        if not considered.any():
            beam_fits_precursor = torch.zeros(
                n_beams, dtype=torch.bool, device=device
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

        # Current peptide masses for considered beams.
        considered_masses = peptide_masses[considered]
        calc_mz = considered_masses / precursor_charge + self.peptide_mass_calculator.proton
        delta_ppm = (calc_mz[:, None] - target_mz) / precursor_mz[:, None] * 1e6
        matches_current = (delta_ppm.abs() < self.precursor_mass_tol).any(dim=1)

        # For stop-token beams, record whether they fit the precursor mass.
        beam_fits_precursor = torch.zeros(
            n_beams, dtype=torch.bool, device=device
        )
        stop_considered = ends_stop_token & considered
        beam_fits_precursor[stop_considered] = matches_current[stop_considered[considered]]

        # For active beams (not stop, not discarded), finish only if adding a
        # negative-mass token still exceeds the precursor tolerance. This matches
        # the original implementation, which does NOT finish active beams solely
        # because their current mass matches the precursor.
        active = considered & ~ends_stop_token
        if active.any() and self._neg_token_masses.numel() > 0:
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

            # [N_active, N_neg]
            neg_masses = active_masses[:, None] + self._neg_token_masses[None, :]
            neg_calc_mz = neg_masses / active_charge[:, None] + self.peptide_mass_calculator.proton
            # [N_active, N_neg, N_isotopes]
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
    ):
        """
        Write finished beams into fixed-size history tensors.

        Storing candidates as tensors (similar to RocNovo) avoids per-step
        Python list growth and enables fully vectorized final selection.
        The update is performed with masked writes to avoid GPU->CPU
        synchronization from ``nonzero``.
        """
        # Compute raw token scores for all beams in one shot.
        vocab = scores.shape[-1]
        tokens_bsl = tokens.view(batch, beam, -1)[:, :, : step + 1]
        smx = torch.softmax(
            scores[:, : step + 1, :].view(batch, beam, step + 1, vocab),
            dim=-1,
        )
        raw_scores = smx.gather(
            3, tokens_bsl.unsqueeze(-1)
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

    def _get_topk_beams(
        self,
        tokens: torch.tensor,
        scores: torch.tensor,
        finished_beams: torch.tensor,
        batch: int,
        step: int,
    ) -> Tuple[torch.tensor, torch.tensor]:
        """
        Find the top-k beams with the highest scores and continue decoding
        those.

        Stop decoding for beams that have been finished.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_spectra * n_beams, max_length)
            Predicted amino acid tokens for all beams and all spectra.
         scores : torch.Tensor of shape
         (n_spectra *  n_beams, max_length, n_amino_acids)
            Scores for the predicted amino acid tokens for all beams and all
            spectra.
        finished_beams : torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating whether the current beams are ready for
            caching.
        batch: int
            Number of spectra in the batch.
        step : int
            Index of the next decoding step.

        Returns
        -------
        tokens : torch.Tensor of shape (n_spectra * n_beams, max_length)
            Predicted amino acid tokens for all beams and all spectra.
         scores : torch.Tensor of shape
         (n_spectra *  n_beams, max_length, n_amino_acids)
            Scores for the predicted amino acid tokens for all beams and all
            spectra.
        """
        beam = self.n_beams  # S
        vocab = self.decoder.vocab_size + 1  # V

        # Reshape to group by spectrum (B for "batch").
        tokens = einops.rearrange(tokens, "(B S) L -> B L S", S=beam)
        scores = einops.rearrange(scores, "(B S) L V -> B L V S", S=beam)

        # Get the previous tokens and scores.
        prev_tokens = einops.repeat(
            tokens[:, :step, :], "B L S -> B L V S", V=vocab
        )
        prev_scores = torch.gather(
            scores[:, :step, :, :], dim=2, index=prev_tokens
        )
        prev_scores = einops.repeat(
            prev_scores[:, :, 0, :], "B L S -> B L (V S)", V=vocab
        )

        # Get the scores for all possible beams at this step.
        step_scores = torch.zeros(batch, step + 1, beam * vocab).type_as(
            scores
        )
        step_scores[:, :step, :] = prev_scores
        step_scores[:, step, :] = einops.rearrange(
            scores[:, step, :, :], "B V S -> B (V S)"
        )

        # Mask out terminated beams. Include precursor m/z tolerance induced
        # termination.
        # TODO: `clone()` is necessary to get the correct output with n_beams=1.
        #   An alternative implementation using base PyTorch instead of einops
        #   might be more efficient.
        finished_mask = einops.repeat(
            finished_beams, "(B S) -> B (V S)", S=beam, V=vocab
        ).clone()
        # Mask out the index '0', i.e. padding token, by default.
        finished_mask[:, :beam] = True

        # Figure out the top K decodings.
        _, top_idx = torch.topk(
            step_scores.nanmean(dim=1) * (~finished_mask).float(), beam
        )
        # Unravel flat indices fully on GPU to avoid CPU round-trip.
        device = tokens.device
        v_idx = (top_idx // beam).to(torch.long)
        s_idx = (top_idx % beam).to(torch.long)
        s_idx_flat = einops.rearrange(s_idx, "B S -> (B S)")
        b_idx = einops.repeat(
            torch.arange(batch, device=device), "B -> (B S)", S=beam
        )

        # Record the top K decodings.
        tokens[:, :step, :] = einops.rearrange(
            prev_tokens[b_idx, :, 0, s_idx_flat], "(B S) L -> B L S", S=beam
        )
        tokens[:, step, :] = v_idx
        scores[:, : step + 1, :, :] = einops.rearrange(
            scores[b_idx, : step + 1, :, s_idx_flat], "(B S) L V -> B L V S", S=beam
        )
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")
        tokens = einops.rearrange(tokens, "B L S -> (B S) L")
        return tokens, scores

    def _get_top_peptide_from_history(
        self,
        history_tokens: torch.Tensor,
        history_raw_scores: torch.Tensor,
        history_mass_fits: torch.Tensor,
        history_mask: torch.Tensor,
        precursors: torch.Tensor,
    ) -> Iterable[List[Tuple[float, np.ndarray, str, float]]]:
        """
        Return the top peptide prediction for each spectrum from history tensors.

        This mirrors RocNovo's history-based selection: all finished beams are
        stored in fixed-size tensors and the final top-1 is chosen by vectorized
        operations over the entire candidate pool.
        """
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

        # Peptide score: mean of raw token scores. If no stop token was predicted,
        # include an explicit 0 (the padded position beyond `step`).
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
            # Amino-acid scores use the pre-penalty peptide score, matching the
            # original _aa_pep_score implementation.
            aa_scores = ((aa_input + model_scores[i, idx]) / 2).cpu().numpy()
            # Drop the trailing stop token or the explicit appended 0.
            aa_scores = aa_scores[:-1]

            pred_tokens = flat_tokens[i, idx, : step + 1]
            if stop:
                pred_tokens = pred_tokens[:-1]
            
            pred_peptide = "".join(self.decoder.detokenize(pred_tokens))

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
    ):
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
            self._token_masses[flat_tokens] * active_mask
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
                tok_scores = ",".join(
                    map("{:.8g}".format, raw_toks[r, :aa_len][:-1])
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

    def drain_analysis_records(self):
        """Return and clear the buffered analysis records."""
        records = self.analysis_records
        self.analysis_records = []
        return records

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
            such that all the spectra in the batch are the same length.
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
        return self.decoder(sequences, precursors, *self.encoder(spectra))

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
        pred, truth = self._forward_step(*batch)
        pred = pred[:, :-1, :].reshape(-1, self.decoder.vocab_size + 1)
        if mode == "train":
            loss = self.celoss(pred, truth.flatten())
        else:
            loss = self.val_celoss(pred, truth.flatten())
        self.log(
            f"{mode}_CELoss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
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
        # Record the loss.
        loss = self.training_step(batch, mode="valid")
        if not self.calculate_precision:
            return loss

        # Calculate and log amino acid and peptide match evaluation metrics from
        # the predicted peptides.
        peptides_pred, peptides_true = [], batch[2]
        for spectrum_preds in self.forward(batch[0], batch[1]):
            for _, _, pred in spectrum_preds:
                peptides_pred.append(pred)

        aa_precision, _, pep_precision = evaluate.aa_match_metrics(
            *evaluate.aa_match_batch(
                peptides_true,
                peptides_pred,
                self.decoder._peptide_mass.masses,
            )
        )
        log_args = dict(on_step=False, on_epoch=True, sync_dist=True)
        self.log(
            "Peptide precision at coverage=1",
            pep_precision,
            **log_args,
        )
        self.log(
            "AA precision at coverage=1",
            aa_precision,
            **log_args,
        )
        return loss

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        predictions: List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]
            Model predictions for the given batch of spectra containing spectrum
            ids, precursor information, peptide sequences as well as peptide
            and amino acid-level confidence scores.
        """
        predictions = []
        for (
            precursor_charge,
            precursor_mz,
            spectrum_i,
            spectrum_preds,
        ) in zip(
            batch[1][:, 1].cpu().detach().numpy(),
            batch[1][:, 2].cpu().detach().numpy(),
            batch[2],
            self.forward(batch[0], batch[1]),
        ):
            for peptide_score, aa_scores, peptide in spectrum_preds:
                predictions.append(
                    (
                        spectrum_i,
                        precursor_charge,
                        precursor_mz,
                        peptide,
                        peptide_score,
                        aa_scores,
                    )
                )

        return predictions

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        train_loss = self.trainer.callback_metrics["train_CELoss"].detach()
        metrics = {
            "step": self.trainer.global_step,
            "train": train_loss.item(),
        }
        self._history.append(metrics)
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics
        metrics = {
            "step": self.trainer.global_step,
            "valid": callback_metrics["valid_CELoss"].detach().item(),
        }

        if self.calculate_precision:
            metrics["valid_aa_precision"] = (
                callback_metrics["AA precision at coverage=1"].detach().item()
            )
            metrics["valid_pep_precision"] = (
                callback_metrics["Peptide precision at coverage=1"]
                .detach()
                .item()
            )
        self._history.append(metrics)
        self._log_history()

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        if self.out_writer is None:
            return
        # Triply nested lists: results -> batch -> step -> spectrum.
        for (
            spectrum_i,
            charge,
            precursor_mz,
            peptide,
            peptide_score,
            aa_scores,
        ) in outputs:
            if len(peptide) == 0:
                continue
            self.out_writer.psms.append(
                (
                    peptide,
                    tuple(spectrum_i),
                    peptide_score,
                    charge,
                    precursor_mz,
                    self.peptide_mass_calculator.mass(peptide, charge),
                    ",".join(list(map("{:.5f}".format, aa_scores))),
                ),
            )

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) == 0:
            return
        if len(self._history) == 1:
            header = "Step\tTrain loss\tValid loss\t"
            if self.calculate_precision:
                header += "Peptide precision\tAA precision"

            logger.info(header)
        metrics = self._history[-1]
        if metrics["step"] % self.n_log == 0:
            msg = "%i\t%.6f\t%.6f"
            vals = [
                metrics["step"],
                metrics.get("train", np.nan),
                metrics.get("valid", np.nan),
            ]

            if self.calculate_precision:
                msg += "\t%.6f\t%.6f"
                vals += [
                    metrics.get("valid_pep_precision", np.nan),
                    metrics.get("valid_aa_precision", np.nan),
                ]

            logger.info(msg, *vals)
            if self.tb_summarywriter is not None:
                for descr, key in [
                    ("loss/train_crossentropy_loss", "train"),
                    ("loss/val_crossentropy_loss", "valid"),
                    ("eval/val_pep_precision", "valid_pep_precision"),
                    ("eval/val_aa_precision", "valid_aa_precision"),
                ]:
                    metric_value = metrics.get(key, np.nan)
                    if not np.isnan(metric_value):
                        self.tb_summarywriter.add_scalar(
                            descr, metric_value, metrics["step"]
                        )

    def configure_optimizers(
        self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        optimizer = torch.optim.Adam(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer, warmup=self.warmup_iters, max_iters=self.max_iters
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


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

    def __init__(
        self, optimizer: torch.optim.Optimizer, warmup: int, max_iters: int
    ):
        self.warmup, self.max_iters = warmup, max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_iters))
        if epoch <= self.warmup:
            lr_factor *= epoch / self.warmup
        return lr_factor


def _calc_mass_error(
    calc_mz: float, obs_mz: float, charge: int, isotope: int = 0
) -> float:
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


def _aa_pep_score(
    aa_scores: np.ndarray, fits_precursor_mz: bool
) -> Tuple[np.ndarray, float]:
    """
    Calculate amino acid and peptide-level confidence score from the raw amino
    acid scores.

    The peptide score is the mean of the raw amino acid scores. The amino acid
    scores are the mean of the raw amino acid scores and the peptide score.

    Parameters
    ----------
    aa_scores : np.ndarray
        Amino acid level confidence scores.
    fits_precursor_mz : bool
        Flag indicating whether the prediction fits the precursor m/z filter.

    Returns
    -------
    aa_scores : np.ndarray
        The amino acid scores.
    peptide_score : float
        The peptide score.
    """
    peptide_score = np.mean(aa_scores)
    aa_scores = (aa_scores + peptide_score) / 2
    if not fits_precursor_mz:
        peptide_score -= 1
    return aa_scores, peptide_score
