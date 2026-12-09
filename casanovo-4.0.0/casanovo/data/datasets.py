"""A PyTorch Dataset class for annotated spectra."""
import re
from typing import Optional, Tuple

import depthcharge
import numpy as np
import spectrum_utils.spectrum as sus
import torch
from torch.utils.data import Dataset


# Mapping from MGF modification notation to Casanovo residue notation.
# Keys are (amino_acid, mod_mass_str) as they appear in MGF SEQ fields.
_AA_MOD_MAP = {
    ("C", "+57.02"): "C+57.021",
    ("M", "+15.99"): "M+15.995",
    ("N", "+.98"): "N+0.984",
    ("Q", "+.98"): "Q+0.984",
}

# N-terminal modifications (no preceding amino acid in MGF).
_NTERM_MOD_MAP = {
    "+42.01": "+42.011",
    "+43.01": "+43.006",
    "-17.03": "-17.027",
    "+25.98": "+43.006-17.027",
}


def normalize_peptide_sequence(peptide: str) -> str:
    """
    Normalize MGF peptide sequence modification notation to Casanovo residue
    notation.

    Examples
    --------
    >>> normalize_peptide_sequence("YGPHTM(+15.99)AGDDPTK")
    'YGPHTM+15.995AGDDPTK'
    >>> normalize_peptide_sequence("NMSN(+.98)GDVMK")
    'NMSN+0.984GDVMK'
    """
    # Replace modifications attached to amino acids.
    def _replace_aa_mod(match):
        aa = match.group(1)
        mass = match.group(2)
        key = (aa, mass)
        if key in _AA_MOD_MAP:
            return _AA_MOD_MAP[key]
        # If unmapped, leave as-is but log could be added later.
        return match.group(0)

    peptide = re.sub(
        r"([A-Z])\(([+-]?\d*\.?\d+)\)", _replace_aa_mod, peptide
    )

    # Replace N-terminal modifications at the start of the sequence.
    def _replace_nterm_mod(match):
        mass = match.group(1)
        return _NTERM_MOD_MAP.get(mass, match.group(0))

    peptide = re.sub(
        r"^\(([+-]?\d*\.?\d+)\)", _replace_nterm_mod, peptide
    )

    return peptide


# Opt-in interface: consumers that need the RAW (unpreprocessed) peak lists
# shipped alongside the model tensors (e.g. predict_async2 computes its
# intensity evidence on the full raw peak list, matching the offline
# IsoScore-Raw pipeline). Default off, so all other paths are unaffected.
_RETURN_RAW_PEAKS = False


def return_raw_peaks(flag: bool = True) -> None:
    """Have the annotated datasets also return the raw (m/z, intensity)
    arrays per spectrum."""
    global _RETURN_RAW_PEAKS
    _RETURN_RAW_PEAKS = flag


class SpectrumDataset(Dataset):
    """
    Parse and retrieve collections of MS/MS spectra.

    Parameters
    ----------
    spectrum_index : depthcharge.data.SpectrumIndex
        The MS/MS spectra to use as a dataset.
    n_peaks : Optional[int]
        The number of top-n most intense peaks to keep in each spectrum. `None`
        retains all peaks.
    min_mz : float
        The minimum m/z to include. The default is 140 m/z, in order to exclude
        TMT and iTRAQ reporter ions.
    max_mz : float
        The maximum m/z to include.
    min_intensity : float
        Remove peaks whose intensity is below `min_intensity` percentage of the
        base peak intensity.
    remove_precursor_tol : float
        Remove peaks within the given mass tolerance in Dalton around the
        precursor mass.
    random_state : Optional[int]
        The NumPy random state. ``None`` leaves mass spectra in the order they
        were parsed.
    """

    def __init__(
        self,
        spectrum_index: depthcharge.data.SpectrumIndex,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: Optional[int] = None,
    ):
        """Initialize a SpectrumDataset"""
        super().__init__()
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        self.rng = np.random.default_rng(random_state)
        self._index = spectrum_index

    def __len__(self) -> int:
        """The number of spectra."""
        return self.n_spectra

    def __getitem__(
        self, idx
    ) -> Tuple[torch.Tensor, float, int, Tuple[str, str]]:
        """
        Return the MS/MS spectrum with the given index.

        Parameters
        ----------
        idx : int
            The index of the spectrum to return.

        Returns
        -------
        spectrum : torch.Tensor of shape (n_peaks, 2)
            A tensor of the spectrum with the m/z and intensity peak values.
        precursor_mz : float
            The precursor m/z.
        precursor_charge : int
            The precursor charge.
        spectrum_id: Tuple[str, str]
            The unique spectrum identifier, formed by its original peak file and
            identifier (index or scan number) therein.
        """
        mz_array, int_array, precursor_mz, precursor_charge = self.index[idx]
        spectrum = self._process_peaks(
            mz_array, int_array, precursor_mz, precursor_charge
        )
        return (
            spectrum,
            precursor_mz,
            precursor_charge,
            self.get_spectrum_id(idx),
        )

    def get_spectrum_id(self, idx: int) -> Tuple[str, str]:
        """
        Return the identifier of the MS/MS spectrum with the given index.

        Parameters
        ----------
        idx : int
            The index of the MS/MS spectrum within the SpectrumIndex.

        Returns
        -------
        ms_data_file : str
            The peak file from which the MS/MS spectrum was originally parsed.
        identifier : str
            The MS/MS spectrum identifier, per PSI recommendations.
        """
        # Keep the HDF5 handle open across calls. The handle is lazily opened
        # by __getitem__ on first access and stays open for subsequent lookups,
        # avoiding the overhead of opening/closing the file for every spectrum.
        if self.index._handle is None:
            self.index.__enter__()
        return self.index.get_spectrum_id(idx)

    def _process_peaks(
        self,
        mz_array: np.ndarray,
        int_array: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
    ) -> torch.Tensor:
        """
        Preprocess the spectrum by removing noise peaks and scaling the peak
        intensities.

        Parameters
        ----------
        mz_array : numpy.ndarray of shape (n_peaks,)
            The spectrum peak m/z values.
        int_array : numpy.ndarray of shape (n_peaks,)
            The spectrum peak intensity values.
        precursor_mz : float
            The precursor m/z.
        precursor_charge : int
            The precursor charge.

        Returns
        -------
        torch.Tensor of shape (n_peaks, 2)
            A tensor of the spectrum with the m/z and intensity peak values.
        """
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mz_array.astype(np.float64),
            int_array.astype(np.float32),
        )
        try:
            spectrum.set_mz_range(self.min_mz, self.max_mz)
            if len(spectrum.mz) == 0:
                raise ValueError
            spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
            if len(spectrum.mz) == 0:
                raise ValueError
            spectrum.filter_intensity(self.min_intensity, self.n_peaks)
            if len(spectrum.mz) == 0:
                raise ValueError
            spectrum.scale_intensity("root", 1)
            intensities = spectrum.intensity / np.linalg.norm(
                spectrum.intensity
            )
            return torch.tensor(np.array([spectrum.mz, intensities])).T.float()
        except ValueError:
            # Replace invalid spectra by a dummy spectrum.
            return torch.tensor([[0, 1]]).float()

    @property
    def n_spectra(self) -> int:
        """The total number of spectra."""
        return self.index.n_spectra

    @property
    def index(self) -> depthcharge.data.SpectrumIndex:
        """The underlying SpectrumIndex."""
        return self._index

    @property
    def rng(self):
        """The NumPy random number generator."""
        return self._rng

    @rng.setter
    def rng(self, seed):
        """Set the NumPy random number generator."""
        self._rng = np.random.default_rng(seed)


class AnnotatedSpectrumDataset(SpectrumDataset):
    """
    Parse and retrieve collections of annotated MS/MS spectra.

    Parameters
    ----------
    annotated_spectrum_index : depthcharge.data.SpectrumIndex
        The MS/MS spectra to use as a dataset.
    n_peaks : Optional[int]
        The number of top-n most intense peaks to keep in each spectrum. `None`
        retains all peaks.
    min_mz : float
        The minimum m/z to include. The default is 140 m/z, in order to exclude
        TMT and iTRAQ reporter ions.
    max_mz : float
        The maximum m/z to include.
    min_intensity : float
        Remove peaks whose intensity is below `min_intensity` percentage of the
        base peak intensity.
    remove_precursor_tol : float
        Remove peaks within the given mass tolerance in Dalton around the
        precursor mass.
    random_state : Optional[int]
        The NumPy random state. ``None`` leaves mass spectra in the order they
        were parsed.
    """

    def __init__(
        self,
        annotated_spectrum_index: depthcharge.data.SpectrumIndex,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: Optional[int] = None,
    ):
        super().__init__(
            annotated_spectrum_index,
            n_peaks=n_peaks,
            min_mz=min_mz,
            max_mz=max_mz,
            min_intensity=min_intensity,
            remove_precursor_tol=remove_precursor_tol,
            random_state=random_state,
        )

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float, int, str]:
        """
        Return the annotated MS/MS spectrum with the given index.

        Parameters
        ----------
        idx : int
            The index of the spectrum to return.

        Returns
        -------
        spectrum : torch.Tensor of shape (n_peaks, 2)
            A tensor of the spectrum with the m/z and intensity peak values.
        precursor_mz : float
            The precursor m/z.
        precursor_charge : int
            The precursor charge.
        annotation : str
            The peptide annotation of the spectrum.
        """
        (
            mz_array,
            int_array,
            precursor_mz,
            precursor_charge,
            peptide,
        ) = self.index[idx]
        spectrum = self._process_peaks(
            mz_array, int_array, precursor_mz, precursor_charge
        )
        peptide = normalize_peptide_sequence(peptide)
        if _RETURN_RAW_PEAKS:
            return (
                spectrum,
                precursor_mz,
                precursor_charge,
                peptide,
                # float64: the fragment matcher works at 20 ppm, and a
                # float32 m/z (±0.1 ppm) flips boundary matches relative
                # to the offline float64 pipeline.
                (mz_array.astype(np.float64), int_array.astype(np.float64)),
            )
        return spectrum, precursor_mz, precursor_charge, peptide


class EvaluatedSpectrumDataset(AnnotatedSpectrumDataset):
    """
    Annotated dataset that also returns the spectrum identifier.

    This is used during evaluation/export to write CSV results containing
    both the ground-truth peptide and the predicted peptide.
    """

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float, int, str, Tuple[str, str]]:
        """
        Return the annotated MS/MS spectrum with its identifier.

        Returns
        -------
        spectrum : torch.Tensor
            The preprocessed spectrum.
        precursor_mz : float
            The precursor m/z.
        precursor_charge : int
            The precursor charge.
        peptide : str
            The normalized peptide annotation.
        spectrum_id : Tuple[str, str]
            The spectrum identifier (file, scan).
        raw_peaks : Tuple[np.ndarray, np.ndarray]  (only when enabled)
            The RAW (unpreprocessed) m/z and intensity arrays.
        """
        out = super().__getitem__(idx)
        if _RETURN_RAW_PEAKS:
            spectrum, precursor_mz, precursor_charge, peptide, raw = out
            return (
                spectrum,
                precursor_mz,
                precursor_charge,
                peptide,
                self.get_spectrum_id(idx),
                raw,
            )
        spectrum, precursor_mz, precursor_charge, peptide = out
        return (
            spectrum,
            precursor_mz,
            precursor_charge,
            peptide,
            self.get_spectrum_id(idx),
        )
