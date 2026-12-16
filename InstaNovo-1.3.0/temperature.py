"""Decoding temperature for a released InstaNovo model.

Temperature scaling divides the residue logits by ``T`` before the softmax. ``T`` above 1 flattens the
distribution over residues, which changes the order in which beam search explores candidates and the score every
candidate ends up with. ``T`` of 1 is an exact no-op.

Where the InstaNovo-1.2.0 directory carries a patched copy of InstaNovo, this directory does not: it works with
``instanovo==1.3.0`` as published on PyPI. Every path by which the transformer turns a hidden state into residue
log-probabilities ends in the same ``nn.Linear``, ``model.head``:

- ``init``, the first decoding step,
- ``score_candidates``, the step beam search scores without a key/value cache,
- ``score_next``, the same step taken from the cache, which is the default in 1.3.0,
- ``score_sequences``, which scores a whole peptide at once.

Wrapping ``head`` therefore scales all four, and matches dividing the logits inside each of them.

Beam search is where temperature changes a prediction. Dividing by ``T`` is monotonic within a single step, so
greedy decoding (``num_beams=1``) picks the same residue every time and only the reported confidence moves. Sums
over several steps are not ordered the same way, so with more than one beam the peptide itself can change.

Prediction only. ``forward`` runs through ``head`` as well, so a scaled model must not be trained or fine-tuned.
"""

from __future__ import annotations

import torch
from torch import nn


class ScaledHead(nn.Module):
    """``model.head`` with its logits divided by a temperature."""

    def __init__(self, head: nn.Module, temperature: float) -> None:
        super().__init__()
        self.head = head
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The wrapped head's logits, divided by the temperature."""
        return self.head(x) / self.temperature


def apply_temperature(model: nn.Module, temperature: float) -> nn.Module:
    """Scale a model's residue logits by ``1 / temperature``, in place.

    Args:
        model: A loaded ``InstaNovo`` transformer.
        temperature: The temperature to decode at. Must be positive. 1 leaves the model untouched.

    Returns:
        The same model, so the call can be chained.

    Raises:
        ValueError: If the temperature is not positive.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if temperature == 1.0:
        return model
    if isinstance(model.head, ScaledHead):
        raise ValueError("this model already decodes at a temperature.")
    model.head = ScaledHead(model.head, temperature)
    return model
