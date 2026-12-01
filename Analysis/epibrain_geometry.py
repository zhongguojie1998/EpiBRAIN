"""
Genome <-> output-bin mapping for EpiBRAIN models. Pure Python, no model imports.

The model returns `bins_to_return` bins from the centre of its `context_length`
input (TargetLengthCrop), and training labels are cropped the same way
(Model/data/data_utils.py:get_labels). Output bin i therefore covers
    [context_start + crop_bp + i * window_size, ... + window_size)
with crop_bp = (context_length - bins_to_return * window_size) // 2, which is
1,024 bp for the 524,288 bp / 16,320 x 32 bp models. `context_start` is the
genomic position of input index 0 (negative when the input is left-padded).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OutputGeometry:
    """Input context and centre-cropped output bins of the model."""

    seq_len: int
    window_size: int
    n_window: int

    def __post_init__(self) -> None:
        covered = self.n_window * self.window_size
        if covered > self.seq_len or (self.seq_len - covered) % 2:
            raise ValueError(
                f"Output span {covered} bp is not a symmetric crop of the {self.seq_len} bp context"
            )

    @classmethod
    def from_config(cls, cfg: Any) -> OutputGeometry:
        """From a model config (OmegaConf / attribute access)."""
        return cls(
            seq_len=int(cfg.data.context_length),
            window_size=int(cfg.data.preprocess.window_size),
            n_window=int(cfg.model.crop_param.bins_to_return),
        )

    @property
    def crop_bp(self) -> int:
        return (self.seq_len - self.n_window * self.window_size) // 2

    @property
    def output_span(self) -> int:
        return self.n_window * self.window_size

    def context_start(self, center: int) -> int:
        """0-based start of the input window centred on `center` (may be < 0)."""
        return center - self.seq_len // 2

    def output_start(self, center: int) -> int:
        """0-based genomic start of output bin 0 for a window centred on `center`."""
        return self.context_start(center) + self.crop_bp

    def output_start_from_context(self, context_start: int) -> int:
        """0-based genomic start of output bin 0 given the input window start."""
        return context_start + self.crop_bp


def output_start_from_attrs(attrs: Mapping[str, Any], n_bins: int, bin_size: int) -> int:
    """
    Genomic start of output bin 0 for a saved prediction (03_0_variant_effect.py,
    03_0_crispri.py HDF5 attrs).

    Files written after the crop fix carry `output_start`. Older files only carry
    the input window (`context_start`, `context_end`); their prediction arrays are
    the centre `n_bins` bins of that window.
    """
    if "output_start" in attrs:
        return int(attrs["output_start"])
    context_start = int(attrs["context_start"])
    context_len = int(attrs["context_end"]) - context_start
    margin = context_len - n_bins * bin_size
    if margin < 0 or margin % 2:
        raise ValueError(
            f"Cannot place {n_bins} x {bin_size} bp bins inside a {context_len} bp context"
        )
    return context_start + margin // 2
