"""
Shared EpiBRAIN inference engine.

Loads the model, FASTA and regression label metadata once, and exposes:
  * fetch_context      genome window (one-hot) centred on a position
  * forward            batched, strand-averaged forward pass on device, with the
                       reverse-complement output flipped back and RNAplus/RNAminus
                       swapped; optional shared_cell_encoder embeddings
  * untransform        vectorised undo of scale / soft-clip / power transform
  * geometry           OutputGeometry (Analysis/epibrain_geometry.py): genome <->
                       output-bin mapping; bin 0 starts crop_bp = 1,024 bp after the
                       context start for the 524,288 bp / 16,320 x 32 bp models

Used by:
  Analysis/01_0_inference_general.py
  Analysis/21_utr_saturation/01_run_saturation.py
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "Model", ROOT / "Analysis"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from data.tokenizer import FastaInterval, one_hot_reverse_complement  # noqa: E402
from epibrain_geometry import OutputGeometry  # noqa: E402  (re-exported)
from model.model_utils import setup_model  # noqa: E402
from utils.config import load_config  # noqa: E402

logger = logging.getLogger(__name__)

STRAND_BOTH = "both"
STRAND_FORWARD = "forward"
STRAND_REVERSE = "reverse"
STRAND_CHOICES = (STRAND_BOTH, STRAND_FORWARD, STRAND_REVERSE)
# Labels of the strand axis of forward(..., emb_per_strand=True)
EMB_STRAND_FORWARD = "forward"
EMB_STRAND_RC = "reverse_complement"

# Default model: full atlas fine-tune. Alternative (basal ganglia only):
#   --exp_name full_finetune_original_loss_celltype_head_dim8_linear --chk 20
DEFAULT_EXP_NAME = "full_finetune_original_loss_celltype_head_dim8_linear_full_atlas"
DEFAULT_CHK = "17"
ALT_EXP_NAME = "full_finetune_original_loss_celltype_head_dim8_linear"
ALT_CHK = "20"

RNA_PLUS = "RNAplus"
RNA_MINUS = "RNAminus"
# Stranded libraries are dUTP-flipped: RNAminus carries + strand transcription and
# RNAplus carries - strand (see Analysis/variant_analysis_pipeline.sh).
RNA_MODALITY_FOR_GENE_STRAND = {"+": RNA_MINUS, "-": RNA_PLUS}

# sum_stat -> power-transform code used by untransform()
_POWER_NONE = 0
_POWER_THREE_QUARTER = 1
_POWER_SQRT = 2
_SUM_STAT_CODE = {
    "sum_three_quarter": _POWER_THREE_QUARTER,
    "sum_sqrt": _POWER_SQRT,
    "mean_sqrt": _POWER_SQRT,
    "avg_sqrt": _POWER_SQRT,
    "sum": _POWER_NONE,
    "mean": _POWER_NONE,
    "avg": _POWER_NONE,
}


# ---------------------------------------------------------------------------
# Paths and config
# ---------------------------------------------------------------------------
def resolve_model_paths(
    checkpoint: str | None,
    config: str | None,
    exp_name: str | None,
    chk: str | None,
    log_base: str = "./logs",
    chk_base: str = "./Chk",
) -> tuple[str, str]:
    """Checkpoint/config from an explicit --checkpoint (+--config) or --exp_name + --chk."""
    if checkpoint:
        return checkpoint, config or str(ROOT / "Model" / "config.yaml")
    if not (exp_name and chk):
        raise ValueError("Provide either a checkpoint (+config) or exp_name and chk")
    checkpoint_path = Path(chk_base) / exp_name / f"chk_epoch_{chk}.pt"
    config_path = config or str(Path(log_base) / exp_name / "overall_setting.yaml")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return str(checkpoint_path), config_path


def load_model_config(config_path: str) -> DictConfig:
    """Saved overall_setting.yaml (plain YAML) or a Hydra config directory."""
    path = Path(config_path)
    if path.is_file() and path.suffix in (".yaml", ".yml"):
        logger.info(f"Loading saved config from: {path}")
        with open(path, "r") as fh:
            return OmegaConf.create(yaml.safe_load(fh))
    logger.info(f"Loading config using Hydra from: {path}")
    return load_config(path)


# ---------------------------------------------------------------------------
# Untransform
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UntransformParams:
    """Per-output-dim parameters; dims absent from the label metadata stay raw."""

    scale: np.ndarray  # [n_dims] float32
    clip_soft: np.ndarray  # [n_dims] float32, NaN = no soft clip
    power: np.ndarray  # [n_dims] int8, _POWER_* codes
    post_mult: np.ndarray  # [n_dims] float32

    @classmethod
    def from_label_meta(cls, meta: pd.DataFrame, n_dims: int) -> UntransformParams:
        scale = np.ones(n_dims, dtype=np.float32)
        clip_soft = np.full(n_dims, np.nan, dtype=np.float32)
        power = np.zeros(n_dims, dtype=np.int8)
        post_mult = np.ones(n_dims, dtype=np.float32)

        for row in meta.itertuples(index=False):
            dim = int(row.dim)
            if dim >= n_dims:
                raise ValueError(f"Label dim {dim} >= model output dims {n_dims}")
            s = getattr(row, "scale", 1.0)
            scale[dim] = 1.0 if pd.isna(s) else float(s)
            c = getattr(row, "clip_soft", 48.0)
            clip_soft[dim] = np.nan if c is None or pd.isna(c) else float(c)
            stat = getattr(row, "sum_stat", "sum_three_quarter")
            if stat not in _SUM_STAT_CODE:
                logger.warning(f"Unknown sum_stat '{stat}' for {row.trial}; no power transform")
            power[dim] = _SUM_STAT_CODE.get(stat, _POWER_NONE)
            # Parity with 01_0_quick_inference_bigwig.py: BasalGanglia ATAC is x100
            if str(row.trial).startswith("BasalGanglia-") and "ATAC" in str(row.trial):
                post_mult[dim] = 100.0
        return cls(scale=scale, clip_soft=clip_soft, power=power, post_mult=post_mult)


def untransform(x: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    """Undo /scale, soft clip and power transform along the last (dim) axis."""
    x = x / params["scale"]
    cs = params["clip_soft"]
    clip_mask = params["has_clip"] & (x > cs)
    x = torch.where(clip_mask, (cs - 1) + (x - (cs - 1)) ** 2, x)
    x = torch.where(params["pow_three_quarter"], x ** (4.0 / 3.0), x)
    x = torch.where(params["pow_sqrt"], (x + 1) ** 2 - 1, x)
    return x * params["post_mult"]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class EpiBrainEngine:
    """Model + FASTA + label metadata, with batched strand-averaged forward passes."""

    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        device: str = "cuda",
        want_embedding: bool = False,
        untransform: bool = True,
        require_label_meta: bool = True,
        data_root: str | Path | None = None,
    ) -> None:
        """
        data_root: BICAN checkout holding the untracked data the config names by
        relative path (Data/source/hg38/hg38.fa). Defaults to this checkout; set it when
        the code runs from a git worktree without data (cross-platform jobs). Label
        metadata is tracked in git and always comes from this checkout.
        """
        self.device = torch.device(device)
        self.data_root = Path(data_root).resolve() if data_root is not None else ROOT
        self.want_embedding = want_embedding
        self.untransform = untransform

        self.cfg = load_model_config(config_path)
        if hasattr(self.cfg.model, "use_compile"):
            self.cfg.model.use_compile = False

        logger.info(f"Loading model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model = setup_model(self.cfg, logger, checkpoint=checkpoint)
        del checkpoint
        self.model.to(self.device)
        self.model.eval()

        self.geometry = OutputGeometry.from_config(self.cfg)
        self.seq_len = self.geometry.seq_len
        self.window_size = self.geometry.window_size
        self.n_window = self.geometry.n_window
        self.celltype_num = int(self.cfg.model.output_heads.regression.celltype_num)
        self.celltype_hidden_dim = int(self.cfg.model.output_heads.celltype_hidden_dim)

        self.fasta_path = str((self.data_root / self.cfg.data.refer_genom).resolve())
        logger.info(f"Loading FASTA from {self.fasta_path}")
        self.fasta = FastaInterval(fasta_file=self.fasta_path, context_length=self.seq_len)
        self.chrom_sizes = read_chrom_sizes(self.fasta_path)

        self._load_label_meta(required=require_label_meta or untransform or want_embedding)
        self._rc_orig, self._rc_swap = self._build_rc_swap_index()
        self._untransform_cache: dict[int, dict[str, torch.Tensor]] = {}

        self._emb_holder: dict[str, torch.Tensor] = {}
        if self.want_embedding:
            self._register_embedding_hook()

        logger.info(
            f"Ready. seq_len={self.seq_len}, window_size={self.window_size}, "
            f"n_window={self.n_window}, crop_bp={self.geometry.crop_bp}, "
            f"n_tracks={len(self.label_names)}, C={self.celltype_num}, H={self.celltype_hidden_dim}"
        )

    # -- setup ------------------------------------------------------------
    def _load_label_meta(self, required: bool) -> None:
        """Track names, output-dim mapping and cell-type order from regression_label_meta.csv."""
        meta_path = ROOT / self.cfg.logging.log_dir / "regression_label_meta.csv"
        if not meta_path.exists():
            if required:
                raise FileNotFoundError(
                    f"regression_label_meta.csv not found at {meta_path}; required for "
                    "untransform, embedding cell-type names and modality lookup"
                )
            logger.warning(f"{meta_path} not found; using generic track names")
            n_tracks = int(self.cfg.model.output_heads.regression.track_num)
            self.label_meta = None
            self.label_names = [f"track_{i}" for i in range(n_tracks)]
            self.dim_index = np.arange(n_tracks, dtype=np.int64)
            self.celltypes_ordered: list[str] = []
            self.celltype_to_idx: dict[str, int] = {}
            return

        logger.info(f"Loading label metadata from {meta_path}")
        meta = pd.read_csv(meta_path)
        missing = {"dim", "trial", "cell_type", "modality"} - set(meta.columns)
        if missing:
            raise ValueError(f"{meta_path} lacks columns {sorted(missing)}")
        self.label_meta = meta
        self.label_names = meta["trial"].tolist()
        self.dim_index = meta["dim"].to_numpy(dtype=np.int64)
        self.celltypes_ordered = meta.sort_values("dim")["cell_type"].drop_duplicates().tolist()
        self.celltype_to_idx = {ct: i for i, ct in enumerate(self.celltypes_ordered)}
        logger.info(f"{len(self.label_names)} tracks, {len(self.celltypes_ordered)} cell types")

    def _build_rc_swap_index(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """RNAplus/RNAminus output-dim pairing, applied after flipping the RC prediction."""
        meta = self.label_meta
        if meta is None or not {RNA_PLUS, RNA_MINUS}.issubset(set(meta["modality"].values)):
            return None, None

        swap: list[int] = []
        for _, row in meta.iterrows():
            partner = {RNA_PLUS: RNA_MINUS, RNA_MINUS: RNA_PLUS}.get(row["modality"])
            if partner is None:
                swap.append(int(row["dim"]))
                continue
            match = meta[(meta["modality"] == partner) & (meta["cell_type"] == row["cell_type"])]
            swap.append(int(match.iloc[0]["dim"]) if len(match) else int(row["dim"]))

        logger.info("Built reverse complement swap index for RNAplus/RNAminus tracks")
        orig = torch.as_tensor(meta["dim"].to_numpy(dtype=np.int64), device=self.device)
        return orig, torch.as_tensor(np.array(swap, dtype=np.int64), device=self.device)

    def _register_embedding_hook(self) -> None:
        """Capture prediction_head.shared_cell_encoder output: [B, L, C*H]."""
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model"):
            pred_head = self.model.base_model.model.prediction_head
        else:
            pred_head = self.model.prediction_head
        if pred_head.shared_cell_encoder is None:
            raise RuntimeError("Model does not use shared_cell_encoder (use_cell_encoder=False)")

        def _hook(_module: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            self._emb_holder["value"] = out

        pred_head.shared_cell_encoder.register_forward_hook(_hook)
        logger.info("Registered forward hook on shared_cell_encoder")

    def _untransform_params(self, n_dims: int) -> dict[str, torch.Tensor]:
        cached = self._untransform_cache.get(n_dims)
        if cached is not None:
            return cached
        if self.label_meta is None:
            raise RuntimeError("untransform requires regression_label_meta.csv")
        p = UntransformParams.from_label_meta(self.label_meta, n_dims)
        dev = self.device
        tensors = {
            "scale": torch.as_tensor(p.scale, device=dev),
            "clip_soft": torch.as_tensor(np.nan_to_num(p.clip_soft, nan=np.inf), device=dev),
            "has_clip": torch.as_tensor(~np.isnan(p.clip_soft), device=dev),
            "pow_three_quarter": torch.as_tensor(p.power == _POWER_THREE_QUARTER, device=dev),
            "pow_sqrt": torch.as_tensor(p.power == _POWER_SQRT, device=dev),
            "post_mult": torch.as_tensor(p.post_mult, device=dev),
        }
        self._untransform_cache[n_dims] = tensors
        return tensors

    # -- label lookups ----------------------------------------------------
    def dims_for(self, modality: str, celltypes: list[str] | None = None) -> np.ndarray:
        """Output dims of `modality`, one per cell type in `celltypes` (default: all, ordered)."""
        if self.label_meta is None:
            raise RuntimeError("Modality lookup requires regression_label_meta.csv")
        sub = self.label_meta[self.label_meta["modality"] == modality].set_index("cell_type")
        cts = self.celltypes_ordered if celltypes is None else celltypes
        missing = [ct for ct in cts if ct not in sub.index]
        if missing:
            raise KeyError(f"No {modality} track for cell types {missing[:5]}")
        return sub.loc[cts, "dim"].to_numpy(dtype=np.int64)

    # -- sequence ---------------------------------------------------------
    def fetch_context(self, chrom: str, center: int) -> tuple[torch.Tensor, int]:
        """One-hot [seq_len, 4] (CPU) of the window centred on `center`, and its 0-based start.

        Positions outside the chromosome are padded with 0.25; genomic position p
        sits at sequence index p - context_start.
        """
        ctx_start = self.geometry.context_start(center)
        token = self.fasta(chr_name=chrom, start=ctx_start, end=ctx_start + self.seq_len, return_augs=False)
        one_hot = token["one_hot"]
        if one_hot.shape[0] != self.seq_len:
            raise RuntimeError(f"Fetched {one_hot.shape[0]} bp for {chrom}:{ctx_start}, expected {self.seq_len}")
        return one_hot, ctx_start

    # -- inference --------------------------------------------------------
    @torch.inference_mode()
    def forward(
        self, seqs: torch.Tensor, strand: str = STRAND_BOTH, emb_per_strand: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Run the model on a batch of one-hot sequences.

        seqs: [B, seq_len, 4] float32 on self.device.
        strand 'both' stacks forward and reverse-complement into one 2B batch and
        averages them; 'forward' / 'reverse' run B sequences on one strand.

        Returns, on self.device and in forward-strand bin order:
            pred [B, n_window, n_dims]   raw output-dim order; untransformed when
                                         self.untransform (use to_label_order())
            emb  [B, n_window, C, H]     strand mean, or None when embeddings were not requested
                 [B, S, n_window, C, H]  with emb_per_strand: one per strand, ordered as
                                         embedding_strands(strand)

        Every strand's prediction and embedding is returned in forward-strand bin order.
        The reverse-complement prediction also swaps RNAplus/RNAminus; its embedding
        cannot be swapped (the 8-dim cell embedding has no plus/minus pairing), so the
        head decodes it to the RC pass's own RNA strands. The strand-mean embedding
        therefore mixes RNA strands; use emb_per_strand when the RNA strand matters.
        """
        if strand not in STRAND_CHOICES:
            raise ValueError(f"Unknown strand '{strand}'. Expected one of {STRAND_CHOICES}")
        if seqs.dim() != 3 or seqs.shape[1:] != (self.seq_len, 4):
            raise ValueError(f"seqs must be [B, {self.seq_len}, 4], got {tuple(seqs.shape)}")
        b = seqs.shape[0]

        parts = []
        if strand in (STRAND_BOTH, STRAND_FORWARD):
            parts.append(seqs)
        if strand in (STRAND_BOTH, STRAND_REVERSE):
            parts.append(one_hot_reverse_complement(seqs))
        x = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        out = self.model(x.permute(0, 2, 1).contiguous(), "regression")  # [nB, n_window, n_dims]
        if out.shape[1] != self.n_window:
            raise RuntimeError(f"Model returned {out.shape[1]} bins, expected {self.n_window}")

        emb_all: torch.Tensor | None = None
        if self.want_embedding:
            raw = self._emb_holder.pop("value")
            emb_all = raw.view(raw.shape[0], self.n_window, self.celltype_num, self.celltype_hidden_dim)

        preds: list[torch.Tensor] = []
        embs: list[torch.Tensor] = []
        if strand in (STRAND_BOTH, STRAND_FORWARD):
            preds.append(out[:b])
            if emb_all is not None:
                embs.append(emb_all[:b])
        if strand in (STRAND_BOTH, STRAND_REVERSE):
            rev = out[-b:].flip(1)
            if self._rc_orig is not None:
                rev[..., self._rc_orig] = rev[..., self._rc_swap]
            preds.append(rev)
            if emb_all is not None:
                embs.append(emb_all[-b:].flip(1))

        pred = preds[0] if len(preds) == 1 else (preds[0] + preds[1]) / 2.0
        emb = None
        if embs and emb_per_strand:
            emb = torch.stack(embs, dim=1)
        elif embs:
            emb = embs[0] if len(embs) == 1 else (embs[0] + embs[1]) / 2.0
        if self.untransform:
            pred = untransform(pred, self._untransform_params(pred.shape[-1]))
        return pred.float(), None if emb is None else emb.float()

    def to_label_order(self, pred: torch.Tensor) -> torch.Tensor:
        """Reorder the last axis from output-dim order to label_names order."""
        return pred[..., torch.as_tensor(self.dim_index, device=pred.device)]


def embedding_strands(strand: str) -> tuple[str, ...]:
    """Strand-axis labels of EpiBrainEngine.forward(..., emb_per_strand=True), in order."""
    if strand not in STRAND_CHOICES:
        raise ValueError(f"Unknown strand '{strand}'. Expected one of {STRAND_CHOICES}")
    out: list[str] = []
    if strand in (STRAND_BOTH, STRAND_FORWARD):
        out.append(EMB_STRAND_FORWARD)
    if strand in (STRAND_BOTH, STRAND_REVERSE):
        out.append(EMB_STRAND_RC)
    return tuple(out)


def read_chrom_sizes(fasta_path: str) -> dict[str, int]:
    """Chromosome sizes from the FASTA .fai index; empty when the index is missing."""
    fai = Path(f"{fasta_path}.fai")
    if not fai.exists():
        logger.warning(f"{fai} not found; chromosome sizes unavailable")
        return {}
    sizes: dict[str, int] = {}
    with open(fai, "r") as fh:
        for line in fh:
            parts = line.split("\t")
            if len(parts) >= 2:
                sizes[parts[0]] = int(parts[1])
    return sizes
