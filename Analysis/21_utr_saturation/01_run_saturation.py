#!/usr/bin/env python3
"""
UTR saturation mutagenesis with EpiBRAIN: one GPU worker.

For every SNV in a plan from 00_prepare_plan.py, stores, for all cell types:
  chromatin  ATAC / K27Ac / K27Me3 / K9Me3: ref and alt signal summed over the
             variant bin +/- flank_bins (63 bins, 2,016 bp by default)
  rna        ref and alt strand-matched RNA signal summed over the exon bins of every
             gene in the window's output (RNAminus for + strand genes, RNAplus for
             - strand genes)
  embedding  shared_cell_encoder output [S, C, H] at the variant bin, ref and alt,
             one per strand (forward, reverse complement), both in genomic bin order

One 524 kb window is centred on each UTR piece of the plan; the reference runs once per window
and each SNV is one alt sequence. --strand both (default) stacks forward and
reverse-complement into one batch. Predictions are averaged over the two strands
(RC output flipped and RNAplus/RNAminus swapped). Embeddings are kept per strand:
the RC embedding cannot be strand-swapped, so its mean with the forward one would
mix RNA strands (EpiBrainEngine.forward). Every forward pass uses the same batch
shape (the reference shares the first batch; the last batch is padded with
reference copies), so ref and alt go through identical GPU kernels. Values are on
the untransformed scale; LFC = log2((alt + 1) / (ref + 1)) is left to the reader.

Work is split into shards (plan.h5:/shards). Workers claim shards through lock
directories in <run_dir>/locks, so workers on any machines that share <run_dir>
can run together. A restarted worker (same --worker_id) resumes its own unfinished
shards first. Results are saved every --flush_every variants; killing a worker
loses at most that much. Progress: 02_status.py.

Output <run_dir>/shards/shard_XXXXX.h5 (all row indices are local to the shard)
    windows/   index (plan window), chrom, start, end, out_start, var_start, n_var,
               gene_start, n_genes, rna_start, refbin_start, first_bin, n_refbins, ref_done
    variants/  window_row, pos (1-based), ref, alt, valid, done, refbin_row, rna_row
    refbins/   window_row, bin (output bin in the window), start (0-based genomic)
    genes/     window_row, gene_id, gene_name, gene_type, strand, exon_bp,
               covered_exon_bp, n_exon_bins
    chromatin/ ref [n_refbins, T]        alt [n_var, T]
    rna/       ref [n_genes, C]          alt [n_rna, C]
    embedding/ ref [n_refbins, S, C, H]  alt [n_var, S, C, H]
    attrs      format_version, chromatin_tracks, celltypes, embedding_strands (JSON),
               flank_bins, strand, ...

    Variant row v, window row w = variants/window_row[v]:
        chromatin ref, embedding ref   row variants/refbin_row[v]
        rna alt                        rows rna_row[v] + j, j < windows/n_genes[w]
        gene j                         genes[windows/gene_start[w] + j], ref rna/ref[same]
    Variants whose reference base is not ACGT have valid=False and NaN values.

Modes:
    --run_dir DIR       shared filesystem (run_lab.sh): workers claim shards of
                        DIR/plan.h5 and write DIR/shards/shard_XXXXX.h5
    --shard N           one shard of --plan into --output; for cross-platform jobs
                        (EpiBRAINx scripts/cross_platform_slurm), one array element each.
                        Rerunning with an existing --output resumes it.

Paths on the command line are relative to the working directory. Configs come from
this checkout (logs/, tracked in git); the checkpoint and FASTA come from --bican_root
(default: this checkout), so the code can run from a git worktree without data.

Usage:
    python Analysis/21_utr_saturation/01_run_saturation.py \
        --run_dir Res/utr_saturation --device cuda:0 --worker_id euler-gpu0

    # pilot: one shard, then stop
    python Analysis/21_utr_saturation/01_run_saturation.py \
        --run_dir Res/utr_saturation_pilot --device cuda:0 --max_shards 1

    # one shard, code from a worktree, data from the platform's BICAN checkout
    python ../EpiBRAINx-xp-utr-saturation.deps/BICAN/Analysis/21_utr_saturation/01_run_saturation.py \
        --plan Data/intermediate/utr_saturation/plan.h5 --shard 7 \
        --output Data/intermediate/utr_saturation/shards/shard_7.h5 --bican_root ../BICAN
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import torch
from pyfaidx import Fasta
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "Model"))
sys.path.append(str(ROOT / "Analysis"))
warnings.filterwarnings("ignore")

from epibrain_engine import (  # noqa: E402
    DEFAULT_CHK,
    DEFAULT_EXP_NAME,
    RNA_MODALITY_FOR_GENE_STRAND,
    STRAND_BOTH,
    STRAND_CHOICES,
    EpiBrainEngine,
    embedding_strands,
    resolve_model_paths,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 2: no LFC datasets; embeddings per strand [.., S, C, H]. Bump on any layout change.
FORMAT_VERSION = 2
BASES = "ACGT"
# base code (A=0 .. T=3, other=4) -> the three alt codes in ACGT order
ALT_CODES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int8)
_BASE_LUT = np.full(256, 4, dtype=np.int8)
for _i, _b in enumerate(BASES):
    _BASE_LUT[ord(_b)] = _i
    _BASE_LUT[ord(_b.lower())] = _i

H5_CACHE_BYTES = 64 * 1024**2


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    """Arrays from plan.h5 (see 00_prepare_plan.py)."""

    path: Path
    attrs: dict[str, object]
    w_chrom: np.ndarray
    w_start: np.ndarray
    w_end: np.ndarray
    w_center: np.ndarray
    w_out_start: np.ndarray
    w_n_var: np.ndarray
    gene_ptr: np.ndarray
    wg_gene: np.ndarray
    wg_covered: np.ndarray
    g_id: np.ndarray
    g_name: np.ndarray
    g_type: np.ndarray
    g_strand: np.ndarray
    g_exon_bp: np.ndarray
    g_exon_ptr: np.ndarray
    ex_start: np.ndarray
    ex_end: np.ndarray
    s_window_start: np.ndarray
    s_n_windows: np.ndarray
    s_n_var: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Plan:
        if not path.exists():
            raise FileNotFoundError(f"Plan not found: {path} (run 00_prepare_plan.py)")
        with h5py.File(path, "r") as hf:
            w, g, s = hf["windows"], hf["genes"], hf["shards"]
            return cls(
                path=path,
                attrs=dict(hf.attrs),
                w_chrom=w["chrom"].asstr()[:],
                w_start=w["start"][:],
                w_end=w["end"][:],
                w_center=w["center"][:],
                w_out_start=w["out_start"][:],
                w_n_var=w["n_var"][:],
                gene_ptr=w["gene_ptr"][:],
                wg_gene=hf["window_genes/gene"][:],
                wg_covered=hf["window_genes/covered_exon_bp"][:],
                g_id=g["gene_id"].asstr()[:],
                g_name=g["gene_name"].asstr()[:],
                g_type=g["gene_type"].asstr()[:],
                g_strand=g["strand"].asstr()[:],
                g_exon_bp=g["exon_bp"][:],
                g_exon_ptr=g["exon_ptr"][:],
                ex_start=hf["exons/start"][:],
                ex_end=hf["exons/end"][:],
                s_window_start=s["window_start"][:],
                s_n_windows=s["n_windows"][:],
                s_n_var=s["n_var"][:],
            )

    @property
    def n_shards(self) -> int:
        return len(self.s_n_var)

    def shard_windows(self, sid: int) -> np.ndarray:
        return np.arange(self.s_window_start[sid], self.s_window_start[sid] + self.s_n_windows[sid])

    def window_genes(self, w: int) -> np.ndarray:
        return self.wg_gene[self.gene_ptr[w]: self.gene_ptr[w + 1]]


def _exclusive_cumsum(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(x)[:-1]]).astype(np.int64)


@dataclass
class ShardLayout:
    """Row offsets of every per-window block inside one shard file."""

    windows: np.ndarray
    var_start: np.ndarray
    n_var: np.ndarray
    gene_start: np.ndarray
    n_genes: np.ndarray
    rna_start: np.ndarray
    refbin_start: np.ndarray
    first_bin: np.ndarray
    n_refbins: np.ndarray

    @classmethod
    def build(cls, plan: Plan, sid: int, window_size: int) -> ShardLayout:
        w = plan.shard_windows(sid)
        n_var = plan.w_n_var[w].astype(np.int64)
        n_genes = (plan.gene_ptr[w + 1] - plan.gene_ptr[w]).astype(np.int64)
        first_bin = (plan.w_start[w] - plan.w_out_start[w]) // window_size
        last_bin = (plan.w_end[w] - 1 - plan.w_out_start[w]) // window_size
        n_refbins = (last_bin - first_bin + 1).astype(np.int64)
        return cls(
            windows=w,
            var_start=_exclusive_cumsum(n_var),
            n_var=n_var,
            gene_start=_exclusive_cumsum(n_genes),
            n_genes=n_genes,
            rna_start=_exclusive_cumsum(n_var * n_genes),
            refbin_start=_exclusive_cumsum(n_refbins),
            first_bin=first_bin.astype(np.int64),
            n_refbins=n_refbins,
        )

    @property
    def n_var_total(self) -> int:
        return int(self.n_var.sum())

    @property
    def n_gene_total(self) -> int:
        return int(self.n_genes.sum())

    @property
    def n_rna_total(self) -> int:
        return int((self.n_var * self.n_genes).sum())

    @property
    def n_refbin_total(self) -> int:
        return int(self.n_refbins.sum())


# ---------------------------------------------------------------------------
# Shard file
# ---------------------------------------------------------------------------
def _dataset(
    grp: h5py.Group,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype | str,
    chunk_rows: int,
    fill: object | None = None,
    data: np.ndarray | None = None,
) -> h5py.Dataset:
    """Chunked dataset (required for SWMR writes); zero-row datasets stay valid."""
    chunks = (max(1, min(chunk_rows, shape[0])),) + tuple(shape[1:])
    kwargs: dict[str, object] = {"chunks": chunks, "maxshape": (None,) + tuple(shape[1:]), "dtype": dtype}
    if fill is not None:
        kwargs["fillvalue"] = fill
    if data is not None:
        return grp.create_dataset(name, data=data, **kwargs)
    return grp.create_dataset(name, shape=shape, **kwargs)


@dataclass(frozen=True)
class OutputShape:
    n_chromatin: int
    n_celltypes: int
    hidden: int
    n_emb_strands: int


class ShardStore:
    """Preallocated HDF5 output for one shard, written in SWMR mode for crash safety."""

    def __init__(self, path: Path, layout: ShardLayout) -> None:
        self.path = path
        self.layout = layout
        self.hf = h5py.File(path, "r+", libver="latest", locking=False, rdcc_nbytes=H5_CACHE_BYTES)
        version = int(self.hf.attrs.get("format_version", 1))
        if version != FORMAT_VERSION:
            self.hf.close()
            raise RuntimeError(
                f"{path} has format {version}, this worker writes {FORMAT_VERSION}; move it away to rerun the shard"
            )
        self.hf.swmr_mode = True
        v = self.hf["variants"]
        self.pos = v["pos"][:].astype(np.int64)
        self.ref_code = _BASE_LUT[v["ref"][:].view(np.uint8)]
        self.alt_code = _BASE_LUT[v["alt"][:].view(np.uint8)]
        self.valid = v["valid"][:].astype(bool)
        self.done = v["done"][:].astype(bool)
        self.refbin_row = v["refbin_row"][:].astype(np.int64)
        self.rna_row = v["rna_row"][:].astype(np.int64)
        self.ref_done = self.hf["windows/ref_done"][:].astype(bool)
        if len(self.pos) != layout.n_var_total:
            raise RuntimeError(f"{path} holds {len(self.pos)} variants, plan says {layout.n_var_total}")

    @classmethod
    def open_or_create(
        cls,
        path: Path,
        plan: Plan,
        sid: int,
        layout: ShardLayout,
        fasta: Fasta,
        shape: OutputShape,
        attrs: dict[str, object],
    ) -> ShardStore:
        if not path.exists():
            cls._create(path, plan, sid, layout, fasta, shape, attrs)
        return cls(path, layout)

    @staticmethod
    def _create(
        path: Path,
        plan: Plan,
        sid: int,
        layout: ShardLayout,
        fasta: Fasta,
        shape: OutputShape,
        attrs: dict[str, object],
    ) -> None:
        lay = layout
        n_w = len(lay.windows)
        win = lay.windows
        ws = int(plan.attrs["window_size"])

        # -- variants -------------------------------------------------------
        window_row = np.repeat(np.arange(n_w, dtype=np.int32), lay.n_var)
        pos0 = np.empty(lay.n_var_total, dtype=np.int64)
        ref = np.empty(lay.n_var_total, dtype="S1")
        alt = np.empty(lay.n_var_total, dtype="S1")
        for wr, w in enumerate(win):
            start, end = int(plan.w_start[w]), int(plan.w_end[w])
            seq = str(fasta[plan.w_chrom[w]][start:end]).upper()
            if len(seq) != end - start:
                raise RuntimeError(f"FASTA returned {len(seq)} bp for {plan.w_chrom[w]}:{start}-{end}")
            codes = _BASE_LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
            sl = slice(lay.var_start[wr], lay.var_start[wr] + lay.n_var[wr])
            pos0[sl] = np.repeat(np.arange(start, end, dtype=np.int64), 3)
            ref_letters = np.frombuffer(seq.encode("ascii"), dtype="S1")
            ref[sl] = np.repeat(ref_letters, 3)
            alt_idx = ALT_CODES[np.minimum(codes, 3)].reshape(-1)
            alt_letters = np.frombuffer(BASES.encode("ascii"), dtype="S1")[alt_idx]
            alt_letters[np.repeat(codes == 4, 3)] = b"N"
            alt[sl] = alt_letters
        valid = (_BASE_LUT[ref.view(np.uint8)] < 4) & (_BASE_LUT[alt.view(np.uint8)] < 4)
        out_start_v = plan.w_out_start[win][window_row]
        var_bin = (pos0 - out_start_v) // ws
        refbin_row = lay.refbin_start[window_row] + (var_bin - lay.first_bin[window_row])
        local_idx = np.arange(lay.n_var_total, dtype=np.int64) - lay.var_start[window_row]
        rna_row = lay.rna_start[window_row] + local_idx * lay.n_genes[window_row]

        # -- genes and reference bins ----------------------------------------
        g_rows = np.concatenate([plan.window_genes(w) for w in win]) if lay.n_gene_total else np.zeros(0, np.int64)
        g_cov = (
            np.concatenate([plan.wg_covered[plan.gene_ptr[w]: plan.gene_ptr[w + 1]] for w in win])
            if lay.n_gene_total else np.zeros(0, np.int64)
        )
        rb_window = np.repeat(np.arange(n_w, dtype=np.int32), lay.n_refbins)
        rb_bin = lay.first_bin[rb_window] + (
            np.arange(lay.n_refbin_total, dtype=np.int64) - lay.refbin_start[rb_window]
        )
        rb_start = plan.w_out_start[win][rb_window] + rb_bin * ws

        str_dt = h5py.string_dtype()
        tmp = path.with_suffix(".h5.tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(tmp, "w", libver="latest", locking=False) as hf:
            hf.attrs.update(attrs)
            hf.attrs["shard"] = sid
            hf.attrs["format_version"] = FORMAT_VERSION

            wg = hf.create_group("windows")
            wg.create_dataset("index", data=win.astype(np.int32))
            wg.create_dataset("chrom", data=plan.w_chrom[win].astype(object), dtype=str_dt)
            for name, values in (
                ("start", plan.w_start[win]), ("end", plan.w_end[win]), ("out_start", plan.w_out_start[win]),
                ("var_start", lay.var_start), ("n_var", lay.n_var), ("gene_start", lay.gene_start),
                ("n_genes", lay.n_genes), ("rna_start", lay.rna_start), ("refbin_start", lay.refbin_start),
                ("first_bin", lay.first_bin), ("n_refbins", lay.n_refbins),
            ):
                wg.create_dataset(name, data=np.asarray(values, dtype=np.int64))
            _dataset(wg, "ref_done", (n_w,), bool, 65536, data=np.zeros(n_w, dtype=bool))

            vg = hf.create_group("variants")
            vg.create_dataset("window_row", data=window_row)
            vg.create_dataset("pos", data=(pos0 + 1).astype(np.int32))
            vg.create_dataset("ref", data=ref)
            vg.create_dataset("alt", data=alt)
            vg.create_dataset("valid", data=valid)
            vg.create_dataset("refbin_row", data=refbin_row.astype(np.int32))
            vg.create_dataset("rna_row", data=rna_row)
            _dataset(vg, "done", (lay.n_var_total,), bool, 65536, data=~valid)

            rg = hf.create_group("refbins")
            rg.create_dataset("window_row", data=rb_window)
            rg.create_dataset("bin", data=rb_bin.astype(np.int32))
            rg.create_dataset("start", data=rb_start.astype(np.int64))

            gg = hf.create_group("genes")
            gg.create_dataset("window_row", data=np.repeat(np.arange(n_w, dtype=np.int32), lay.n_genes))
            for name, values in (("gene_id", plan.g_id), ("gene_name", plan.g_name), ("gene_type", plan.g_type)):
                gg.create_dataset(name, data=values[g_rows].astype(object), dtype=str_dt)
            gg.create_dataset("strand", data=plan.g_strand[g_rows].astype("S1"))
            gg.create_dataset("exon_bp", data=plan.g_exon_bp[g_rows].astype(np.int64))
            gg.create_dataset("covered_exon_bp", data=g_cov.astype(np.int64))
            _dataset(gg, "n_exon_bins", (lay.n_gene_total,), np.int32, 65536, data=np.full(lay.n_gene_total, -1, np.int32))

            n_t, n_c, n_h, n_s = shape.n_chromatin, shape.n_celltypes, shape.hidden, shape.n_emb_strands
            nan = np.float32("nan")
            cg = hf.create_group("chromatin")
            _dataset(cg, "ref", (lay.n_refbin_total, n_t), np.float32, 1024, nan)
            _dataset(cg, "alt", (lay.n_var_total, n_t), np.float32, 1024, nan)
            ng = hf.create_group("rna")
            _dataset(ng, "ref", (lay.n_gene_total, n_c), np.float32, 4096, nan)
            _dataset(ng, "alt", (lay.n_rna_total, n_c), np.float32, 4096, nan)
            eg = hf.create_group("embedding")
            _dataset(eg, "ref", (lay.n_refbin_total, n_s, n_c, n_h), np.float32, 256, nan)
            _dataset(eg, "alt", (lay.n_var_total, n_s, n_c, n_h), np.float32, 256, nan)
        os.replace(tmp, path)
        logger.info(
            f"Created {path}: {n_w} windows, {lay.n_var_total:,} variants "
            f"({int((~valid).sum())} invalid), {lay.n_rna_total:,} RNA rows"
        )

    # -- writes -------------------------------------------------------------
    def write_window_ref(
        self,
        wr: int,
        chromatin_ref: np.ndarray,
        emb_ref: np.ndarray,
        rna_ref: np.ndarray,
        n_exon_bins: np.ndarray,
    ) -> None:
        lay = self.layout
        r0, r1 = lay.refbin_start[wr], lay.refbin_start[wr] + lay.n_refbins[wr]
        g0, g1 = lay.gene_start[wr], lay.gene_start[wr] + lay.n_genes[wr]
        self.hf["chromatin/ref"][r0:r1] = chromatin_ref
        self.hf["embedding/ref"][r0:r1] = emb_ref
        if g1 > g0:
            self.hf["rna/ref"][g0:g1] = rna_ref
            self.hf["genes/n_exon_bins"][g0:g1] = n_exon_bins
        self.hf["windows/ref_done"][wr] = True
        self.ref_done[wr] = True
        self.hf.flush()

    def write_variants(self, wr: int, rows: np.ndarray, out: VariantResults) -> None:
        """Write one window's buffered variants (sorted rows), then mark them done."""
        n_genes = int(self.layout.n_genes[wr])
        breaks = np.flatnonzero(np.diff(rows) != 1) + 1
        for seg in np.split(np.arange(len(rows)), breaks):
            a, b = int(rows[seg[0]]), int(rows[seg[-1]]) + 1
            self.hf["chromatin/alt"][a:b] = out.chromatin_alt[seg]
            self.hf["embedding/alt"][a:b] = out.emb_alt[seg]
            if n_genes:
                q0 = int(self.rna_row[a])
                q1 = q0 + (b - a) * n_genes
                self.hf["rna/alt"][q0:q1] = out.rna_alt[seg].reshape(-1, out.rna_alt.shape[-1])
        self.hf.flush()
        for seg in np.split(np.arange(len(rows)), breaks):
            a, b = int(rows[seg[0]]), int(rows[seg[-1]]) + 1
            self.hf["variants/done"][a:b] = True
        self.done[rows] = True
        self.hf.flush()

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def n_valid_done(self) -> int:
        return int((self.valid & self.done).sum())

    @property
    def complete(self) -> bool:
        return bool(self.done.all() and self.ref_done.all())

    def close(self) -> None:
        self.hf.close()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VariantResults:
    """Per-variant outputs for n variants of one window."""

    chromatin_alt: np.ndarray  # [n, T]
    emb_alt: np.ndarray  # [n, S, C, H]
    rna_alt: np.ndarray  # [n, G, C]


class VariantBuffer:
    """CPU results of one window's variants, pending a write."""

    def __init__(self) -> None:
        self._rows: list[np.ndarray] = []
        self._parts: list[VariantResults] = []

    def add(self, rows: np.ndarray, results: VariantResults) -> None:
        self._rows.append(rows)
        self._parts.append(results)

    def __len__(self) -> int:
        return sum(len(r) for r in self._rows)

    def take(self) -> tuple[np.ndarray, VariantResults]:
        """Concatenated (rows, results); empties the buffer."""
        rows = np.concatenate(self._rows)
        merged = VariantResults(**{
            name: np.concatenate([getattr(part, name) for part in self._parts])
            for name in VariantResults.__dataclass_fields__
        })
        self._rows, self._parts = [], []
        return rows, merged


@dataclass
class RefState:
    chromatin: torch.Tensor  # [n_refbins, T]
    embedding: torch.Tensor  # [n_refbins, S, C, H]
    rna: torch.Tensor  # [G, C]


class ProgressFile:
    """<run_dir>/progress/shard_XXXXX.json, read by 02_status.py."""

    def __init__(self, run_dir: Path, sid: int, worker_id: str, n_total: int, n_done: int) -> None:
        self.path = run_dir / "progress" / f"shard_{sid:05d}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        self.state = {
            "shard": sid, "worker": worker_id, "host": socket.gethostname(), "pid": os.getpid(),
            "n_total": n_total, "n_done": n_done, "session_start_done": n_done,
            "session_started_at": now, "updated_at": now,
        }
        self._write()

    def update(self, n_done: int) -> None:
        self.state["n_done"] = n_done
        self.state["updated_at"] = time.time()
        self._write()

    def _write(self) -> None:
        tmp = self.path.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path)


class SaturationRunner:
    """Turns windows of a shard into ref / alt summaries and per-strand embeddings."""

    def __init__(
        self,
        engine: EpiBrainEngine,
        plan: Plan,
        strand: str,
        batch_size: int,
        flush_every: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError("--batch_size must be >= 1")
        self.engine = engine
        self.plan = plan
        self.strand = strand
        self.batch_size = batch_size
        self.flush_every = flush_every
        self.emb_strands = embedding_strands(strand)
        self.flank = int(plan.attrs["flank_bins"])
        self.window_size = engine.window_size
        dev = engine.device

        meta = engine.label_meta
        assert meta is not None
        chrom_rows = meta[~meta["modality"].str.startswith("RNA")]
        self.chromatin_tracks: list[str] = chrom_rows["trial"].tolist()
        self.celltypes: list[str] = list(engine.celltypes_ordered)
        self.chrom_dims = torch.as_tensor(chrom_rows["dim"].to_numpy(dtype=np.int64), device=dev)
        self.rna_dims_plus_gene = torch.as_tensor(engine.dims_for(RNA_MODALITY_FOR_GENE_STRAND["+"]), device=dev)
        self.rna_dims_minus_gene = torch.as_tensor(engine.dims_for(RNA_MODALITY_FOR_GENE_STRAND["-"]), device=dev)
        self.offsets = torch.arange(-self.flank, self.flank + 1, device=dev)
        self.eye = torch.eye(4, device=dev)

    @property
    def output_shape(self) -> OutputShape:
        return OutputShape(
            len(self.chromatin_tracks), len(self.celltypes), self.engine.celltype_hidden_dim, len(self.emb_strands)
        )

    # -- per-shard ----------------------------------------------------------
    def run_shard(self, store: ShardStore, progress: ProgressFile | None, desc: str) -> int:
        """Score every variant the shard still lacks; returns how many that was."""
        lay = store.layout
        todo_total = int((store.valid & ~store.done).sum())
        with tqdm(total=todo_total, desc=desc, mininterval=60, unit="var") as pbar:
            for wr in range(len(lay.windows)):
                sl = slice(lay.var_start[wr], lay.var_start[wr] + lay.n_var[wr])
                rows = np.flatnonzero(store.valid[sl] & ~store.done[sl]) + lay.var_start[wr]
                if len(rows) == 0 and store.ref_done[wr]:
                    continue
                self._run_window(store, wr, rows, progress, pbar)
        return todo_total

    # -- per-window ---------------------------------------------------------
    @torch.inference_mode()
    def _run_window(
        self, store: ShardStore, wr: int, rows: np.ndarray, progress: ProgressFile | None, pbar: tqdm
    ) -> None:
        eng, lay, plan = self.engine, store.layout, self.plan
        w = int(lay.windows[wr])
        chrom, center, out_start = plan.w_chrom[w], int(plan.w_center[w]), int(plan.w_out_start[w])
        seq, ctx_start = eng.fetch_context(chrom, center)
        if ctx_start + eng.geometry.crop_bp != out_start:
            raise RuntimeError(f"Window {w}: output start {ctx_start + eng.geometry.crop_bp} != plan {out_start}")
        dev = eng.device
        base = seq.to(dev)

        pos0 = store.pos[rows] - 1
        seq_idx = torch.as_tensor(pos0 - ctx_start, device=dev)
        var_bin = torch.as_tensor((pos0 - out_start) // self.window_size, device=dev)
        alt_code = torch.as_tensor(store.alt_code[rows].astype(np.int64), device=dev)
        if len(rows):
            fetched = base[seq_idx].argmax(-1)
            expected = torch.as_tensor(store.ref_code[rows].astype(np.int64), device=dev)
            n_bad = int((fetched != expected).sum())
            if n_bad:
                raise RuntimeError(f"Window {w} ({chrom}): {n_bad} reference bases differ from the model FASTA")

        exon_mask, plus_mask, n_exon_bins = self._exon_matrix(w, out_start)
        first_bin, n_refbins = int(lay.first_bin[wr]), int(lay.n_refbins[wr])

        jobs = np.concatenate([[-1], np.arange(len(rows))])  # -1 = reference
        bsz = self.batch_size
        ref_state: RefState | None = None
        buf = VariantBuffer()
        for b0 in range(0, len(jobs), bsz):
            batch = jobs[b0: b0 + bsz]
            slots = np.flatnonzero(batch >= 0)
            vi = torch.as_tensor(batch[slots], device=dev)
            slots_t = torch.as_tensor(slots, device=dev)

            seqs = base.unsqueeze(0).repeat(bsz, 1, 1)
            if len(slots):
                seqs[slots_t, seq_idx[vi]] = self.eye[alt_code[vi]]
            pred, emb = eng.forward(seqs, self.strand, emb_per_strand=True)  # emb [B, S, L, C, H]
            assert emb is not None

            if batch[0] == -1:
                ref_state = self._reference(pred[0], emb[0], first_bin, n_refbins, exon_mask, plus_mask)
                store.write_window_ref(
                    wr,
                    ref_state.chromatin.cpu().numpy(),
                    ref_state.embedding.cpu().numpy(),
                    ref_state.rna.cpu().numpy(),
                    n_exon_bins,
                )
            if not len(slots):
                continue
            assert ref_state is not None
            out = self._alternates(pred[slots_t], emb[slots_t], var_bin[vi], exon_mask, plus_mask)
            buf.add(rows[batch[slots]], VariantResults(**{k: v.cpu().numpy() for k, v in out.items()}))
            pbar.update(len(slots))
            if len(buf) >= self.flush_every:
                self._flush(store, wr, buf, progress)
        if len(buf):
            self._flush(store, wr, buf, progress)

    def _flush(self, store: ShardStore, wr: int, buf: VariantBuffer, progress: ProgressFile | None) -> None:
        rows, merged = buf.take()
        store.write_variants(wr, rows, merged)
        if progress is not None:
            progress.update(store.n_valid_done)

    # -- summaries ----------------------------------------------------------
    def _exon_matrix(self, w: int, out_start: int) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """[n_window, G] 0/1 exon-bin mask, [G] '+'-strand mask, [G] exon bins per gene."""
        plan, ws, n_window = self.plan, self.window_size, self.engine.n_window
        genes = plan.window_genes(w)
        mask = np.zeros((n_window, len(genes)), dtype=np.float32)
        for j, g in enumerate(genes):
            e0, e1 = plan.g_exon_ptr[g], plan.g_exon_ptr[g + 1]
            lo = np.clip((plan.ex_start[e0:e1] - out_start) // ws, 0, n_window)
            hi = np.clip((plan.ex_end[e0:e1] - out_start + ws - 1) // ws, 0, n_window)
            for a, b in zip(lo, hi):
                if b > a:
                    mask[a:b, j] = 1.0
        n_exon_bins = mask.sum(0).astype(np.int32)
        if len(genes) and (n_exon_bins == 0).any():
            raise RuntimeError(f"Window {w}: a listed gene has no exon bins in the output")
        dev = self.engine.device
        plus = torch.as_tensor(plan.g_strand[genes] == "+", device=dev)
        return torch.as_tensor(mask, device=dev), plus, n_exon_bins

    def _flank_sums(self, x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """x [n, n_window, T], centers [n, k] -> [n, k, T] sums over centre +/- flank bins."""
        idx = centers.unsqueeze(-1) + self.offsets  # [n, k, 2f+1]
        n = x.shape[0]
        rows = torch.arange(n, device=x.device).view(n, 1, 1)
        return x[rows, idx].sum(2)

    def _gene_sums(self, pred: torch.Tensor, exon_mask: torch.Tensor, plus_mask: torch.Tensor) -> torch.Tensor:
        """pred [n, n_window, D] -> [n, G, C] strand-matched RNA summed over exon bins."""
        if exon_mask.shape[1] == 0:
            return pred.new_zeros((pred.shape[0], 0, len(self.celltypes)))
        on_plus = torch.einsum("nlc,lg->ngc", pred[..., self.rna_dims_plus_gene], exon_mask)
        on_minus = torch.einsum("nlc,lg->ngc", pred[..., self.rna_dims_minus_gene], exon_mask)
        return torch.where(plus_mask.view(1, -1, 1), on_plus, on_minus)

    def _reference(
        self,
        pred_ref: torch.Tensor,
        emb_ref: torch.Tensor,
        first_bin: int,
        n_refbins: int,
        exon_mask: torch.Tensor,
        plus_mask: torch.Tensor,
    ) -> RefState:
        """pred_ref [n_window, D], emb_ref [S, n_window, C, H] -> reference summaries of one window."""
        dev = pred_ref.device
        bins = torch.arange(first_bin, first_bin + n_refbins, device=dev).unsqueeze(0)  # [1, R]
        chromatin = self._flank_sums(pred_ref[None][..., self.chrom_dims], bins)[0]  # [R, T]
        embedding = emb_ref[:, first_bin: first_bin + n_refbins].transpose(0, 1)  # [R, S, C, H]
        rna = self._gene_sums(pred_ref[None], exon_mask, plus_mask)[0]  # [G, C]
        return RefState(chromatin=chromatin, embedding=embedding, rna=rna)

    def _alternates(
        self,
        pred: torch.Tensor,
        emb: torch.Tensor,
        var_bin: torch.Tensor,
        exon_mask: torch.Tensor,
        plus_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """pred [n, n_window, D], emb [n, S, n_window, C, H], var_bin [n] -> per-variant outputs."""
        n = pred.shape[0]
        return {
            "chromatin_alt": self._flank_sums(pred[..., self.chrom_dims], var_bin.unsqueeze(1))[:, 0],  # [n, T]
            "emb_alt": emb.transpose(1, 2)[torch.arange(n, device=emb.device), var_bin],  # [n, S, C, H]
            "rna_alt": self._gene_sums(pred, exon_mask, plus_mask),  # [n, G, C]
        }


# ---------------------------------------------------------------------------
# Work distribution
# ---------------------------------------------------------------------------
class ShardClaimer:
    """Atomic mkdir locks in <run_dir>/locks; completion markers in <run_dir>/done."""

    def __init__(self, run_dir: Path, worker_id: str, candidates: list[int]) -> None:
        self.locks = run_dir / "locks"
        self.done = run_dir / "done"
        self.locks.mkdir(parents=True, exist_ok=True)
        self.done.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id
        self.candidates = candidates

    @staticmethod
    def _name(sid: int) -> str:
        return f"shard_{sid:05d}"

    def _owner(self, sid: int) -> str | None:
        try:
            return json.loads((self.locks / self._name(sid) / "owner.json").read_text())["worker_id"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return None

    def is_done(self, sid: int) -> bool:
        return (self.done / self._name(sid)).exists()

    def next_shard(self) -> int | None:
        locked = {p.name for p in self.locks.iterdir()}
        for sid in self.candidates:
            if self._name(sid) in locked and not self.is_done(sid) and self._owner(sid) == self.worker_id:
                logger.info(f"Resuming own shard {sid}")
                return sid
        for sid in self.candidates:
            if self._name(sid) in locked or self.is_done(sid):
                continue
            try:
                (self.locks / self._name(sid)).mkdir()
            except FileExistsError:
                continue
            owner = {"worker_id": self.worker_id, "host": socket.gethostname(), "pid": os.getpid(),
                     "claimed_at": time.time()}
            (self.locks / self._name(sid) / "owner.json").write_text(json.dumps(owner))
            logger.info(f"Claimed shard {sid}")
            return sid
        return None

    def mark_done(self, sid: int) -> None:
        (self.done / self._name(sid)).touch()


def check_run_config(run_dir: Path, settings: dict[str, object]) -> None:
    """All workers of a run must share model, plan and scoring settings."""
    path = run_dir / "run_config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
        if diff:
            raise SystemExit(f"Settings differ from {path} (saved, now): {diff}")
        return
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(settings, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run_dir",
                      help="Shared-filesystem mode: claim shards of <run_dir>/plan.h5, write <run_dir>/shards/")
    mode.add_argument("--shard", type=int,
                      help="Single-shard mode: run this shard of --plan into --output (cross-platform jobs)")
    p.add_argument("--plan", default=None, help="Plan file (run_dir mode default: <run_dir>/plan.h5)")
    p.add_argument("--output", default=None, help="Single-shard mode: output HDF5 file")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--worker_id", default=None, help="run_dir mode: stable id for resuming (default: <host>-<device>)")
    p.add_argument("--shards", type=int, nargs="*", default=None, help="run_dir mode: restrict to these shard ids")
    p.add_argument("--max_shards", type=int, default=None, help="run_dir mode: stop after this many shards")
    p.add_argument("--batch_size", type=int, default=2,
                   help="Sequences per forward pass per strand (both strands: 2x this)")
    p.add_argument("--strand", choices=STRAND_CHOICES, default=STRAND_BOTH)
    p.add_argument("--flush_every", type=int, default=512, help="Variants between saves")
    p.add_argument("--allow_tf32", action="store_true",
                   help="Allow TF32 convolutions/matmuls (faster on Ampere+, ~1e-3 relative error)")
    p.add_argument("--bican_root", default=str(ROOT),
                   help="BICAN checkout holding the untracked Chk/ and Data/source/ "
                        "(default: the checkout this script is in)")
    p.add_argument("--exp_name", "-e", default=DEFAULT_EXP_NAME)
    p.add_argument("--chk", default=DEFAULT_CHK)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--log_base", default=str(ROOT / "logs"),
                   help="Model configs, tracked in git (default: <this checkout>/logs)")
    p.add_argument("--chk_base", default=None, help="Default: <bican_root>/Chk")
    return p


def _check_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.shard is not None:
        if args.plan is None or args.output is None:
            p.error("--shard needs --plan and --output")
        claim_only = [f for f in ("worker_id", "shards", "max_shards") if getattr(args, f) is not None]
        if claim_only:
            p.error(f"--shard mode does not take {', '.join('--' + f for f in claim_only)}")
    elif args.output is not None:
        p.error("--output is for --shard mode")


def process_shard(
    runner: SaturationRunner,
    plan: Plan,
    sid: int,
    path: Path,
    fasta: Fasta,
    attrs: dict[str, object],
    progress_for: Callable[[ShardStore], ProgressFile] | None = None,
) -> None:
    """Create or resume one shard file and run every variant it still lacks."""
    layout = ShardLayout.build(plan, sid, runner.window_size)
    store = ShardStore.open_or_create(path, plan, sid, layout, fasta, runner.output_shape, attrs)
    device = runner.engine.device
    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    try:
        progress = progress_for(store) if progress_for is not None else None
        n_scored = runner.run_shard(store, progress, desc=f"shard {sid}")
        complete = store.complete
    finally:
        store.close()
    if not complete:
        raise RuntimeError(f"Shard {sid} finished its loop but has unfinished variants")
    elapsed = time.time() - t0
    peak = (
        f", peak GPU memory {torch.cuda.max_memory_reserved(device) / 2**20:,.0f} MiB reserved"
        f" ({torch.cuda.get_device_name(device)})" if on_cuda else ""
    )
    logger.info(
        f"Shard {sid} done: {n_scored:,} variants in {elapsed / 3600:.2f} h "
        f"({n_scored / max(elapsed, 1e-9):.2f} variants/s){peak} -> {path}"
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _check_args(parser, args)

    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    plan_path = Path(args.plan).resolve() if args.plan else run_dir / "plan.h5"
    plan = Plan.load(plan_path)
    bican_root = Path(args.bican_root).resolve()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32

    try:
        checkpoint, config = resolve_model_paths(
            args.checkpoint, args.config, args.exp_name, args.chk,
            args.log_base, args.chk_base or str(bican_root / "Chk"),
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    if run_dir is not None:
        check_run_config(run_dir, {
            "plan": str(plan.path),
            "checkpoint": str(Path(checkpoint).resolve()),
            "config": str(Path(config).resolve()),
            "strand": args.strand,
            "allow_tf32": args.allow_tf32,
            "format_version": FORMAT_VERSION,
        })

    engine = EpiBrainEngine(
        checkpoint, config, device=args.device, want_embedding=True, untransform=True, data_root=bican_root
    )
    geom = engine.geometry
    for key, value in (("seq_len", geom.seq_len), ("window_size", geom.window_size),
                       ("n_window", geom.n_window), ("crop_bp", geom.crop_bp)):
        if int(plan.attrs[key]) != value:
            raise SystemExit(f"Plan {key}={plan.attrs[key]} but model has {value}")

    runner = SaturationRunner(engine, plan, args.strand, args.batch_size, args.flush_every)
    attrs: dict[str, object] = {
        "plan": str(plan.path),
        "checkpoint": str(Path(checkpoint).resolve()),
        "strand": args.strand,
        "embedding_strands": json.dumps(list(runner.emb_strands)),
        "flank_bins": runner.flank,
        "window_size": geom.window_size,
        "chromatin_tracks": json.dumps(runner.chromatin_tracks),
        "celltypes": json.dumps(runner.celltypes),
        "rna_strand_rule": json.dumps(RNA_MODALITY_FOR_GENE_STRAND),
        "allow_tf32": args.allow_tf32,
        "batch_size": args.batch_size,
        "values": "untransformed model scale; predictions averaged over strands, embeddings per strand",
    }
    fasta = Fasta(engine.fasta_path)

    if args.shard is not None:
        if not 0 <= args.shard < plan.n_shards:
            raise SystemExit(f"--shard {args.shard} out of range [0, {plan.n_shards})")
        logger.info(f"Shard {args.shard} on {args.device}, batch {args.batch_size} -> {args.output}")
        process_shard(runner, plan, args.shard, Path(args.output).resolve(), fasta, attrs)
        return

    assert run_dir is not None
    worker_id = args.worker_id or f"{socket.gethostname().split('.')[0]}-{args.device.replace(':', '')}"
    candidates = list(range(plan.n_shards)) if args.shards is None else sorted(set(args.shards))
    bad = [s for s in candidates if not 0 <= s < plan.n_shards]
    if bad:
        raise SystemExit(f"Shard ids out of range [0, {plan.n_shards}): {bad}")
    claimer = ShardClaimer(run_dir, worker_id, candidates)
    logger.info(f"Worker {worker_id} on {args.device}: {len(candidates)} candidate shards, batch {args.batch_size}")

    n_processed = 0
    while args.max_shards is None or n_processed < args.max_shards:
        sid = claimer.next_shard()
        if sid is None:
            logger.info("No shards left to claim")
            break
        process_shard(
            runner, plan, sid, run_dir / "shards" / f"shard_{sid:05d}.h5", fasta, attrs,
            progress_for=lambda st, sid=sid: ProgressFile(run_dir, sid, worker_id, st.n_valid, st.n_valid_done),
        )
        claimer.mark_done(sid)
        n_processed += 1


if __name__ == "__main__":
    main()
