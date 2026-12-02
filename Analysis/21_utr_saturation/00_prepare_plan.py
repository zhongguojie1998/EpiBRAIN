#!/usr/bin/env python3
"""
Plan a UTR saturation-mutagenesis run with EpiBRAIN.

Merges overlapping UTRs, splits merged runs into pieces of at most --max_window_bp
(100 bp by default), centres one model window on each piece, lists the genes whose
exons fall inside each window's output, and packs consecutive windows into shards
of about --variants_per_shard variants for 01_run_saturation.py. CPU only.

Shard size sets the run time of one job element: at 1,600 variants a shard takes
~10 min on an RTX PRO 6000 Blackwell (2.4 variants/s) and ~20 min on an A40
(1.3 variants/s), strict fp32, batch 2 (pilot, 2026-12-01). Each window adds one
reference pass, under 1% of a 300-variant window.

Variants are implicit: every SNV (3 per bp) inside each merged UTR. Window w owns
global variant rows [var_offset[w], var_offset[w] + n_var[w]); 0-based position p
maps to rows var_offset[w] + 3 * (p - start[w]) + k, where k runs over the three
non-reference bases in ACGT order.

Output <output_dir>/plan.h5
    attrs      seq_len, window_size, n_window, crop_bp, flank_bins, biotypes, bed,
               gtf, fasta, config, n_windows, n_variants, n_shards
    windows/   chrom, start, end, center, out_start, n_var, var_offset, shard,
               gene_ptr [n_windows + 1] (CSR into window_genes/)
    window_genes/  gene (row in genes/), covered_exon_bp
    genes/     gene_id, gene_name, gene_type, chrom, strand, exon_bp,
               exon_ptr [n_genes + 1] (CSR into exons/)
    exons/     start, end            0-based half-open, merged per gene
    utr/       chrom, start, end, name, id, window   one row per input BED row
    shards/    window_start, n_windows, var_offset, n_var

Usage:
    python Analysis/21_utr_saturation/00_prepare_plan.py \
        --bed /home/az2798/Hi-Res/generated_data/processed_utr_metadata.bed \
        --output_dir Res/utr_saturation

    # pilot: first 40 shards only
    python Analysis/21_utr_saturation/00_prepare_plan.py \
        --bed processed_utr_metadata.bed --output_dir Res/utr_saturation_pilot --max_shards 40
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "Model"))
sys.path.append(str(ROOT / "Analysis"))

from epibrain_engine import (  # noqa: E402
    DEFAULT_EXP_NAME,
    OutputGeometry,
    load_model_config,
    read_chrom_sizes,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CONFIG = ROOT / "logs" / DEFAULT_EXP_NAME / "overall_setting.yaml"  # tracked in git
GTF_REL = "Data/source/gencode.v48.annotation.gtf.gz"  # under --bican_root
DEFAULT_BIOTYPES = ("protein_coding", "lncRNA")

_ATTR_RE = {
    "gene_id": re.compile(r'gene_id "([^"]+)"'),
    "gene_name": re.compile(r'gene_name "([^"]+)"'),
    "gene_type": re.compile(r'gene_type "([^"]+)"'),
}


# ---------------------------------------------------------------------------
# UTR windows
# ---------------------------------------------------------------------------
def load_utr_bed(path: Path, chrom_sizes: dict[str, int], exclude: set[str]) -> pd.DataFrame:
    """BED rows (chrom, start, end [, name, id]) on chromosomes present in the FASTA."""
    bed = pd.read_csv(path, sep="\t", header=None, comment="#", dtype={0: str})
    if bed.shape[1] < 3:
        raise ValueError(f"{path} needs at least 3 columns (chrom, start, end)")
    out = pd.DataFrame({
        "chrom": bed[0].astype(str),
        "start": bed[1].astype(np.int64),
        "end": bed[2].astype(np.int64),
        "name": bed[3].astype(str) if bed.shape[1] > 3 else "",
        "id": bed[4].astype(str) if bed.shape[1] > 4 else "",
    })
    bad = out["end"] <= out["start"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} BED rows have end <= start")

    keep = ~out["chrom"].isin(exclude) & out["chrom"].isin(chrom_sizes.keys())
    dropped = out.loc[~keep, "chrom"].value_counts()
    if len(dropped):
        logger.info(f"Dropped {int((~keep).sum())} BED rows on excluded/unknown chromosomes: {dropped.to_dict()}")
    out = out[keep].reset_index(drop=True)

    over = out["end"] > out["chrom"].map(chrom_sizes)
    if over.any():
        raise ValueError(f"{int(over.sum())} BED rows extend past the chromosome end")
    return out


def merge_and_split(bed: pd.DataFrame, chrom_order: list[str], max_window_bp: int) -> pd.DataFrame:
    """Merge overlapping/adjacent rows per chromosome; split merged runs longer than max_window_bp."""
    rows: list[tuple[str, int, int]] = []
    order = {c: i for i, c in enumerate(chrom_order)}
    for chrom in sorted(bed["chrom"].unique(), key=lambda c: order[c]):
        sub = bed[bed["chrom"] == chrom].sort_values("start")
        cur_s, cur_e = -1, -1
        merged: list[tuple[int, int]] = []
        for s, e in zip(sub["start"].to_numpy(), sub["end"].to_numpy()):
            if s > cur_e:
                if cur_e >= 0:
                    merged.append((cur_s, cur_e))
                cur_s, cur_e = int(s), int(e)
            else:
                cur_e = max(cur_e, int(e))
        merged.append((cur_s, cur_e))

        for s, e in merged:
            n_pieces = -(-(e - s) // max_window_bp)
            edges = np.linspace(s, e, n_pieces + 1).round().astype(np.int64)
            rows.extend((chrom, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]))
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def assign_utr_rows(bed: pd.DataFrame, windows: pd.DataFrame) -> np.ndarray:
    """Window index holding each BED row's start position; -1 when no window holds it."""
    out = np.full(len(bed), -1, dtype=np.int32)
    for chrom, w in windows.groupby("chrom", sort=False):
        mask = (bed["chrom"] == chrom).to_numpy()
        starts = bed.loc[mask, "start"].to_numpy()
        pos = np.searchsorted(w["start"].to_numpy(), starts, side="right") - 1
        inside = (pos >= 0) & (starts < w["end"].to_numpy()[np.clip(pos, 0, None)])
        out[np.flatnonzero(mask)[inside]] = w.index.to_numpy()[pos[inside]]
    return out


def count_label_tracks(cfg_log_dir: str) -> tuple[int, int]:
    """(# non-RNA tracks, # cell types) from the model's regression_label_meta.csv."""
    meta = pd.read_csv(ROOT / cfg_log_dir / "regression_label_meta.csv")
    n_chromatin = int((~meta["modality"].str.startswith("RNA")).sum())
    return n_chromatin, int(meta["cell_type"].nunique())


# ---------------------------------------------------------------------------
# Genes
# ---------------------------------------------------------------------------
@dataclass
class GeneTable:
    meta: pd.DataFrame  # gene_id, gene_name, gene_type, chrom, strand, gene_start, gene_end, exon_bp
    exon_ptr: np.ndarray  # [n_genes + 1]
    exon_start: np.ndarray
    exon_end: np.ndarray


def load_genes(gtf_path: Path, biotypes: set[str], chroms: set[str]) -> GeneTable:
    """Union of all transcripts' exons per gene, for genes of the requested biotypes."""
    exons: dict[str, list[tuple[int, int]]] = {}
    info: dict[str, tuple[str, str, str, str]] = {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t", 8)
            if len(parts) < 9 or parts[2] != "exon" or parts[0] not in chroms:
                continue
            attrs = parts[8]
            m_type = _ATTR_RE["gene_type"].search(attrs)
            if m_type is None or m_type.group(1) not in biotypes:
                continue
            m_id = _ATTR_RE["gene_id"].search(attrs)
            if m_id is None:
                continue
            gid = m_id.group(1)
            if gid not in info:
                m_name = _ATTR_RE["gene_name"].search(attrs)
                info[gid] = (m_name.group(1) if m_name else gid, m_type.group(1), parts[0], parts[6])
            exons.setdefault(gid, []).append((int(parts[3]) - 1, int(parts[4])))

    if not info:
        raise ValueError(f"No exons of biotypes {sorted(biotypes)} in {gtf_path}")

    gene_ids = sorted(info, key=lambda g: (info[g][2], min(s for s, _ in exons[g])))
    ptr = [0]
    ex_s: list[int] = []
    ex_e: list[int] = []
    records = []
    for gid in gene_ids:
        merged: list[list[int]] = []
        for s, e in sorted(exons[gid]):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        ex_s.extend(m[0] for m in merged)
        ex_e.extend(m[1] for m in merged)
        ptr.append(len(ex_s))
        name, gtype, chrom, strand = info[gid]
        if strand not in ("+", "-"):
            raise ValueError(f"Gene {gid} has strand '{strand}'")
        records.append((gid, name, gtype, chrom, strand, merged[0][0], merged[-1][1],
                        sum(e - s for s, e in merged)))

    meta = pd.DataFrame(records, columns=[
        "gene_id", "gene_name", "gene_type", "chrom", "strand", "gene_start", "gene_end", "exon_bp",
    ])
    logger.info(f"Loaded {len(meta)} genes ({meta['gene_type'].value_counts().to_dict()}), {len(ex_s)} merged exons")
    return GeneTable(meta, np.asarray(ptr, dtype=np.int64),
                     np.asarray(ex_s, dtype=np.int64), np.asarray(ex_e, dtype=np.int64))


def genes_per_window(
    windows: pd.DataFrame, genes: GeneTable, output_span: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR (gene_ptr, gene_idx, covered_exon_bp) of genes with exonic bp inside each window's output."""
    gm = genes.meta
    ptr = [0]
    idx: list[np.ndarray] = []
    cov: list[np.ndarray] = []
    by_chrom = {c: g.index.to_numpy() for c, g in gm.groupby("chrom", sort=False)}
    max_len = int((gm["gene_end"] - gm["gene_start"]).max())

    for chrom, out_start in zip(windows["chrom"].to_numpy(), windows["out_start"].to_numpy()):
        out_end = out_start + output_span
        cand = by_chrom.get(chrom)
        if cand is None:
            ptr.append(ptr[-1])
            continue
        g_start = gm["gene_start"].to_numpy()[cand]
        lo = np.searchsorted(g_start, out_start - max_len, side="left")
        hi = np.searchsorted(g_start, out_end, side="left")
        sel = cand[lo:hi]
        sel = sel[gm["gene_end"].to_numpy()[sel] > out_start]
        if len(sel) == 0:
            ptr.append(ptr[-1])
            continue

        e0 = genes.exon_ptr[sel]
        e1 = genes.exon_ptr[sel + 1]
        flat = np.concatenate([np.arange(a, b) for a, b in zip(e0, e1)])
        overlap = np.clip(
            np.minimum(genes.exon_end[flat], out_end) - np.maximum(genes.exon_start[flat], out_start), 0, None
        )
        covered = np.add.reduceat(overlap, np.concatenate([[0], np.cumsum(e1 - e0)[:-1]]))
        keep = covered > 0
        idx.append(sel[keep])
        cov.append(covered[keep])
        ptr.append(ptr[-1] + int(keep.sum()))

    gene_idx = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
    covered_bp = np.concatenate(cov) if cov else np.zeros(0, dtype=np.int64)
    return np.asarray(ptr, dtype=np.int64), gene_idx.astype(np.int32), covered_bp.astype(np.int64)


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------
def assign_shards(n_var: np.ndarray, variants_per_shard: int) -> np.ndarray:
    """
    Consecutive windows per shard. A window joins the open shard when that brings the
    shard's variant count closer to variants_per_shard (acc + n/2 <= target), so every
    shard holds the target +/- half of its largest window.
    """
    shard = np.empty(len(n_var), dtype=np.int32)
    sid, acc = 0, 0
    for i, n in enumerate(n_var):
        if acc > 0 and 2 * acc + int(n) > 2 * variants_per_shard:
            sid, acc = sid + 1, 0
        shard[i] = sid
        acc += int(n)
    return shard


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _write_table(grp: h5py.Group, df: pd.DataFrame) -> None:
    str_dt = h5py.string_dtype()
    for col in df.columns:
        values = df[col].to_numpy()
        if values.dtype == object:
            grp.create_dataset(col, data=values.astype(object), dtype=str_dt)
        else:
            grp.create_dataset(col, data=values)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bed", required=True, help="UTR BED: chrom, start, end [, name, id]")
    p.add_argument("--output_dir", "-o", required=True)
    p.add_argument("--bican_root", default=str(ROOT),
                   help="BICAN checkout holding Data/source/ (FASTA, GTF); default: this checkout")
    p.add_argument("--gtf", default=None, help=f"Default: <bican_root>/{GTF_REL}")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="Model overall_setting.yaml (geometry + FASTA)")
    p.add_argument("--biotypes", nargs="+", default=list(DEFAULT_BIOTYPES), help="GENCODE gene_type values for RNA genes")
    p.add_argument("--exclude_chroms", nargs="*", default=["chrM"])
    p.add_argument("--flank_bins", type=int, default=31,
                   help="Chromatin signal = variant bin +/- flank_bins (31 -> 63 bins, 2,016 bp)")
    p.add_argument("--max_window_bp", type=int, default=100,
                   help="Split merged UTR runs into windows of at most this many bp (3 variants per bp); "
                        "smaller windows pack shards closer to --variants_per_shard")
    p.add_argument("--variants_per_shard", type=int, default=1_600,
                   help="Target variants per shard (one job element); sets its run time")
    p.add_argument("--max_shards", type=int, default=None, help="Keep only the first N shards (pilot runs)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing plan.h5")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_path = Path(args.output_dir) / "plan.h5"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists; pass --force to overwrite (running shards depend on it)")

    cfg = load_model_config(args.config)
    geom = OutputGeometry.from_config(cfg)
    bican_root = Path(args.bican_root).resolve()
    gtf_path = Path(args.gtf) if args.gtf else bican_root / GTF_REL
    fasta_path = str((bican_root / cfg.data.refer_genom).resolve())
    chrom_sizes = read_chrom_sizes(fasta_path)
    if not chrom_sizes:
        raise SystemExit(f"FASTA index {fasta_path}.fai is required")

    max_span = geom.output_span - 2 * (args.flank_bins + 1) * geom.window_size
    if args.max_window_bp > max_span:
        raise SystemExit(f"--max_window_bp {args.max_window_bp} exceeds the usable output span {max_span}")

    bed = load_utr_bed(Path(args.bed), chrom_sizes, set(args.exclude_chroms))
    windows = merge_and_split(bed, list(chrom_sizes), args.max_window_bp)
    windows["n_var"] = 3 * (windows["end"] - windows["start"])
    windows["shard"] = assign_shards(windows["n_var"].to_numpy(), args.variants_per_shard)
    if args.max_shards is not None:
        windows = windows[windows["shard"] < args.max_shards].copy()

    windows["center"] = (windows["start"] + windows["end"]) // 2
    windows["out_start"] = windows["center"].map(geom.output_start).astype(np.int64)
    first_bin = (windows["start"] - windows["out_start"]) // geom.window_size
    last_bin = (windows["end"] - 1 - windows["out_start"]) // geom.window_size
    if (first_bin < args.flank_bins).any() or (last_bin >= geom.n_window - args.flank_bins).any():
        raise RuntimeError("Some UTR positions have flank bins outside the model output")
    windows["var_offset"] = np.concatenate([[0], np.cumsum(windows["n_var"].to_numpy())[:-1]])
    utr_window = assign_utr_rows(bed, windows)
    if args.max_shards is not None:
        bed, utr_window = bed[utr_window >= 0].reset_index(drop=True), utr_window[utr_window >= 0]
        logger.info(f"Pilot: kept {args.max_shards} shards, {len(windows)} windows, {len(bed)} BED rows")
    elif (utr_window < 0).any():
        raise RuntimeError(f"{int((utr_window < 0).sum())} BED rows fall outside the merged windows")

    genes = load_genes(gtf_path, set(args.biotypes), set(windows["chrom"].unique()))
    gene_ptr, gene_idx, covered_bp = genes_per_window(windows, genes, geom.output_span)

    n_var = windows["n_var"].to_numpy()
    n_genes = np.diff(gene_ptr)
    shard_df = (
        windows.reset_index().groupby("shard")
        .agg(window_start=("index", "min"), n_windows=("index", "size"),
             var_offset=("var_offset", "min"), n_var=("n_var", "sum"))
        .reset_index(drop=True)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as hf:
        hf.attrs.update({
            "seq_len": geom.seq_len, "window_size": geom.window_size, "n_window": geom.n_window,
            "crop_bp": geom.crop_bp, "flank_bins": args.flank_bins,
            "biotypes": ",".join(args.biotypes), "bed": str(Path(args.bed).resolve()),
            "gtf": str(gtf_path.resolve()), "fasta": fasta_path,
            "config": str(Path(args.config).resolve()),
            "n_windows": len(windows), "n_variants": int(n_var.sum()), "n_shards": len(shard_df),
        })
        _write_table(hf.create_group("windows"), windows[
            ["chrom", "start", "end", "center", "out_start", "n_var", "var_offset", "shard"]
        ].astype({"chrom": object}))
        hf["windows"].create_dataset("gene_ptr", data=gene_ptr)
        wg = hf.create_group("window_genes")
        wg.create_dataset("gene", data=gene_idx)
        wg.create_dataset("covered_exon_bp", data=covered_bp)
        _write_table(hf.create_group("genes"), genes.meta[
            ["gene_id", "gene_name", "gene_type", "chrom", "strand", "exon_bp"]
        ].astype({c: object for c in ("gene_id", "gene_name", "gene_type", "chrom", "strand")}))
        hf["genes"].create_dataset("exon_ptr", data=genes.exon_ptr)
        ex = hf.create_group("exons")
        ex.create_dataset("start", data=genes.exon_start)
        ex.create_dataset("end", data=genes.exon_end)
        utr = bed.assign(window=utr_window).astype({"chrom": object, "name": object, "id": object})
        _write_table(hf.create_group("utr"), utr)
        _write_table(hf.create_group("shards"), shard_df)
    os.replace(tmp_path, out_path)

    logger.info(
        f"Wrote {out_path}: {len(windows)} windows, {int(n_var.sum()):,} variants, "
        f"{len(shard_df)} shards; genes per window mean {n_genes.mean():.1f}, "
        f"SNV-weighted mean {np.average(n_genes, weights=n_var):.1f}"
    )
    n_chromatin, n_ct = count_label_tracks(cfg.logging.log_dir)
    hidden = int(cfg.model.output_heads.celltype_hidden_dim)
    emb_strands = 2  # 01_run_saturation.py --strand both (default) keeps one embedding per strand
    est_bytes = 4 * (
        int(n_var.sum()) * (n_chromatin + emb_strands * n_ct * hidden)  # chromatin alt, alt embeddings
        + int((n_genes * n_var).sum()) * n_ct  # RNA alt
    )
    logger.info(
        f"Expected variant-level output ~{est_bytes / 1e12:.2f} TB "
        f"(fp32, {n_chromatin} chromatin tracks, {n_ct} cell types, {emb_strands} embedding strands)"
    )


if __name__ == "__main__":
    main()
