#!/bin/bash
set -euo pipefail
NAME=$1
BASE=/gpfs/commons/groups/ren_lab/guojiezhong/BICAN
REF=$BASE/Analysis/12_ldsc/reference
ANN=$BASE/Analysis/12_s_ldsc_continous/annotations_by_trait/annotations_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats/$NAME
RES=$BASE/Analysis/12_s_ldsc_continous/results_by_trait/results_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats
mkdir -p $RES

# Flags copied verbatim from the December run's logged Call (results_borzoi_*/all.log):
#   --not-M-5-50        normalise by M, not M_5_50 (also what the BICAN runs used)
#   --print-delete-vals emits .delete/.part_delete, required by quantile_h2g.r
#   no --frqfile-chr    December omitted it; --not-M-5-50 makes it unnecessary
# The munged sumstats path is likewise December's, not the stale one in
# 03_run_sldsc_regression.sh (which points at the raw enriched file).
/gpfs/commons/home/guojiezhong/miniconda3/envs/ldsc/bin/python $REF/ldsc/ldsc.py \
    --h2 $REF/GWAStraits/PGC.Nature.2014.Schizophrenia.sumstats.gz \
    --ref-ld-chr $REF/1000G_EUR_Phase3_baseline/baseline.,$ANN/$NAME. \
    --w-ld-chr $REF/weights_hm3_no_hla/weights. \
    --not-M-5-50 \
    --overlap-annot \
    --out $RES/$NAME \
    --print-coefficients \
    --print-delete-vals
