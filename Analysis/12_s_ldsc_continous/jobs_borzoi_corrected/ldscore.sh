#!/bin/bash
set -euo pipefail
NAME=$1; CHR=$2
BASE=/gpfs/commons/groups/ren_lab/guojiezhong/BICAN
REF=$BASE/Analysis/12_ldsc/reference
ANN=$BASE/Analysis/12_s_ldsc_continous/annotations_by_trait/annotations_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats/$NAME
OUT=$ANN/$NAME.$CHR
[ -f "$OUT.l2.ldscore.gz" ] && { echo "chr$CHR already done"; exit 0; }
/gpfs/commons/home/guojiezhong/miniconda3/envs/ldsc/bin/python $REF/ldsc/ldsc.py \
    --l2 \
    --bfile $REF/1000G_EUR_Phase3_plink/1000G.EUR.QC.$CHR \
    --ld-wind-cm 1 \
    --annot $ANN/$NAME.$CHR.annot.gz \
    --out $OUT \
    --print-snps $BASE/Analysis/12_s_ldsc_continous/listHM3.txt
