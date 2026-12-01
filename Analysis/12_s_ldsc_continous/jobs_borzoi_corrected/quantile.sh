#!/bin/bash
set -euo pipefail
NAME=$1
BASE=/gpfs/commons/groups/ren_lab/guojiezhong/BICAN
REF=$BASE/Analysis/12_ldsc/reference
LDSC_DIR=$REF/ldsc
ANN=$BASE/Analysis/12_s_ldsc_continous/annotations_by_trait/annotations_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats
RES=$BASE/Analysis/12_s_ldsc_continous/results_by_trait/results_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats
Q=$BASE/Analysis/12_s_ldsc_continous/quantile_results_by_trait/quantile_results_borzoi_corrected_PGC_Nature_2014_Schizophrenia_fullinfo.sumstats
mkdir -p $Q

# Step 2a: annotation sums by quantile (20 quantiles, MAF>0.05) -- matches the
# December run, whose all.quantile_h2g.txt has 20 rows (last row = top 5%).
perl $LDSC_DIR/ContinuousAnnotations/quantile_M.pl \
    --frqfile-chr $REF/1000G_EUR_Phase3_plink/1000G.EUR.QC. \
    --ref-annot-chr $REF/1000G_EUR_Phase3_baseline/baseline.,$ANN/$NAME/$NAME. \
    --annot-header $NAME \
    --nb-quantile 20 \
    --maf 0.05 \
    --exclude0 \
    --out $Q/$NAME.quantile_M.txt

# Step 2b: quantile-specific heritability
/gpfs/commons/home/guojiezhong/miniconda3/envs/ldsc/bin/Rscript \
    $LDSC_DIR/ContinuousAnnotations/quantile_h2g.r \
    $Q/$NAME.quantile_M.txt \
    $RES/$NAME \
    $Q/$NAME.quantile_h2g.txt
