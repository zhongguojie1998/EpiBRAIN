# %%
"""Top-5% heritability barplot: BICAN BasalGanglia cell types vs Borzoi baselines.

Bars    : per-cell-type BICAN annotations, top quantile (5%) prop_h2g.
Ref lines: Borzoi All   -- L2 over all 7,611 tracks
           Borzoi Brain -- L2 over the 296 brain tracks (brain_tracks.txt)
Both Borzoi lines are recomputed from borzoi_schizo_corrected.h5 (fixed relative
positional basis) using results/local_log_square, the same score as the bars.
"""
import glob
import importlib.util

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

BASE = '/gpfs/commons/groups/ren_lab/guojiezhong/BICAN'
TRAIT = 'PGC_Nature_2014_Schizophrenia_fullinfo.sumstats'
QDIR = f'{BASE}/Analysis/12_s_ldsc_continous/quantile_results_by_trait'
BICAN_Q = f'{QDIR}/quantile_results_{TRAIT}'
BORZOI_Q = f'{QDIR}/quantile_results_borzoi_corrected_{TRAIT}'
FIGDIR = f'{BASE}/figures/12_s_ldsc_continous'

spec = importlib.util.spec_from_file_location(
    "subclass_colors_module", f"{BASE}/Analysis/00_basalganglia_subclass_colors.py")
subclass_colors_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subclass_colors_module)
subclass_colors = {k.replace(' ', '-'): v
                   for k, v in subclass_colors_module.subclass_colors.items()}

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# %% load BICAN per-track top-5%
files = glob.glob(f'{BICAN_Q}/*h2g.txt')
tracks = [f.split('/')[-1].replace('.quantile_h2g.txt', '') for f in files]
df_meta = pd.read_csv(
    f'{BASE}/Data/data_config/basal_ganglia_miniatlas_drop_celltype_v1.csv',
    sep=',', index_col=0)

res_matrix, res_matrix_se = pd.DataFrame(), pd.DataFrame()
for _, row in df_meta.iterrows():
    track_name = row['exp']
    if track_name not in tracks:
        continue
    df_temp = pd.read_csv(f'{BICAN_Q}/{track_name}.quantile_h2g.txt', sep='\t')
    res_temp = df_temp[['prop_h2g']].rename(columns={'prop_h2g': track_name})
    res_temp_se = df_temp[['prop_h2g_se']].rename(columns={'prop_h2g_se': track_name})
    res_matrix = res_temp if res_matrix.empty else pd.concat([res_matrix, res_temp], axis=1)
    res_matrix_se = (res_temp_se if res_matrix_se.empty
                     else pd.concat([res_matrix_se, res_temp_se], axis=1))

# %% Borzoi reference lines (top quantile = last row = top 5%)
borzoi = {}
for name, label, color in (('all', 'Borzoi All Top 5%', 'red'),
                           ('brain', 'Borzoi Brain Top 5%', 'darkblue')):
    r = pd.read_csv(f'{BORZOI_Q}/{name}.quantile_h2g.txt', sep='\t')
    borzoi[name] = (r['prop_h2g'].values[-1], r['prop_h2g_se'].values[-1], label, color)
    print(f'{label}: {borzoi[name][0]:.6f} +/- {borzoi[name][1]:.6f}')

# %% barplot per modality
basal_ganglia_celltypes = df_meta[df_meta['atlas_name'] == 'BasalGanglia'].copy()
for modality in basal_ganglia_celltypes['modality'].unique():
    mod = basal_ganglia_celltypes[basal_ganglia_celltypes['modality'] == modality]
    cols = [c for c in mod['exp'].values if c in res_matrix.columns]
    if not cols:
        continue
    top10 = res_matrix[cols].iloc[-1, :]
    top10_se = res_matrix_se[cols].iloc[-1, :]
    top10.index = [mod[mod['exp'] == i]['celltype'].values[0].replace('BasalGanglia-', '')
                   for i in top10.index]
    top10_se.index = top10.index
    top10 = top10.sort_values(ascending=False)
    top10_se = top10_se[top10.index]
    colors = [subclass_colors.get(ct, '#808080') for ct in top10.index]

    fig, ax = plt.subplots(figsize=(6, 4))
    top10.plot(kind='bar', yerr=top10_se, ax=ax, capsize=4,
               color=colors, edgecolor='black')
    for _, (val, se, label, color) in borzoi.items():
        ax.axhline(y=val, color=color, linestyle='--', linewidth=1.2)
        ax.fill_between([-1, len(top10)], val - se, val + se, color=color, alpha=0.15)
    ax.set_xlim(-0.7, len(top10) - 0.3)
    plt.xticks(rotation=45, ha='right')
    ax.set_title(f'Schizophrenia Heritability - {modality}')
    ax.set_ylabel('Proportion of Heritability')
    ax.set_xlabel('Basal Ganglia Cell Types')
    ax.legend(handles=[Line2D([0], [0], color=c, linestyle='--', label=l)
                       for _, (_, _, l, c) in borzoi.items()],
              loc='upper right', fontsize=8)
    fig.tight_layout()
    out = f'{FIGDIR}/schizophrenia_basal_ganglia_{modality}_top10_barplot_no_eqtl_prop_h2g.pdf'
    fig.savefig(out)
    plt.close(fig)
    print(f'saved {out}')
