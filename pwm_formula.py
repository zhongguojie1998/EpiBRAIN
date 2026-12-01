"""Render the PWM-from-attribution formula used in Analysis/02_motif_region_tomtom.py.

Index convention: i = base (A/C/G/T), j = position.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

fig = plt.figure(figsize=(9.0, 2.6), dpi=300)
fig.patch.set_facecolor("white")

fig.text(0.02, 0.5, r"$PWM_{i,j}\ =$", fontsize=20, va="center")
fig.text(0.245, 0.5, r"$\{$", fontsize=95, va="center", ha="center")

fig.text(0.29, 0.775,
         r"$\dfrac{2^{\,S_{i,j}-m_j}}{\sum_i 2^{\,S_{i,j}-m_j}}$", fontsize=18, va="center")
fig.text(0.53, 0.775, r"$m_j=\max_i S_{i,j}$", fontsize=16, va="center")
fig.text(0.78, 0.775, r"$if\ \sum_j S_{ref,j}\geq 0$", fontsize=17, va="center")

fig.text(0.29, 0.225,
         r"$\dfrac{2^{-S_{i,j}-m'_j}}{\sum_i 2^{-S_{i,j}-m'_j}}$", fontsize=18, va="center")
fig.text(0.53, 0.225, r"$m'_j=\max_i(-S_{i,j})$", fontsize=16, va="center")
fig.text(0.78, 0.225, r"$if\ \sum_j S_{ref,j}< 0$", fontsize=17, va="center")

fig.savefig("pwm_formula.png", bbox_inches="tight", facecolor="white")
