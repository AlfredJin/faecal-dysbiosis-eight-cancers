# -*- coding: utf-8 -*-
"""Supplementary Figure 1 | Compositional confirmation and prevalence shifts

Output: figures_out/FigS1_aitchison_prevalence.pdf and .png
Inputs: results/supp_aitchison_permanova.csv, supp_aitchison_permdisp.json, results/da_species_q.csv
Shared helpers (paths, palette, PERMANOVA, CLR, plot style) come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

set_style()
m = load_meta()
CAN = [g for g in GROUP_ORDER if g not in ("Health", "Benign")]
GCOL = PALETTE


fig = plt.figure(figsize=(7.09, 5.4))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.15], hspace=0.62, wspace=0.42)

ai = pd.read_csv(os.path.join(RES, "supp_aitchison_permanova.csv"))
ax = fig.add_subplot(gs[0, 0])
lab = ["Group", "Group +\ncovariates", "Covariates", "Collection\nera"]
vals = [ai.R2[0]*100, ai.R2[1]*100, ai.R2[2]*100, ai.R2[3]*100]
cols = ["#E15759", "#E15759", "#9C9C9C", "#4E79A7"]
b = ax.bar(range(4), vals, color=cols, width=0.66, edgecolor="none")
for i, v in enumerate(vals):
    ax.text(i, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=5.4)
ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=5.4)
ax.set_ylabel("Explained variance, Aitchison (%%)", fontsize=6)
ax.set_ylim(0, max(vals)*1.28)
ax.set_title("Aitchison distance: variance components", fontsize=6.4, loc="left")

# b: prevalence shift distribution
pv = pd.read_csv(os.path.join(RES, "supp_prevalence_da.csv"))
ax = fig.add_subplot(gs[0, 1])
for i, g in enumerate(CAN + ["Benign"]):
    d = pv[pv.group == g]
    ax.scatter(np.full(len(d), i) + np.random.default_rng(3).normal(0, 0.07, len(d)),
               d["diff"], s=1.6, color=GCOL.get(g, "#999"), alpha=0.55, linewidth=0)
    sig = d[d.q < 0.05]
    ax.scatter(np.full(len(sig), i), sig["diff"], s=4.2, color=GCOL.get(g, "#999"),
               edgecolor="k", linewidth=0.15, zorder=4)
ax.axhline(0, color="k", lw=0.4)
ax.set_xticks(range(len(CAN)+1)); ax.set_xticklabels([lbl(g) for g in CAN]+["Benign"], rotation=90, fontsize=5.2)
ax.set_ylabel("Prevalence difference (case - control, %)", fontsize=5.8)
ax.set_title("Species prevalence shifts (Fisher, FDR<0.05 ringed)", fontsize=6, loc="left")

# c: Aitchison PCoA coloured by era within health, small
D = np.load(os.path.join(RES, "aitchison_dist.npy"))
sub = m.dropna(subset=["age", "sex", "bmi", "year"])
ax = fig.add_subplot(gs[1, :])
pc = pd.read_csv(os.path.join(RES, "pcoa.csv"), index_col=0)
heal = m[m.group == "Health"]
for yr, cc, mk in [(2023, "#4E79A7", "o"), (2025, "#A0CBE8", "^")]:
    ids = [i for i in heal.index[heal.year == yr] if i in pc.index]
    ax.scatter(pc.loc[ids, "PC1"], pc.loc[ids, "PC2"], s=2.2, color=cc, marker=mk,
               alpha=0.6, linewidth=0, label=f"Healthy {yr} (n={len(ids)})")
for g in CAN:
    ids = [i for i in m.index[m.group == g] if i in pc.index]
    ax.scatter(pc.loc[ids, "PC1"], pc.loc[ids, "PC2"], s=1.4, color=GCOL[g], alpha=0.22,
               linewidth=0, label=g)
ax.set_xlabel("PC1 (31.4%)", fontsize=6); ax.set_ylabel("PC2 (23.3%)", fontsize=6)
ax.legend(fontsize=4.2, ncol=3, frameon=False, markerscale=3, loc="upper right",
          handletextpad=0.2, columnspacing=0.7, borderpad=0.1)
ax.set_title("Bray-Curtis ordination: healthy 2023 vs 2025 overlap", fontsize=6.4, loc="left")
save(fig, "FigS1_aitchison_prevalence")
