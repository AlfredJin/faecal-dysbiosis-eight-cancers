# -*- coding: utf-8 -*-
"""Figure 8 | Host phenotype and the microbiome

Output: figures_out/Fig8_host_phenotype.pdf and .png
Inputs: results/host_corr_r.csv, results/host_corr_q.csv, results/mets_health_trend.csv
Shared helpers (paths, palette, PERMANOVA, CLR, plot style) come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy import stats

set_style()
m = load_meta()
G = list(GROUP_ORDER); COL = [PALETTE[g] for g in G]
BAD = ("metagenome", "Unassigned", "unidentified", "uncultured_bacterium", "uncultured_organism")
def clean(s): return not any(b.lower() in s.lower() for b in BAD)


R = pd.read_csv(os.path.join(RES, "host_corr_r.csv"), index_col=0)
Qh = pd.read_csv(os.path.join(RES, "host_corr_q.csv"), index_col=0)
R = R[Qh.columns]; Qh = Qh[R.columns]
keepc = [c for c in R.columns if c in ("shannon", "richness") or clean(c)]
R = R[keepc]; Qh = Qh[R.columns]

fig = plt.figure(figsize=(7.09, 6.3))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.70, wspace=0.40,
              left=0.15, right=0.985, top=0.952, bottom=0.13)

ax = fig.add_subplot(gs[0, :])
im = ax.imshow(R.values, cmap="RdBu_r", aspect="auto", norm=TwoSlopeNorm(vcenter=0, vmin=-0.2, vmax=0.2))
ax.set_xticks(np.arange(R.shape[1]))
ax.set_xticklabels([c.replace("_", " ") for c in R.columns], rotation=45, ha="right", fontsize=5.6,
                   fontstyle="italic")
ax.set_yticks(np.arange(R.shape[0])); ax.set_yticklabels(R.index, fontsize=6.2)
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        q = Qh.values[i, j]
        if q < 0.05:
            ax.text(j, i, "***" if q < 0.001 else "**" if q < 0.01 else "*", ha="center", va="center",
                    fontsize=4.4, color="white" if abs(R.values[i, j]) > 0.13 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.016, pad=0.01)
cb.set_label("Partial Spearman r", fontsize=6.4); cb.ax.tick_params(labelsize=5.8)
ax.set_title("Host phenotype and microbiome: partial correlations", loc="left", pad=6)
ax.text(1.0, 1.06, "adjusted for cancer group, age, sex, BMI, year", transform=ax.transAxes,
        ha="right", fontsize=5.6, color="#666666")
panel(ax, "a", x=-0.115)

# b) glucose vs shannon
ax = fig.add_subplot(gs[1, 0])
d = m.dropna(subset=["glu", "shannon"])
d = d[d.glu < 15]
for g in G:
    s = d[d.group == g]
    ax.scatter(s.glu, s.shannon, s=1.6, color=PALETTE[g], alpha=0.45, lw=0, rasterized=True)
rho, pv = stats.spearmanr(d.glu, d.shannon)
ax.set_xlabel("Fasting glucose (mmol/L)"); ax.set_ylabel("Shannon diversity")
ax.set_title("Glycaemia and diversity", loc="left")
ax.text(0.97, 0.06, f"rho = {rho:.2f}, P = {pv:.1e}", transform=ax.transAxes, ha="right", fontsize=6.0)
panel(ax, "b")

# c) distance to cancer centroid by MetS
ax = fig.add_subplot(gs[1, 1])
pc = pd.read_csv(os.path.join(RES, "pcoa.csv"), index_col=0)
cen = pc.loc[m.index[m.group.isin(CANCERS)], ["PC1", "PC2", "PC3"]].mean(0).values
hh = m[m.group == "Health"]
P = pc.loc[hh.index, ["PC1", "PC2", "PC3"]].values
dd = np.sqrt(((P - cen)**2).sum(1))
ks = [k for k in range(5) if (hh.MetS_n == k).sum() >= 8]
data = [dd[(hh.MetS_n == k).values] for k in ks]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                medianprops=dict(color="white", lw=1.0))
for patch in bp["boxes"]:
    patch.set_facecolor("#9ECAE1"); patch.set_edgecolor("#4292C6"); patch.set_linewidth(0.6)
for i, d_ in enumerate(data):
    ax.scatter(i+1 + np.random.default_rng(i).uniform(-0.14, 0.14, len(d_)), d_, s=2.2,
               color="#333333", alpha=0.45, lw=0)
ax.set_xticks(np.arange(len(ks))+1)
ax.set_xticklabels([f"{k}\n(n={len(hh[hh.MetS_n==k])})" for k in ks])
ax.set_xlabel("Metabolic syndrome components"); ax.set_ylabel("Distance to cancer centroid")
pv2 = stats.kruskal(*data).pvalue
ax.text(0.97, 0.06, f"P = {pv2:.2f}", transform=ax.transAxes, ha="right", fontsize=6.0)
ax.set_title("Metabolic burden and cancer-like microbiota", loc="left")
panel(ax, "c")
save(fig, "Fig8_host_phenotype")
plt.close(fig)
print("fig8 ok")
