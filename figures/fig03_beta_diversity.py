# -*- coding: utf-8 -*-
"""Figure 3 | Beta diversity and variance components

Output: figures_out/Fig3_beta_diversity.pdf and .png
Inputs: data/meta.csv; results/pcoa.csv, results/permanova_vs_health.csv, results/variance_partition.csv, results/dist_to_health.csv
Shared helpers (paths, palette, PERMANOVA, CLR, plot style) come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, Patch
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy import stats

set_style()
m = load_meta()
G = [g for g in GROUP_ORDER]
COL = [PALETTE[g] for g in G]
rng = np.random.default_rng(7)

def jitter(n, w=0.16):
    return rng.uniform(-w, w, n)

def violin(ax, data, colors, positions=None, width=0.72, show_box=True, bp_col="#333333"):
    pos = np.arange(len(data)) + 1 if positions is None else positions
    vp = ax.violinplot(data, positions=pos, widths=width, showextrema=False, showmedians=False)
    for i, b in enumerate(vp["bodies"]):
        b.set_facecolor(colors[i]); b.set_edgecolor("none"); b.set_alpha(0.55)
    if show_box:
        bp = ax.boxplot(data, positions=pos, widths=0.20, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.1),
                        boxprops=dict(facecolor=bp_col, edgecolor=bp_col, lw=0.5),
                        whiskerprops=dict(color=bp_col, lw=0.6), capprops=dict(color=bp_col, lw=0.6))
    return pos


pc = pd.read_csv(os.path.join(RES, "pcoa.csv"), index_col=0)
pv = pd.read_csv(os.path.join(RES, "permanova_vs_health.csv"))
fig = plt.figure(figsize=(7.09, 6.4))
gs = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.38,
              left=0.075, right=0.985, top=0.955, bottom=0.09)

ax = fig.add_subplot(gs[0, 0])
for g in G:
    s = pc.loc[m.index[m.group == g]]
    ax.scatter(s.PC1, s.PC2, s=2.0, color=PALETTE[g], alpha=0.45, lw=0, label=f"{lbl(g)} (n={len(s)})")
for g in G:
    s = pc.loc[m.index[m.group == g], ["PC1", "PC2"]].values
    mu = s.mean(0); cov = np.cov(s.T)
    w_, v_ = np.linalg.eigh(cov); order = w_.argsort()[::-1]
    w_, v_ = w_[order], v_[:, order]
    ang = np.degrees(np.arctan2(*v_[:, 0][::-1]))
    e = Ellipse(mu, 2*1.5*np.sqrt(w_[0]), 2*1.5*np.sqrt(w_[1]), angle=ang, fill=False,
                edgecolor=PALETTE[g], lw=0.9)
    ax.add_patch(e)
ax.set_xlabel("PCoA 1 (31.4%)"); ax.set_ylabel("PCoA 2 (23.3%)")
leg = ax.legend(ncol=2, fontsize=5.6, loc="lower left", handletextpad=0.3, columnspacing=0.7,
          borderpad=0.3, labelspacing=0.35, frameon=True, facecolor="white", edgecolor="none")
leg.get_frame().set_alpha(0.82)
ax.set_title("Bray–Curtis PCoA", loc="left")
panel(ax, "a")

ax = fig.add_subplot(gs[0, 1])
pv2 = pv.sort_values("R2")
yy = np.arange(len(pv2))
ax.hlines(yy, 0, pv2.R2*100, color="#BDBDBD", lw=0.8)
for i, (_, r) in enumerate(pv2.iterrows()):
    ax.scatter(r.R2*100, i, s=28, color=PALETTE[r.group], zorder=3, edgecolor="white", lw=0.5)
    lab = "***" if r.p <= 0.001 else "**" if r.p <= 0.01 else "*" if r.p <= 0.05 else "ns"
    ax.text(r.R2*100 + 0.12, i, f"{r.R2*100:.2f} {lab}", va="center", fontsize=6.0)
ax.set_yticks(yy); ax.set_yticklabels([lbl(g) for g in pv2.group])
ax.set_xlabel("PERMANOVA R² vs healthy control (%)")
ax.set_xlim(0, 2.9)
ax.set_title("Between-group community variation", loc="left")
panel(ax, "b")

ax = fig.add_subplot(gs[1, 0])
vp = json.load(open(os.path.join(RES, "variance_partition.json")))
names = ["Cancer group", "Host phenotype", "Collection year"]
vals = [vp["group_unique"]*100, vp["host_unique"]*100, vp["era_unique"]*100]
cols = ["#4E79A7", "#F28E2B", "#BAB0AC"]
bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.55, edgecolor="white")
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.02, b.get_y() + b.get_height()/2, f"{v:.2f}", va="center", fontsize=6.3)
ax.set_xlabel("Unique variance explained (R², %)")
ax.set_xlim(0, max(vals)*1.55)
ax.text(0.99, 0.05, f"Total R² = {vp['full']*100:.2f}%\nadjusted 3.89%\nn = {int(vp.get('n', 0)) if 'n' in vp else 2469}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9, color="#555555")
ax.set_title("Variance partition of community structure", loc="left")
panel(ax, "c")

ax = fig.add_subplot(gs[1, 1])
hc = pc.loc[m.index[m.group == "Health"], ["PC1", "PC2", "PC3"]].mean(0).values
dd = []
for g in G:
    idx = m.index[m.group == g]
    P = pc.loc[idx, ["PC1", "PC2", "PC3"]].values
    dd.append(np.sqrt(((P - hc)**2).sum(1)))
violin(ax, dd, COL)
ax.set_xticks(np.arange(len(G)) + 1); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_ylabel("Distance to healthy centroid (PCoA 1–3)")
ax.set_title("Departure from healthy microbiome space", loc="left")
panel(ax, "d")
save(fig, "Fig3_beta_diversity")
plt.close(fig)
print("fig3 ok")
