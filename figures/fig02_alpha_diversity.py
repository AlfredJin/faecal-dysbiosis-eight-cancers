# -*- coding: utf-8 -*-
"""Figure 2 | Alpha diversity across ten groups

Output: figures_out/Fig2_alpha_diversity.pdf and .png
Inputs: data/meta.csv; results/alpha_group_coef.csv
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


coef = pd.read_csv(os.path.join(RES, "alpha_group_coef.csv"))
fig = plt.figure(figsize=(7.09, 6.4))
gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.40,
              left=0.08, right=0.985, top=0.955, bottom=0.09)

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"

for k, (metric, ylab) in enumerate([("shannon", "Shannon diversity"), ("richness", "Observed species richness")]):
    ax = fig.add_subplot(gs[0, k])
    data = [m.loc[m.group == g, metric].dropna().values for g in G]
    violin(ax, data, COL)
    ax.set_xticks(np.arange(len(G)) + 1); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
    ax.set_ylabel(ylab)
    sub = coef[coef.metric == metric].set_index("group")
    ymax = ax.get_ylim()[1]
    for i, g in enumerate(G):
        if g == "Health" or g not in sub.index: continue
        q = sub.loc[g, "q"]
        ax.text(i + 1, ymax * 1.005, stars(q), ha="center", va="bottom", fontsize=6.5,
                color="#B2182B" if q < 0.05 else "#777777")
    ax.set_ylim(top=ymax * 1.09)
    ax.set_title(("Shannon diversity" if metric == "shannon" else "Richness") + " vs healthy control", loc="left")
    panel(ax, "ab"[k])

# c) adjusted effect size forest
ax = fig.add_subplot(gs[1, 0])
rows = []
for _, r in coef[coef.metric == "shannon"].iterrows():
    rows.append((r["group"], r["pct_change"], 100*(np.exp(r["lo"])-1), 100*(np.exp(r["hi"])-1), r["q"]))
rows = sorted(rows, key=lambda r: r[1])
for i, (g, obs, lo, hi, q) in enumerate(rows):
    ax.plot([lo, hi], [i, i], color=PALETTE[g], lw=1.3, solid_capstyle="round")
    ax.scatter(obs, i, s=26, color=PALETTE[g], zorder=3, edgecolor="white", lw=0.5)
    ax.text(hi + 0.4, i, stars(q), va="center", fontsize=6.2, color="#B2182B" if q < 0.05 else "#777777")
ax.axvline(0, color="#999999", lw=0.6, ls="--")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("Adjusted change in Shannon vs healthy (%)")
ax.set_xlim(-18, 5)
ax.text(0.0, -0.30, "Linear model on log(Shannon), adjusted for age, sex, BMI and collection year", transform=ax.transAxes, fontsize=5.6, color="#666666")
ax.set_title("Effect size vs healthy control", loc="left")
panel(ax, "c")

# d) MetS gradient within healthy
ax = fig.add_subplot(gs[1, 1])
hh = m[m.group == "Health"]
ks = [0, 1, 2, 3, 4]
data = [hh.loc[hh.MetS_n == k, "shannon"].dropna().values for k in ks]
data = [d for d in data if len(d) >= 5]
violin(ax, data, ["#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5"][:len(data)])
for i, d in enumerate(data):
    ax.scatter(i + 1 + jitter(len(d), 0.10), d, s=1.4, color="#333333", alpha=0.4, lw=0)
ax.set_xticks(np.arange(len(data)) + 1)
ax.set_xticklabels([f"{k}\n(n={len(hh[hh.MetS_n==k])})" for k in ks[:len(data)]])
ax.set_xlabel("Number of metabolic syndrome components")
ax.set_ylabel("Shannon diversity")
pv = stats.kruskal(*data).pvalue
ax.text(0.97, 0.06, f"Kruskal-Wallis P = {pv:.1e}", transform=ax.transAxes, ha="right", fontsize=6.3)
ax.set_title("Metabolic burden within healthy controls", loc="left")
panel(ax, "d")
save(fig, "Fig2_alpha_diversity")
plt.close(fig)
print("fig2 ok")
