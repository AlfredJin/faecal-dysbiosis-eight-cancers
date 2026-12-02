# -*- coding: utf-8 -*-
"""Figure 1 | Cohort structure, demography and clinical phenotype

Output: figures_out/Fig1_cohort_clinical.pdf and .png
Inputs: data/meta.csv; results/table1_manuscript.csv and the clinical columns of meta.csv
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


fig = plt.figure(figsize=(7.09, 6.5))
gs = GridSpec(2, 2, figure=fig, hspace=0.62, wspace=0.42,
              left=0.075, right=0.985, top=0.955, bottom=0.08)

# a) sample counts stacked by year
ax = fig.add_subplot(gs[0, 0])
yrs = [2022, 2023, 2024, 2025]
ycol = ["#1F3B73", "#3E7CB1", "#9ECAE1", "#DEEBF7"]
cnt = m.groupby(["group", "year"]).size().unstack(fill_value=0).reindex(G)
bottom = np.zeros(len(G))
for y, c in zip(yrs, ycol):
    v = cnt.get(y, pd.Series(0, index=G)).values
    ax.bar(np.arange(len(G)), v, bottom=bottom, color=c, edgecolor="white", lw=0.4, width=0.75, label=str(y))
    bottom += v
for i, t in enumerate(bottom):
    ax.text(i, t + 14, str(int(t)), ha="center", va="bottom", fontsize=6.2)
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_ylabel("Samples (n)"); ax.set_ylim(0, bottom.max()*1.16)
ax.legend(title="Collection year", ncol=2, loc="upper right", title_fontsize=6.2, handlelength=0.9,
          columnspacing=0.9, handletextpad=0.4)
ax.set_title("Cohort composition", loc="left")
panel(ax, "a")

# b) age by group
ax = fig.add_subplot(gs[0, 1])
data = [m.loc[m.group == g, "age"].dropna().values for g in G]
violin(ax, data, COL)
for i, d in enumerate(data):
    ax.scatter(i + 1 + jitter(len(d), 0.11), d, s=1.1, color="#4D4D4D", alpha=0.35, lw=0)
ax.set_xticks(np.arange(len(G)) + 1); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_ylabel("Age (years)"); ax.set_title("Age distribution", loc="left")
ax.set_ylim(10, 95)
panel(ax, "b")

# c) comorbidity prevalence heatmap
ax = fig.add_subplot(gs[1, 0])
vars_ = ["obesity", "hypertension", "hyperglycemia", "highTG", "lowHDL", "anemia", "MetS"]
lab = ["Obesity", "Hypertension", "Hyperglycemia", "High TG", "Low HDL-C", "Anemia", "MetS"]
prev = m.groupby("group")[vars_].mean().reindex(G).T.values * 100
im = ax.imshow(prev, cmap="RdBu_r", vmin=0, vmax=70, aspect="auto")
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_yticks(np.arange(len(vars_))); ax.set_yticklabels(lab)
for i in range(prev.shape[0]):
    for j in range(prev.shape[1]):
        ax.text(j, i, f"{prev[i,j]:.0f}", ha="center", va="center", fontsize=5.4,
                color="white" if prev[i, j] > 42 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Prevalence (%)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
ax.set_title("Metabolic / haematological comorbidity", loc="left")
panel(ax, "c", x=-0.30)

# d) tumour marker positivity
ax = fig.add_subplot(gs[1, 1])
mk = {"cea": ("CEA > 5", 5.0), "ca199": ("CA19-9 > 37", 37.0), "afp": ("AFP > 7", 7.0), "ca125": ("CA125 > 35", 35.0)}
rows = []
for k, (l, c) in mk.items():
    rows.append([100 * (m.loc[m.group == g, k] > c).mean() for g in G])
pos = np.array(rows)
im = ax.imshow(pos, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_yticks(np.arange(len(mk))); ax.set_yticklabels([v[0] for v in mk.values()])
for i in range(pos.shape[0]):
    for j in range(pos.shape[1]):
        ax.text(j, i, f"{pos[i,j]:.0f}", ha="center", va="center", fontsize=5.4,
                color="white" if pos[i, j] > 55 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Above cut-off (%)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
ax.set_title("Tumour marker elevation", loc="left")
panel(ax, "d", x=-0.22)
save(fig, "Fig1_cohort_clinical")
plt.close(fig)
print("fig1 ok")
