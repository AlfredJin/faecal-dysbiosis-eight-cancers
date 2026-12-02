# -*- coding: utf-8 -*-
"""Figure 9 | Collection era versus cancer group

Output: figures_out/Fig9_era_confounding.pdf and .png
Inputs: data/meta.csv; results/era_sensitivity.csv, variance_partition.csv, permanova_vs_health_by_era.csv, alpha_group_coef.csv
Shared helpers (paths, palette, PERMANOVA, CLR, plot style) come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

m = load_meta()
era = pd.read_csv(os.path.join(RES, "era_sensitivity.csv"))
vpj = pd.read_csv(os.path.join(RES, "variance_partition.csv")).set_index("term")["unique_R2"]
n_vp = int(m.dropna(subset=["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr","year"]).shape[0])
per = pd.read_csv(os.path.join(RES, "permanova_vs_health_by_era.csv"))
alpha = pd.read_csv(os.path.join(RES, "alpha_group_coef.csv"))
set_style()

SHORT = {"Health":"Healthy","Benign":"Benign","Lung":"Lung","Gastric":"Gastric","Gut":"Colorectal",
         "Breast":"Breast","Thyroid":"Thyroid","Esophagus":"Esophagus","Ovary":"Ovary","Cervix":"Cervix"}

fig = plt.figure(figsize=(180/25.4, 168/25.4))
gs = GridSpec(2, 3, figure=fig, hspace=0.60, wspace=0.46,
              left=0.085, right=0.985, top=0.94, bottom=0.09)

# a,b  healthy controls 2023 vs 2025
h = m[m.group == "Health"]
for i, metric in enumerate(["shannon", "richness"]):
    ax = fig.add_subplot(gs[0, i])
    dat = [h.loc[h.year == 2023, metric].dropna(), h.loc[h.year == 2025, metric].dropna()]
    parts = ax.violinplot(dat, showextrema=False, widths=0.8)
    for j, b in enumerate(parts["bodies"]):
        b.set_facecolor(["#9DB4CE", "#4E79A7"][j]); b.set_alpha(0.5); b.set_edgecolor("none")
    ax.boxplot(dat, widths=0.13, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#333333", edgecolor="#333333"),
               medianprops=dict(color="white"), whiskerprops=dict(color="#333333", lw=0.7),
               capprops=dict(color="#333333", lw=0.7))
    for j, v in enumerate(dat):
        x = np.random.default_rng(j).normal(j+1, 0.05, len(v))
        ax.scatter(x, v, s=0.5, color="#333333", alpha=0.22, linewidths=0, zorder=1)
    p = era.loc[(era.test == "Health 2023 vs 2025") & (era.metric == metric), "p"].values[0]
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["2023 NovaSeq\n(n=%d)" % len(dat[0]), "2025 G99\n(n=%d)" % len(dat[1])], fontsize=6.2)
    ax.set_ylabel({"shannon":"Shannon diversity","richness":"Observed species"}[metric])
    ax.set_title("Healthy controls, %s" % ("Shannon" if metric == "shannon" else "richness"), loc="left")
    top = max(np.percentile(np.concatenate(dat), 99.8), np.max(dat[1]))
    ax.set_ylim(top=top*1.16)
    ax.plot([1, 1, 2, 2], [top*1.04, top*1.08, top*1.08, top*1.04], color="#333333", lw=0.7)
    ax.text(1.5, top*1.095, "P = %.2g" % p, ha="center", va="bottom", fontsize=6.4)
    panel(ax, "ab"[i])

# c  variance partition (explained components only)
ax = fig.add_subplot(gs[0, 2])
terms = [("Collection era", float(vpj.get("era", np.nan)), "#8C8C8C"),
         ("Cancer group", float(vpj.get("group", np.nan)), "#E15759"),
         ("Host phenotype", float(vpj.get("host", np.nan)), "#4E79A7")]
xs = np.arange(len(terms)); w = 0.34
vals = [t[1]*100 for t in terms]
adj = {"Collection era": 2.15, "Cancer group": 0.77, "Host phenotype": 0.75}
ax.bar(xs - w/2, vals, width=w, color=[t[2] for t in terms], edgecolor="white", lw=0.5)
ax.bar(xs + w/2, [adj[t[0]] for t in terms], width=w, color="white",
       edgecolor=[t[2] for t in terms], lw=0.9, hatch="////")
for x, v in zip(xs - w/2, vals):
    ax.text(x, v + 0.05, "%.2f" % v, ha="center", va="bottom", fontsize=6.2, fontweight="bold")
for x, t in zip(xs + w/2, terms):
    ax.text(x, adj[t[0]] + 0.05, "%.2f" % adj[t[0]], ha="center", va="bottom", fontsize=6.2, color="#555555")
ax.set_xticks(xs); ax.set_xticklabels([t[0].replace(" ", "\n") for t in terms], fontsize=6.2)
ax.set_ylim(0, max(vals)*1.42); ax.set_ylabel("Unique variance explained (%)")
ax.set_title("Variance partition (n=%d)" % n_vp, loc="left")
ax.text(0.98, 0.95, "solid, raw R²\nhatched, adjusted R²", transform=ax.transAxes,
        ha="right", va="top", fontsize=5.8, color="#555555")
panel(ax, "c", x=-0.20)

# d  within-era replication, per cancer
ax = fig.add_subplot(gs[1, 0:2])
piv = per.pivot(index="group", columns="year", values="R2").dropna()
order = piv.mean(axis=1).sort_values().index
for i, g in enumerate(order):
    a, b = piv.loc[g, 2023]*100, piv.loc[g, 2025]*100
    ax.plot([a, b], [i, i], color="#D5D5D5", lw=1.3, zorder=1)
    ax.scatter(a, i, s=26, color="#7FA8C9", zorder=2, edgecolor="white", lw=0.5)
    ax.scatter(b, i, s=26, color="#E15759", zorder=2, edgecolor="white", lw=0.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT.get(g, g) for g in order])
ax.set_xlabel("PERMANOVA R² vs healthy controls, within one era (%)")
ax.set_title("Cancer signal replicates in both collection eras", loc="left")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#7FA8C9", label="2023 (NovaSeq)"),
                   plt.Line2D([], [], marker="o", ls="", color="#E15759", label="2025 (G99)")],
          loc="lower right", fontsize=6.0)
panel(ax, "d")

# e  pooled adjusted Shannon effect
ax = fig.add_subplot(gs[1, 2])
sub = alpha[alpha.metric == "shannon"].set_index("group")
idx = [g for g in CANCERS if g in sub.index][::-1]
ax.axvline(0, color="#999999", lw=0.6, ls="--")
for i, g in enumerate(idx):
    v = sub.loc[g, "pct_change"]; sig = sub.loc[g, "q"] < 0.05
    lo = (np.exp(sub.loc[g, "lo"])-1)*100; hi = (np.exp(sub.loc[g, "hi"])-1)*100
    ax.plot([lo, hi], [i, i], color=PALETTE[g], lw=1.0, alpha=0.85)
    ax.scatter(v, i, s=24, color=PALETTE[g] if sig else "white", edgecolor=PALETTE[g], lw=0.9, zorder=3)
ax.set_yticks(range(len(idx))); ax.set_yticklabels([SHORT.get(g, g) for g in idx], fontsize=6.4)
ax.set_xlabel("Adjusted Δ Shannon vs healthy (%)")
ax.set_ylim(-1.75, len(idx) - 0.35)
ax.set_title("Pooled adjusted effect", loc="left")
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", markerfacecolor="#666666", markeredgecolor="#666666",
                              markersize=4, label="q < 0.05"),
                   plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#666666",
                              markersize=4, label="q ≥ 0.05")],
          loc="lower left", fontsize=5.8, handletextpad=0.4, borderaxespad=0.2, frameon=False)
panel(ax, "e", x=-0.36)
save(fig, "Fig9_era_confounding")
