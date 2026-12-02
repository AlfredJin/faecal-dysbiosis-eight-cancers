# -*- coding: utf-8 -*-
"""Supplementary Figure 2 | Inferred function and core-species model

Output: figures_out/FigS2_function_core_model.pdf and .png
Inputs: results/supp_functional_counts.json, results/supp_core7_model.json, results/supp_core_cooccurrence.json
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


fu = pd.read_csv(os.path.join(RES, "supp_functional_da.csv"))
fig = plt.figure(figsize=(7.09, 5.6))
gs = GridSpec(2, 3, figure=fig, hspace=0.72, wspace=0.5)
for j, db in enumerate(["GBM", "GMM", "CAZY"]):
    ax = fig.add_subplot(gs[0, j])
    for i, g in enumerate(CAN + ["Benign"]):
        d = fu[(fu.database == db) & (fu.group == g)]
        ax.scatter(np.full(len(d), i) + np.random.default_rng(1).normal(0, 0.08, len(d)),
                   d.beta, s=1.6, color=GCOL.get(g, "#999"), alpha=0.6, linewidth=0)
        s2 = d[d.q < 0.05]
        if len(s2):
            ax.scatter(np.full(len(s2), i), s2.beta, s=3.4, color=GCOL.get(g, "#999"),
                       edgecolor="k", linewidth=0.12, zorder=3)
    ax.axhline(0, color="k", lw=0.35)
    ax.set_xticks(range(len(CAN)+1)); ax.set_xticklabels([lbl(g) for g in CAN]+["Benign"], rotation=90, fontsize=4.6)
    ax.set_title(db, fontsize=6.2, loc="left")
    if j == 0:
        ax.set_ylabel("CLR effect size, case vs control", fontsize=5.6)

ax = fig.add_subplot(gs[1, 0:2])
cnt = (fu[fu.q < 0.05].groupby(["database", "group"]).size().unstack(fill_value=0)
       .reindex(columns=CAN + ["Benign"], fill_value=0))
x = np.arange(len(CAN)+1); w = 0.26
for k, (db, cc) in enumerate(zip(["GBM", "GMM", "CAZY"], ["#4E79A7", "#F28E2B", "#59A14F"])):
    ax.bar(x + (k-1)*w, cnt.loc[db].values, width=w, color=cc, label=db, edgecolor="none")
ax.set_xticks(x); ax.set_xticklabels([lbl(g) for g in CAN]+["Benign"], rotation=90, fontsize=5.2)
ax.set_ylabel("FDR<0.05 modules (n)", fontsize=5.6)
ax.legend(fontsize=5, frameon=False, ncol=3, loc="upper right")
ax.set_title("Inferred functional modules differing from controls", fontsize=6.2, loc="left")

ax = fig.add_subplot(gs[1, 2])
c7 = json.load(open(os.path.join(RES, "supp_core7_model.json")))
ax.bar([0], [c7["auc_any_cancer"]], color="#B07AA1", width=0.5)
ax.axhline(0.95, color="#999", ls="--", lw=0.5)
ax.text(0, c7["auc_any_cancer"] + 0.012, f'{c7["auc_any_cancer"]:.3f}', ha="center", fontsize=5.6)
ax.set_ylim(0.5, 1.0); ax.set_xticks([])
ax.set_ylabel("Cross-validated AUC", fontsize=5.6)
ax.set_title("7-species core model", fontsize=6.2, loc="left")
save(fig, "FigS2_function_core")
print("FIGS DONE")
