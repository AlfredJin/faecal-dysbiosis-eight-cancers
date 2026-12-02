# -*- coding: utf-8 -*-
"""Figure 7 | Classification performance

Output: figures_out/Fig7_machine_learning.pdf and .png
Inputs: results/ml_rev_auc.csv, results/ml_rev_roc.json, results/ml_permutation_importance.csv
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


auc = pd.read_csv(os.path.join(RES, "ml_rev_auc.csv"))
roc = json.load(open(os.path.join(RES, "ml_rev_roc.json")))
imp = pd.read_csv(os.path.join(RES, "ml_permutation_importance.csv"), index_col=0)
imp.columns = ["importance"]
imp = imp[[clean(s) for s in imp.index]]

fig = plt.figure(figsize=(7.09, 6.2))
gs = GridSpec(2, 2, figure=fig, hspace=0.52, wspace=0.42, left=0.09, right=0.985, top=0.955, bottom=0.10)

ax = fig.add_subplot(gs[0, 0])
mcols = {"species": "#4E79A7", "genus": "#76B7B2", "routine_clinical": "#BAB0AC",
         "tumour_markers": "#E1A33A", "routine+markers": "#9C755F",
         "species+routine": "#59A14F", "species+routine+markers": "#C0392B"}
mlab = {"species": "Species", "genus": "Genus", "routine_clinical": "Routine clinical",
        "tumour_markers": "Tumour markers", "routine+markers": "Bloods + markers",
        "species+routine": "Species + bloods", "species+routine+markers": "Species + bloods + markers"}
for k in mcols:
    d = roc["AnyCancer_" + k]
    ax.plot(d["fpr"], d["tpr"], color=mcols[k], lw=0.9, label=f"{mlab[k]} ({d['auc']:.2f})")
ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.6, ls=":")
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
ax.legend(fontsize=5.0, loc="lower right", handlelength=1.2, labelspacing=0.22, borderaxespad=0.3)
ax.set_title("Any cancer vs healthy control", loc="left")
panel(ax, "a")

ax = fig.add_subplot(gs[0, 1])
a2 = auc[(auc.model == "species") & (auc.group != "AnyCancer")].sort_values("auc")
yy = np.arange(len(a2))
ax.hlines(yy, a2.lo, a2.hi, color=[PALETTE[g] for g in a2.group], lw=1.1, alpha=0.75)
ax.scatter(a2.auc, yy, s=22, color=[PALETTE[g] for g in a2.group], zorder=3, edgecolor="white", lw=0.4)
ax.axvline(0.5, color="#999999", lw=0.6, ls="--")
ax.set_yticks(yy); ax.set_yticklabels([lbl(g) for g in a2.group])
ax.set_xlabel("Cross-validated AUC (95% CI)")
ax.set_xlim(0.6, 1.0)
ax.set_title("Per-cancer discrimination", loc="left")
panel(ax, "b")

ax = fig.add_subplot(gs[1, 0])
top = imp.iloc[:15].iloc[::-1]
ax.barh(np.arange(len(top)), top["importance"] * 100, color="#4E79A7", height=0.64)
ax.set_yticks(np.arange(len(top)))
ax.set_yticklabels([s.replace("_", " ") for s in top.index], fontsize=5.8, fontstyle="italic")
ax.set_xlabel("Permutation importance (percentage points of AUC)")
ax.set_title("Species driving pan-cancer classification", loc="left")
panel(ax, "c")

ax = fig.add_subplot(gs[1, 1])
era = auc[auc.group == "AnyCancer_vs_Benign"]
cv_r = era[era.model == "species_cv"].iloc[0]; er = era[era.model == "species_era_holdout"].iloc[0]
ax.bar([0, 1], [cv_r.auc, er.auc], color=["#BAB0AC", "#C0392B"], width=0.55, edgecolor="white")
ax.errorbar([0, 1], [cv_r.auc, er.auc], yerr=[[cv_r.auc - cv_r.lo, er.auc - er.lo], [cv_r.hi - cv_r.auc, er.hi - er.auc]],
            fmt="none", ecolor="#333333", lw=0.9, capsize=2.5)
hv = [cv_r.hi, er.hi]
for i, (v, n) in enumerate([(cv_r.auc, int(cv_r.n)), (er.auc, int(er.n))]):
    ax.text(i, hv[i] + 0.020, f"{v:.2f}\n(n={n})", ha="center", va="bottom", fontsize=6.0)
ax.axhline(0.5, color="#999999", lw=0.6, ls="--")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Within-era CV", "Temporal holdout\n(2024-2025)"], fontsize=6.4)
ax.set_ylim(0.35, 0.92); ax.set_ylabel("AUC")
ax.set_title("Cancer vs benign: temporal generalisation", loc="left")
panel(ax, "d")
save(fig, "Fig7_machine_learning")
plt.close(fig)
print("fig7 ok")
