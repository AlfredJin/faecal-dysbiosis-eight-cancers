# -*- coding: utf-8 -*-
"""Figure 10 | Similarity among tumour groups

Output: figures_out/Fig10_intertumour_similarity.pdf and .png
Inputs: results/similarity_centroid_aitchison.csv, similarity_permanova_pairs.csv, similarity_signature_corr.csv, similarity_transfer_auc.csv
Shared helpers (paths, palette, PERMANOVA, CLR, plot style) come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram

set_style()
m = load_meta()
BC = pd.read_csv(os.path.join(RES, "similarity_centroid_bc.csv"), index_col=0)
pw = pd.read_csv(os.path.join(RES, "similarity_permanova_pairs.csv"))
corr = pd.read_csv(os.path.join(RES, "similarity_signature_corr.csv"), index_col=0)
T = pd.read_csv(os.path.join(RES, "similarity_transfer_auc.csv"), index_col=0)

SHORT = {"Health": "Healthy", "Benign": "Benign", "Lung": "Lung", "Gastric": "Gastric",
         "Gut": "Colorectal", "Breast": "Breast", "Thyroid": "Thyroid",
         "Esophagus": "Esophageal", "Ovary": "Ovarian", "Cervix": "Cervical"}
groups = list(BC.index)
tumour = [g for g in groups if g != "Health"]

Zg = linkage(squareform(BC.values, checks=False), method="average")
ord_g = [groups[i] for i in leaves_list(Zg)]
corr_o = list(corr.index)
Zc = linkage(squareform(1 - corr.values, checks=False), method="average")
ord_c = [corr_o[i] for i in leaves_list(Zc)]

fig = plt.figure(figsize=(180 / 25.4, 122 / 25.4))
def sq(x0, y0, w, h=None):
    return fig.add_axes([x0, y0, w, h if h else w])

# ---------------- a: centroid distance, top dendrogram, labels on the right
axa = sq(0.055, 0.556, 0.225, 0.334)
Ma = BC.loc[ord_g, ord_g].values
vmax = np.nanmax(Ma)
ima = axa.imshow(Ma, cmap="Oranges", vmin=0, vmax=vmax, aspect="equal")
na = len(ord_g)
for i in range(na):
    for j in range(na):
        axa.text(j, i, "%.2f" % Ma[i, j], ha="center", va="center", fontsize=5.0,
                 color="white" if Ma[i, j] > 0.70 * vmax else "#333333")
axa.set_xticks(range(na)); axa.set_xticklabels([SHORT[g] for g in ord_g], rotation=90)
axa.set_yticks(range(na)); axa.yaxis.tick_right()
axa.set_yticklabels([SHORT[g] for g in ord_g])
axa.tick_params(length=0)
for s in axa.spines.values():
    s.set_visible(False)
axa.set_xticks(np.arange(-.5, na, 1), minor=True); axa.set_yticks(np.arange(-.5, na, 1), minor=True)
axa.grid(which="minor", color="white", lw=0.8); axa.tick_params(which="minor", length=0)
axa.set_xticklabels([SHORT[g] for g in ord_g], rotation=90, fontsize=6.2)

axa_t = fig.add_axes([0.055, 0.894, 0.225, 0.046])
dendrogram(Zg, orientation="top", ax=axa_t, no_labels=True, color_threshold=0,
           above_threshold_color="#333333", link_color_func=lambda k: "#333333")
axa_t.axis("off")
panel(axa_t, "a", x=-0.13, y=1.32)

cax_a = fig.add_axes([0.375, 0.623, 0.009, 0.20])
cba = fig.colorbar(ima, cax=cax_a)
cba.set_label("Bray\u2013Curtis distance\n(0 to maximum observed)", fontsize=6.0, labelpad=2)
cba.ax.tick_params(labelsize=5.8); cba.outline.set_linewidth(0.4)

# ---------------- b: pairwise PERMANOVA R2, lower triangle only
axb = sq(0.645, 0.556, 0.215, 0.319)
R = pd.DataFrame(np.nan, index=tumour, columns=tumour, dtype=float)
Q = pd.DataFrame(np.nan, index=tumour, columns=tumour, dtype=float)
for _, r in pw.iterrows():
    R.loc[r.group_a, r.group_b] = r.R2; R.loc[r.group_b, r.group_a] = r.R2
    Q.loc[r.group_a, r.group_b] = r.q;   Q.loc[r.group_b, r.group_a] = r.q
mask = np.triu(np.ones((len(tumour), len(tumour)), bool), 1)
Rl = np.ma.masked_where(mask, R.loc[tumour, tumour].values * 100)
imb = axb.imshow(Rl, cmap="Oranges", vmin=0, vmax=2.0, aspect="equal")
nb = len(tumour)
for i in range(nb):
    for j in range(nb):
        if i > j:
            v = R.loc[tumour[i], tumour[j]] * 100
            q = Q.loc[tumour[i], tumour[j]]
            axb.text(j, i, "%.1f" % v + ("*" if q < 0.05 else ""), ha="center", va="center",
                     fontsize=5.0, color="white" if v > 1.45 else "#333333")
axb.set_xticks(range(nb)); axb.set_xticklabels([SHORT[g] for g in tumour], rotation=90, fontsize=6.2)
axb.set_yticks(range(nb)); axb.set_yticklabels([SHORT[g] for g in tumour], fontsize=6.2)
axb.tick_params(length=0)
for s in axb.spines.values():
    s.set_visible(False)
panel(axb, "b", x=-0.30, y=1.12)
cax_b = fig.add_axes([0.872, 0.623, 0.009, 0.20])
cbb = fig.colorbar(imb, cax=cax_b)
cbb.set_label("PERMANOVA R\u00b2 (%)", fontsize=6.2, labelpad=2)
cbb.ax.tick_params(labelsize=5.8); cbb.outline.set_linewidth(0.4)

# ---------------- c: effect-size correlation
axc = sq(0.075, 0.072, 0.215, 0.319)
Mc = corr.loc[ord_c, ord_c].values
imc = axc.imshow(Mc, cmap="Blues", vmin=0, vmax=1, aspect="equal")
nc = len(ord_c)
for i in range(nc):
    for j in range(nc):
        axc.text(j, i, "%.2f" % Mc[i, j], ha="center", va="center", fontsize=5.0,
                 color="white" if Mc[i, j] > 0.78 else "#333333")
axc.set_xticks(range(nc)); axc.set_xticklabels([SHORT[g] for g in ord_c], rotation=90, fontsize=6.2)
axc.set_yticks(range(nc)); axc.set_yticklabels([SHORT[g] for g in ord_c], fontsize=6.2)
axc.tick_params(length=0)
for s in axc.spines.values():
    s.set_visible(False)
panel(axc, "c", x=-0.30, y=1.12)
cax_c = fig.add_axes([0.318, 0.139, 0.009, 0.20])
cbc = fig.colorbar(imc, cax=cax_c)
cbc.set_label("Spearman \u03c1 of effect sizes", fontsize=6.2, labelpad=2)
cbc.ax.tick_params(labelsize=5.8); cbc.outline.set_linewidth(0.4)

# ---------------- d: transferability matrix
axd = sq(0.645, 0.072, 0.215, 0.319)
Mt = T.loc[CANCERS, CANCERS].values
imd = axd.imshow(Mt, cmap="Blues", vmin=0.68, vmax=0.95, aspect="equal")
nd = len(CANCERS)
for i in range(nd):
    for j in range(nd):
        axd.text(j, i, "%.2f" % Mt[i, j], ha="center", va="center", fontsize=5.0,
                 color="white" if Mt[i, j] > (0.68 + 0.72 * (0.95 - 0.68)) else "#333333")
for i in range(nd):
    axd.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#333333", lw=0.9))
axd.set_xticks(range(nd)); axd.set_xticklabels([SHORT[g] for g in CANCERS], rotation=90, fontsize=6.2)
axd.set_yticks(range(nd)); axd.set_yticklabels([SHORT[g] for g in CANCERS], fontsize=6.2)
axd.tick_params(length=0)
for s in axd.spines.values():
    s.set_visible(False)
axd.set_xlabel("Tested on (vs controls)", fontsize=6.6, labelpad=2.5)
axd.set_ylabel("Trained on (vs controls)", fontsize=6.6, labelpad=2.5)
panel(axd, "d", x=-0.34, y=1.12)
cax_d = fig.add_axes([0.872, 0.139, 0.009, 0.20])
cbd = fig.colorbar(imd, cax=cax_d)
cbd.set_label("Cross-validated AUC", fontsize=6.2, labelpad=2)
cbd.ax.tick_params(labelsize=5.8); cbd.outline.set_linewidth(0.4)

save(fig, "Fig10_intertumour_similarity")
print("ok", ord_g, ord_c)
