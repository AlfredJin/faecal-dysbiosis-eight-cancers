# -*- coding: utf-8 -*-
"""Figure 4 | Taxonomic composition

Output: figures_out/Fig4_composition.pdf and .png
Inputs: results/composition_phylum.csv, composition_genus.csv, composition_species.csv, da_species_log2fc.csv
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


phy = pd.read_csv(os.path.join(RES, "composition_phylum.csv"), index_col=0)
gen = pd.read_csv(os.path.join(RES, "composition_genus.csv"), index_col=0)
con = pd.read_csv(os.path.join(RES, "da_species_consistency.csv"))
L = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0)[m.index]
Lc = pd.DataFrame(clr(L.values).T, index=m.index, columns=L.index)

BAD = ("metagenome", "Unassigned", "unidentified", "uncultured_bacterium", "uncultured_organism")
def clean(name):
    return not any(b.lower() in name.lower() for b in BAD)

fig = plt.figure(figsize=(7.09, 6.6))
gs = GridSpec(2, 4, figure=fig, width_ratios=[3, 1.05, 3, 1.05], height_ratios=[1, 1.30],
              hspace=0.42, wspace=0.10, left=0.085, right=0.975, top=0.955, bottom=0.10)

ax = fig.add_subplot(gs[0, 0])
cand = [i for i in phy.mean(1).sort_values(ascending=False).index if i != "Other"]
top = cand[:5]
oth = [i for i in phy.index if i not in top]
dat = phy.loc[top].copy(); dat.loc["Other phyla"] = phy.loc[oth].sum()
pcol = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#76B7B2", "#D9D9D9"]
bottom = np.zeros(len(G))
for i, t in enumerate(dat.index):
    v = dat.loc[t, G].values * 100
    ax.bar(np.arange(len(G)), v, bottom=bottom, color=pcol[i], width=0.75, label=t,
           edgecolor="white", lw=0.3)
    bottom += v
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_ylabel("Relative abundance (%)"); ax.set_ylim(0, 100); ax.set_xlim(-0.6, len(G)-0.4)
ax.legend(fontsize=5.6, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.0,
          handletextpad=0.4, labelspacing=0.35, borderaxespad=0)
ax.set_title("Phylum composition", loc="left")
panel(ax, "a", x=-0.185, y=1.10)

ax = fig.add_subplot(gs[0, 2])
topg = [g for g in gen.mean(1).sort_values(ascending=False).index if clean(g) and g not in ("Other","Other genera")][:10]
othg = [i for i in gen.index if i not in topg]
dat = gen.loc[topg].copy(); dat.loc["Other genera"] = gen.loc[othg].sum()
gcol = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#76B7B2", "#EDC948",
        "#FF9DA7", "#9C755F", "#BAB0AC", "#86BCB6", "#D9D9D9"]
bottom = np.zeros(len(G))
for i, t in enumerate(dat.index):
    v = dat.loc[t, G].values * 100
    ax.bar(np.arange(len(G)), v, bottom=bottom, color=gcol[i], width=0.75,
           label=t.replace("Escherichia-Shigella", "Escherichia/Shigella"), edgecolor="white", lw=0.3)
    bottom += v
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_ylabel("Relative abundance (%)"); ax.set_ylim(0, 100); ax.set_xlim(-0.6, len(G)-0.4)
ax.legend(fontsize=5.3, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.0,
          handletextpad=0.35, labelspacing=0.28, borderaxespad=0)
ax.set_title("Genus composition (top 10)", loc="left")
panel(ax, "b", x=-0.155, y=1.10)

ax = fig.add_subplot(gs[1, :])
con2 = con[[clean(s) for s in con.species]]
sig = con2.sort_values("n_cancer_sig", ascending=False).head(16).species.tolist()
Zl = Lc[sig]
Zz = (Zl - Zl.mean()) / Zl.std()
mean_z = pd.DataFrame({g: Zz.loc[m.index[m.group == g]].mean(0) for g in G})
im = ax.imshow(mean_z.values, cmap="RdBu_r", aspect="auto",
               norm=TwoSlopeNorm(vcenter=0, vmin=-1.1, vmax=1.1))
ax.set_xticks(np.arange(len(G))); ax.set_xticklabels([lbl(g) for g in G], rotation=45, ha="right")
ax.set_yticks(np.arange(len(sig)))
ax.set_yticklabels([s.replace("_", " ") for s in sig], fontsize=5.8, fontstyle="italic")
cb = fig.colorbar(im, ax=ax, fraction=0.016, pad=0.01)
cb.set_label("Mean CLR (z-score)", fontsize=6.4); cb.ax.tick_params(labelsize=5.8)
ax.set_title("Species depletion and enrichment across cancer types", loc="left", pad=6)
panel(ax, "c", x=-0.075)
save(fig, "Fig4_composition")
plt.close(fig)
print("fig4 ok")
