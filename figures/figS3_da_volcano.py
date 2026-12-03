# -*- coding: utf-8 -*-
"""Figure S5 | Species-level differential abundance (volcano plots)

Output: figures_out/FigS3_da_volcano.pdf and .png
Inputs: results/da_species_<group>.csv (one per tumour group)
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


das = {g: pd.read_csv(os.path.join(RES, f"da_species_{g}.csv")) for g in CANCERS}
fig, axes = plt.subplots(2, 4, figsize=(7.09, 4.05))
for ax, g in zip(axes.ravel(), CANCERS):
    d = das[g].copy()
    d = d[[clean(s) for s in d.species]]
    d["y"] = -np.log10(np.clip(d.q, 1e-12, 1))
    sig = d.q < 0.05
    ax.scatter(d.loc[~sig, "beta"], d.loc[~sig, "y"], s=2.2, color="#C9C9C9", lw=0, rasterized=True)
    up = sig & (d.beta > 0); dn = sig & (d.beta < 0)
    ax.scatter(d.loc[dn, "beta"], d.loc[dn, "y"], s=3.0, color="#3B6FB6", lw=0, rasterized=True)
    ax.scatter(d.loc[up, "beta"], d.loc[up, "y"], s=3.0, color="#C0392B", lw=0, rasterized=True)
    ax.axhline(-np.log10(0.05), color="#999999", lw=0.5, ls="--")
    ax.axvline(0, color="#BBBBBB", lw=0.5)
    ax.set_title(f"{lbl(g)} ({int(sig.sum())} species)", loc="left", fontsize=7.6, color=PALETTE[g])
    ax.set_xlim(-2.2, 2.0)
    d2 = d[sig].copy()
    keys = []
    for side in (True, False):
        sel = d2[(d2.beta > 0) == side]
        if len(sel) == 0: continue
        r = sel.sort_values("y", ascending=False).iloc[0]
        nm = r.species.replace("uncultured_", "uncult. ").replace("_", " ")
        if len(nm) > 26: nm = nm[:24] + "..."
        keys.append(("Enriched: " if side else "Depleted: ") + nm)
    ymax = d["y"].max()
    ax.set_ylim(-0.4, ymax*1.52)
    ax.set_xlim(-2.9, 2.9)
    if keys:
        ax.text(0.015, 0.985, "\n".join(keys), transform=ax.transAxes, fontsize=4.2,
                va="top", ha="left", color="#333333", linespacing=1.4)
    if g == CANCERS[0] or g == CANCERS[4]:
        ax.set_ylabel("-log10 (FDR q)")
    if g in CANCERS[4:]:
        ax.set_xlabel("CLR coefficient vs healthy")
for ax in axes.ravel()[len(CANCERS):]: ax.axis("off")
handles = [Line2D([], [], marker="o", ls="", color="#C0392B", ms=3, label="Enriched (q<0.05)"),
           Line2D([], [], marker="o", ls="", color="#3B6FB6", ms=3, label="Depleted (q<0.05)"),
           Line2D([], [], marker="o", ls="", color="#C9C9C9", ms=3, label="Not significant")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, -0.015))
fig.subplots_adjust(left=0.075, right=0.99, top=0.94, bottom=0.16, hspace=0.55, wspace=0.28)
save(fig, "Fig5_da_volcano")
plt.close(fig)
print("fig5 ok")
