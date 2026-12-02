# -*- coding: utf-8 -*-
"""Figure 6 | Shared species signature

Output: figures_out/Fig6_shared_signature.pdf and .png
Inputs: results/da_species_q.csv, results/da_attenuation.csv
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
das = {g: pd.read_csv(os.path.join(RES, f"da_species_{g}.csv")) for g in CANCERS}
G = list(GROUP_ORDER); COL = [PALETTE[g] for g in G]
BAD = ("metagenome", "Unassigned", "unidentified", "uncultured_bacterium", "uncultured_organism")
def clean(s): return not any(b.lower() in s.lower() for b in BAD)


qmat = {}; bmat = {}
for g in CANCERS:
    d = das[g].set_index("species")
    qmat[g] = d.q; bmat[g] = d.beta
Q = pd.DataFrame(qmat); B = pd.DataFrame(bmat)
con = pd.read_csv(os.path.join(RES, "da_species_consistency.csv"))
con = con[[clean(s) for s in con.species]]
core = con[con.core].sort_values("mean_beta").species.tolist()
extra = con[~con.core].sort_values("n_cancer_sig", ascending=False).head(max(0, 20-len(core))).species.tolist()
sig_rows = core + extra
Bs = B.loc[sig_rows, CANCERS]; Qs = Q.loc[sig_rows, CANCERS]

fig = plt.figure(figsize=(7.09, 6.5))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.45, 1.0], hspace=0.42, wspace=0.40,
              left=0.235, right=0.985, top=0.955, bottom=0.09)

ax = fig.add_subplot(gs[0, :])
im = ax.imshow(Bs.values, cmap="RdBu_r", aspect="auto", norm=TwoSlopeNorm(vcenter=0, vmin=-1.6, vmax=1.6))
ax.set_xticks(np.arange(len(CANCERS))); ax.set_xticklabels([lbl(g) for g in CANCERS], rotation=45, ha="right")
ax.set_yticks(np.arange(len(sig_rows)))
ax.set_yticklabels([s.replace("_", " ") for s in sig_rows], fontsize=5.9, fontstyle="italic")
for i in range(Bs.shape[0]):
    for j in range(Bs.shape[1]):
        q = Qs.values[i, j]
        if q < 0.05:
            ax.text(j, i, "***" if q < 0.001 else "**" if q < 0.01 else "*", ha="center", va="center",
                    fontsize=4.4, color="white" if abs(Bs.values[i, j]) > 0.9 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
cb.set_label("CLR coefficient vs healthy", fontsize=6.4); cb.ax.tick_params(labelsize=5.8)
ax.set_title("Shared and cancer-specific species signature (asterisks: FDR q within cancer type)",
             loc="left", pad=5, fontsize=7.8)
panel(ax, "a", x=-0.30)

# b) attenuation
att = pd.read_csv(os.path.join(RES, "da_attenuation.csv"))
att = att[[clean(s) for s in att.species]]
ax = fig.add_subplot(gs[1, 0])
keep = att.q_adj < 0.05
ax.scatter(att.loc[keep, "beta_base"], att.loc[keep, "beta_adj"], s=9, color="#3B6FB6",
           alpha=0.8, lw=0, label=f"Retained (n={int(keep.sum())})")
ax.scatter(att.loc[~keep, "beta_base"], att.loc[~keep, "beta_adj"], s=9, color="#E0A0A0",
           alpha=0.8, lw=0, label=f"Attenuated (n={int((~keep).sum())})")
lim = [att.beta_base.min()-0.1, att.beta_base.max()+0.1]
ax.plot(lim, lim, color="#777777", lw=0.6, ls="--")
ax.set_xlabel("Coefficient, base model"); ax.set_ylabel("Adjusted for host phenotype")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.legend(fontsize=5.6, loc="upper left", handletextpad=0.4, borderpad=0.2)
ax.text(0.97, 0.05, f"median attenuation {att.attenuation.median()*100:.0f}%",
        transform=ax.transAxes, ha="right", fontsize=5.8, color="#666666")
ax.set_title("Robustness to host phenotype", loc="left")
panel(ax, "b")

# c) up/down counts
ax = fig.add_subplot(gs[1, 1])
counts = []
for g in CANCERS:
    s = Q[g] < 0.05
    counts.append((g, int((s & (B[g] > 0)).sum()), int((s & (B[g] < 0)).sum())))
yy = np.arange(len(CANCERS))
up = np.array([c[1] for c in counts]); dn = np.array([c[2] for c in counts])
ax.barh(yy, dn, color="#3B6FB6", height=0.6, label="Depleted")
ax.barh(yy, up, left=dn, color="#C0392B", height=0.6, label="Enriched")
for i, (g, u, d) in enumerate(counts):
    ax.text(u+d+0.8, i, str(u+d), va="center", fontsize=5.8)
ax.set_yticks(yy); ax.set_yticklabels([lbl(g) for g in CANCERS])
ax.set_xlabel("Number of significant species (q<0.05)")
ax.set_xlim(0, max(up+dn)*1.22)
ax.legend(fontsize=5.6, loc="lower right", handlelength=1.0)
ax.set_title("Differential species burden", loc="left")
panel(ax, "c")
save(fig, "Fig6_shared_signature")
plt.close(fig)
print("fig6 ok")
