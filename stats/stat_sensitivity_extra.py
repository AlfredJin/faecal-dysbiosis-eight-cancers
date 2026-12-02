# -*- coding: utf-8 -*-
"""Sensitivity analyses | PERMDISP with 525 axes, panel restriction, CLR pseudo-count sensitivity and ALDEx2-style Dirichlet concordance.

Output: results/permdisp_full.json, panel_restriction.json, da_clr_sensitivity.csv, da_aldex_concordance.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from scipy import stats
from scipy.spatial.distance import squareform

m = load_meta()
G = GROUP_ORDER

# ---------------------------------------------------------------- (a) PERMDISP, full space
D = np.load(os.path.join(RES, "braycurtis.npz"))["D"].astype(np.float64)
n = D.shape[0]
assert n == len(m)
J = np.eye(n) - np.ones((n, n)) / n
B = -0.5 * J @ (D ** 2) @ J
w, V = np.linalg.eigh(B)
pos = w > max(w.max() * 1e-8, 0)
X = V[:, pos] * np.sqrt(w[pos])
print("full-space axes kept: %d (of %d), variance covered %.4f" % (pos.sum(), n, w[pos].sum() / w[w > 0].sum()))

grp = m.group.astype(str).values
dist = np.zeros(n)
for g in np.unique(grp):
    idx = grp == g
    c = X[idx].mean(0)
    dist[idx] = np.sqrt(((X[idx] - c) ** 2).sum(1))
rows = []
for g in G:
    idx = grp == g
    rows.append({"group": g, "n": int(idx.sum()), "mean_dist": float(dist[idx].mean()),
                 "median_dist": float(np.median(dist[idx]))})
pd.DataFrame(rows).to_csv(os.path.join(RES, "permdisp_full_groups.csv"), index=False)
lev = stats.levene(*[dist[grp == g] for g in G], center="median")
kw = stats.kruskal(*[dist[grp == g] for g in G])
out = {"axes": int(pos.sum()), "variance_covered": float(w[pos].sum() / w[w > 0].sum()),
       "levene_stat": float(lev.statistic), "levene_p": float(lev.pvalue),
       "kruskal_stat": float(kw.statistic), "kruskal_p": float(kw.pvalue)}
# pairwise vs Health (Levene, BH)
ph = dist[grp == "Health"]
pw = []
for g in G[1:]:
    if (grp == g).sum() < 10: continue
    l = stats.levene(ph, dist[grp == g], center="median")
    pw.append({"group": g, "levene_stat": float(l.statistic), "p": float(l.pvalue)})
pw = pd.DataFrame(pw)
pw["q"] = bh(pw.p.values)
pw.to_csv(os.path.join(RES, "permdisp_full_pairwise.csv"), index=False)
out["n_pairwise_q_lt_05"] = int((pw.q < 0.05).sum())
json.dump(out, open(os.path.join(RES, "permdisp_full.json"), "w"), indent=1)
print("PERMDISP full:", json.dumps(out))

# ---------------------------------------------------------------- (b) panel restriction
deep_path = os.path.join(RAW, "species_all_previous_delivery.csv")
if os.path.exists(deep_path):
    deep = pd.read_csv(deep_path, index_col=0)
    panel = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0)
    common = [s for s in panel.index if s in deep.index]
    ov = [s for s in panel.columns if s in deep.columns]
    print("panel species found in deep table: %d/%d; overlapping samples: %d" % (len(common), len(panel.index), len(ov)))
    P = panel[ov].T[common]
    Dp = deep[ov].T
    def shannon(x):
        p = x / x.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    sh_p, sh_d = shannon(P.values), shannon(Dp.values)
    rich_p, rich_d = (P.values > 0).sum(1), (Dp.values > 0).sum(1)
    rho_s = stats.spearmanr(sh_p, sh_d); rho_r = stats.spearmanr(rich_p, rich_d)
    share = P.values.sum(1) / np.maximum(Dp.values.sum(1), 1e-12)
    res = {"n_overlap": len(ov), "panel_species_matched": len(common),
           "shannon_panel_median": float(np.median(sh_p)), "shannon_deep_median": float(np.median(sh_d)),
           "richness_panel_median": float(np.median(rich_p)), "richness_deep_median": float(np.median(rich_d)),
           "richness_panel_min": float(rich_p.min()), "richness_deep_min": float(rich_d.min()),
           "spearman_shannon": float(rho_s.correlation), "spearman_shannon_p": float(rho_s.pvalue),
           "spearman_richness": float(rho_r.correlation), "spearman_richness_p": float(rho_r.pvalue),
           "panel_share_of_deep_abundance_median": float(np.median(share))}
    json.dump(res, open(os.path.join(RES, "panel_restriction.json"), "w"), indent=1)
    print("panel restriction:", json.dumps(res))

else:
    print("(b) panel restriction skipped: %s not found (set PAN16S_RAW)" % deep_path)

# ---------------------------------------------------------------- (c) ALDEx2-style MC
rng = np.random.default_rng(20261116)
L = panel.T.loc[m.index]
depth = 20000
C = np.rint(L.values * depth) + 0.5
def clr_dirichlet(counts, n_mc=128):
    out = []
    for _ in range(n_mc):
        q = rng.gamma(shape=counts + 0.5)
        q = q / q.sum(axis=1, keepdims=True)
        lq = np.log(q)
        out.append(lq - lq.mean(axis=1, keepdims=True))
    return np.array(out)

rows = []
for g in CANCERS + ["Benign"]:
    idx_case = (m.group.astype(str) == g).values
    idx_ctrl = (m.group.astype(str) == "Health").values
    if idx_case.sum() < 10: continue
    sub = np.vstack([C[idx_ctrl], C[idx_case]])
    mc = clr_dirichlet(sub, 128)
    n1 = int(idx_ctrl.sum())
    eff, pv = [], []
    for t in range(sub.shape[1]):
        dif = mc[:, n1:, t].mean(1) - mc[:, :n1, t].mean(1)
        eff.append(float(np.mean(dif)))
        try:
            pv.append(float(stats.wilcoxon(dif).pvalue))
        except Exception:
            pv.append(1.0)
    q = bh(np.array(pv))
    for i, s in enumerate(L.columns):
        rows.append({"group": g, "species": s, "aldex_effect": eff[i], "p": pv[i], "q": float(q[i])})
al = pd.DataFrame(rows)
al.to_csv(os.path.join(RES, "da_aldex.csv"), index=False)

rows = []
for g in CANCERS + ["Benign"]:
    a = al[al.group == g].set_index("species")
    f = os.path.join(RES, "da_species_%s.csv" % g)
    if not os.path.exists(f) or not len(a): continue
    b = pd.read_csv(f).set_index("species")
    j = a.join(b[["beta", "q"]], rsuffix="_ols", how="inner")
    if not len(j): continue
    rho = stats.spearmanr(j.aldex_effect, j.beta)
    sa = set(j.index[j.q < 0.05]); sb = set(j.index[j.q_ols < 0.05])
    rows.append({"group": g, "n": len(j), "spearman_effect": float(rho.correlation),
                 "p": float(rho.pvalue), "n_aldex_sig": len(sa), "n_ols_sig": len(sb),
                 "overlap": len(sa & sb), "jaccard": len(sa & sb) / max(1, len(sa | sb)),
                 "sign_agree": float(np.mean(np.sign(j.aldex_effect) == np.sign(j.beta)))})
conc = pd.DataFrame(rows)
conc.to_csv(os.path.join(RES, "da_aldex_concordance.csv"), index=False)
print(conc.to_string())
print("aldex done")
