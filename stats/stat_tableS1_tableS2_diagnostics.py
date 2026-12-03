# -*- coding: utf-8 -*-
"""Tables S1 and S2 | Richness shift, Ezekiel-adjusted R2 and the non-hyperglycaemic sensitivity analysis.

Inputs: data/species_rel.csv, data/meta.csv, results/braycurtis.npz, results/variance_partition.csv
Outputs: results/richness_drop_species.csv, results/variance_adjusted_r2.csv, results/sens_nonglycaemic.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import re
from scipy import stats

import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from scipy import stats

m = load_meta()
S = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0).T.loc[m.index]

def norm(x):
    if pd.isna(x): return None
    try: return "S%d" % int(round(float(str(x).strip())))
    except Exception:
        s = re.sub(r"\D", "", str(x)); return "S"+s if s else None

# ---------- 3) richness drop mechanism ----------
c23 = list(m[(m.group=="Health") & (m.year==2023)].index); c25 = list(m[(m.group=="Health") & (m.year==2025)].index)
p23 = (S.loc[c23] > 0).mean(); p25 = (S.loc[c25] > 0).mean()
rich23 = (S.loc[c23] > 0).sum(axis=1).mean(); rich25 = (S.loc[c25] > 0).sum(axis=1).mean()
sh23 = m.loc[c23,"shannon"].mean(); sh25 = m.loc[c25,"shannon"].mean()
ab = S.loc[c23].mean()
d = pd.DataFrame({"prev23":p23, "prev25":p25, "dprev":p25-p23, "abund":ab})
d["logabund"] = np.log10(d.abund.clip(1e-8))
rho, prho = stats.spearmanr(d.dprev, d.logabund)
print("\nrichness %.2f -> %.2f (%.1f%%); Shannon %.2f -> %.2f (%.1f%%)"
      % (rich23, rich25, 100*(rich25/rich23-1), sh23, sh25, 100*(sh25/sh23-1)))
print("dprev vs log abundance Spearman rho=%.3f p=%.2g" % (rho, prho))
print("largest prevalence losses:\n", d.sort_values("dprev").head(6)[["prev23","prev25","dprev","abund"]].round(3).to_string())
print("largest gains:\n", d.sort_values("dprev").tail(4)[["prev23","prev25","dprev","abund"]].round(3).to_string())
d.to_csv(os.path.join(RES, "richness_drop_species.csv"), encoding="utf-8")

# ---------- 4) adjusted R2 ----------
n = 2430
rows = []
for name, r2, p in [("Collection era", 0.0193, 1), ("Cancer group", 0.0114, 9),
                    ("Host phenotype", 0.0120, 11), ("Joint model", 0.0472, 21)]:
    adj = 1 - (1-r2)*(n-1)/(n-p-1)
    rows.append(dict(block=name, r2=r2, p=p, adj_r2=adj))
    print("  %-16s R2=%.4f adjR2=%.4f (df=%d)" % (name, r2, adj, p))
pd.DataFrame(rows).to_csv(os.path.join(RES, "variance_adjusted_r2.csv"), index=False)

# ---------- 5) hyperglycaemia-excluded sensitivity (SVD projection) ----------
def pmanova(D, design, nperm=499, seed=0):
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    G = -0.5 * J @ (D ** 2) @ J
    U, s, _ = np.linalg.svd(design, full_matrices=False)
    A = U[:, s > s.max() * 1e-8]
    sst = np.trace(G); sse = sst - np.sum(A * (G @ A))
    df1 = A.shape[1] - 1; df2 = n - A.shape[1]
    F = ((sst - sse) / df1) / (sse / df2)
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm):
        Ap = A[rng.permutation(n)]
        ssep = sst - np.sum((G @ Ap) * Ap)
        if ((sst - ssep) / df1) / (ssep / df2) >= F: cnt += 1
    return (sst - sse) / sst, F, (cnt + 1) / (nperm + 1)

D = np.load(os.path.join(RES, "braycurtis.npz"))["D"]
pick = m[(m.glu.isna()) | (m.glu < 6.1)].dropna(subset=["age", "bmi"]).copy()
pick = pick[pick.sex.notna()]
pos = {s: i for i, s in enumerate(m.index)}
idx = [pos[s] for s in pick.index]
Ds = D[np.ix_(idx, idx)]; df = pick
X, _ = design_matrix(df, ["group"]); r2, F, p = pmanova(Ds, X, nperm=299)
Xc, _ = design_matrix(df, ["group", "age", "sex", "bmi", "year"]); r2c, Fc, pc = pmanova(Ds, Xc, nperm=299)
Xy, _ = design_matrix(df, ["year"]); ry, Fy, py = pmanova(Ds, Xy, nperm=299)
print("\nnon-hyperglycaemic n=%d: group R2=%.4f (p=%.4f); +cov R2=%.4f (p=%.4f); era R2=%.4f (p=%.4f)"
      % (len(df), r2, p, r2c, pc, ry, py))
pd.DataFrame([dict(subset="non-hyperglycaemic", n=len(df), r2_group=r2, p_group=p, r2_adj=r2c, p_adj=pc,
                   r2_era=ry, p_era=py)]).to_csv(os.path.join(RES, "sens_nonglycaemic.csv"), index=False)
