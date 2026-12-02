# -*- coding: utf-8 -*-
"""Figure 3 | Beta diversity: Bray-Curtis PCoA, PERMANOVA versus controls, PERMDISP.

Output: results/pcoa.csv, permanova_vs_health.csv, permdisp.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import statsmodels.formula.api as smf
from scipy.spatial.distance import pdist, squareform
from scipy import stats

m = load_meta()
print(m.shape)
print("alpha cols:", [c for c in ["shannon","simpson","chao1","richness","pielou"] if c in m.columns])


sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0)
sp = sp[m.index]
X = sp.values.T.astype(float)
D = squareform(pdist(X, metric="braycurtis"))
np.savez_compressed(os.path.join(RES,"braycurtis.npz"), D=D.astype(np.float32))
coords, ev = pcoa(D, k=6)
pc = pd.DataFrame(coords[:,:6], index=m.index, columns=["PC1","PC2","PC3","PC4","PC5","PC6"])
pc.to_csv(os.path.join(RES,"pcoa.csv"), encoding="utf-8")
print("explained:", (ev[:6]*100).round(2))

dm = m.dropna(subset=["age","sex","bmi","year"]).copy()
idx = [m.index.get_loc(i) for i in dm.index]
Ds = D[np.ix_(idx,idx)]
out = []
def run(name, terms, nperm=999):
    Xd, names = design_matrix(dm, terms)
    r2, F, p = permanova(Ds, Xd, nperm=nperm)
    out.append(dict(model=name, terms="+".join(terms) if terms else "intercept", R2=r2, F=F, p=p, n=len(dm)))
    print("%-30s R2=%.4f F=%.2f p=%.004f" % (name, r2, F, p))
    return r2, p
run("group only", ["group"])
run("group + covariates", ["group","age","sex","bmi","year"])
run("covariates only", ["age","sex","bmi","year"])
run("year only", ["year"])
# marginal R2 of each covariate (adjusted for group)
for t in ["age","sex","bmi","year"]:
    others = [x for x in ["age","sex","bmi","year"] if x != t]
    Xfull,_ = design_matrix(dm, ["group"]+others+[t]); Xred,_ = design_matrix(dm, ["group"]+others)
    from common import permanova as pv
    n=len(dm); J=np.eye(n)-np.ones((n,n))/n; G=-0.5*J@(Ds**2)@J
    def r2_of(Xd):
        H=Xd@np.linalg.pinv(Xd.T@Xd)@Xd.T; return np.trace(H@G)/np.trace(G)
    out.append(dict(model="marginal:"+t, terms=t, R2=r2_of(Xfull)-r2_of(Xred), F=np.nan, p=np.nan, n=n))
    print("marginal", t, round(r2_of(Xfull)-r2_of(Xred),4))
pd.DataFrame(out).to_csv(os.path.join(RES,"permanova.csv"), index=False, encoding="utf-8")

# per-cancer vs health
rows=[]
for g in CANCERS + ["Benign"]:
    sub = dm[dm.group.isin(["Health",g])]
    ii=[m.index.get_loc(i) for i in sub.index]; Dg=D[np.ix_(ii,ii)]
    Xd,_ = design_matrix(sub, ["group"]); r2,F,p = permanova(Dg, Xd, nperm=999)
    rows.append(dict(group=g, R2=r2, F=F, p=p, n=len(sub)))
    print("vs Health", g, round(r2,4), round(p,4))
pd.DataFrame(rows).to_csv(os.path.join(RES,"permanova_vs_health.csv"), index=False, encoding="utf-8")

# distance to own-group centroid in PCoA space (first 6 axes)
P = pc[["PC1","PC2","PC3","PC4","PC5","PC6"]].values
dist = []
for g in GROUP_ORDER:
    mask = (m.group==g).values
    cen = P[mask].mean(axis=0)
    dist.append(np.sqrt(((P[mask]-cen)**2).sum(axis=1)))
lev = stats.levene(*dist, center="median")
print("Levene (dispersion) W=%.2f p=%.3g" % (lev.statistic, lev.pvalue))
disp = []
for g,dd in zip(GROUP_ORDER, dist):
    disp.append(dict(group=g, mean_dist=float(np.mean(dd)), sd=float(np.std(dd)), n=len(dd)))
pd.DataFrame(disp).to_csv(os.path.join(RES,"permdisp.csv"), index=False, encoding="utf-8")

# distance to Health centroid (all samples, PCoA space)
hc = P[(m.group=="Health").values].mean(axis=0)
d2h = np.sqrt(((P-hc)**2).sum(axis=1))
pd.DataFrame({"d_health":d2h}, index=m.index).to_csv(os.path.join(RES,"dist_to_health.csv"), encoding="utf-8")
print("done")
