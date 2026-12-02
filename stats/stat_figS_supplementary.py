# -*- coding: utf-8 -*-
"""Supplementary Figures | Aitchison-distance confirmation, PERMDISP, inferred function and the core-species model.

Output: results/supp_*.csv/json
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.spatial.distance import pdist, squareform
from scipy import stats

m = load_meta()
sp = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0)
sp = sp[[c for c in m.index if c in sp.columns]]
CANCERS = [g for g in GROUP_ORDER if g not in ("Health", "Benign")]

# A. Aitchison PERMANOVA
X = clr(sp.T.values.astype(float))
D = squareform(pdist(X, "euclidean"))
np.save(os.path.join(RES, "aitchison_dist.npy"), D)
sub = m.dropna(subset=["age", "sex", "bmi", "year"]).copy()
pos = [m.index.get_loc(i) for i in sub.index]
Ds = D[np.ix_(pos, pos)]
rows = []
for label, terms, reduced in [
        ("group only", ["group"], []),
        ("group + covariates", ["group", "age", "sex", "bmi", "year"], ["age", "sex", "bmi", "year"]),
        ("covariates only", ["age", "sex", "bmi", "year"], []),
        ("year only", ["year"], [])]:
    Xd, _ = design_matrix(sub, terms)
    r2f, Ff, pf = permanova(Ds, Xd, nperm=1999, seed=7)
    r2 = r2f
    if reduced:
        Xr, _ = design_matrix(sub, reduced)
        r2 -= permanova(Ds, Xr, nperm=199, seed=7)[0]
    rows.append(dict(model=label, R2=r2, R2_full=r2f, p=pf, n=len(sub)))
pd.DataFrame(rows).to_csv(os.path.join(RES, "supp_aitchison_permanova.csv"), index=False)
print("aitchison done")

dev = []
for g in GROUP_ORDER:
    p_ = np.where(sub.group.values == g)[0]
    if len(p_) >= 5:
        dev.append(np.mean(Ds[np.ix_(p_, p_)], axis=1))
lev = stats.levene(*dev)
json.dump({"levene_stat": float(lev.statistic), "p": float(lev.pvalue)},
          open(os.path.join(RES, "supp_aitchison_permdisp.json"), "w"))

# B. prevalence
pres = (sp > 0)
prev_rows = []
for g in CANCERS + ["Benign"]:
    a = pres.loc[:, m.group == g].sum(axis=1)
    b = pres.loc[:, m.group == "Health"].sum(axis=1)
    na, nb = int((m.group == g).sum()), int((m.group == "Health").sum())
    for s in sp.index:
        tab = [[int(a[s]), na - int(a[s])], [int(b[s]), nb - int(b[s])]]
        try:
            odds, pv_ = stats.fisher_exact(tab)
        except Exception:
            continue
        prev_rows.append(dict(group=g, species=s, prev_case=100*a[s]/na, prev_health=100*b[s]/nb,
                              diff=100*(a[s]/na - b[s]/nb), OR=odds, p=pv_))
pv = pd.DataFrame(prev_rows)
pv["q"] = np.nan
for g, d in pv.groupby("group"):
    pv.loc[d.index, "q"] = bh(d.p.values)
pv.to_csv(os.path.join(RES, "supp_prevalence_da.csv"), index=False)
print("prev:", pv[pv.q < 0.05].groupby("group").size().to_dict())

# C. functional modules
def load_func(name):
    f = os.path.join(ROOT, "data1102", "Picrust2", name + ".txt")
    d = pd.read_csv(f, sep="\t", index_col=0)
    d.columns = [str(c).strip() for c in d.columns]
    d.index = d.index.astype(str)
    common = [c for c in d.columns if c in m.index]
    d = d[common]
    rel = d.div(d.sum(axis=0), axis=1).fillna(0)
    return rel[(rel > 0).mean(axis=1) >= 0.5]

func_rows, func_counts = [], {}
for name in ["GBM", "GMM", "CAZY"]:
    rel = load_func(name)
    Z = pd.DataFrame(clr(rel.T.values.astype(float) + 1e-6), index=rel.columns, columns=rel.index)
    for g in CANCERS:
        sub2 = m[(m.group == "Health") | (m.group == g)].dropna(subset=["age", "sex", "bmi", "year"])
        idx = [i for i in sub2.index if i in Z.index]
        if len(idx) < 100:
            continue
        sub2 = sub2.loc[idx]
        y = Z.loc[idx]
        Xd = sm.add_constant(pd.DataFrame({
            "case": (sub2.group == g).astype(float).values,
            "age": sub2.age.values, "sex": (sub2.sex == "Female").astype(float).values,
            "bmi": sub2.bmi.values, "year": sub2.year.values}, index=idx))
        for f in y.columns:
            mod = sm.OLS(y[f].values, Xd.values).fit(cov_type="HC3")
            func_rows.append(dict(database=name, group=g, feature=f, beta=mod.params[1],
                                  p=mod.pvalues[1], n=len(sub2)))
    func_counts[name] = int(rel.shape[0])
    print("func", name, rel.shape)
fu = pd.DataFrame(func_rows)
fu["q"] = np.nan
for (db, g), d in fu.groupby(["database", "group"]):
    fu.loc[d.index, "q"] = bh(d.p.values)
fu.to_csv(os.path.join(RES, "supp_functional_da.csv"), index=False)
json.dump(func_counts, open(os.path.join(RES, "supp_functional_counts.json"), "w"))
print("func sig:", fu[fu.q < 0.05].groupby(["database", "group"]).size().to_dict())

# D. sensitivity
def group_r2(sub3):
    sub3 = sub3.dropna(subset=["age", "sex", "bmi", "year"])
    if sub3.group.nunique() < 2 or len(sub3) < 60:
        return None
    ps = [m.index.get_loc(i) for i in sub3.index]
    Dsub = D[np.ix_(ps, ps)]
    out = {}
    for label, terms, red in [("group only", ["group"], []),
                              ("group + covariates", ["group", "age", "sex", "bmi", "year"], ["age", "sex", "bmi", "year"])]:
        Xd, _ = design_matrix(sub3, terms)
        r2f, Ff, pf = permanova(Dsub, Xd, nperm=999, seed=5)
        r2 = r2f
        if red:
            Xr, _ = design_matrix(sub3, red)
            r2 -= permanova(Dsub, Xr, nperm=199, seed=5)[0]
        out[label] = [float(r2), float(pf), int(len(sub3))]
    return out

sens = {
  "all": group_r2(m),
  "exclude_2026": group_r2(m[m.year < 2026]),
  "bmi_complete": group_r2(m.dropna(subset=["bmi"])),
  "female_only": group_r2(m[(m.sex == "Female") & m.group.isin(["Health", "Breast", "Cervix", "Ovary", "Thyroid"])]),
  "male_only": group_r2(m[(m.sex == "Male") & m.group.isin(["Health", "Lung", "Gastric", "Gut", "Esophagus"])]),
}
json.dump({k: v for k, v in sens.items() if v}, open(os.path.join(RES, "supp_sensitivity.json"), "w"), indent=1)
print("sens done")

# E. core model
CORE = ["Ruminococcus_bicirculans", "Bacteroides_dorei", "Bifidobacterium_catenulatum",
        "Streptococcus_infantis", "Enterococcus_durans", "Parabacteroides_merdae", "Prevotella_copri"]
CORE = [c for c in CORE if c in sp.index]
Xc = clr(sp.loc[CORE].T.values.astype(float))
mask = ((m.group == "Health") | m.group.isin(CANCERS)).values
y = (m.group != "Health").astype(int).values
auc7 = cross_val_score(RandomForestClassifier(n_estimators=400, n_jobs=1, random_state=1),
                       Xc[mask], y[mask], cv=StratifiedKFold(5, shuffle=True, random_state=1),
                       scoring="roc_auc").mean()
json.dump({"core_species": CORE, "auc_any_cancer": float(auc7), "n": int(mask.sum())},
          open(os.path.join(RES, "supp_core7_model.json"), "w"), indent=1)

hp = np.log1p(sp.loc[CORE, m.group == "Health"].T)
pairs, rr, pp = [], [], []
for i in range(len(CORE)):
    for j in range(i + 1, len(CORE)):
        r, p = stats.spearmanr(hp.iloc[:, i], hp.iloc[:, j])
        pairs.append(CORE[i] + "~" + CORE[j]); rr.append(float(r)); pp.append(float(p))
json.dump({"pairs": pairs, "rho": rr, "p": pp},
          open(os.path.join(RES, "supp_core_cooccurrence.json"), "w"))
print("core7 AUC", round(auc7, 3), "DONE")
