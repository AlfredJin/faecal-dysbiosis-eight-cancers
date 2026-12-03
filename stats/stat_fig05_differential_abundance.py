# -*- coding: utf-8 -*-
"""Figures S3 and 5 | Species-level differential abundance: CLR + OLS with HC3 standard errors, BH-FDR, effect sizes and cross-tumour consistency.

Output: results/da_species_<group>.csv, da_species_q.csv, da_species_consistency.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import os, sys, numpy as np, pandas as pd
import statsmodels.api as sm

m = load_meta()
sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0)[m.index]
L = clr(sp.values)
feat = sp.index.tolist()

def design(sub, group_col):
    parts = [np.ones(len(sub))]
    parts.append((sub[group_col]=="case").astype(float).values)
    parts.append(sub["age"].values.astype(float))
    parts.append((sub["sex"]=="Male").astype(float).values)
    parts.append(sub["bmi"].values.astype(float))
    yrs = sorted(sub["year"].dropna().unique())
    for y in yrs[1:]:
        parts.append((sub["year"]==y).astype(float).values)
    return np.column_stack(parts)

def linreg_multi(Y, X):
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    n, p = X.shape
    # HC3
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    w = 1.0/(1.0-h)**2
    c = X @ XtX_inv[1, :]
    var = (w * c**2) @ (resid**2)
    se1 = np.sqrt(np.clip(var, 1e-12, None))
    se = np.tile(se1, (X.shape[1], 1))
    t = beta[1]/se1
    from scipy import stats as st
    pval = 2*st.t.sf(np.abs(t), n-p)
    return beta[1], se[1], pval

base = m.dropna(subset=["age","sex","bmi","year"]).copy()
res_all = []
for g in CANCERS + ["Benign"]:
    sub = base[base.group.isin(["Health", g])].copy()
    sub["grp"] = np.where(sub.group==g, "case", "control")
    X = design(sub, "grp")
    Y = L[:, [m.index.get_loc(i) for i in sub.index]].T
    b, se, p = linreg_multi(Y, X)
    q = bh(p)
    prev_c = (sp.loc[feat, sub[sub.grp=="control"].index]>0).mean(axis=1).values
    prev_k = (sp.loc[feat, sub[sub.grp=="case"].index]>0).mean(axis=1).values
    df = pd.DataFrame(dict(species=feat, beta=b, se=se, p=p, q=q,
                           prev_control=prev_c, prev_case=prev_k, group=g, n_case=int((sub.grp=="case").sum())))
    df["fold"] = 2**df["beta"]
    df = df.sort_values("beta")
    df.to_csv(os.path.join(RES, "da_species_%s.csv" % g), index=False, encoding="utf-8")
    res_all.append(df)
    print(g, "sig q<0.05:", int((df.q<0.05).sum()), "up:", int(((df.q<0.05)&(df.beta>0)).sum()),
          "down:", int(((df.q<0.05)&(df.beta<0)).sum()), "min q", round(df.q.min(),4))

# pooled any-cancer vs health
sub = base[base.group.isin(["Health"]+CANCERS)].copy()
sub["grp"] = np.where(sub.group=="Health", "control", "case")
X = design(sub, "grp")
Y = L[:, [m.index.get_loc(i) for i in sub.index]].T
b, se, p = linreg_multi(Y, X); q = bh(p)
pooled = pd.DataFrame(dict(species=feat, beta=b, se=se, p=p, q=q, group="AnyCancer",
                          n_case=int((sub.grp=="case").sum())))
pooled["fold"] = 2**pooled["beta"]
pooled.to_csv(os.path.join(RES,"da_species_AnyCancer.csv"), index=False, encoding="utf-8")
print("AnyCancer sig:", int((pooled.q<0.05).sum()))
res_all.append(pooled)

allda = pd.concat(res_all, ignore_index=True)
# log2 fold-change matrix (cancers only)
cancer_da = allda[allda.group.isin(CANCERS)]
fc = cancer_da.pivot(index="species", columns="group", values="beta")[CANCERS]
qs = cancer_da.pivot(index="species", columns="group", values="q")[CANCERS]
# consistency: number of cancers with q<0.05 and same sign as mean
sig = (qs<0.05) & fc.notna()
mean_b = fc.mean(axis=1)
same_sign = sig & (np.sign(fc).eq(np.sign(mean_b), axis=0))
consistency = same_sign.sum(axis=1)
summary = pd.DataFrame({"mean_beta": mean_b, "n_cancer_sig": sig.sum(axis=1),
                        "n_consistent": consistency, "max_abs_beta": fc.abs().max(axis=1),
                        "n_up": (sig & (fc>0)).sum(axis=1), "n_down": (sig & (fc<0)).sum(axis=1)})
summary["core"] = (consistency>=6)
summary["specific"] = (sig.sum(axis=1)<=2) & (sig.sum(axis=1)>=1)
summary = summary.sort_values(["n_consistent","max_abs_beta"], ascending=False)
summary.to_csv(os.path.join(RES,"da_species_consistency.csv"), encoding="utf-8")
fc.to_csv(os.path.join(RES,"da_species_log2fc.csv"), encoding="utf-8")
qs.to_csv(os.path.join(RES,"da_species_q.csv"), encoding="utf-8")
print("core species:", int(summary.core.sum()), "specific:", int(summary.specific.sum()))
print(summary.head(20).round(3).to_string())

# sensitivity: 2023-only (era-matched)
base23 = base[base.year==2023]
rows=[]
for g in CANCERS:
    sub = base23[base23.group.isin(["Health", g])].copy()
    if (sub.group==g).sum() < 30: continue
    sub["grp"] = np.where(sub.group==g, "case", "control")
    X = design(sub[["age","sex","bmi","year"]].assign(grp=sub.grp.values), "grp")
    Y = L[:, [m.index.get_loc(i) for i in sub.index]].T
    b, se, p = linreg_multi(Y, X); q = bh(p)
    rows.append(pd.DataFrame(dict(species=feat, beta=b, q=q, group=g)))
s23 = pd.concat(rows)
piv = s23.pivot(index="species", columns="group", values="q")
piv.to_csv(os.path.join(RES,"da_species_q_2023.csv"), encoding="utf-8")
print("2023-only sig counts:", (piv<0.05).sum().to_dict())
print("done")
