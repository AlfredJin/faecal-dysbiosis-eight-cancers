# -*- coding: utf-8 -*-
"""Figure 6a,d | ROC coordinates and bootstrap intervals for the models shown in Figure 7.

Output: results/ml_rev_auc.csv, ml_rev_roc.json
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve

RS = 42
m = load_meta()
sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0).T.loc[m.index]
ge = pd.read_csv(os.path.join(DATA,"genus_rel.csv"), index_col=0).T.loc[m.index]
Lsp = pd.DataFrame(clr(sp.values.T).T, index=m.index, columns=sp.columns)
Lge = pd.DataFrame(clr(ge.values.T).T, index=m.index, columns=ge.columns)
ROUTINE = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
MARK = ["log_CEA","log_CA199","log_CA125","log_AFP"]
clin = m[ROUTINE+MARK].copy(); clin["sex"] = (clin["sex"]=="Male").astype(float)

def rf(): return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                        class_weight="balanced_subsample", n_jobs=1, random_state=RS)
def pipe(): return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("rf", rf())])

def cv(X, y, n=5):
    y = np.asarray(y).astype(int); oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(n, shuffle=True, random_state=RS).split(X, y):
        p = pipe(); p.fit(X[tr], y[tr]); oof[te] = p.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof), oof

def ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); a = []
    y = np.asarray(y); s = np.asarray(s)
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        a.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(a,2.5)), float(np.percentile(a,97.5))

sub = m[m.group.isin(["Health"]+CANCERS)]
y = (sub.group != "Health").astype(int).values
sets = {"species": Lsp.loc[sub.index].values,
        "genus": Lge.loc[sub.index].values,
        "routine_clinical": clin.loc[sub.index, ROUTINE].values,
        "tumour_markers": clin.loc[sub.index, MARK].values,
        "routine+markers": clin.loc[sub.index, ROUTINE+MARK].values,
        "species+routine": np.hstack([Lsp.loc[sub.index].values, clin.loc[sub.index, ROUTINE].values]),
        "species+routine+markers": np.hstack([Lsp.loc[sub.index].values, clin.loc[sub.index, ROUTINE+MARK].values])}
roc, rows = {}, []
for k, X in sets.items():
    a, oof = cv(X, y); lo, hi = ci(y, oof)
    fpr, tpr, _ = roc_curve(y, oof)
    roc["AnyCancer_"+k] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), auc=float(a), lo=lo, hi=hi)
    rows.append(dict(group="AnyCancer", model=k, auc=a, lo=lo, hi=hi, n=len(sub)))
    print("%-26s %.3f (%.3f-%.3f)" % (k, a, lo, hi))

for g in CANCERS + ["Benign"]:
    s = m[m.group.isin(["Health", g])]
    yg = (s.group == g).astype(int).values
    a, oof = cv(Lsp.loc[s.index].values, yg); lo, hi = ci(yg, oof)
    rows.append(dict(group=g, model="species", auc=a, lo=lo, hi=hi, n=len(s)))
    print("vs Health %-10s %.3f (%.3f-%.3f) n=%d" % (g, a, lo, hi, len(s)))

# cancer vs benign: within-era CV and temporal holdout
cb = m[m.group.isin(CANCERS+["Benign"])]
ycb = (cb.group != "Benign").astype(int).values
Xcb = Lsp.loc[cb.index].values
a, oof = cv(Xcb, ycb); lo, hi = ci(ycb, oof)
rows.append(dict(group="AnyCancer_vs_Benign", model="species_cv", auc=a, lo=lo, hi=hi, n=len(cb)))
print("cancer vs benign CV %.3f (%.3f-%.3f) n=%d" % (a, lo, hi, len(cb)))
tr = cb.year.isin([2022, 2023]).values; te = ~tr
p = pipe(); p.fit(Xcb[tr], ycb[tr]); pr = p.predict_proba(Xcb[te])[:,1]
at = roc_auc_score(ycb[te], pr); lo2, hi2 = ci(ycb[te], pr)
rows.append(dict(group="AnyCancer_vs_Benign", model="species_era_holdout", auc=at, lo=lo2, hi=hi2, n=int(te.sum())))
print("temporal holdout %.3f (%.3f-%.3f) n=%d" % (at, lo2, hi2, te.sum()))

pd.DataFrame(rows).to_csv(os.path.join(RES, "ml_rev_auc.csv"), index=False)
json.dump(roc, open(os.path.join(RES, "ml_rev_roc.json"), "w"))
print("saved")
