# -*- coding: utf-8 -*-
"""Figure 6 | Cross-validated classifiers, ROC curves, permutation importance, cancer-versus-benign models.

Output: results/ml_auc.csv, ml_roc.json, ml_importance_species.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.base import clone

RS = 42
m = load_meta()
sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0)[m.index]
ge = pd.read_csv(os.path.join(DATA,"genus_rel.csv"), index_col=0)[m.index]
Lsp = pd.DataFrame(clr(sp.values).T, index=m.index, columns=sp.index)
Lge = pd.DataFrame(clr(ge.values).T, index=m.index, columns=ge.index)

CLIN = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
clin = m[CLIN].copy(); clin["sex"] = (clin["sex"]=="Male").astype(float)
clin = clin.fillna(clin.median())

def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=1, random_state=RS)

def cv_auc(X, y, n_splits=5, repeats=1):
    """out-of-fold predictions + AUC, optional repeats averaged."""
    y = np.asarray(y).astype(int)
    aucs, oof_all = [], np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RS)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = rf(); clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof), oof

def boot_ci(y, score, n=1000, seed=0):
    rng = np.random.default_rng(seed); aucs=[]
    y=np.asarray(y); score=np.asarray(score)
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx]))<2: continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    return np.percentile(aucs,[2.5,97.5])

rows = []; roc_store = {}
for g in CANCERS + ["Benign"]:
    sub = m[m.group.isin(["Health", g])]
    y = (sub.group==g).astype(int).values
    Xs = Lsp.loc[sub.index].values
    auc, oof = cv_auc(Xs, y)
    lo, hi = boot_ci(y, oof)
    rows.append(dict(group=g, model="species", auc=auc, lo=lo, hi=hi, n=len(sub), n_case=int(y.sum())))
    roc_store[g] = dict(fpr=roc_curve(y, oof)[0].tolist(), tpr=roc_curve(y, oof)[1].tolist())
    print("vs Health", g, round(auc,3), (round(lo,3), round(hi,3)))

# AnyCancer: species vs genus vs clinical vs combined
sub = m[m.group.isin(["Health"]+CANCERS)]
y = (sub.group!="Health").astype(int).values
sets = {"species": Lsp.loc[sub.index].values,
        "genus": Lge.loc[sub.index].values,
        "clinical": clin.loc[sub.index].values,
        "species+clinical": np.hstack([Lsp.loc[sub.index].values, clin.loc[sub.index].values])}
for name, X in sets.items():
    auc, oof = cv_auc(X, y)
    lo, hi = boot_ci(y, oof)
    rows.append(dict(group="AnyCancer", model=name, auc=auc, lo=lo, hi=hi, n=len(sub), n_case=int(y.sum())))
    roc_store["AnyCancer_"+name] = dict(fpr=roc_curve(y, oof)[0].tolist(), tpr=roc_curve(y, oof)[1].tolist(),
                                        auc=auc, lo=lo, hi=hi)
    print("AnyCancer", name, round(auc,3), (round(lo,3), round(hi,3)))

# feature importance (species, AnyCancer, full fit)
clf = rf(); clf.fit(Lsp.loc[sub.index].values, y)
imp = pd.Series(clf.feature_importances_, index=sp.index).sort_values(ascending=False)
imp.head(30).to_csv(os.path.join(RES,"ml_importance_species.csv"), encoding="utf-8")
print(imp.head(12).round(4).to_string())

# era-held-out: cancer vs benign, train 2022-2023 -> test 2024-2025
cb = m[m.group.isin(CANCERS+["Benign"])]
ycb = (cb.group!="Benign").astype(int).values
tr = (cb.year<=2023).values; te = ~tr
Xt = Lsp.loc[cb.index].values
clf = rf(); clf.fit(Xt[tr], ycb[tr])
pred = clf.predict_proba(Xt[te])[:,1]
auc_era = roc_auc_score(ycb[te], pred)
lo, hi = boot_ci(ycb[te], pred)
rows.append(dict(group="AnyCancer_vs_Benign", model="species_era_holdout", auc=auc_era, lo=lo, hi=hi,
                 n=int(te.sum()), n_case=int(ycb[te].sum())))
print("era holdout anycancer vs benign", round(auc_era,3), (round(lo,3), round(hi,3)), "test n", te.sum())
# within-era CV for same task (upper bound)
auc_cb, oof_cb = cv_auc(Xt, ycb)
rows.append(dict(group="AnyCancer_vs_Benign", model="species_cv", auc=auc_cb, lo=boot_ci(ycb,oof_cb)[0],
                 hi=boot_ci(ycb,oof_cb)[1], n=len(cb), n_case=int(ycb.sum())))
print("cancer vs benign within-era CV", round(auc_cb,3))

pd.DataFrame(rows).to_csv(os.path.join(RES,"ml_auc.csv"), index=False, encoding="utf-8")
json.dump(roc_store, open(os.path.join(RES,"ml_roc.json"),"w"), ensure_ascii=False)
print("done")
