# -*- coding: utf-8 -*-
"""Figure 6 (matched subset) | 1:1 propensity-matched 2023 subset: routine clinical versus species models.

Output: results/psm_clinical.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import os, sys, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

RS = 42
m = load_meta()
sp = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0).T.loc[m.index]
Lsp = pd.DataFrame(clr(sp.values.T).T, index=m.index, columns=sp.columns)
ROUTINE = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
MARKERS = ["log_CEA","log_CA199","log_CA125","log_AFP"]
have_mk = [c for c in MARKERS if c in m.columns]
clin = m[ROUTINE + have_mk].copy(); clin["sex"] = (clin["sex"] == "Male").astype(float)

def pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("rf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                                   class_weight="balanced_subsample", n_jobs=1, random_state=RS))])

def cv_auc(X, y, n_splits=5, seed=RS):
    y = np.asarray(y).astype(int); oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        p = pipe(); p.fit(X[tr], y[tr]); oof[te] = p.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof

def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); a = []
    y = np.asarray(y); s = np.asarray(s)
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        a.append(roc_auc_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5])

s23 = m[(m.year == 2023) & (m.group.isin(["Health"] + CANCERS))]
y23 = (s23.group != "Health").astype(int).values
Xp = np.column_stack([s23["age"].fillna(m.age.median()),
                      (s23["sex"] == "Male").astype(float),
                      s23["bmi"].fillna(m.bmi.median())])
mu, sd = Xp.mean(0), Xp.std(0)
psm = LogisticRegression(max_iter=1000).fit((Xp - mu) / sd, y23).predict_proba((Xp - mu) / sd)[:, 1]
ctrl = np.where(y23 == 0)[0]; case = np.where(y23 == 1)[0]
rng = np.random.default_rng(RS); used = set(); matched = []
for c in rng.permutation(case):
    order = ctrl[np.argsort(np.abs(psm[ctrl] - psm[c]))]
    for k in order:
        if k not in used:
            used.add(k); matched += [c, k]; break
mrows = sorted(matched)
ym = y23[mrows]
idx = s23.index[mrows]
sets = {
    "routine_clinical": clin.loc[idx, ROUTINE].values,
    "routine+markers": clin.loc[idx, ROUTINE + have_mk].values,
    "species+routine": np.hstack([Lsp.loc[idx].values, clin.loc[idx, ROUTINE].values]),
}
rows = []
for k, X in sets.items():
    a, oof = cv_auc(X, ym); lo, hi = boot_ci(ym, oof)
    rows.append(dict(model=k, auc=a, lo=lo, hi=hi, n=len(ym)))
    print("PSM %-20s AUC %.3f (%.3f-%.3f) n=%d" % (k, a, lo, hi, len(ym)))
pd.DataFrame(rows).to_csv(os.path.join(RES, "psm_clinical.csv"), index=False, encoding="utf-8")
