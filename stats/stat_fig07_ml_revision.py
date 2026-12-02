# -*- coding: utf-8 -*-
"""Figure 7 | Model ladder (species / genus / routine clinical / tumour markers), 2023-only, era holdout and matched-subset models.

Output: results/ml_revision.csv, ml_2023_by_cancer.csv, ml_permutation_importance.csv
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from scipy import stats

RS = 42
m = load_meta()
sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0).T.loc[m.index]
ge = pd.read_csv(os.path.join(DATA,"genus_rel.csv"), index_col=0).T.loc[m.index]
Lsp = pd.DataFrame(clr(sp.values.T).T, index=m.index, columns=sp.columns)
Lge = pd.DataFrame(clr(ge.values.T).T, index=m.index, columns=ge.columns)

ROUTINE = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
MARKERS = ["log_CEA","log_CA199","log_CA125","log_AFP"]
have_mk = [c for c in MARKERS if c in m.columns]
clin = m[ROUTINE + have_mk].copy(); clin["sex"] = (clin["sex"]=="Male").astype(float)

def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=1, random_state=RS)

def pipe(nfeat_hint=None):
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("rf", rf())])

def cv_auc(X, y, n_splits=5, seed=RS):
    y = np.asarray(y).astype(int); oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        p = pipe(); p.fit(X[tr], y[tr]); oof[te] = p.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof), oof

def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); a = []
    y = np.asarray(y); s = np.asarray(s)
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        a.append(roc_auc_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5])

sub = m[m.group.isin(["Health"] + CANCERS)]
y = (sub.group != "Health").astype(int).values
sets = {
    "species": Lsp.loc[sub.index].values,
    "genus": Lge.loc[sub.index].values,
    "routine_clinical": clin.loc[sub.index, ROUTINE].values,
    "tumour_markers": clin.loc[sub.index, have_mk].values,
    "routine+markers": clin.loc[sub.index, ROUTINE + have_mk].values,
    "species+routine": np.hstack([Lsp.loc[sub.index].values, clin.loc[sub.index, ROUTINE].values]),
    "species+routine+markers": np.hstack([Lsp.loc[sub.index].values, clin.loc[sub.index, ROUTINE + have_mk].values]),
}
rows = []; oofs = {}
for name, X in sets.items():
    a, oof = cv_auc(X, y); lo, hi = boot_ci(y, oof)
    rows.append(dict(eval="all_eras", model=name, auc=a, lo=lo, hi=hi, n=len(sub)))
    oofs[name] = oof
    print("all eras  %-24s AUC %.3f (%.3f-%.3f)" % (name, a, lo, hi))

# ---- era-matched (2023 only) ----
s23 = m[(m.year == 2023) & (m.group.isin(["Health"] + CANCERS))]
y23 = (s23.group != "Health").astype(int).values
a, oof = cv_auc(Lsp.loc[s23.index].values, y23); lo, hi = boot_ci(y23, oof)
rows.append(dict(eval="2023_only", model="species", auc=a, lo=lo, hi=hi, n=len(s23)))
print("\n2023 only species         AUC %.3f (%.3f-%.3f) n=%d cases=%d" % (a, lo, hi, len(s23), y23.sum()))
a2, oof2 = cv_auc(np.hstack([Lsp.loc[s23.index].values, clin.loc[s23.index, ROUTINE].values]), y23)
lo2, hi2 = boot_ci(y23, oof2)
rows.append(dict(eval="2023_only", model="species+routine", auc=a2, lo=lo2, hi=hi2, n=len(s23)))
print("2023 only species+routine AUC %.3f (%.3f-%.3f)" % (a2, lo2, hi2))

# per-cancer within 2023
per = []
for g in CANCERS:
    sg = m[(m.year == 2023) & (m.group.isin(["Health", g]))]
    if (sg.group == g).sum() < 30: continue
    yg = (sg.group == g).astype(int).values
    ag, og = cv_auc(Lsp.loc[sg.index].values, yg)
    per.append(dict(group=g, n=len(sg), n_case=int(yg.sum()), auc_2023=ag))
    print("   2023 %-10s AUC %.3f (n=%d, cases=%d)" % (g, ag, len(sg), yg.sum()))
pd.DataFrame(per).to_csv(os.path.join(RES, "ml_2023_by_cancer.csv"), index=False)

# ---- propensity-matched (2023, age/sex/BMI) ----
Xp = np.column_stack([m.loc[s23.index, "age"].fillna(m.age.median()),
                      (m.loc[s23.index, "sex"] == "Male").astype(float),
                      m.loc[s23.index, "bmi"].fillna(m.bmi.median())])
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
Xm = Lsp.loc[s23.index].values[mrows]; ym = y23[mrows]
am, oofm = cv_auc(Xm, ym); lom, him = boot_ci(ym, oofm)
print("\nPSM-matched 2023 (1:1 on age/sex/BMI): n=%d cases=%d AUC %.3f (%.3f-%.3f)"
      % (len(ym), ym.sum(), am, lom, him))
rows.append(dict(eval="2023_psm_matched", model="species", auc=am, lo=lom, hi=him, n=len(ym)))
print("  age cases %.1f vs controls %.1f; BMI %.1f vs %.1f"
      % (m.loc[s23.index[mrows][ym==1], "age"].mean(), m.loc[s23.index[mrows][ym==0], "age"].mean(),
         m.loc[s23.index[mrows][ym==1], "bmi"].mean(), m.loc[s23.index[mrows][ym==0], "bmi"].mean()))

pd.DataFrame(rows).to_csv(os.path.join(RES, "ml_revision.csv"), index=False)

# ---- permutation importance (species, any cancer) ----
Xa = Lsp.loc[sub.index].values; imp = np.zeros(Xa.shape[1]); cnt = 0
for tr, te in StratifiedKFold(5, shuffle=True, random_state=RS).split(Xa, y):
    p = pipe(); p.fit(Xa[tr], y[tr])
    r = permutation_importance(p, Xa[te], y[te], scoring="roc_auc", n_repeats=10,
                               random_state=RS, n_jobs=1)
    imp += r.importances_mean; cnt += 1
imp /= cnt
pi = pd.Series(imp, index=sp.columns).sort_values(ascending=False)
pi.head(15).to_csv(os.path.join(RES, "ml_permutation_importance.csv"), header=["importance"], encoding="utf-8")
print("\npermutation importance top 10:\n", pi.head(10).round(4).to_string())

# ---- CLR zero-handling sensitivity ----
gg = m[m.group.isin(["Health", "AnyCancer"]) | (m.group != "Health")]
def da(pseudo):
    L = pd.DataFrame(clr(sp.values.T, pseudo=pseudo).T, index=m.index, columns=sp.columns)
    out = {}
    d = m[m.group.isin(["Health"] + CANCERS)]
    yy = (d.group != "Health").astype(float).values
    import statsmodels.api as sm
    coefs, pv = {}, {}
    for s in sp.columns:
        X = sm.add_constant(np.column_stack([yy, d.age.fillna(d.age.median()), (d.sex=="Male").astype(float),
                                             d.bmi.fillna(d.bmi.median()), d.year]))
        fit = sm.OLS(L.loc[d.index, s].values, X).fit(cov_type="HC3")
        coefs[s] = fit.params[1]; pv[s] = fit.pvalues[1]
    q = pd.Series(bh(np.array(list(pv.values()))), index=list(pv.keys()))
    return pd.Series(coefs), q
c1, q1 = da(None); c2, q2 = da(1e-6); c3, q3 = da(0.5)
print("\nCLR pseudo sensitivity: rho(half-min, 1e-6)=%.3f ; rho(half-min, 0.5)=%.3f"
      % (stats.spearmanr(c1, c2).statistic, stats.spearmanr(c1, c3).statistic))
print("significant (q<0.05): half-min %d, 1e-6 %d, +0.5 %d ; overlap %d"
      % ((q1<0.05).sum(), (q2<0.05).sum(), (q3<0.05).sum(),
         len(set(q1[q1<0.05].index) & set(q3[q3<0.05].index))))
# rank-based cross-check (Wilcoxon on CLR half-min, any cancer vs health)
d = m[m.group.isin(["Health"] + CANCERS)]
ww = {}
for s in sp.columns:
    a = Lsp.loc[d.index[d.group=="Health"], s]; b = Lsp.loc[d.index[d.group!="Health"], s]
    ww[s] = stats.mannwhitneyu(a, b).pvalue
qw = pd.Series(bh(np.array(list(ww.values()))), index=list(ww.keys()))
L = pd.DataFrame(clr(sp.values.T).T, index=m.index, columns=sp.columns)
print("Wilcoxon q<0.05: %d ; overlap with OLS %d"
      % ((qw<0.05).sum(), len(set(qw[qw<0.05].index) & set(q1[q1<0.05].index))))
pd.DataFrame({"coef_halfmin": c1, "coef_1e-6": c2, "coef_05": c3, "q_halfmin": q1, "q_1e-6": q2,
              "q_05": q3, "q_wilcoxon": qw}).to_csv(os.path.join(RES, "da_clr_sensitivity.csv"), encoding="utf-8")
