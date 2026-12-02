# -*- coding: utf-8 -*-
"""Figure 2 | Alpha-diversity models: per-group coefficients versus healthy controls adjusted for age, sex, BMI and collection year, BH-FDR across groups.

Output: results/alpha_group_coef.csv, alpha_pairwise.csv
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


res_rows = []
for metric in ["shannon","richness","pielou"]:
    d = m.dropna(subset=[metric,"age","sex","bmi","year"]).copy()
    d["y"] = np.log(d[metric]) if metric != "pielou" else d[metric]
    mod = smf.ols("y ~ C(group) + age + C(sex) + bmi + C(year)", data=d).fit(cov_type="HC3")
    ci = mod.conf_int()
    for g in GROUP_ORDER[1:]:
        key = "C(group)[T.%s]" % g
        if key not in mod.params: continue
        b = mod.params[key]; lo, hi = ci.loc[key]
        res_rows.append(dict(metric=metric, group=g, beta=b, se=mod.bse[key],
                             lo=lo, hi=hi, p=mod.pvalues[key], n=int((d.group==g).sum())))
    # omnibus F test for group
    an = smf.ols("y ~ C(group)", data=d).fit()
    kw = stats.kruskal(*[d.loc[d.group==g,"y"].values for g in GROUP_ORDER if (d.group==g).sum()>2])
    print(metric, "n=",len(d), "KW H=%.1f p=%.3g" % (kw.statistic, kw.pvalue))
alpha_res = pd.DataFrame(res_rows)
alpha_res["q"] = bh(alpha_res.p.values)
alpha_res["pct_change"] = (np.exp(alpha_res.beta)-1)*100
alpha_res.to_csv(os.path.join(RES,"alpha_group_coef.csv"), index=False, encoding="utf-8")
print(alpha_res.round(4).to_string())

# pairwise wilcoxon (unadjusted, for supplement)
rows = []
for metric in ["shannon","richness"]:
    for g in GROUP_ORDER[1:]:
        a = m.loc[m.group=="Health", metric].dropna(); b = m.loc[m.group==g, metric].dropna()
        u,p = stats.mannwhitneyu(a,b, alternative="two-sided")
        rows.append(dict(metric=metric, group=g, median_health=a.median(), median_group=b.median(), p=p))
pw = pd.DataFrame(rows); pw["q"] = bh(pw.p.values)
pw.to_csv(os.path.join(RES,"alpha_pairwise.csv"), index=False, encoding="utf-8")
