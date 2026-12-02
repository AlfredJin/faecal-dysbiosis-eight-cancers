# -*- coding: utf-8 -*-
"""Figure 9 | Collection-era analyses: era effect within controls, group effect within era, variance partition including era.

Output: results/era_sensitivity.csv, variance_partition.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import statsmodels.formula.api as smf
from scipy import stats

m = load_meta()
D = np.load(os.path.join(RES, "braycurtis.npz"))["D"]
print("n", len(m))

rows = []
# ---------- (1) era effect within Health ----------
h = m[m.group == "Health"]
for metric in ["shannon", "richness"]:
    a = h.loc[h.year == 2023, metric].dropna(); b = h.loc[h.year == 2025, metric].dropna()
    u, p = stats.mannwhitneyu(a, b)
    rows.append(dict(test="Health 2023 vs 2025", metric=metric, est=b.mean()-a.mean(),
                     pct=(b.mean()/a.mean()-1)*100, p=p, n2023=len(a), n2025=len(b)))
    print("era", metric, round(a.mean(),3), round(b.mean(),3), "p=%.3g" % p)

# era effect on beta: Health 2023 vs 2025 only
ih = [m.index.get_loc(i) for i in h.index]
Dh = D[np.ix_(ih, ih)]
Xd, _ = design_matrix(h, ["year"])
r2, F, p = permanova(Dh, Xd, nperm=999)
print("Health era beta R2=%.4f p=%.4f" % (r2, p))
rows.append(dict(test="Health 2023 vs 2025 (beta)", metric="bray", est=r2, pct=np.nan, p=p, n2023=int((h.year==2023).sum()), n2025=int((h.year==2025).sum())))

# ---------- (2) group effect within era ----------
def era_group_r2(year, label):
    sub = m[(m.year == year)].copy()
    sub = sub[sub.group.isin(["Health"] + CANCERS)]
    if sub.group.nunique() < 3: return None
    ii = [m.index.get_loc(i) for i in sub.index]; Ds = D[np.ix_(ii, ii)]
    Xd, _ = design_matrix(sub, ["group"])
    r2, F, p = permanova(Ds, Xd, nperm=999)
    row = dict(test="group within %d" % year, metric="bray", est=r2, pct=np.nan, p=p,
               n2023=int((sub.year==2023).sum()), n2025=int((sub.year==2025).sum()))
    rows.append(row); print("%s n=%d R2=%.4f p=%.4f" % (label, len(sub), r2, p)); return row
era_group_r2(2023, "2023 only")
era_group_r2(2025, "2025 only")

# per-cancer vs Health within 2023 and within 2025
per = []
m["year"] = pd.to_numeric(m["year"], errors="coerce").astype("Int64")
for g in CANCERS + ["Benign"]:
    for yr in [2023, 2025]:
        sub = m[m.group.isin(["Health", g]) & (m.year == yr)]
        if len(sub) == 0: continue
        vc = sub.group.value_counts(); vc = vc[vc > 0]
        if len(vc) < 2 or vc.min() < 8: continue
        ii = [m.index.get_loc(i) for i in sub.index]; Ds = D[np.ix_(ii, ii)]
        Xd, _ = design_matrix(sub, ["group"])
        r2, F, p = permanova(Ds, Xd, nperm=499)
        per.append(dict(group=g, year=yr, R2=r2, F=F, p=p, n=len(sub)))
per = pd.DataFrame(per, columns=["group","year","R2","F","p","n"])
per.to_csv(os.path.join(RES, "permanova_vs_health_by_era.csv"), index=False, encoding="utf-8")
print(per.pivot(index="group", columns="year", values="R2").round(4).to_string() if len(per) else "no per-cancer era rows")

# ---------- (3) variance partition with era ----------
HOSTV = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
dm = m.dropna(subset=HOSTV+["year","group"]).copy()
ii = [m.index.get_loc(i) for i in dm.index]; Ds = D[np.ix_(ii, ii)]
part = []
def r2_of(terms):
    Xd, _ = design_matrix(dm, terms)
    n = len(dm); J = np.eye(n) - np.ones((n,n))/n; G = -0.5*J@(Ds**2)@J
    H = Xd @ np.linalg.pinv(Xd.T @ Xd) @ Xd.T
    return np.trace(H @ G)/np.trace(G)
HOST = ["age","sex","bmi","NLR","hb","glu","tg","hdl","ldl","alt","cr"]
base = r2_of(["group"] + HOST + ["year"])
for nm, full, red in [
    ("group", ["group"]+HOST+["year"], HOST+["year"]),
    ("host", ["group"]+HOST+["year"], ["group","year"]),
    ("era",  ["group"]+HOST+["year"], ["group"]+HOST),
]:
    v = r2_of(full) - r2_of(red)
    part.append(dict(term=nm, unique_R2=v, total_R2=base))
    print("unique R2 %s = %.4f" % (nm, v))
part.append(dict(term="total", unique_R2=base, total_R2=base))
pd.DataFrame(part).to_csv(os.path.join(RES, "variance_partition.csv"), index=False, encoding="utf-8")
vp = {r["term"] + ("_unique" if r["term"] != "total" else ""): float(r["unique_R2"]) for r in part}
vp["group_unique"] = vp.get("group_unique", vp.get("group_unique")); vp["host_unique"] = vp.get("host_unique")
vp["era_unique"] = vp.get("era_unique"); vp["full"] = float(base); vp["n"] = int(len(dm))
if vp["group_unique"] is None: vp["group_unique"] = vp.get("group")
json.dump(vp, open(os.path.join(RES, "variance_partition.json"), "w"), indent=1)
print(vp)

pd.DataFrame(rows).to_csv(os.path.join(RES, "era_sensitivity.csv"), index=False, encoding="utf-8")
print("done")
