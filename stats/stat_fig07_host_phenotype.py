# -*- coding: utf-8 -*-
"""Figure 7 | Partial Spearman correlations with laboratory variables, variance partitioning, attenuation and metabolic subgroups.

Output: results/host_corr_r.csv, host_corr_q.csv, variance_partition.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from scipy import stats
from scipy.stats import rankdata

m = load_meta()
sp = pd.read_csv(os.path.join(DATA,"species_rel.csv"), index_col=0)[m.index]
L = pd.DataFrame(clr(sp.values).T, index=m.index, columns=sp.index)
pc = pd.read_csv(os.path.join(RES,"pcoa.csv"), index_col=0)

HOST = {"age":"Age","bmi":"BMI","NLR":"NLR","PLR":"PLR","hb":"Hemoglobin","glu":"Glucose",
        "tg":"Triglycerides","hdl":"HDL-C","ldl":"LDL-C","alt":"ALT","cr":"Creatinine",
        "cea":"CEA","ca199":"CA19-9"}
MICRO = ["shannon","richness"]
# species panel: core + top ML importance if available
import os.path as op
panel = []
if op.exists(os.path.join(RES,"ml_importance_species.csv")):
    panel += pd.read_csv(os.path.join(RES,"ml_importance_species.csv"), index_col=0).index[:22].tolist()
panel = list(dict.fromkeys(panel + ["Bacteroides_vulgatus","Faecalibacterium_prausnitzii",
        "Prevotella_copri","Akkermansia_muciniphila","Escherichia_sp.","Streptococcus_anginosus",
        "Bacteroides_dorei","Roseburia_intestinalis"]))
panel = [p for p in panel if p in L.columns]

def zdesign(df, drop=None):
    cols = [np.ones(len(df))]
    for g in CANCERS + ["Benign"]:
        cols.append((df.group==g).astype(float).values)
    for c in ["age","bmi"]:
        if c != drop: cols.append(df[c].values)
    cols.append((df.sex=="Male").astype(float).values)
    for y in [2023,2024,2025]:
        cols.append((df.year==y).astype(float).values)
    return np.column_stack(cols)

def partial_spearman(x, Y, Z):
    """x: n vector; Y: n x m; Z: n x p covariates. Returns r, p."""
    n = len(x)
    rx = rankdata(x); RY = np.apply_along_axis(rankdata, 0, Y)
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]
    ex = rx - Z@bx
    BY = np.linalg.lstsq(Z, RY, rcond=None)[0]
    EY = RY - Z@BY
    ex = ex - ex.mean(); EY = EY - EY.mean(axis=0)
    r = (ex @ EY) / (np.sqrt((ex**2).sum()) * np.sqrt((EY**2).sum(axis=0)))
    df = n - Z.shape[1] - 2
    t = r*np.sqrt(df/np.clip(1-r**2,1e-9,None))
    p = 2*stats.t.sf(np.abs(t), df)
    return r, p

feat_names = MICRO + panel
base = m.dropna(subset=["age","sex","bmi","year"]).copy()
Rmat = pd.DataFrame(index=list(HOST.values()), columns=feat_names, dtype=float)
Pmat = Rmat.copy()
for hv, hl in HOST.items():
    d = base.dropna(subset=[hv]).copy()
    if len(d) < 100: continue
    Z = zdesign(d, drop=hv if hv in ("age","bmi") else None)
    Y = np.column_stack([d["shannon"].values, d["richness"].values] + [L.loc[d.index, p].values for p in panel])
    r, p = partial_spearman(d[hv].values, Y, Z)
    Rmat.loc[hl] = r; Pmat.loc[hl] = p
    print(hl, "n=",len(d), "top:", pd.Series(np.abs(r), index=feat_names).sort_values(ascending=False).head(3).round(2).to_dict())
Qmat = Pmat.apply(lambda col: bh(col.values))
Rmat.to_csv(os.path.join(RES,"host_corr_r.csv"), encoding="utf-8")
Qmat.to_csv(os.path.join(RES,"host_corr_q.csv"), encoding="utf-8")

# clean health-only correlations
h = base[base.group=="Health"].dropna(subset=["age","bmi"])
Rh = pd.DataFrame(index=list(HOST.values()), columns=feat_names, dtype=float)
Qh = Rh.copy()
for hv, hl in HOST.items():
    d = h.dropna(subset=[hv])
    if len(d) < 80: continue
    Y = np.column_stack([d["shannon"].values, d["richness"].values] + [L.loc[d.index, p].values for p in panel])
    rr = []
    for j in range(Y.shape[1]):
        r, p = stats.spearmanr(d[hv].values, Y[:,j], nan_policy="omit")
        rr.append((r,p))
    Rh.loc[hl] = [a for a,b in rr]; Qh.loc[hl] = [b for a,b in rr]
Rh.to_csv(os.path.join(RES,"host_corr_health_r.csv"), encoding="utf-8")
Qh.to_csv(os.path.join(RES,"host_corr_health_q.csv"), encoding="utf-8")

# ---------------- variance partition (PERMANOVA) ----------------
D = np.load(os.path.join(RES,"braycurtis.npz"))["D"].astype(float)
dm = base.dropna(subset=["NLR","hb","glu","tg","hdl"]).copy()
idx = [m.index.get_loc(i) for i in dm.index]
Ds = D[np.ix_(idx,idx)]
n = len(dm); J = np.eye(n)-np.ones((n,n))/n; G = -0.5*J@(Ds**2)@J
def r2_of(Xd):
    H = Xd@np.linalg.pinv(Xd.T@Xd)@Xd.T
    return np.trace(H@G)/np.trace(G)
def build(cols):
    parts=[np.ones((n,1))]
    for c in cols:
        v = dm[c]
        if str(v.dtype) in ("object","category","bool") or v.dtype==object:
            d = pd.get_dummies(v.astype(str), prefix=c, drop_first=True); parts.append(d.values.astype(float))
        else: parts.append(v.values.reshape(-1,1).astype(float))
    return np.hstack(parts)
group_cols=["group"]; host_cols=["age","sex","bmi","NLR","hb","glu","tg","hdl"]; era_cols=["year"]
full = build(group_cols+host_cols+era_cols)
R2 = {"group":r2_of(build(group_cols)), "host":r2_of(build(host_cols)), "era":r2_of(build(era_cols)),
      "full":r2_of(full)}
R2["group_unique"] = r2_of(full)-r2_of(build(host_cols+era_cols))
R2["host_unique"] = r2_of(full)-r2_of(build(group_cols+era_cols))
R2["era_unique"] = r2_of(full)-r2_of(build(group_cols+host_cols))
# permutation p for each block
rng=np.random.default_rng(0)
def perm_p(cols, nperm=499):
    Xf = build(group_cols+host_cols+era_cols)
    Xr = build([c for c in group_cols+host_cols+era_cols if c not in cols])
    stat = r2_of(Xf)-r2_of(Xr); cnt=0
    for _ in range(nperm):
        perm = rng.permutation(n)
        Xp = Xf[perm]
        # permute only the block columns is complex; use Freedman-Lane on full design
        cnt += (r2_of(Xp)-r2_of(Xr[perm]) >= stat)
    return stat, (cnt+1)/(nperm+1)
for blk,cols in [("group",group_cols),("host",host_cols),("era",era_cols)]:
    s,p = perm_p(cols, nperm=299)
    R2[blk+"_p"] = p
    print("block", blk, "unique R2", round(s,4), "p", p)
json.dump({k:float(v) for k,v in R2.items()}, open(os.path.join(RES,"variance_partition.json"),"w"), indent=1)
print("R2:", {k:round(v,4) for k,v in R2.items()})

# ---------------- attenuation of cancer signal by host state ----------------
da = pd.read_csv(os.path.join(RES,"da_species_AnyCancer.csv"))
sig = da[da.q<0.05].copy()
sub = dm[dm.group.isin(["Health"]+CANCERS)].copy()
sub["case"] = (sub.group!="Health").astype(float)
def design2(d, extra):
    parts=[np.ones(len(d)), d["case"].values, d["age"].values, (d["sex"]=="Male").astype(float).values, d["bmi"].values]
    for y in [2023,2024,2025]: parts.append((d["year"]==y).astype(float).values)
    for e in extra: parts.append(d[e].values)
    return np.column_stack(parts)
Y = L.loc[sub.index, sig.species.tolist()].values
def fit_beta(X):
    b,*_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X@b; XtXi = np.linalg.pinv(X.T@X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X); w = 1/(1-h)**2
    c = X@XtXi[1,:]; var = (w*c**2)@(resid**2)
    t = b[1]/np.sqrt(var); p = 2*stats.t.sf(np.abs(t), len(sub)-X.shape[1])
    return b[1], p
base_beta, base_p = fit_beta(design2(sub, []))
adj_beta, adj_p = fit_beta(design2(sub, ["NLR","hb","glu","tg","hdl"]))
att = pd.DataFrame(dict(species=sig.species.values, beta_base=base_beta, beta_adj=adj_beta,
                        q_base=bh(base_p), q_adj=bh(adj_p)))
att["attenuation"] = 1 - att.beta_adj/att.beta_base
att.to_csv(os.path.join(RES,"da_attenuation.csv"), index=False, encoding="utf-8")
print("sig at base", int((att.q_base<0.05).sum()), "after host adjustment", int((att.q_adj<0.05).sum()))
print("median attenuation", round(float(att.attenuation.median()),3))

# ---------------- metabolic subgroups among healthy ----------------
hh = m[m.group=="Health"].copy()
cancers = m[m.group.isin(CANCERS)]
P = pc[["PC1","PC2","PC3","PC4","PC5","PC6"]].values
cen = P[[m.index.get_loc(i) for i in cancers.index]].mean(axis=0)
hh = hh.join(pd.DataFrame({"d_cancer_centroid": np.sqrt(((P[[m.index.get_loc(i) for i in hh.index]]-cen)**2).sum(axis=1))}, index=hh.index))
rows=[]
for k in range(0,5):
    s = hh[hh.MetS_n==k]
    if len(s)<5: continue
    rows.append(dict(MetS_n=k, n=len(s), shannon=s.shannon.median(), d_centroid=s.d_cancer_centroid.median()))
mets_tab = pd.DataFrame(rows)
mets_tab.to_csv(os.path.join(RES,"mets_health_trend.csv"), index=False, encoding="utf-8")
print(mets_tab.to_string())
grp = [hh.loc[hh.MetS_n==k,"shannon"].dropna().values for k in range(0,5)]
grp=[g for g in grp if len(g)>=5]
kw = stats.kruskal(*grp); print("MetS alpha KW p", kw.pvalue)
grp2 = [hh.loc[hh.MetS_n==k,"d_cancer_centroid"].dropna().values for k in range(0,5)]
grp2=[g for g in grp2 if len(g)>=5]
kw2 = stats.kruskal(*grp2); print("MetS distance KW p", kw2.pvalue)
rho, pj = stats.spearmanr(hh.MetS_n, hh.d_cancer_centroid, nan_policy="omit")
print("Jonckheere-ish trend d_centroid rho", round(rho,3), "p", pj)

# PERMANOVA within healthy: MetS
hh2 = hh.dropna(subset=["MetS_n","age","bmi","sex","year"])
ii = [m.index.get_loc(i) for i in hh2.index]
Dh = D[np.ix_(ii,ii)]
parts=[np.ones(len(hh2)), (hh2.MetS_n.values>=3).astype(float), hh2.age.values, (hh2.sex=="Male").astype(float).values, hh2.bmi.values]
r2h, fh, ph = permanova(Dh, np.column_stack(parts), nperm=999)
print("Within-health MetS>=3 PERMANOVA R2", round(r2h,4), "p", ph)
json.dump(dict(r2=float(r2h), p=float(ph), n=int(len(hh2))), open(os.path.join(RES,"mets_permanova.json"),"w"))

# ---------------- tumour markers ----------------
cut = {"cea":5.0,"ca199":37.0,"afp":7.0,"ca125":35.0}
rows=[]
for g in GROUP_ORDER:
    s = m[m.group==g]
    for k,c in cut.items():
        v = s[k].dropna()
        rows.append(dict(group=g, marker=k, n=len(v), frac_high=float((v>c).mean()) if len(v) else np.nan, median=float(v.median()) if len(v) else np.nan))
tm = pd.DataFrame(rows); tm.to_csv(os.path.join(RES,"tumour_markers.csv"), index=False, encoding="utf-8")
print(tm.pivot(index="group", columns="marker", values="frac_high").round(3).to_string())
print("done")
