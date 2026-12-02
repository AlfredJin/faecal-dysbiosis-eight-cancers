# -*- coding: utf-8 -*-
"""Figure 10 | Centroid distances, pairwise PERMANOVA, effect-size correlation and cross-tumour classifier transport.

Output: results/similarity_*.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

RS = 42
m = load_meta()
sp = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0)[m.index]
X = sp.values.T.astype(float)                      # samples x species
Xc = X / X.sum(1, keepdims=True)                   # close the 47-species panel
CLRdf = pd.DataFrame(clr(sp.values).T, index=m.index, columns=sp.index)   # samples x species (CLR)
CLR = CLRdf.values
groups = [g for g in GROUP_ORDER]                  # Health first
tumour = [g for g in groups if g != "Health"]

# ---------- (1) centroid distances ----------
cen = {g: Xc[(m.group == g).values].mean(0) for g in groups}
BC = pd.DataFrame(index=groups, columns=groups, dtype=float)
for a in groups:
    for b in groups:
        BC.loc[a, b] = 0.5 * np.abs(cen[a] - cen[b]).sum()
AIT = pd.DataFrame(index=groups, columns=groups, dtype=float)
clr_cen = {g: CLR[(m.group == g).values].mean(0) for g in groups}
for a in groups:
    for b in groups:
        AIT.loc[a, b] = np.linalg.norm(clr_cen[a] - clr_cen[b])
BC.to_csv(os.path.join(RES, "similarity_centroid_bc.csv"), encoding="utf-8-sig")
AIT.to_csv(os.path.join(RES, "similarity_centroid_aitchison.csv"), encoding="utf-8-sig")

Zbc = linkage(squareform(BC.values, checks=False), method="average")
order_bc = [groups[i] for i in leaves_list(Zbc)]
Zait = linkage(squareform(AIT.values, checks=False), method="average")
order_ait = [groups[i] for i in leaves_list(Zait)]

cc = [BC.loc[a, b] for i, a in enumerate(tumour) for b in tumour[i+1:]]
ch = [BC.loc[a, "Health"] for a in tumour]
u_cc_ch = mannwhitneyu(cc, ch, alternative="less")

# cancer-to-cancer distances expressed relative to the cancer-to-health distance
ratio = pd.Series({a: np.mean([BC.loc[a, b] for b in tumour if b != a]) / BC.loc[a, "Health"] for a in tumour})

# ---------- (2) pairwise PERMANOVA among the nine non-health groups ----------
rows = []
for i, a in enumerate(tumour):
    for b in tumour[i+1:]:
        sub = m[m.group.isin([a, b])]
        D = squareform(pdist(Xc[m.group.isin([a, b]).values], metric="braycurtis"))
        y = (sub.group == a).astype(float).values
        design = np.column_stack([np.ones(len(y)), y])
        r2, F, p = permanova(D, design, nperm=9999, seed=7)
        rows.append(dict(group_a=a, group_b=b, n_a=int((sub.group == a).sum()),
                         n_b=int((sub.group == b).sum()), R2=r2, F=F, p=p))
pw = pd.DataFrame(rows)
pw["q"] = bh(pw["p"].values)
pw = pw.sort_values("R2", ascending=False).reset_index(drop=True)
pw.to_csv(os.path.join(RES, "similarity_permanova_pairs.csv"), index=False, encoding="utf-8-sig")

# ---------- (3) signature similarity ----------
l2 = pd.read_csv(os.path.join(RES, "da_species_log2fc.csv"), index_col=0)[CANCERS]
q = pd.read_csv(os.path.join(RES, "da_species_q.csv"), index_col=0)[CANCERS]
corr = l2.corr(method="spearman")
corr.to_csv(os.path.join(RES, "similarity_signature_corr.csv"), encoding="utf-8-sig")
sig = {c: set(q.index[q[c] < 0.05]) for c in CANCERS}
jac = pd.DataFrame(index=CANCERS, columns=CANCERS, dtype=float)
for a in CANCERS:
    for b in CANCERS:
        jac.loc[a, b] = len(sig[a] & sig[b]) / max(1, len(sig[a] | sig[b]))
jac.to_csv(os.path.join(RES, "similarity_jaccard.csv"), encoding="utf-8-sig")
n_sig = {c: len(sig[c]) for c in CANCERS}

# ---------- (4) transferability of the species classifier ----------
feat = CLRdf
def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=1, random_state=RS)

def transfer(feat_df, meta_df, cancers):
    """Train on cancer i vs controls, then score every cancer j against the SAME held-out
    controls. Controls are split into five disjoint folds, so no control used for scoring
    was seen during training; the tumour samples of each test set are always unseen as well.
    The diagonal (cancer i's own held-out samples) and the off-diagonal (a different tumour
    type) are therefore estimated with identical test-set construction."""
    idx_h = meta_df.index[meta_df.group == "Health"]
    diag, off = {}, {}
    skf_h = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    for a in cancers:
        idx_a = meta_df.index[meta_df.group == a]
        yh = np.zeros(len(idx_h))
        h_folds = [idx_h[te] for _, te in skf_h.split(np.zeros(len(idx_h)), yh)]
        ya = np.ones(len(idx_a))
        a_folds = [idx_a[te] for _, te in StratifiedKFold(n_splits=5, shuffle=True,
                                                          random_state=RS).split(np.zeros(len(idx_a)), ya)]
        d_aucs = []; o_aucs = {(a, b): [] for b in cancers}
        for k in range(5):
            h_te = h_folds[k]; h_tr = idx_h.difference(h_te)
            a_te = a_folds[k]; a_tr = idx_a.difference(a_te)
            tr_idx = a_tr.union(h_tr)
            y = (meta_df.loc[tr_idx].group == a).astype(int).values
            clf = rf(); clf.fit(feat_df.loc[tr_idx].values, y)
            te_idx = a_te.union(h_te)
            yt = (meta_df.loc[te_idx].group == a).astype(int).values
            d_aucs.append(roc_auc_score(yt, clf.predict_proba(feat_df.loc[te_idx].values)[:, 1]))
            for b in cancers:
                idx_b = meta_df.index[meta_df.group == b]
                te_b = idx_b.union(h_te)
                yb = (meta_df.loc[te_b].group == b).astype(int).values
                o_aucs[(a, b)].append(roc_auc_score(yb, clf.predict_proba(feat_df.loc[te_b].values)[:, 1]))
        diag[a] = float(np.mean(d_aucs))
        for b in cancers:
            off[(a, b)] = float(np.mean(o_aucs[(a, b)]))
    return diag, off

diag, off = transfer(feat, m, CANCERS)
T = pd.DataFrame(index=CANCERS, columns=CANCERS, dtype=float)
for a in CANCERS:
    for b in CANCERS:
        T.loc[a, b] = diag[a] if a == b else off[(a, b)]
T.to_csv(os.path.join(RES, "similarity_transfer_auc.csv"), encoding="utf-8-sig")

# era-matched sensitivity: 2023 only, where every group has samples
m23 = m[m.year == 2023]
n23 = m23.group.value_counts()
cancers23 = [c for c in CANCERS if n23.get(c, 0) >= 40]
diag23, off23 = transfer(feat, m23, cancers23) if len(cancers23) >= 3 else ({}, {})
T23 = pd.DataFrame(index=cancers23, columns=cancers23, dtype=float)
for a in cancers23:
    for b in cancers23:
        T23.loc[a, b] = diag23[a] if a == b else off23[(a, b)]
T23.to_csv(os.path.join(RES, "similarity_transfer_auc_2023.csv"), encoding="utf-8-sig")
print("era-matched n:", n23.to_dict())

offdiag = [off[(a, b)] for a in CANCERS for b in CANCERS if a != b]
offdiag23 = [off23[(a, b)] for a in cancers23 for b in cancers23 if a != b] if off23 else []
summary = {
    "n_samples": int(len(m)),
    "mean_BC_tumour_tumour": float(np.mean(cc)),
    "mean_BC_tumour_health": float(np.mean(ch)),
    "mannwhitney_p_tumour_closer": float(u_cc_ch.pvalue),
    "min_BC_pair": {"pair": [pw.iloc[0].group_a, pw.iloc[0].group_b], "BC": float(BC.loc[pw.iloc[0].group_a, pw.iloc[0].group_b])} if len(pw) else None,
    "centroid_order_bc": order_bc,
    "permanova_pairs": len(pw),
    "permanova_pair_R2_median": float(pw["R2"].median()),
    "permanova_pair_R2_range": [float(pw["R2"].min()), float(pw["R2"].max())],
    "permanova_pairs_sig_q05": int((pw["q"] < 0.05).sum()),
    "signature_corr_median": float(corr.values[np.triu_indices(len(CANCERS), 1)].mean()),
    "signature_corr_min": float(np.min(corr.values[np.triu_indices(len(CANCERS), 1)])),
    "jaccard_mean": float(jac.values[np.triu_indices(len(CANCERS), 1)].mean()),
    "n_sig_species": n_sig,
    "transfer_auc_diag_mean": float(np.mean(list(diag.values()))),
    "transfer_auc_offdiag_mean": float(np.mean(offdiag)),
    "transfer_auc_offdiag_range": [float(np.min(offdiag)), float(np.max(offdiag))],
    "transfer_auc_diag": {k: float(v) for k, v in diag.items()},
    "transfer_auc_offdiag_mean_2023": float(np.mean(offdiag23)) if offdiag23 else None,
    "transfer_auc_diag_mean_2023": float(np.mean(list(diag23.values()))) if diag23 else None,
    "transfer_2023_cancers": cancers23,
    "ratio_cancer_to_health": {k: float(v) for k, v in ratio.items()},
}
json.dump(summary, open(os.path.join(RES, "similarity_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

print("centroid BC order:", order_bc)
print("BC tumour-tumour %.4f vs tumour-health %.4f  MWU p=%.3g" % (np.mean(cc), np.mean(ch), u_cc_ch.pvalue))
print("pairwise PERMANOVA n=%d  R2 median %.4f  range %.4f-%.4f  q<0.05: %d" %
      (len(pw), pw.R2.median(), pw.R2.min(), pw.R2.max(), (pw.q < 0.05).sum()))
print("signature Spearman mean %.3f  min %.3f" % (summary["signature_corr_median"], summary["signature_corr_min"]))
print("transfer AUC diag %.3f  off-diag %.3f (%.3f-%.3f)" %
      (summary["transfer_auc_diag_mean"], summary["transfer_auc_offdiag_mean"],
       *summary["transfer_auc_offdiag_range"]))
print(pw.head(6).to_string(index=False))
