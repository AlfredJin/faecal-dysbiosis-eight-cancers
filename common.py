# -*- coding: utf-8 -*-
"""Shared helpers for the pan-cancer faecal 16S re-analysis code release.

Contents
--------
paths           DATA / RES / FIG directories (overridable by environment variables)
palette         group order, display labels and colours used by every figure
statistics      bh (Benjamini-Hochberg), clr, pcoa, permanova, design_matrix
plotting        set_style, save, panel, lbl

Environment variables
---------------------
PAN16S_DATA     directory holding meta.csv and the taxonomy tables (default ./data)
PAN16S_RESULTS  directory holding the derived tables written by stats/ (default ./results)
PAN16S_FIGURES  output directory for figures (default ./figures_out)
PAN16S_RAW      optional exports that are not redistributed (default ./data/raw)
"""
import os, json, numpy as np, pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("PAN16S_DATA", os.path.join(HERE, "data")))
RES = os.path.abspath(os.environ.get("PAN16S_RESULTS", os.path.join(HERE, "results")))
FIG = os.path.abspath(os.environ.get("PAN16S_FIGURES", os.path.join(HERE, "figures_out")))
RAW = os.path.abspath(os.environ.get("PAN16S_RAW", os.path.join(DATA, "raw")))
for _d in (RES, FIG):
    os.makedirs(_d, exist_ok=True)

_CFG_FILE = os.path.join(HERE, "config", "config.json")
if os.path.exists(_CFG_FILE):
    CFG = json.load(open(_CFG_FILE, encoding="utf-8"))
else:
    CFG = {
        "group_order": ["Health", "Benign", "Lung", "Gastric", "Gut", "Breast",
                        "Thyroid", "Esophagus", "Ovary", "Cervix"],
        "palette": {"Health": "#4E79A7", "Benign": "#BAB0AC", "Lung": "#E15759",
                    "Gastric": "#F28E2B", "Gut": "#9C755F", "Breast": "#B07AA1",
                    "Thyroid": "#59A14F", "Esophagus": "#76B7B2", "Ovary": "#EDC948",
                    "Cervix": "#FF9DA7"},
        "group_cn": {"Health": "Healthy control", "Benign": "Benign lesion", "Lung": "Lung cancer",
                     "Gastric": "Gastric cancer", "Gut": "Colorectal cancer", "Breast": "Breast cancer",
                     "Thyroid": "Thyroid cancer", "Esophagus": "Esophageal cancer",
                     "Ovary": "Ovarian cancer", "Cervix": "Cervical cancer"},
    }
GROUP_ORDER = CFG["group_order"]; GROUP_CN = CFG["group_cn"]; PALETTE = CFG["palette"]
CN = GROUP_CN
CANCERS = GROUP_ORDER[2:]

LABELS = {"Health": "Healthy", "Gut": "Colorectal"}

def lbl(g):
    return LABELS.get(g, g)

def load_meta():
    p = os.path.join(DATA, "meta.csv")
    if not os.path.exists(p):
        raise SystemExit(
            "meta.csv not found in %s.\n"
            "Set PAN16S_DATA to the directory that holds meta.csv, or see data/README.md "
            "for the columns this file must contain." % DATA)
    m = pd.read_csv(p, index_col=0)
    m["group"] = pd.Categorical(m["group"], GROUP_ORDER, ordered=True)
    return m

def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); out = np.full(p.shape, np.nan)
    q = p[ok]; n = len(q)
    if n == 0: return out
    order = np.argsort(q); ranked = q[order]*n/np.arange(1,n+1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(n); tmp[order] = np.clip(ranked,0,1); out[ok] = tmp
    return out

def clr(mat, pseudo=None):
    X = np.asarray(mat, float)
    if pseudo is None:
        nz = X[X>0]
        pseudo = 0.5*nz.min() if nz.size else 1e-6
    Y = X + pseudo
    return np.log(Y) - np.log(Y).mean(axis=0, keepdims=True)

def pcoa(D, k=4):
    n = D.shape[0]
    J = np.eye(n) - np.ones((n,n))/n
    G = -0.5 * J @ (D**2) @ J
    w, V = np.linalg.eigh(G)
    idx = np.argsort(w)[::-1][:k]
    w = w[idx]; V = V[:,idx]
    coords = V * np.sqrt(np.clip(w,0,None))
    return coords, np.clip(w,0,None)/np.sum(np.clip(w,0,None))

def permanova(D, design, nperm=999, seed=0):
    """design: n x p matrix including intercept. Returns R2, pseudo-F, p.
    Fast path: H = A A^T with A = X (X^T X)^-1/2, so trace(H_perm G) = sum(A[perm]*B[perm])."""
    n = D.shape[0]
    J = np.eye(n) - np.ones((n,n))/n
    G = -0.5 * J @ (D**2) @ J
    XtX = design.T @ design
    w, V = np.linalg.eigh(XtX)
    keep = w > 1e-9
    A = design @ (V[:,keep] / np.sqrt(w[keep]))
    k = A.shape[1]
    sst = np.trace(G)
    sse = sst - np.sum(A * (G @ A))
    df1 = np.linalg.matrix_rank(design) - 1
    df2 = n - np.linalg.matrix_rank(design)
    F = ((sst-sse)/df1)/(sse/df2) if df1>0 else np.nan
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm):
        perm = rng.permutation(n)
        Ap = A[perm]
        ssep = sst - np.sum((G @ Ap) * Ap)
        Fp = ((sst-ssep)/df1)/(ssep/df2) if df1>0 else np.nan
        if Fp >= F: cnt += 1
    return (sst-sse)/sst, F, (cnt+1)/(nperm+1)

def design_matrix(df, terms):
    parts = [np.ones((len(df),1))]; names = ["Intercept"]
    for t in terms:
        v = df[t]
        if v.dtype == object or str(v.dtype) == "category":
            d = pd.get_dummies(v.astype(str), prefix=t, drop_first=True)
        else:
            d = pd.DataFrame({t: v.values})
        parts.append(d.values.astype(float)); names += list(d.columns)
    return np.hstack(parts), names

def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family":"sans-serif",
        "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
        "font.size":7.5, "axes.titlesize":8.5, "axes.labelsize":7.5,
        "xtick.labelsize":7, "ytick.labelsize":7, "legend.fontsize":6.8,
        "axes.linewidth":0.6, "xtick.major.width":0.6, "ytick.major.width":0.6,
        "xtick.major.size":2.5, "ytick.major.size":2.5,
        "axes.spines.top":False, "axes.spines.right":False,
        "figure.dpi":150, "savefig.dpi":300, "savefig.bbox":"tight",
        "pdf.fonttype":42, "ps.fonttype":42, "axes.unicode_minus":False,
        "legend.frameon":False, "lines.linewidth":0.9,
    })

def save(fig, name):
    p_pdf = os.path.join(FIG, name+".pdf"); p_png = os.path.join(FIG, name+".png")
    fig.savefig(p_pdf); fig.savefig(p_png, dpi=300)
    print("saved", p_png)

def panel(ax, letter, x=-0.14, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", ha="left")
