# -*- coding: utf-8 -*-
"""Table 3 | Assembled Table 3.

Output: results/table3_manuscript.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import os, sys, numpy as np, pandas as pd

pw = pd.read_csv(os.path.join(RES, "similarity_permanova_pairs.csv"))
BC = pd.read_csv(os.path.join(RES, "similarity_centroid_bc.csv"), index_col=0)
J = pd.read_csv(os.path.join(RES, "similarity_jaccard.csv"), index_col=0)
T = pd.read_csv(os.path.join(RES, "similarity_transfer_auc.csv"), index_col=0)

rows = []
for _, r in pw.iterrows():
    a, b = r.group_a, r.group_b
    if a not in CANCERS or b not in CANCERS:
        continue
    rows.append(dict(pair="%s vs %s" % (a, b), n=int(r.n_a + r.n_b),
                     bc=round(float(BC.loc[a, b]), 3), R2=round(float(r.R2) * 100, 2),
                     q=float(r.q), jac=round(float(J.loc[a, b]), 2),
                     auc_ab=round(float(T.loc[a, b]), 3), auc_ba=round(float(T.loc[b, a]), 3)))
df = pd.DataFrame(rows).sort_values("R2", ascending=False)
df.to_csv(os.path.join(RES, "table3_manuscript.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("rows", len(df))
