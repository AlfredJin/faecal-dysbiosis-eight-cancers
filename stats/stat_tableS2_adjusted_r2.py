# -*- coding: utf-8 -*-
"""Table S2 (adjusted R2) | Ezekiel-adjusted R2 for the distance-based variance partition.

Output: results/variance_adjusted_r2.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

part = pd.read_csv(os.path.join(RES, "variance_partition.csv"))
n = 2430
npred = {"group": 9, "host": 11, "era": 1, "total": 21}
name = {"group": "Cancer group", "host": "Host phenotype", "era": "Collection era", "total": "Joint model"}
rows = []
for _, r in part.iterrows():
    t = r["term"]; p = npred[t]; r2 = float(r["unique_R2"])
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    rows.append(dict(block=name[t], r2=round(r2, 4), p=p, adj_r2=round(adj, 4)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "variance_adjusted_r2.csv"), index=False, encoding="utf-8")
print(out.to_string())
