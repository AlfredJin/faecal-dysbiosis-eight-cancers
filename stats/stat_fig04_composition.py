# -*- coding: utf-8 -*-
"""Figure 4 | Phylum, genus and species composition summaries.

Output: results/composition_phylum.csv, composition_genus.csv, composition_species.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import os, sys, numpy as np, pandas as pd
m = load_meta()
def summarize(fn, topn, label):
    d = pd.read_csv(os.path.join(DATA, fn), index_col=0)[m.index]
    gm = d.groupby(m.group.values, axis=1).mean()
    gm = gm[GROUP_ORDER]
    mean_all = gm.mean(axis=1).sort_values(ascending=False)
    top = mean_all.head(topn).index.tolist()
    out = gm.loc[top].copy()
    out.loc["Other"] = gm.drop(index=top).sum(axis=0)
    out.to_csv(os.path.join(RES, "composition_%s.csv" % label), encoding="utf-8")
    print(label, out.round(3).to_string())
    return out
ph = summarize("phylum_rel.csv", 8, "phylum")
ge = summarize("genus_rel.csv", 15, "genus")
sp = summarize("species_rel.csv", 20, "species")
# targeted taxa panel (genus level)
ge_all = pd.read_csv(os.path.join(DATA,"genus_all.csv"), index_col=0)[m.index]
panel = ["Bacteroides","Prevotella","Faecalibacterium","Bifidobacterium","Escherichia","Klebsiella",
         "Streptococcus","Lactobacillus","Akkermansia","Fusobacterium","Enterococcus","Blautia",
         "Roseburia","Eubacterium","Clostridium","Ruminococcus","Dorea","Collinsella"]
found = [p for p in panel if p in ge_all.index]
print("panel found", len(found), "missing", [p for p in panel if p not in ge_all.index])
gp = ge_all.loc[found].groupby(m.group.values, axis=1).mean()[GROUP_ORDER]
gp.to_csv(os.path.join(RES,"composition_panel.csv"), encoding="utf-8")
print(gp.round(4).to_string())
