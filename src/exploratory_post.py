"""
POST-FREEZE EXPLORATORY (2026-12-02, partner review of the results). Not pre-specified.
P1: within-source Spearman of K against T (tau 0.5) at dose 0, in-source models, all
    photographs; photograph-weighted combination, within-source permutation null
    (20,000), stratified bootstrap interval. Also at the H3 doses for comparison.
P2: N1 per-angle mean change in T, A and K per source.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

rng = np.random.default_rng(20261203)
pm = pd.read_csv("results/study/analysis/photo_measures.csv")
out = {}


def comb(d):
    per, w, groups = [], [], []
    for s, g in d.groupby("source"):
        g = g.dropna(subset=["K", "T0.5"])
        if len(g) >= 3 and g.K.nunique() > 1 and g["T0.5"].nunique() > 1:
            per.append(spearmanr(g.K, g["T0.5"])[0]); w.append(len(g)); groups.append(g)
    return float(np.average(per, weights=w)), dict(zip([g.source.iloc[0] for g in groups], np.round(per, 3))), groups


for cond in ["D0", "B2", "B3", "C3", "C4", "X3", "X4"]:
    d = pm[pm.cond == cond]
    obs, per, groups = comb(d)
    null = []
    for _ in range(20000 if cond == "D0" else 2000):
        r = [spearmanr(g.K.values, rng.permutation(g["T0.5"].values))[0] for g in groups]
        null.append(np.average(r, weights=[len(g) for g in groups]))
    null = np.array(null)
    bs = []
    for _ in range(2000):
        bb = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for g in groups])
        bs.append(comb(bb)[0])
    out[cond] = {"rho": round(obs, 3), "ci95": np.round(np.nanpercentile(bs, [2.5, 97.5]), 3).tolist(),
                 "p_two_sided": float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null))),
                 "per_source": per}
x = pd.read_csv("results/study/analysis/per_dose_changes.csv")
n1 = x[(x.family == "N1") & (x.measure.isin(["T0.5", "A", "K"]))]
out["N1_per_angle"] = {m: n1[n1.measure == m].set_index("dose")[[c for c in n1.columns if c.startswith("chg_")]].round(4).to_dict()
                       for m in ["T0.5", "A", "K"]}
json.dump(out, open("results/study/analysis/exploratory_post.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "N1_per_angle"}, indent=1, default=float))
print(pd.DataFrame(out["N1_per_angle"]["T0.5"]).round(3).to_string())
