"""
POST-FREEZE EXPLORATORY 2 (2026-12-02, partner's second review of the results).
Not pre-specified.
P3: within-source Spearman of K against T (tau 0.5) at every dose of every family.
P4: under X, per photograph, change from dose 0 in K and in T: within-source
    Spearman of dK against dT, and the share of photographs whose K falls.
    Two modes cancelling predicts a negative dK-dT association (commission
    photographs gain false calls and miss less); a uniform, failure-unrelated
    rise in K predicts none.
P5: N1 per-source per-angle mean change in T with 95% bootstrap intervals.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

rng = np.random.default_rng(20261204)
pm = pd.read_csv("results/study/analysis/photo_measures.csv")


def comb(d, x, y):
    per, w = [], []
    for s, g in d.groupby("source"):
        g = g.dropna(subset=[x, y])
        if len(g) >= 3 and g[x].nunique() > 1 and g[y].nunique() > 1:
            per.append(spearmanr(g[x], g[y])[0]); w.append(len(g))
    return float(np.average(per, weights=w)) if per else np.nan


def boot(d, x, y, n=1000):
    gs = [g for _, g in d.groupby("source")]
    bs = [comb(pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for g in gs]), x, y)
          for _ in range(n)]
    return np.round(np.nanpercentile(bs, [2.5, 97.5]), 3).tolist()


out = {"P3": {}, "P4": {}, "P5": {}}
for fam in ["B", "C", "R", "X", "I"]:
    for k in range(1, 6):
        d = pm[pm.cond == f"{fam}{k}"]
        out["P3"][f"{fam}{k}"] = {"rho": round(comb(d, "K", "T0.5"), 3), "ci95": boot(d, "K", "T0.5")}
d0 = pm[pm.cond == "D0"].set_index("parent")
for k in range(1, 6):
    d = pm[pm.cond == f"X{k}"].set_index("parent")
    ch = pd.DataFrame({"source": d.source, "dK": d.K - d0.K, "dT": d["T0.5"] - d0["T0.5"]}).dropna()
    out["P4"][f"X{k}"] = {"rho_dK_dT": round(comb(ch, "dK", "dT"), 3), "ci95": boot(ch, "dK", "dT"),
                          "share_K_falls": round(float((ch.dK < 0).mean()), 3),
                          "share_K_rises": round(float((ch.dK > 0).mean()), 3)}
for s in ["Masonry", "Ceramic"]:
    d0s = d0[d0.source == s]
    for k, ang in enumerate([30, 60, 90, 135, 180], 1):
        d = pm[pm.cond == f"N1{k}"].set_index("parent").loc[d0s.index]
        ch = (d["T0.5"] - d0s["T0.5"]).dropna().values
        bs = ch[rng.integers(0, len(ch), (2000, len(ch)))].mean(1)
        out["P5"][f"{s} {ang}"] = {"mean": round(float(ch.mean()), 3),
                                   "ci95": np.round(np.percentile(bs, [2.5, 97.5]), 3).tolist(), "n": len(ch)}
json.dump(out, open("results/study/analysis/exploratory_post2.json", "w"), indent=1)
for part in out:
    print(part)
    for k, v in out[part].items():
        print(" ", k, v)
