"""
POST-FREEZE EXPLORATORY 3 (2026-12-02, partner's third review). Not pre-specified.
P6: per family and dose, change in the within-source K-T Spearman from dose 0,
    paired stratified bootstrap over photographs (same photographs both sides);
    reports the upper 95% bound (largest rise consistent with the data).
P7: under X, within-source partial Spearman of dK with dT controlling for dA
    (rank residuals), per dose.
P8: N1 per-angle change in T with 95% intervals for every colour source; per-source
    N1 equivalence result at 135 and 180; colourfulness (mean channel spread of
    the undegraded test images) against the 180-degree effect.
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata, spearmanr

rng = np.random.default_rng(20261205)
pm = pd.read_csv("results/study/analysis/photo_measures.csv")
d0 = pm[pm.cond == "D0"].set_index("parent")


def comb_rho(frames):
    per, w = [], []
    for g in frames:
        g = g.dropna()
        if len(g) >= 3 and g.iloc[:, 0].nunique() > 1 and g.iloc[:, 1].nunique() > 1:
            per.append(spearmanr(g.iloc[:, 0], g.iloc[:, 1])[0]); w.append(len(g))
    return float(np.average(per, weights=w)) if per else np.nan


out = {"P6": {}, "P7": {}, "P8": {}}
srcs = sorted(d0.source.unique())
for fam in ["B", "C", "R", "X", "I"]:
    for k in range(1, 6):
        dk = pm[pm.cond == f"{fam}{k}"].set_index("parent")
        groups = {s: d0.index[d0.source == s] for s in srcs}

        def stat(draw):
            a = comb_rho([d0.loc[draw[s], ["K", "T0.5"]] for s in srcs])
            b = comb_rho([dk.loc[draw[s], ["K", "T0.5"]] for s in srcs])
            return b - a
        obs = stat(groups)
        bs = [stat({s: np.asarray(groups[s])[rng.integers(0, len(groups[s]), len(groups[s]))] for s in srcs})
              for _ in range(1000)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        out["P6"][f"{fam}{k}"] = {"change_from_dose0": round(obs, 3), "ci95": [round(lo, 3), round(hi, 3)]}


def partial(g):
    r = {c: rankdata(g[c]) for c in ["dK", "dT", "dA"]}
    def res(y):
        X = np.c_[np.ones(len(g)), r["dA"]]
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    a, b = res(r["dK"]), res(r["dT"])
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def comb_partial(ch):
    per, w = [], []
    for _, g in ch.groupby("source"):
        if len(g) >= 4:
            v = partial(g)
            if np.isfinite(v):
                per.append(v); w.append(len(g))
    return float(np.average(per, weights=w))


for k in range(1, 6):
    d = pm[pm.cond == f"X{k}"].set_index("parent")
    ch = pd.DataFrame({"source": d0.source, "dK": d.K - d0.K, "dT": d["T0.5"] - d0["T0.5"], "dA": d.A - d0.A}).dropna()
    obs = comb_partial(ch)
    gs = [g for _, g in ch.groupby("source")]
    bs = [comb_partial(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in gs])) for _ in range(1000)]
    raw = comb_rho([g[["dK", "dT"]] for g in gs])
    out["P7"][f"X{k}"] = {"raw_rho_dK_dT": round(raw, 3), "partial_given_dA": round(obs, 3),
                          "ci95": np.round(np.nanpercentile(bs, [2.5, 97.5]), 3).tolist()}

colour = [s for s in srcs if s != "GAPS384"]
for s in colour:
    d0s = d0[d0.source == s]
    for k, ang in enumerate([30, 60, 90, 135, 180], 1):
        d = pm[pm.cond == f"N1{k}"].set_index("parent").loc[d0s.index]
        ch = (d["T0.5"] - d0s["T0.5"]).dropna().values
        bs = ch[rng.integers(0, len(ch), (2000, len(ch)))].mean(1)
        out["P8"][f"{s} {ang}"] = {"mean": round(float(ch.mean()), 3),
                                   "ci95": np.round(np.percentile(bs, [2.5, 97.5]), 3).tolist()}
eq = pd.read_csv("results/study/analysis/equivalence.csv")
e = eq[(eq.family == "N1") & (eq.dose.isin([135, 180])) & (eq.measure.isin(["T", "A", "K"]))]
out["P8"]["equivalence_135_180"] = e.pivot_table(index=["dose", "source"], columns="measure", values="result", aggfunc="first").reset_index().to_dict("records")
pod = Path = __import__("pathlib").Path
split = json.loads((Path(__import__("os").environ["POD_REPO"]) / "splits" / "all_sources.json").read_text(encoding="utf-8"))
root = Path(json.loads(Path("../pod-work/runs/all_sources__unet-resnet34__seed20261126/manifest.json").read_text())["args"]["data_root"])
spread = {}
for it in split["test"]:
    if it["source"] in colour:
        a = np.asarray(Image.open(root / it["img"]).convert("RGB"), float)
        spread.setdefault(it["source"], []).append(float((a.max(2) - a.min(2)).mean()))
spread = {s: round(float(np.mean(v)), 1) for s, v in spread.items()}
eff = {s: out["P8"][f"{s} 180"]["mean"] for s in colour}
out["P8"]["colourfulness"] = spread
out["P8"]["spearman_colour_vs_effect180"] = round(float(spearmanr([spread[s] for s in colour], [eff[s] for s in colour])[0]), 3)
out["P8"]["spearman_without_Masonry"] = round(float(spearmanr([spread[s] for s in colour if s != "Masonry"], [eff[s] for s in colour if s != "Masonry"])[0]), 3)
json.dump(out, open("results/study/analysis/exploratory_post3.json", "w"), indent=1)
for part in out:
    print(part)
    for k, v in out[part].items():
        print(" ", k, v)
