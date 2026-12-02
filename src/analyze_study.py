"""
Analysis of the degradation study (PRESPEC.md, frozen v8), from the raw per-image
outputs of run_study.py. Refuses to run unless the PRESPEC hash matches and the
gate passed.

    python src/analyze_study.py --pod-repo <pod> --qf-results <quiet-failure/results>

Implementation choices (where the PRESPEC leaves a detail to code; fixed before
any result was read):
- Parents come from the POD index (sources.csv), as in the pilot. T is defined
  for a photograph only if it has annotated crack length.
- Photograph-level measures: counts and areas pooled over the photograph's images
  per seed, then the mean over the five seeds (PRESPEC 4). T: tau 0.5 primary,
  0.25 secondary. A = predicted px / image px. K = false calls per megapixel of
  crack-free area. D = mean over the 10 seed pairs of 1 - |and| / |or| pooled over
  the photograph (empty union = 0). ATC-cc = FN_hat / (FN_hat + TP_hat) per seed,
  NaN if both are 0, mean over defined seeds.
- Trend (6.2): Spearman with average ranks for ties; zero variance = 0. Exact
  within-photograph permutation of dose labels, 20,000 draws; p = (1 + #null at
  least as extreme) / (1 + 20,000). "Flat or down" is tested one-sided for an
  increase and "flat or up" one-sided for a decrease: the prediction holds if
  that test does not succeed after Holm. Two-sided cells use |statistic|.
- H3 (6.3): within-source AUROC with ties counted as one half; one-sided
  percentile-bootstrap p (share of resamples on the wrong side of 0.5);
  claimed for a family if p < 0.05.
- Equivalence (6.4): TOST at alpha 0.05 via the 90% stratified-bootstrap
  interval of the mean paired change; relative margins are relative to the
  source's mean photograph-level value at dose 0.
- Triangulation (7): a source's predicted increase in T is read from its own
  dose-response (source median statistic against source mean T, linear
  interpolation) at a statistic distance from dose 0 equal to the source's
  difference from the training pool (median over the 1,145 validation images),
  only when that difference lies in the family's degrading direction and within
  the ladder span on that source; otherwise "out of range" and no prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimators as E  # noqa: E402
from run_study import SEEDS, FAMILIES  # noqa: E402

SOURCES = ["CFD", "Ceramic", "Crack500", "DeepCrack", "GAPS384", "Masonry", "Volker"]
K_TESTABLE = ["Ceramic", "Crack500", "GAPS384", "Masonry"]
TAUS = [0.5, 0.25]
N_PERM, N_BOOT, RNG_SEED = 20000, 2000, 20261202
# predicted direction per (family, measure): +1 up, -1 down, "ns+" flat or down
# (test for increase must fail), "ns-" flat or up, 0 two-sided
PRED = {
    "B": {"A": -1, "K": "ns+", "T": 1},
    "C": {"A": -1, "K": "ns+", "T": 1},
    "R": {"A": -1, "K": "ns+", "T": 1},
    "X": {"A": 1, "K": 1, "T": "ns-"},
    "I": {"A": 0, "K": 0, "T": 1},
}
MARGIN = {"T": ("abs", 0.02), "A": ("rel", 0.05), "K": ("rel", 0.10)}
TRI = {"B": ("blur_crete", 1, SOURCES), "C": ("bandpass_contrast", -1, ["Ceramic", "Crack500", "DeepCrack", "Masonry"]),
       "I": ("lowfreq_ratio", 1, SOURCES)}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_cond(path):
    z = np.load(path, allow_pickle=True)
    pi = pd.DataFrame(z["per_img"].tolist(), columns=["seed", "image_id", "fc", "free_px", "pred_px",
                                                    "img_px", "fn_hat", "tp_hat"])
    ins = pd.DataFrame(z["inst"].tolist(), columns=["seed", "instance_id", "covered_px"])
    pr = pd.DataFrame(z["pairs"].tolist())
    pr = pr.rename(columns={0: "image_id"})
    st = pd.DataFrame(json.loads(str(z["stats"])))
    return pi, ins, pr, st


def photo_measures(pi, ins, pr, parent_of, inst_info):
    pi = pi.assign(parent=pi.image_id.map(parent_of))
    g = pi.groupby(["parent", "seed"])[["fc", "free_px", "pred_px", "img_px", "fn_hat", "tp_hat"]].sum()
    g["A"] = g.pred_px / g.img_px
    g["K"] = g.fc / (g.free_px / 1e6)
    d = g.fn_hat + g.tp_hat
    g["ATC_cc"] = np.where(d > 0, g.fn_hat / d.where(d > 0, 1), np.nan)
    out = g.groupby("parent")[["A", "K", "ATC_cc"]].mean()
    ins = ins.merge(inst_info, on="instance_id")
    for tau in TAUS:
        miss = ins.length_px * (ins.covered_px < tau * ins.area_px)
        t = ins.assign(miss=miss).groupby(["parent", "seed"])[["miss", "length_px"]].sum()
        t["T"] = t.miss / t.length_px
        out[f"T{tau}"] = t.groupby("parent")["T"].mean()
    pr = pr.assign(parent=pr.image_id.map(parent_of))
    cols = [c for c in pr.columns if c not in ("image_id", "parent")]
    s = pr.groupby("parent")[cols].sum()
    vals = []
    for k in range(0, len(cols), 2):
        inter, uni = s[cols[k]], s[cols[k + 1]]
        vals.append(np.where(uni > 0, 1 - inter / uni.where(uni > 0, 1), 0.0))
    out["D"] = np.mean(vals, axis=0)
    return out


def trend_rho(M):
    """M: photographs x 6 doses. Spearman per photograph (zero variance -> 0)."""
    R = np.apply_along_axis(rankdata, 1, M)
    Rc = R - R.mean(1, keepdims=True)
    dose = np.arange(M.shape[1], dtype=float)
    dc = dose - dose.mean()
    den = np.sqrt((Rc ** 2).sum(1)) * np.sqrt((dc ** 2).sum())
    rho = np.where(den > 0, (Rc * dc).sum(1) / np.where(den > 0, den, 1), 0.0)
    return rho, Rc, den


def perm_null(Rc, den, rng, n=N_PERM, chunk=2000):
    dose = np.arange(Rc.shape[1], dtype=float)
    dc = dose - dose.mean()
    out = []
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        perm = np.argsort(rng.random((m, Rc.shape[0], Rc.shape[1])), axis=2)
        dp = dc[perm]
        r = np.where(den > 0, (dp * Rc[None]).sum(2) / np.where(den > 0, den, 1)[None], 0.0)
        out.append(r.mean(1))
    return np.concatenate(out)


def boot_mean(vals_by_src, rng, n=N_BOOT):
    """Stratified bootstrap of the photograph-weighted mean."""
    arrs = [np.asarray(v, float) for v in vals_by_src if len(v)]
    tot = sum(len(a) for a in arrs)
    bs = np.zeros(n)
    for a in arrs:
        idx = rng.integers(0, len(a), (n, len(a)))
        bs += a[idx].sum(1)
    return bs / tot


def p_dir(obs, null, pred):
    if pred in (1, "ns+"):
        return (1 + (null >= obs).sum()) / (1 + len(null))
    if pred in (-1, "ns-"):
        return (1 + (null <= obs).sum()) / (1 + len(null))
    return (1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-repo", required=True, type=Path)
    ap.add_argument("--qf-results", required=True, type=Path)
    ap.add_argument("--study", default=Path("results/study"), type=Path)
    a = ap.parse_args(argv)
    root = HERE.parent
    recorded = (root / "PRESPEC.sha256").read_text().split()[0]
    if sha256_file(root / "PRESPEC.md") != recorded:
        raise SystemExit("PRESPEC.md does not match its recorded hash")
    if json.loads((a.study / "gate" / "gate_summary.json").read_text())["verdict"] != "PASS":
        raise SystemExit("gate did not pass")
    out = a.study / "analysis"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    idx = pd.read_csv(a.pod_repo / "index" / "sources.csv")
    split = json.loads((a.pod_repo / "splits" / "all_sources.json").read_text(encoding="utf-8"))
    test_ids = {it["image_id"] for it in split["test"]}
    parent_of = {r.image_id: r.parent for r in idx.itertuples() if r.image_id in test_ids}
    src_of_parent = {r.parent: r.source for r in idx.itertuples() if r.image_id in test_ids}
    tg = pd.read_csv(Path("../pod-work/results_final/r3/targets.csv"))
    tg = tg[(tg.condition == "in_source") & (tg.seed == SEEDS[0])]
    inst_info = tg[["instance_id", "length_px", "area_px"]].assign(
        parent=tg.image_id.map(parent_of))

    # photograph-level measures for every condition
    conds = ["D0"] + [f"{f}{k}" for f in FAMILIES for k in range(1, 6)]
    PM, ST = {}, {}
    for c in conds:
        pi, ins, pr, st = load_cond(a.study / "conds" / f"{c}.npz")
        PM[c] = photo_measures(pi, ins, pr, parent_of, inst_info)
        st["source"] = st.image_id.map(lambda i: src_of_parent[parent_of[i]])
        ST[c] = st
    long = pd.concat({c: m for c, m in PM.items()}, names=["cond", "parent"]).reset_index()
    long["source"] = long.parent.map(src_of_parent)
    long.to_csv(out / "photo_measures.csv", index=False)
    summary = {"prespec_sha256": recorded, "implementation_choices": __doc__.split("Implementation choices")[1].strip()}

    def matrix(fam, meas, srcs=None):
        ps = PM["D0"].index
        if fam == "N1":
            ps = PM["N11"].index
        cols = [PM["D0"].loc[ps, meas]] + [PM[f"{fam}{k}"].loc[ps, meas] for k in range(1, 6)]
        Mx = pd.concat(cols, axis=1)
        Mx.columns = range(6)
        Mx = Mx.dropna()
        src = Mx.index.map(src_of_parent)
        if srcs is not None:
            Mx = Mx[np.isin(src, srcs)]
            src = Mx.index.map(src_of_parent)
        return Mx, np.asarray(src)

    # ---------------- 6.2 trend tests ----------------
    rows = []
    for fam, preds in PRED.items():
        for meas, pred in preds.items():
            for tau in TAUS:
                if meas != "T" and tau != 0.5:
                    continue
                mname = f"T{tau}" if meas == "T" else meas
                variants = [("all", None), ("no_Crack500", [s for s in SOURCES if s != "Crack500"])]
                if meas == "K":
                    variants.append(("K_testable", K_TESTABLE))
                for vname, srcs in variants:
                    Mx, src = matrix(fam, mname, srcs)
                    rho, Rc, den = trend_rho(Mx.values)
                    obs = rho.mean()
                    null = perm_null(Rc, den, rng)
                    bs = boot_mean([rho[src == s] for s in SOURCES], rng)
                    r = {"family": fam, "measure": meas, "tau": tau if meas == "T" else None,
                         "variant": vname, "pred": str(pred), "n_photos": len(rho), "stat": obs,
                         "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                         "p": p_dir(obs, null, pred),
                         "n_zero_var": int((den == 0).sum())}
                    for s in SOURCES:
                        r[f"rho_{s}"] = rho[src == s].mean() if (src == s).any() else np.nan
                        r[f"zv_{s}"] = int(((den == 0) & (src == s)).sum())
                    rows.append(r)
    tr = pd.DataFrame(rows)
    conf = (tr.variant == "all") & ((tr.measure != "T") | (tr.tau == 0.5))
    tr.loc[conf, "p_holm"] = holm(tr.loc[conf, "p"].values)

    def verdict(r):
        if pd.isna(r.p_holm):
            return ""
        sig = r.p_holm < 0.05
        if r.pred in ("ns+", "ns-"):
            return "prediction holds (no significant change in the excluded direction)" if not sig else "PREDICTION FAILS"
        if r.pred == "0":
            return "significant change (two-sided)" if sig else "no significant change (two-sided)"
        return "prediction supported" if sig else "not supported"
    tr["verdict"] = tr.apply(verdict, axis=1)
    tr.to_csv(out / "trend_tests.csv", index=False)
    summary["trend_confirmatory"] = tr[conf][["family", "measure", "pred", "stat", "ci_lo", "ci_hi", "p", "p_holm", "verdict", "n_zero_var"]].round(4).to_dict("records")

    # secondary: D and ATC-cc trends, descriptive; per-dose means
    sec = []
    for fam in list(PRED) + ["N1", "N2"]:
        for meas in ["D", "ATC_cc"] + (["A", "K", "T0.5", "T0.25"] if fam in ("N1", "N2") else []):
            Mx, src = matrix(fam, meas)
            rho, Rc, den = trend_rho(Mx.values)
            sec.append({"family": fam, "measure": meas, "n": len(rho), "trend_stat": rho.mean(),
                        **{f"mean_d{k}": Mx[k].mean() for k in range(6)}})
    pd.DataFrame(sec).to_csv(out / "trend_secondary_descriptive.csv", index=False)
    perdose = []
    for fam in FAMILIES:
        for meas in ["A", "K", "T0.5", "T0.25", "D", "ATC_cc"]:
            Mx, src = matrix(fam, meas)
            for k in range(1, 6):
                ch = (Mx[k] - Mx[0]).values
                bs = boot_mean([ch[src == s] for s in SOURCES], rng)
                perdose.append({"family": fam, "measure": meas, "dose_index": k, "dose": FAMILIES[fam][k - 1],
                                "mean_change": ch.mean(), "ci_lo": np.percentile(bs, 2.5),
                                "ci_hi": np.percentile(bs, 97.5),
                                **{f"chg_{s}": ch[src == s].mean() if (src == s).any() else np.nan for s in SOURCES}})
    pd.DataFrame(perdose).to_csv(out / "per_dose_changes.csv", index=False)

    # N2 q50 and q30: exploratory, uncorrected sign-flip tests
    expl = []
    for k, q in [(4, 50), (5, 30)]:
        for meas, pred in [("A", -1), ("K", 0), ("T0.5", 1)]:
            Mx, src = matrix("N2", meas)
            ch = (Mx[k] - Mx[0]).values
            flips = rng.choice([-1, 1], (N_PERM, len(ch)))
            null = (flips * ch).mean(1)
            expl.append({"q": q, "measure": meas, "pred": pred, "mean_change": ch.mean(),
                         "p_uncorrected": p_dir(ch.mean(), null, pred)})
    pd.DataFrame(expl).to_csv(out / "n2_low_quality_exploratory.csv", index=False)

    # ---------------- 6.3 H3 ----------------
    h3 = {}
    for fam, want in [("B", -1), ("C", -1), ("X", 1)]:
        elig = []
        for k in range(1, 6):
            m = PM[f"{fam}{k}"].dropna(subset=["T0.5"])
            ok = []
            for s in SOURCES:
                t = m[m.index.map(src_of_parent) == s]["T0.5"]
                if (t > 0.5).sum() >= 3 and (t <= 0.5).sum() >= 3:
                    ok.append(s)
            elig.append((k, ok))
        good = [(k, ok) for k, ok in elig if len(ok) >= 5]
        rec = {"eligibility": {k: ok for k, ok in elig}}
        if len(good) < 2:
            rec["testable"] = False
            h3[fam] = rec
            continue
        (k1, s1), (k2, s2) = good[-2], good[-1]
        srcset = sorted(set(s1) & set(s2))
        rec.update({"testable": True, "doses": [k1, k2], "source_set": srcset})

        par_by_src = {s: [p for p in PM[f"{fam}{k1}"].dropna(subset=["T0.5"]).index
                          if src_of_parent[p] == s] for s in srcset}

        def auroc_stat(srcs, rs=None):
            draw = {s: (np.asarray(par_by_src[s])[rs.integers(0, len(par_by_src[s]), len(par_by_src[s]))]
                        if rs is not None else par_by_src[s]) for s in srcs}
            vals = []
            for k in (k1, k2):
                m = PM[f"{fam}{k}"]
                per, w = [], []
                for s in srcs:
                    g = m.loc[draw[s]]
                    y = g["T0.5"] > 0.5
                    if y.nunique() == 2:
                        per.append(roc_auc_score(y, g["K"]))
                        w.append(len(g))
                vals.append(np.average(per, weights=w) if per else np.nan)
            return float(np.mean(vals)), vals

        for vname, srcs in [("primary", srcset), ("K_testable", [s for s in srcset if s in K_TESTABLE])]:
            if not srcs:
                rec[vname] = {"n_sources": 0}
                continue
            obs, per_dose = auroc_stat(srcs)
            bs = np.array([auroc_stat(srcs, rng)[0] for _ in range(N_BOOT)])
            bs = bs[np.isfinite(bs)]
            p = float(((bs >= 0.5) if want < 0 else (bs <= 0.5)).mean())
            rec[vname] = {"n_sources": len(srcs), "sources": srcs, "auroc_mean": obs, "auroc_per_dose": per_dose,
                          "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "p_one_sided": p, "holds": bool(p < 0.05),
                          "descriptive_only": len(srcs) < 3}
        h3[fam] = rec
    if all(h3[f].get("testable") for f in "BCX"):
        b, c, x = (h3[f]["primary"]["holds"] for f in "BCX")
        h3["verdict"] = ("H3 claimed" if (b and c and x) else
                         f"partial support (failed: {', '.join(f for f, v in zip('BC', (b, c)) if not v)})" if x and (b or c) else
                         "H3 not supported")
    else:
        h3["verdict"] = "not testable for: " + ", ".join(f for f in "BCX" if not h3[f].get("testable"))
    summary["H3"] = h3

    # ---------------- 6.4 equivalence ----------------
    kres = pd.read_csv(a.qf_results / "design" / "k_resolution_by_source.csv").set_index("source")
    eq = []
    for fam, ks in [("N1", range(1, 6)), ("N2", [1])]:
        for k in ks:
            for s in SOURCES:
                if fam == "N1" and s == "GAPS384":
                    continue
                cells = {}
                for meas, mname in [("T", "T0.5"), ("A", "A"), ("K", "K"), ("T0.25", "T0.25")]:
                    Mx, src = matrix(fam, mname, [s])
                    ch = (Mx[k] - Mx[0]).values
                    kind, mv = MARGIN["T" if meas.startswith("T") else meas]
                    marg = mv if kind == "abs" else mv * Mx[0].mean()
                    idxs = rng.integers(0, len(ch), (N_BOOT, len(ch)))
                    bsm = ch[idxs].mean(1)
                    lo, hi = np.percentile(bsm, [5, 95])
                    untest = meas == "K" and kres.loc[s, "calls_in_10pct"] < 3
                    res = ("untestable" if untest else
                           "equivalent" if (lo > -marg and hi < marg) else
                           "non-null" if (lo > marg or hi < -marg) else "equivalence not established")
                    cells[meas] = res
                    eq.append({"family": fam, "dose": FAMILIES[fam][k - 1], "source": s, "measure": meas,
                               "n": len(ch), "mean_change": ch.mean(), "ci90_lo": lo, "ci90_hi": hi,
                               "margin": marg, "result": res})
                core = [cells[m] for m in ("T", "A", "K") if cells[m] != "untestable"]
                eq.append({"family": fam, "dose": FAMILIES[fam][k - 1], "source": s, "measure": "ALL(T,A,K)",
                           "result": "null observed" if all(c == "equivalent" for c in core) else "null not observed"})
    eqd = pd.DataFrame(eq)
    eqd.to_csv(out / "equivalence.csv", index=False)
    summary["H0"] = eqd[eqd.measure == "ALL(T,A,K)"].groupby(["family", "dose"]).result.apply(
        lambda r: f"{(r == 'null observed').sum()}/{len(r)} sources").to_dict()
    summary["H0"] = {f"{k[0]} {k[1]}": v for k, v in summary["H0"].items()}
    n1 = pd.concat([ST[f"N1{k}"].assign(angle=FAMILIES["N1"][k - 1]) for k in range(1, 6)])
    if "mean_abs_dL" in n1.columns:
        n1[n1.mean_abs_dL > 0.5].to_csv(out / "n1_images_dL_over_0.5.csv", index=False)
        summary["N1_dL_over_0.5"] = int((n1.mean_abs_dL > 0.5).sum())
        summary["N1_images_evaluated"] = int(n1.mean_abs_dL.notna().sum())

    # ---------------- 7 triangulation ----------------
    pod_data = Path(json.loads((Path("../pod-work/runs/all_sources__unet-resnet34__seed20261126/manifest.json")).read_text())["args"]["data_root"])
    pool = {"blur_crete": [], "bandpass_contrast": [], "lowfreq_ratio": []}
    for it in split["val"]:
        im = np.asarray(Image.open(pod_data / it["img"]).convert("RGB"))
        for k in pool:
            pool[k].append(getattr(E, k)(im))
    pool_med = {k: float(np.median(v)) for k, v in pool.items()}
    delta = pd.read_csv(a.qf_results / "delta_source.csv").set_index("source")
    tri = []
    for fam, (stat, sign, srcs) in TRI.items():
        for s in srcs:
            curve_s = [ST["D0"][ST["D0"].source == s][stat].median()] + \
                      [ST[f"{fam}{k}"][ST[f"{fam}{k}"].source == s][stat].median() for k in range(1, 6)]
            Mx, src = matrix(fam, "T0.5", [s])
            curve_t = [Mx[k].mean() for k in range(6)]
            x = sign * (np.array(curve_s) - curve_s[0])          # degrading distance from dose 0
            d = sign * (curve_s[0] - pool_med[stat])               # source minus pool, degrading direction
            if d < 0 or d > x[-1]:
                pred, status = np.nan, "out of range" + (" (opposite direction)" if d < 0 else " (beyond ladder)")
            else:
                pred, status = float(np.interp(d, x, curve_t) - curve_t[0]), "in range"
            tri.append({"family": fam, "source": s, "stat_source": curve_s[0], "stat_pool": pool_med[stat],
                        "distance": d, "ladder_span": x[-1], "predicted_dT": pred,
                        "observed_dT": float(delta.loc[s, "r3_tau0.5"]), "status": status})
    tri = pd.DataFrame(tri)
    tri.to_csv(out / "triangulation.csv", index=False)
    trs = {}
    for fam in TRI:
        t = tri[(tri.family == fam) & (tri.status == "in range")]
        r = {"n_in_range": len(t), "share_explained": float(t.predicted_dT.sum() / t.observed_dT.sum()) if len(t) else None}
        if fam != "C" and len(t) >= 3:
            r["spearman_descriptive"] = float(spearmanr(t.predicted_dT, t.observed_dT)[0])
        trs[fam] = r
    summary["H4"] = trs
    summary["pool_median_stats"] = pool_med
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "implementation_choices"}, indent=1, default=float))


if __name__ == "__main__":
    main()
