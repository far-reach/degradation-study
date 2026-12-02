"""
Degradation study runner (PRESPEC.md, frozen v8).

Runs the five in-source models (all_sources, seeds 20261126..30) on every test
image of the seven sources at dose 0 and at every dose of every family, and
writes per-image raw quantities only (no analysis happens here):

  per_image.csv.gz   cond, seed, image_id: false calls, crack-free px, predicted
                     px, image px, ATC-cc counts (FN_hat, TP_hat)
  instances.csv.gz   cond, seed, instance_id: covered px (for T at any tau)
  pairs.csv.gz       cond, image_id: intersection and union for the 10 seed pairs (D)
  stats.csv.gz       cond, image_id: the B, C, I statistics of the input image
                     (families B, C, I and dose 0 only), N1 mean |dL*|
  gate/              dose-0 masks against the stored POD masks (section 1.4)

Dose 0 returns the original array untouched (perturb.apply with dose None), and
preprocessing, batching, autocast and threshold copy the original test pass, so
the gate is an exact-reproduction check. `--gate-only` stops after dose 0; the
full run refuses to start unless the gate summary says PASS.

    python src/run_study.py --pod-repo <pod> --runs <pod-work/runs> \
        --qwork <quiet-work> --targets <pod-work/results_final/r3/targets.csv> [--gate-only]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimators as E  # noqa: E402
import perturb as P  # noqa: E402
from validate import LADDERS, N1_ANGLES, N2_Q, seed_of  # noqa: E402

SEEDS = [20261126, 20261127, 20261128, 20261129, 20261130]
FAMILIES = {**LADDERS, "N1": N1_ANGLES, "N2": N2_Q}
STAT_FAMILIES = {"B", "C", "I"}
COLOUR_LESS = {"GAPS384"}  # N1 applies to colour sources only (PRESPEC 2)
MIN_AREA, LINK = 10, 3


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def src_sha() -> str:
    h = hashlib.sha256()
    for p in sorted(HERE.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def resize_nearest(arr, size_wh):
    if (arr.shape[1], arr.shape[0]) == tuple(size_wh):
        return arr
    if arr.dtype == np.uint16:
        return np.asarray(Image.fromarray(arr.astype(np.int32), mode="I").resize(size_wh, Image.NEAREST)).astype(np.uint16)
    return np.asarray(Image.fromarray(arr).resize(size_wh, Image.NEAREST))


def conditions():
    out = [("D0", None, None)]
    for fam, lad in FAMILIES.items():
        for k, d in enumerate(lad, 1):
            out.append((f"{fam}{k}", fam, d))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-repo", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--qwork", required=True, type=Path)
    ap.add_argument("--targets", required=True, type=Path)
    ap.add_argument("--qf-src", required=True, type=Path, help="quiet-failure src (metrics.py)")
    ap.add_argument("--out", default=Path("results/study"), type=Path)
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args(argv)

    root = HERE.parent
    recorded = (root / "PRESPEC.sha256").read_text().split()[0]
    if sha256_file(root / "PRESPEC.md") != recorded:
        raise SystemExit("PRESPEC.md does not match its recorded hash")
    sys.path.insert(0, str(a.pod_repo / "src"))
    sys.path.insert(0, str(a.qf_src))
    import seg_train as st  # noqa: E402
    import metrics as M  # noqa: E402
    from width import instances_from_mask  # noqa: E402

    out = a.out
    (out / "conds").mkdir(parents=True, exist_ok=True)
    (out / "gate").mkdir(parents=True, exist_ok=True)
    if not a.gate_only:
        g = json.loads((out / "gate" / "gate_summary.json").read_text())
        if g["verdict"] != "PASS":
            raise SystemExit("gate did not pass; the study may not run")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runs = [a.runs / f"all_sources__unet-resnet34__seed{s}" for s in SEEDS]
    mans = [json.loads((r / "manifest.json").read_text(encoding="utf-8")) for r in runs]
    args0 = mans[0]["args"]
    size, bs = int(args0["size"]), int(args0["batch_size"])
    amp = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}.get(mans[0]["amp"])
    if amp is not None and dev.type != "cuda":
        raise SystemExit("recorded autocast needs CUDA for an exact reproduction")
    data_root = Path(args0["data_root"])
    split = json.loads((a.pod_repo / "splits" / mans[0]["split_file"]).read_text(encoding="utf-8"))
    items = split["test"]
    tex = json.loads((root / "results" / "texture_scale.json").read_text())["texture_sigma_px"]

    models, fits = [], []
    for s, r in zip(SEEDS, runs):
        m = st.build_model(args0["arch"], args0["encoder"], False).to(dev)
        m.load_state_dict(torch.load(r / "best.pt", map_location=dev))
        m.eval()
        models.append(m)
        vh = np.load(a.qwork / r.name / "val_hist.npz")
        fits.append(M.atc_cc_fit(vh["hist_crack"], vh["hist_bg"]))

    # ground truth, instances and the expected instance ids
    tg = pd.read_csv(a.targets)
    tg = tg[(tg.condition == "in_source") & (tg.seed == SEEDS[0])]
    expect = tg.groupby("image_id").instance_id.apply(set).to_dict()
    imgs, gts, labs = {}, {}, {}
    for it in items:
        iid = it["image_id"]
        imgs[iid] = np.asarray(Image.open(data_root / it["img"]).convert("RGB"))
        gt = st.load_mask(data_root / it["gt"])
        gts[iid] = gt
        lab, n = instances_from_mask(gt, min_area=MIN_AREA, link_radius=LINK)
        labs[iid] = (lab, n)
        got = {f"{iid}#{k}" for k in range(1, n + 1)}
        if got != expect.get(iid, set()):
            raise SystemExit(f"instance ids differ from the POD table for {iid}")
    print(f"loaded {len(items)} images, {sum(n for _, n in labs.values())} instances", flush=True)

    mean, std = st.IMAGENET_MEAN, st.IMAGENET_STD
    neg_q = M._Q < M.PRED_Q
    s_all = M._S_ALL
    cond_list = conditions()[:1] if a.gate_only else conditions()
    t_start = time.time()
    for cname, fam, dose in cond_list:
        done = out / "conds" / f"{cname}.npz"
        if done.exists():
            print(f"skip {cname}", flush=True)
            continue
        t0 = time.time()
        sel = [it for it in items if not (fam == "N1" and it["source"] in COLOUR_LESS)]
        pert = {it["image_id"]: P.apply(fam, imgs[it["image_id"]], dose,
                                        seed=seed_of(it["image_id"]), sigma_px=tex)
                for it in sel}
        per_img, inst, pairs, stats = [], [], [], []
        for i0 in range(0, len(sel), bs):
            chunk = sel[i0:i0 + bs]
            xs = []
            for it in chunk:
                im = Image.fromarray(pert[it["image_id"]])
                if im.size != (size, size):
                    im = im.resize((size, size), Image.BILINEAR)
                x = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
                xs.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
            x = torch.stack(xs).to(dev)
            masks = {}
            for si, (s, m) in enumerate(zip(SEEDS, models)):
                with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                    logits = m(x)
                p = torch.sigmoid(logits.float())
                pred = (p >= st.THRESHOLD).cpu().numpy()
                p = p.cpu().numpy()
                for k, it in enumerate(chunk):
                    iid = it["image_id"]
                    gt = gts[iid]
                    wh = (gt.shape[1], gt.shape[0])
                    pm = resize_nearest(pred[k, 0].astype(np.uint8) * 255, wh) > 127
                    q = resize_nearest(M.quantize(p[k, 0]), wh)
                    masks[(si, iid)] = pm
                    fc, free = M.false_calls(pm, gt)
                    tn, tp_ = fits[si]
                    neg = q < M.PRED_Q
                    sq = s_all[q]
                    per_img.append((s, iid, fc, free, int(pm.sum()), int(pm.size),
                                    int((neg & (sq < tn)).sum()), int((~neg & (sq >= tp_)).sum())))
                    lab, n = labs[iid]
                    cov = np.bincount(lab[pm], minlength=n + 1)
                    for j in range(1, n + 1):
                        inst.append((s, f"{iid}#{j}", int(cov[j])))
                    if fam is None:
                        Image.fromarray(pm.astype(np.uint8) * 255).save(out / "gate" / f"{s}__{iid}.png")
            for it in chunk:
                iid = it["image_id"]
                row = [iid]
                for x1, x2 in itertools.combinations(range(len(SEEDS)), 2):
                    A_, B_ = masks[(x1, iid)], masks[(x2, iid)]
                    row += [int((A_ & B_).sum()), int((A_ | B_).sum())]
                pairs.append(row)
        for it in sel:
            iid = it["image_id"]
            im = pert[iid]
            r = {"image_id": iid}
            if fam is None or fam in STAT_FAMILIES:
                r.update({"blur_crete": E.blur_crete(im), "bandpass_contrast": E.bandpass_contrast(im),
                          "lowfreq_ratio": E.lowfreq_ratio(im)})
            if fam == "N1":
                r.update(P.chroma_l_change(imgs[iid], dose))
            stats.append(r)
        np.savez_compressed(
            done,
            per_img=np.array(per_img, dtype=object), inst=np.array(inst, dtype=object),
            pairs=np.array(pairs, dtype=object), stats=json.dumps(stats))
        print(f"{cname} ({fam} {dose}): {len(sel)} images, {time.time() - t0:.0f} s", flush=True)

    if a.gate_only:
        rows = []
        for s, r in zip(SEEDS, runs):
            for it in items:
                iid = it["image_id"]
                stored = np.array(Image.open(r / "preds" / f"{iid}.png").convert("L")) > 127
                mine = np.array(Image.open(out / "gate" / f"{s}__{iid}.png").convert("L")) > 127
                c = M.gate_compare(stored, mine)
                rows.append({"seed": s, "image_id": iid, **c, "pass": int(M.gate_pass(c))})
        g = pd.DataFrame(rows)
        g.to_csv(out / "gate" / "gate_per_image.csv", index=False)
        summ = {"n": len(g), "n_exact": int((g.n_diff == 0).sum()),
                "n_mismatch": int((g.n_diff != 0).sum()), "n_fail_tolerance": int((g["pass"] == 0).sum()),
                "max_n_diff": int(g.n_diff.max()),
                "rule": "PRESPEC 1.4: dose 0 must reproduce the stored POD masks exactly"}
        summ["verdict"] = "PASS" if summ["n_mismatch"] == 0 else "FAIL"
        (out / "gate" / "gate_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print(json.dumps(summ, indent=1))
        for p_ in (out / "gate").glob("*__*.png"):
            p_.unlink()

    man = {"prespec_sha256": recorded, "src_sha256": src_sha(),
           "pod_src_sha256": hashlib.sha256(b"".join(
               p.read_bytes().replace(b"\r\n", b"\n") for p in sorted((a.pod_repo / "src").glob("*.py")))).hexdigest(),
           "checkpoints": {r.name: sha256_file(r / "best.pt") for r in runs},
           "texture_sigma_px": tex, "batch_size": bs, "size": size, "amp": str(amp),
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor(),
           "packages": st.package_versions(), "seconds": round(time.time() - t_start, 1),
           "gate_only": a.gate_only}
    (out / ("manifest_gate.json" if a.gate_only else "manifest_run.json")).write_text(
        json.dumps(man, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
