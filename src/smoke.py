"""
Timing smoke run (PRESPEC open item 5). Runs ONE in-source model (one seed) on ONE
source's test images for every family at every dose, and records only wall-clock
times. No prediction is scored, summarised or written to disk, and no annotation
is loaded: outcome inspection is impossible by construction.

    python src/smoke.py --pod-repo <pod repo> --runs <pod-work/runs> --source CFD
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import perturb as P
from validate import LADDERS, N1_ANGLES, N2_Q, seed_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-repo", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--source", default="CFD")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default=Path("results/smoke_timing.json"), type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.pod_repo / "src"))
    import seg_train as st  # noqa: E402

    run = a.runs / f"all_sources__unet-resnet34__seed{a.seed}"
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    args = man["args"]
    data_root = Path(args["data_root"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.bfloat16 if (man["amp"] == "torch.bfloat16" and dev.type == "cuda") else None
    model = st.build_model(args["arch"], args["encoder"], False).to(dev)
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    model.eval()
    tex = json.loads(Path("results/texture_scale.json").read_text())["texture_sigma_px"]
    split = json.loads((a.pod_repo / "splits" / "all_sources.json").read_text(encoding="utf-8"))
    items = [it for it in split["test"] if it["source"] == a.source]
    imgs = [(it["image_id"], np.asarray(Image.open(data_root / it["img"]).convert("RGB"))) for it in items]
    mean = np.asarray(st.IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(st.IMAGENET_STD, dtype=np.float32)

    def infer(batch):
        x = np.stack([(b.astype(np.float32) / 255.0 - mean) / std for b in batch]).transpose(0, 3, 1, 2)
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
            y = model(torch.from_numpy(np.ascontiguousarray(x)).to(dev))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return y.shape  # nothing is kept

    doses = {**{f: lad for f, lad in LADDERS.items()}, "N1": N1_ANGLES, "N2": N2_Q}
    timing = {"source": a.source, "n_images": len(imgs), "device": str(dev), "per_family_dose_s": {}}
    t_all = time.time()
    for fam, lad in doses.items():
        for d in lad:
            t0 = time.time()
            pert = [P.apply(fam, im, d, seed=seed_of(iid), sigma_px=tex) for iid, im in imgs]
            t1 = time.time()
            for i in range(0, len(pert), int(args["batch_size"])):
                infer(pert[i:i + int(args["batch_size"])])
            t2 = time.time()
            timing["per_family_dose_s"][f"{fam}:{d}"] = {"perturb_s": round(t1 - t0, 2), "infer_s": round(t2 - t1, 2)}
    timing["total_s"] = round(time.time() - t_all, 1)
    timing["s_per_image_per_dose"] = round(timing["total_s"] / (len(imgs) * sum(len(v) for v in doses.values())), 4)
    a.out.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in timing.items() if k != "per_family_dose_s"}, indent=1))


if __name__ == "__main__":
    main()
