"""One seed on each of 21 scrolls: VC3D's GrowPatch against sheetwalk, from the same point and for the same size.

The GrowPatch surfaces, their seeds, sizes and running times are the published ones of
https://github.com/Bullo27/first-letters-survey (65 patches, grown on a 14-core Xeon). For every scroll the
patch with the highest support among the published ones is taken, so the comparison leans towards GrowPatch.

Three measures. `on_prediction` is villa pull request 1906, which VC3D prints after growth: the share of grid points
whose nearest voxel is set in the surface prediction the patch was grown on. sheetwalk is built to stay there, so
this one favours it. `along_scan` looks at the scan itself, which neither tool does: the share of spots where the
papyrus runs along the surface, within 20 degrees. Our surfaces are smaller, so `along_scan_same_area` repeats this for the part of
the GrowPatch surface nearest to the seed, cut to the area of ours. `meets_itself` needs neither: the share of the surface that lies where
a distant part of the same surface already is, which cannot happen on a real sheet. The walker keeps this at zero by
rule, so here it only judges GrowPatch. The pictures show what the numbers mean: fibres where the surface
stays on a sheet, onion rings where it cuts through the layers.

usage: python benchmarks/survey_seeds.py SURVEY_CLONE OUT [--size 4000] [--only PHerc0826 ...] [--cache DIR]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from sheetwalk.bricks import Bricks, find_volume
from sheetwalk.field import Field
from sheetwalk.surface import along, crop, layers, load_tifxyz, regrid, save_tifxyz, twice
from sheetwalk.walk import Walker


def support(S, G, K):
    return float((S.sample(np.floor(G[K] + 0.5)) > 0).mean())


def meets_itself(G, K, step):
    G, K = regrid(G, K, step, 8) if step != 8 else (G, K)
    return round(float(len(np.unique(twice(G, K, 8)[2])) / K.sum()), 3)


def nearest(G, K, step, seed, area):
    """The part of a surface nearest to the seed, `area` square voxels large."""
    i, j = np.unravel_index(np.where(K, np.linalg.norm(G - seed, axis=-1), np.inf).argmin(), K.shape)
    y, x = np.indices(K.shape)
    r = np.where(K, np.hypot(y - i, x - j), np.inf)
    return K & (r <= np.sort(r[K])[min(int(area / step ** 2), K.sum()) - 1])


def middle(G, K, step, window=2400):
    n = window // step
    i, j = np.argwhere(K).mean(0).astype(int)
    a, b = np.clip(i - n // 2, 0, max(K.shape[0] - n, 0)), np.clip(j - n // 2, 0, max(K.shape[1] - n, 0))
    return G[a : a + n + 1, b : b + n + 1], K[a : a + n + 1, b : b + n + 1]


def show(scan, G, K, step):
    """The page at one pixel per two voxels."""
    st, M = layers(scan, G, K, step, half=0)
    v = st[0].astype(float)
    lo, hi = np.percentile(v[M], [1, 99])
    v = np.where(M, np.clip((v - lo) / (hi - lo), 0, 1) * 255, 235).astype(np.uint8)
    return cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("survey", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=4000)
    p.add_argument("--only", nargs="+")
    p.add_argument("--cache")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    patches = json.loads((a.survey / "results/results.json").read_text())["patches"]
    sup = json.loads((a.survey / "analysis/on_prediction_support/support_check.json").read_text())["patches"]
    best = {}
    for q in patches:
        name = Path(q["tifxyz"]).name                          # PHerc0826_v3_s9.tifxyz
        scroll, turn, s = name.split(".")[0].split("_")
        v = sup[f"{turn}/{scroll}/{s}"]["support_pct"]
        if scroll not in best or v > best[scroll][0]:
            best[scroll] = (v, q, name)
    for scroll, (v, q, name) in sorted(best.items()):
        done = a.out / f"{scroll}.json"
        if done.exists() or (a.only and scroll not in a.only):
            continue
        scan, level, surf = find_volume(scroll, q["volume"])
        um, seed = q["voxel_um"], [q["seed"][k] for k in "xyz"]
        S = Bricks(surf, 0, a.cache, 40_000, binary=True)
        G0, K0, s0, _ = load_tifxyz(a.survey / q["tifxyz"])
        r = {"scroll": scroll, "volume": q["volume"], "seed_xyz": seed,
             "growpatch": {"patch": name, "area_cm2": q["area_cm2"], "on_prediction": round(support(S, G0, K0), 3), "published_support_pct": v, "seconds": q.get("grow_s"), "by_eye": q["visual_qa"]["surface"]}}
        t = time.time()
        w = Walker(S, Field(S), a.size // 8, a.size // 8, 8, voxel_um=um)
        try:
            w.seed_point(seed[::-1])
        except SystemExit as e:
            r["sheetwalk"] = {"error": str(e)}
            done.write_text(json.dumps(r, indent=1))
            print(json.dumps(r), flush=True)
            continue
        w.run(log=None)
        r["sheetwalk"] = {**w.report(), "seconds": round(time.time() - t)}
        c = crop(w.K)
        G, K = w.G[c], w.K[c]
        save_tifxyz(a.out / f"{scroll}.tifxyz", G, K, 8, um, scroll=scroll, scan=scan, level=level, surface_prediction=surf, seed=seed, walk=r["sheetwalk"])
        del w, S
        C = Bricks(scan, level, a.cache, 4000)
        for tag, g, k, s in (("growpatch", G0, K0, s0), ("sheetwalk", G, K, 8)):
            r[tag]["meets_itself"] = meets_itself(g, k, s)
            g, k = middle(g, k, s)
            cv2.imwrite(str(a.out / f"{scroll}_{tag}.jpg"), show(C, g, k, s))
            r[tag]["along_scan"] = along(C, g, k)
        cut = nearest(G0, K0, s0, np.array(seed[::-1]), K.sum() * 64)
        c = crop(cut)
        r["growpatch"]["along_scan_same_area"], r["sheetwalk"]["along_scan_same_area"] = along(C, G0[c], cut[c]), along(C, G, K)
        del C
        done.write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
