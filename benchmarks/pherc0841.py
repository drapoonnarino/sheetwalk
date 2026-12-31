"""Three seeds on known text of PHerc. 841: does the grown surface stay on the sheet, and can the text be read on it?

The seeds, the scan and the first two measures are those of arm B2 of
https://github.com/Bullo27/first-letters-survey/tree/main/analysis/unseen_scroll_pherc0841, which ran VC3D's
GrowPatch from the same three points. Reference: the team's traced surfaces and the team's ink prediction from
the 2.4 um scan of the same scroll, both from the open-data bucket.

usage: python benchmarks/pherc0841.py OUT [--size 4000] [--ink9um a.pth b.pth] [--v4 reader-v4.pth] [--v5 reader-v5.pt]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from sheetwalk.bricks import BUCKET, listdir, session
from sheetwalk.surface import dense, load_tifxyz

SEEDS = {"w00": (4171, 4200, 13415), "ag144": (3893, 3690, 14682), "ag174": (3818, 3425, 14789)}
VX = 9.366


def team(name, folder):
    """The team's mesh in voxels of the 9.366 um scan and its ink map from the 2.4 um scan."""
    folder.mkdir(parents=True, exist_ok=True)
    key = {"w00": "w00", "ag144": "20260220144552896", "ag174": "20260220174252405"}[name]
    seg = next(p for p in listdir("PHerc0841/segments/") if key in p)
    mesh = next(p for p in listdir(seg + "mesh/") if "on-20250821151531" in p)
    for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if not (folder / f).exists():
            (folder / f).write_bytes(session().get(BUCKET + mesh + f).content)
    if not (folder / "ink.jpg").exists():
        import re
        t = session().get(BUCKET + "?list-type=2&prefix=" + seg + "ink-detection/downsampled/").text
        k = next(k for k in re.findall(r"<Key>([^<]+)</Key>", t) if "2.403um" in k)
        (folder / "ink.jpg").write_bytes(session().get(BUCKET + k).content)
    G, K, _, _ = load_tifxyz(folder)
    f, (h, w) = 10, K.shape
    y, x = np.meshgrid(np.linspace(0, h - 1, (h - 1) * f + 1), np.linspace(0, w - 1, (w - 1) * f + 1), indexing="ij")
    a, b = np.clip(y.astype(int), 0, h - 2), np.clip(x.astype(int), 0, w - 2)
    u, v = (y - a)[..., None], (x - b)[..., None]
    ok = K[a, b] & K[a + 1, b] & K[a, b + 1] & K[a + 1, b + 1]
    Q = G[a, b] * (1 - u) * (1 - v) + G[a + 1, b] * u * (1 - v) + G[a, b + 1] * (1 - u) * v + G[a + 1, b + 1] * u * v
    return cKDTree(Q[ok].astype(np.float32)), y[ok] / h, x[ok] / w, cv2.imread(str(folder / "ink.jpg"), 0).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=4000)
    p.add_argument("--only", nargs="+", default=list(SEEDS))
    p.add_argument("--cache")
    p.add_argument("--ink9um", nargs="+")
    p.add_argument("--v4")
    p.add_argument("--v5")
    a = p.parse_args()
    run = lambda *c: subprocess.run([sys.executable, "-m", "sheetwalk.cli", *map(str, c)], check=True)
    for name in a.only:
        out = a.out / name
        if not (out / "layers.npy").exists():
            run("walk", "--scroll", "PHerc0841", "--volume", "20250821151531", "--seed", *SEEDS[name], "--size", a.size, a.size, "--out", out, *(["--cache", a.cache] if a.cache else []))
        if a.v5 and not (out / "ink_v5.npy").exists():
            run("read", out, "--v5", a.v5)                 # first: it also turns the written side up
        if a.v4 and not (out / "ink_v4.npy").exists():
            run("read", out, "--flat", a.v4, "--name", "v4")
        if a.ink9um and not (out / "ink_ink9um.npy").exists():
            run("read", out, "--flat", *a.ink9um, "--name", "ink9um")
        G, K, step, meta = load_tifxyz(out)
        tree, ty, tx, ink = team(name, a.out / "team" / name)
        d = tree.query(G[K], workers=-1)[0]
        near, c = d <= 60, np.linalg.norm(G[K] - np.array(SEEDS[name][::-1]), axis=1)
        r = {"seed": name, **meta["walk"], "side": meta.get("side"), "median_distance_overlap_vox": round(float(np.median(d[near])), 2), "share_within_5_vox": round(float((d <= 5).mean()), 3),
             "share_within_10_vox": round(float((d <= 10).mean()), 3), "share_overlap": round(float(near.mean()), 3),
             "median_distance_by_radius_vox": {f"{lo}-{hi}": round(float(np.median(d[(c >= lo) & (c < hi)])), 1) for lo, hi in ((0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000)) if ((c >= lo) & (c < hi)).any()}}
        # the team's ink carried onto our page: pixel -> 3D point -> nearest point of the team's surface -> its ink map
        P, _, M = dense(G, K, step)
        P, M = P[::2, ::2], M[::2, ::2]
        dd, i = tree.query(P[M], workers=-1)
        my, mx = np.full(M.shape, -1, np.float32), np.full(M.shape, -1, np.float32)
        my[M], mx[M] = ty[i] * ink.shape[0], tx[i] * ink.shape[1]
        ref, far = cv2.remap(ink, mx, my, cv2.INTER_LINEAR, borderValue=0), np.full(M.shape, 999.0)
        far[M] = dd
        np.savez_compressed(out / "team_ink.npz", ink=ref.astype(np.uint8), distance=far.astype(np.float16), mask=M)
        s = 500 / (2 * VX)                                  # 0.5 mm smoothing, as in the original test
        soft = lambda u: cv2.GaussianBlur(np.where(M, u, 0).astype(np.float32), (0, 0), s) / np.maximum(cv2.GaussianBlur(M.astype(np.float32), (0, 0), s), 0.05)
        ref = soft(ref)
        for f in sorted(out.glob("ink_*.npy")):
            e, null = soft(np.load(f).astype(np.float32)[::2, ::2]), []
            corr = lambda t, k: float(np.corrcoef(e[k], t[k])[0, 1])
            for mm in (10000, 20000):
                for dy, dx in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    h = (round(dy * mm / (2 * VX)), round(dx * mm / (2 * VX)))
                    k = M & np.roll(M, h, (0, 1))
                    if k.sum() > 5000:
                        null.append(corr(np.roll(ref, h, (0, 1)), k))
            r[f.stem] = {"r_whole_page": round(corr(ref, M), 3), "r_where_surfaces_within_12_vox": round(corr(ref, M & (far < 12)), 3), "largest_r_of_shifted_maps": round(max(null), 3)}
        (a.out / f"{name}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
