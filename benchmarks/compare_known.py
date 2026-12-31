"""A page on known text of PHerc. 841 next to the team's surface and ink map of the same place.

The team's surface and ink map come from the open-data bucket (segment auto_grown_20260220174252405, on the 2.4 um scan). Each
pixel of our page takes the ink of the nearest point of that surface. Both maps are then smoothed over 0.5 mm and correlated,
on the whole page and where the two surfaces lie within 12 voxels of 9.6 um (0.12 mm).

usage: sheetwalk walk --scroll PHerc0841 --volume 20260319124803 --seed 15118 13630 7746 --size 2000 2600 --out page
       sheetwalk read page --v5 reader-v5.pt
       python benchmarks/compare_known.py page
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sheetwalk.bricks import BUCKET, listdir, session
from sheetwalk.surface import coarse, dense, load_tifxyz


def team(folder: Path, level: int):
    """Points of the team's surface, one every 5 voxels, and where each lies on their ink map."""
    folder.mkdir(parents=True, exist_ok=True)
    segment = next(p for p in listdir("PHerc0841/segments/") if "20260220174252405" in p)
    mesh = next(p for p in listdir(segment + "mesh/") if p.endswith("on-20260319124803-2.403um.tifxyz/"))
    for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if not (folder / f).exists():
            (folder / f).write_bytes(session().get(BUCKET + mesh + f).content)
    if not (folder / "ink.jpg").exists():
        found = session().get(BUCKET + "?list-type=2&prefix=" + segment + "ink-detection/downsampled/").text
        key = next(k for k in re.findall(r"<Key>([^<]+)</Key>", found) if "2.403um" in k)
        (folder / "ink.jpg").write_bytes(session().get(BUCKET + key).content)
    G, K, _, _ = load_tifxyz(folder)
    G, (h, w), f = coarse(G, level), K.shape, 4
    y, x = np.meshgrid(np.linspace(0, h - 1, (h - 1) * f + 1), np.linspace(0, w - 1, (w - 1) * f + 1), indexing="ij")
    a, b = np.clip(y.astype(int), 0, h - 2), np.clip(x.astype(int), 0, w - 2)
    u, v = (y - a)[..., None], (x - b)[..., None]
    ok = K[a, b] & K[a + 1, b] & K[a, b + 1] & K[a + 1, b + 1]
    P = G[a, b] * (1 - u) * (1 - v) + G[a + 1, b] * u * (1 - v) + G[a, b + 1] * (1 - u) * v + G[a + 1, b + 1] * u * v
    return P[ok].astype(np.float32), y[ok] / h, x[ok] / w, cv2.imread(str(folder / "ink.jpg"), 0).astype(np.float32)


def main():
    page = Path(sys.argv[1])
    G, K, step, meta = load_tifxyz(page)
    P, _, M = dense(G, K, step)
    P, M = P[::2, ::2], M[::2, ::2]
    ink = np.load(page / "ink_v5.npy").astype(np.float32)[::2, ::2]
    Q, y, x, theirs = team(page / "team", meta["level"])
    d, i = cKDTree(Q).query(P[M], workers=-1)
    at_y, at_x = np.full(M.shape, -1, np.float32), np.full(M.shape, -1, np.float32)
    at_y[M], at_x[M] = y[i] * theirs.shape[0], x[i] * theirs.shape[1]
    theirs = cv2.remap(theirs, at_x, at_y, cv2.INTER_LINEAR, borderValue=0)
    near = np.zeros_like(M)
    near[M] = d < 12
    s = 500 / (2 * meta["grid_um"])

    def soft(a):
        return cv2.GaussianBlur(np.where(M, a, 0).astype(np.float32), (0, 0), s) / np.maximum(cv2.GaussianBlur(M.astype(np.float32), (0, 0), s), 0.05)

    a, b = soft(ink), soft(theirs)
    r = {"median_distance_voxels": float(np.median(d)), "share_within_12_voxels": float(near[M].mean()),
         "r_there": float(np.corrcoef(a[near], b[near])[0, 1]), "r_whole_page": float(np.corrcoef(a[M], b[M])[0, 1])}
    print(json.dumps({k: round(v, 3) for k, v in r.items()}))
    np.savez_compressed(page / "team_ink.npz", ink=theirs.astype(np.uint8), near=near, mask=M)


if __name__ == "__main__":
    main()
