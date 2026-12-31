"""The usual look at a surface: one slice of the scan across the scroll, with the line where the surface goes through it.

Draws GrowPatch (red) and sheetwalk (yellow) of benchmarks/survey_seeds.py side by side, at the height of the seed they
share (white dot). A surface that stays on its sheet is one line along the papyrus. Lines that cross, double back or run
outside the papyrus are mistakes.

usage: python benchmarks/slices.py SURVEY_CLONE OUT_OF_SURVEY_SEEDS [--only PHerc0826 ...] [--half 750] [--cache DIR]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sheetwalk.bricks import Bricks, find_volume
from sheetwalk.surface import load_tifxyz

RED, YELLOW = (70, 70, 255), (0, 215, 255)


def crossing(G, K, z, longest):
    """Where the grid goes through the plane at height z: pairs of points (y, x), one pair per triangle of the grid."""
    H, W = K.shape
    out = []
    for corners in (((0, 0), (0, 1), (1, 0)), ((1, 1), (1, 0), (0, 1))):
        g = np.stack([G[a : H - 1 + a, b : W - 1 + b] for a, b in corners], 2)
        g = g[np.all([K[a : H - 1 + a, b : W - 1 + b] for a, b in corners], 0)]
        d, ends, hits = g[..., 0] - z, [], []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit = d[:, i] * d[:, j] < 0
            t = np.where(hit, d[:, i] / np.where(hit, d[:, i] - d[:, j], 1), 0)[:, None]
            ends.append(np.where(hit[:, None], g[:, i, 1:] + (g[:, j, 1:] - g[:, i, 1:]) * t, np.nan))
            hits.append(hit)
        two = np.sum(hits, 0) == 2
        e = np.stack(ends, 1)[two]
        out.append(e[np.isfinite(e).all(-1)].reshape(-1, 2, 2))
    out = np.concatenate(out)
    return out[np.linalg.norm(out[:, 0] - out[:, 1], axis=1) < longest]


def slab(scan, z, box):
    y, x = np.meshgrid(np.arange(*box[0]), np.arange(*box[1]), indexing="ij")
    v = scan.sample(np.stack([np.full(y.shape, z), y, x], -1).reshape(-1, 3).astype(float)).reshape(y.shape)
    lo, hi = np.percentile(v[v > 0], [2, 99.5])
    return (np.clip((v - lo) / (hi - lo), 0, 1) * 235).astype(np.uint8)


def draw(grey, box, line, seed, colour, scale):
    v = cv2.cvtColor(cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    at = lambda p: tuple(int(round((c - b[0] + 0.5) * scale * 8)) for c, b in ((p[1], box[1]), (p[0], box[0])))
    for a, b in line:
        cv2.line(v, at(a), at(b), colour, 2, cv2.LINE_AA, 3)
    for size, c in ((6, (0, 0, 0)), (4, (255, 255, 255))):
        cv2.circle(v, tuple(q // 8 for q in at(seed)), size, c, -1, cv2.LINE_AA)
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("survey", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", nargs="+")
    p.add_argument("--half", type=int, default=750, help="half the size of the window in voxels")
    p.add_argument("--scale", type=float, default=0.7)
    p.add_argument("--cache")
    a = p.parse_args()
    patches = {Path(q["tifxyz"]).name: q["tifxyz"] for q in json.loads((a.survey / "results/results.json").read_text())["patches"]}
    (a.out / "slices").mkdir(exist_ok=True)
    for f in sorted(a.out.glob("PHerc*.json")):
        r = json.loads(f.read_text())
        name = r["scroll"]
        if (a.only and name not in a.only) or r["sheetwalk"].get("area_cm2", 0) < 0.5:
            continue
        z, seed = r["seed_xyz"][2], np.array(r["seed_xyz"][1::-1], float)
        lines = []
        for folder in (a.survey / patches[r["growpatch"]["patch"]], a.out / f"{name}.tifxyz"):
            G, K, step, _ = load_tifxyz(folder)
            lines.append(crossing(G, K, z, 4 * step))
        near = np.concatenate(lines).reshape(-1, 2)
        near = near[(np.abs(near - seed) < a.half).all(1)]
        lo, hi = near.min(0), near.max(0)
        half = np.clip((hi - lo) / 2 + 50, 250, a.half)
        box = [(max(int(m - h), 0), int(m + h)) for m, h in zip((lo + hi) / 2, half)]
        scan, level, _ = find_volume(name, r["volume"])
        grey = slab(Bricks(scan, level, a.cache, 6000), z, box)
        two = [draw(grey, box, line, seed, c, a.scale) for line, c in zip(lines, (RED, YELLOW))]
        gap = np.full((len(two[0]), 12, 3), 255, np.uint8)
        cv2.imwrite(str(a.out / "slices" / f"{name}.jpg"), np.hstack([two[0], gap, two[1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(name, two[0].shape, flush=True)


if __name__ == "__main__":
    main()
