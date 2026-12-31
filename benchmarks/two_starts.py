"""Does a walk that starts elsewhere on a page find the same sheet?

Eight pages of 2 x 2 cm in PHerc. 841, five on the 2.4 um scan and three on the 9.4 um scan. On each page two more walks
start 4 mm from the seed, one on either side, at the point with the widest clean papyrus around it. Counted is the share of
the common area where the two pages lie on the same sheet (closer than 5 voxels, 0.05 mm, across the sheet).

`--without` switches off the step that settles the sheet of every part of the page at once.

usage: python benchmarks/two_starts.py OUT.json [--without] [--size 2000] [--cache DIR]
"""
import argparse
import json
import time

import numpy as np
from scipy import ndimage as nd

from sheetwalk.bricks import Bricks, find_volume
from sheetwalk.check import compare
from sheetwalk.field import Field
from sheetwalk.surface import coarse
from sheetwalk.walk import Walker

# x, y, z in the full scan. The five were picked by `sheetwalk survey`, the three are those of benchmarks/pherc0841.py
SEEDS = {"20260319124803": [(9410, 15682, 10562), (14018, 15554, 2626), (5826, 19266, 13122), (9538, 8898, 7746), (7874, 8898, 12738)],
         "20250821151531": [(3818, 3425, 14789), (4171, 4200, 13415), (3893, 3690, 14682)]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--without", action="store_true")
    p.add_argument("--size", type=int, default=2000)
    p.add_argument("--cache")
    a = p.parse_args()
    if a.without:
        Walker.sort_sheets = lambda self: (0, 0)
    rows = []
    for volume, seeds in SEEDS.items():
        scan, level, surf = find_volume("PHerc0841", volume)
        um = float(scan.split("um-")[0].split("-")[-1]) * 2 ** level
        S = Bricks(surf, 0, a.cache, 40_000, binary=True)
        F = Field(S)

        def page(zyx):
            t = time.time()
            w = Walker(S, F, a.size // 8, a.size // 8, 8, voxel_um=um)
            w.seed_point(zyx)
            w.run(log=None)
            return w, round(time.time() - t)

        for seed in seeds:
            w, seconds = page(coarse(seed[::-1], level))
            i, j, h, v = w.seed
            y, x = np.indices(w.K.shape) - np.array([i + h // 2, j + v // 2])[:, None, None]
            r, room = np.hypot(y, x), nd.distance_transform_edt(np.pad(w.K & w.on, 1))[1:-1, 1:-1]
            for side in (x < 0, x > 0):
                q = np.unravel_index(np.where((np.abs(r - 4000 / 8 / um) < 4) & side, room, -1).argmax(), r.shape)
                b, more = page(w.G[q])
                s = compare(w.G, w.K, b.G, b.K, q)
                share = lambda k: round(float((s[k] == 1).sum() / max((s[k] > 0).sum(), 1)), 3)
                mm = r * 8 * um / 1000
                rows.append({"volume": volume, "seed": seed, "cm2": [w.report()["area_cm2"], b.report()["area_cm2"]], "seconds": [seconds, more], "same_sheet": share(w.K),
                             "by_mm_from_the_seed": {f"{lo}-{lo + 2.5}": share((mm >= lo) & (mm < lo + 2.5)) for lo in (0, 2.5, 5, 7.5)}})
                print(json.dumps(rows[-1]), flush=True)
    for name, k in (("2.4 um scan", rows[:10]), ("9.4 um scan", rows[10:]), ("all", rows)):
        print(name, "same sheet, mean", np.mean([r["same_sheet"] for r in k]).round(3), "median", np.median([r["same_sheet"] for r in k]).round(3),
              "by distance", np.mean([list(r["by_mm_from_the_seed"].values()) for r in k], 0).round(2).tolist())
    open(a.out, "w").write(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
