"""sheetwalk walk | check | read | rows | survey"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def picture(path, a, M, lo=None, hi=None, invert=False, voxel_um=9.362):
    """Grey picture with a 1 cm bar."""
    v = a[M]
    lo, hi = np.percentile(v, 1) if lo is None else lo, np.percentile(v, 99) if hi is None else hi
    x = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    x = np.where(M, 255 * (1 - x) if invert else 255 * x, 210).astype(np.uint8)
    L, h = int(round(10000 / voxel_um)), x.shape[0]
    x = cv2.copyMakeBorder(x, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=255)
    cv2.rectangle(x, (20, h + 18), (20 + L, h + 26), 0, -1)
    cv2.putText(x, "1 cm", (30 + L, h + 32), 0, 0.9, 0, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), x)


def walk(a):
    from .bricks import Bricks, find_volume
    from .field import Field
    from .surface import along, coarse, crop, layers, load_tifxyz, save_tifxyz
    from .walk import Walker
    if a.surface:
        scan, level, surf = a.scan, a.level, a.surface
    else:
        scan, level, surf = find_volume(a.scroll, a.volume or "")
        scan = a.scan or scan
    um = a.voxel_um or float(scan.split("um-")[0].split("-")[-1]) * 2 ** level
    print(f"scan {scan} level {level}, {um:.3f} um\nsurface prediction {surf}")
    t = time.time()
    S = Bricks(surf, 0, a.cache, 40_000, binary=True)
    H, W = (int(v / a.step) for v in a.size)
    w = Walker(S, Field(S), H, W, a.step, voxel_um=um)
    at = (int(a.at[0] * H), int(a.at[1] * W)) if a.at else None
    if a.start:
        G, K, spacing, given = load_tifxyz(a.start)
        if given.get("voxels") != "full scan":         # a surface from another tool: always in voxels of the full scan
            G, spacing = coarse(G, level), spacing / 2 ** level
        w.seed_patch(np.where(K[..., None], G, np.nan), spacing, at)
    elif a.atlas:
        G, spacing = atlas_patch(*a.atlas), 2
        w.seed_patch(G, spacing, at)
    else:
        moved = w.seed_point(coarse(a.seed[::-1], level), at)
        if moved > 30:
            print(f"the sheets are torn or crowded at that point: started {moved * um / 1000:.1f} mm away, where they are clean")
    w.run(area_cm2=a.area)
    r = {**w.report(), "seconds": round(time.time() - t), "megabytes": round(S.received / 1e6)}
    print(json.dumps(r))
    out, c = Path(a.out), crop(w.K)
    G, K = w.G[c], w.K[c]
    save_tifxyz(out, G, K, a.step, um, level, scroll=a.scroll, scan=scan, surface_prediction=surf, seed=a.seed, walk=r)
    np.save(out / "confirmed.npy", w.on[c])
    del w, S
    if not a.no_layers:
        C = Bricks(scan, level, a.cache, 4000)
        st, M = layers(C, G, K, a.step)
        np.save(out / "layers.npy", st)
        np.save(out / "mask.npy", M)
        picture(out / "papyrus.jpg", st[len(st) // 2], M, voxel_um=um)
        meta = json.loads((out / "meta.json").read_text())
        meta["walk"]["along_scan"] = v = along(C, G, K)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        if v is not None:
            print(f"check on the scan itself: the papyrus runs along the page at {100 * v:.0f} % of the spots")
        print(f"wrote {out} ({time.time() - t:.0f} s, {C.received / 1e6:.0f} MB of scan)")


def check(a):
    """Our own pages are checked in place. For a surface of another tool the results go to a new folder."""
    from . import check as C
    from .bricks import Bricks, find_volume
    from .field import Field
    from .surface import OURS, coarse, crop, load_tifxyz, regrid, save_tifxyz
    from .walk import Walker
    folder = Path(a.folder)
    G, K, step, meta = load_tifxyz(folder)
    own = meta.get("source") == "sheetwalk"
    if own:
        scan, level, surf, um = meta["scan"], meta["level"], meta["surface_prediction"], meta["grid_um"]
    else:
        scan, level, surf = find_volume(a.scroll, a.volume or "")
        um = float(scan.split("um-")[0].split("-")[-1]) * 2 ** level
        (G, K), step = regrid(coarse(G, level), K, step / 2 ** level, 8), 8
    out = Path(a.out) if a.out else folder if own else folder.with_name(folder.name + "-check")
    out.mkdir(parents=True, exist_ok=True)
    S = Bricks(surf, 0, a.cache, 40_000, binary=True)
    F = Field(S)
    w = Walker(S, F, *K.shape, step, voxel_um=um)
    w.G, w.K = np.where(K[..., None], G, 0), K.copy()
    w._look(K)
    seed, at = a.seed or meta.get("seed"), np.argwhere(K).mean(0)
    if seed and any(seed):
        d = np.where(K, np.linalg.norm(G - coarse(seed[::-1], level), axis=-1), np.inf)
        at = np.array(np.unravel_index(d.argmin(), d.shape))
    count = a.starts or max(4, int(np.ceil(2.5 * K.sum() * step ** 2 / (a.size[0] * a.size[1]))))
    same, other = C.check(S, F, G, K, w.on & K, step, um, count, a.size, at)
    np.save(out / "check.npy", np.stack([same, other]))
    seen = K & (same + other > 0)
    r = {"starts": count, "reached": round(float(seen.sum() / K.sum()), 3), "same_sheet": round(float((seen & (same >= other)).sum() / max(seen.sum(), 1)), 3)}
    print(f"{count} new starts reached {r['reached']:.0%} of the page. There, {r['same_sheet']:.0%} lies on the sheet they found")
    grey = np.full((K.shape[0] * step, K.shape[1] * step), 170, np.uint8)
    if own:
        meta["check"] = r
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    else:
        (out / "check.json").write_text(json.dumps({"surface": str(folder), "surface_prediction": surf, **r}, indent=2))
    if (folder / "layers.npy").exists():
        st, M = np.load(folder / "layers.npy", mmap_mode="r"), np.load(folder / "mask.npy")
        v = st[len(st) // 2]
        lo, hi = np.percentile(v[M], [1, 99])
        grey = (np.clip((v.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(out / "check.jpg"), C.drawing(grey, same, other, K, step))
    if a.cut:
        k = C.trusted(K, same, other, at)
        c = crop(k)
        keep = {n: v for n, v in meta.items() if n not in OURS}
        save_tifxyz(Path(a.cut), G[c], k[c], step, um, level, **{**keep, "scan": scan, "surface_prediction": surf, "cut_from": folder.name})
        print(f"wrote {a.cut}: {k.sum() * (step * um * 1e-4) ** 2:.2f} cm2 around the seed that most walks agree on")


def atlas_patch(parquet: str, name: str):
    """A patch of ATLAS-15k (huggingface.co/datasets/Qualzz20/ATLAS-15k) as z, y, x."""
    import glob
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(parquet)):
        t = pq.read_table(f, columns=["id", "x", "y", "z"], filters=[("id", "=", name)])
        if t.num_rows:
            r = t.to_pylist()[0]
            return np.stack([np.array(r[k], float) for k in "zyx"], -1)
    raise SystemExit(f"{name} is not in {parquet}")


def page(out: Path, G, K, step: int, meta: dict, cache=None):
    """The layers around a surface: those written by `walk`, or read again from the scan named in meta.json."""
    if (out / "layers.npy").exists():
        return np.load(out / "layers.npy"), np.load(out / "mask.npy")
    from .bricks import Bricks
    from .surface import layers
    st, M = layers(Bricks(meta["scan"], meta["level"], cache, 4000), G, K, step)
    np.save(out / "layers.npy", st)
    np.save(out / "mask.npy", M)
    picture(out / "papyrus.jpg", st[len(st) // 2], M, voxel_um=meta["grid_um"])
    return st, M


def read(a):
    from .surface import OURS, flip, load_tifxyz, save_tifxyz
    out = Path(a.folder)
    G, K, step, meta = load_tifxyz(out)
    um = meta["grid_um"]
    (st, M), maps = page(out, G, K, step, meta, a.cache), {}
    if a.v5:
        from .readers import V5
        r = V5(a.v5)
        if not meta.get("side"):
            f, b = r.side(st, M)
            meta["side"] = {"as_grown": round(float(f), 3), "reversed": round(float(b), 3)}
            print(f"written side up: {f:.2f} as grown, {b:.2f} from the other side")
            if b > f:                                  # turn the surface once, so the written side faces up in the files too
                (G, K), st, M = flip(G, K), st[::-1, :, ::-1], M[:, ::-1]
                save_tifxyz(out, G, K, step, um, meta["level"], **{k: v for k, v in meta.items() if k not in OURS})
                np.save(out / "layers.npy", st)
                np.save(out / "mask.npy", M)
                if (out / "confirmed.npy").exists():
                    np.save(out / "confirmed.npy", np.load(out / "confirmed.npy")[:, ::-1])
                picture(out / "papyrus.jpg", st[len(st) // 2], M, voxel_um=um)
            else:
                (out / "meta.json").write_text(json.dumps(meta, indent=2))
        maps["v5"] = r
    if a.hecate:
        from .readers import Hecate
        maps["hecate"] = Hecate(a.hecate)
    if a.flat:
        from .readers import Flat
        maps[a.name] = Flat(*a.flat)
    for name, r in maps.items():
        t = time.time()
        e = r(np.ascontiguousarray(st), M)
        np.save(out / f"ink_{name}.npy", np.where(M, e, 0).astype(np.float16))
        picture(out / f"ink_{name}.png", e, M, 0.2, 0.7, True, um)
        print(f"wrote {out}/ink_{name}.png ({time.time() - t:.0f} s)")
        if a.control:
            e = r(np.ascontiguousarray(st[::-1]), M)
            np.save(out / f"ink_{name}_reversed.npy", np.where(M, e, 0).astype(np.float16))
            picture(out / f"ink_{name}_reversed.png", e, M, 0.2, 0.7, True, um)
    if (out / "ink_v5.npy").exists() and (out / "ink_hecate.npy").exists():
        from .agree import agreement
        maps = {f.stem[4:]: np.load(f).astype(np.float32) for f in out.glob("ink_*.npy")}
        print("agreement of v5 and hecate", json.dumps(agreement(maps["v5"], maps["hecate"], M, um)))
        if "hecate_reversed" in maps:
            print("the same with the layers read backwards", json.dumps(agreement(maps["v5"], maps["hecate_reversed"], M, um)))


def rows(a):
    from .rows import straighten, test_rows
    from .surface import load_tifxyz
    out = Path(a.folder)
    G, K, step, meta = load_tifxyz(out)
    um = meta["grid_um"]
    st, M = page(out, G, K, step, meta)
    layer = np.asarray(st[len(st) // 2])
    height, _ = straighten(layer, M)
    for f in sorted(out.glob("ink_*.npy")):
        print(f.stem, json.dumps(test_rows(np.load(f).astype(np.float32), layer, M, um, height=height)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sheetwalk", description="Follow one papyrus sheet through a scan, starting from a point. No GPU, no download of the scan.")
    s = p.add_subparsers(dest="cmd", required=True)
    w = s.add_parser("walk", help="grow a surface")
    w.add_argument("--scroll", help="folder of the open-data bucket, for example PHerc0841")
    w.add_argument("--volume", help="volume id, when the scroll has several")
    w.add_argument("--scan", help="scan volume, when it is not in the bucket")
    w.add_argument("--surface", help="recto prediction on the same grid as --level of --scan")
    w.add_argument("--level", type=int, default=0)
    w.add_argument("--voxel-um", type=float)
    w.add_argument("--seed", type=float, nargs=3, metavar=("X", "Y", "Z"), help="a point on or near the sheet, in voxels of the full scan, as VC3D shows them")
    w.add_argument("--start", help="start from this tifxyz surface instead of a point")
    w.add_argument("--atlas", nargs=2, metavar=("PARQUET", "ID"), help="start from an ATLAS-15k patch")
    w.add_argument("--size", type=float, nargs=2, default=(3200, 3200), metavar=("H", "W"), help="largest height and width in voxels of the surface prediction, 9 to 10 um each (default 3200 3200, about 3 x 3 cm)")
    w.add_argument("--at", type=float, nargs=2, metavar=("Y", "X"), help="where the seed lies in that window, 0 to 1 (default: the middle)")
    w.add_argument("--area", type=float, help="stop at this many cm2")
    w.add_argument("--step", type=int, default=8, help="voxels between grid points")
    w.add_argument("--cache", help="folder for what was streamed (default ~/.cache/sheetwalk)")
    w.add_argument("--no-layers", action="store_true")
    w.add_argument("--out", required=True)
    w.set_defaults(run=walk)
    c = s.add_parser("check", help="walk again from points along a surface: do they find the same sheet? Works on any tifxyz")
    c.add_argument("folder")
    c.add_argument("--scroll", help="for a surface of another tool: its scroll in the open-data bucket")
    c.add_argument("--volume", help="and the volume whose voxels it is in")
    c.add_argument("--seed", type=float, nargs=3, metavar=("X", "Y", "Z"), help="the point whose sheet counts for --cut (default: the seed in meta.json, or the middle)")
    c.add_argument("--starts", type=int, help="how many (default: enough to see every part about twice)")
    c.add_argument("--size", type=float, nargs=2, default=(1600, 1600), metavar=("H", "W"), help="window of each new walk, in voxels of the surface prediction")
    c.add_argument("--cut", metavar="FOLDER", help="also write the part of the surface around the seed that most of them agree with")
    c.add_argument("--out", help="folder for the results")
    c.add_argument("--cache")
    c.set_defaults(run=check)
    r = s.add_parser("read", help="read ink on a grown surface")
    r.add_argument("folder")
    r.add_argument("--v5", help="reader-v5.pt")
    r.add_argument("--hecate", help="hecate_9.6um.pth, with hecate.py next to it: a second reader; run --v5 first, it finds the written side")
    r.add_argument("--flat", nargs="+", help="Reader V3/V4 or ink_9um checkpoints, averaged")
    r.add_argument("--name", default="flat")
    r.add_argument("--control", action="store_true", help="also read the layers backwards")
    r.add_argument("--cache")
    r.set_defaults(run=read)
    v = s.add_parser("survey", help="a first look at a scroll: grow and read small surfaces at many places")
    v.add_argument("--scroll", required=True)
    v.add_argument("--volume")
    v.add_argument("--count", type=int, default=8)
    v.add_argument("--size", type=float, nargs=2, default=(1200, 1800), metavar=("H", "W"))
    v.add_argument("--v5", required=True, help="reader-v5.pt")
    v.add_argument("--hecate", help="hecate_9.6um.pth: read each place a second time and tell how well the two readers agree")
    v.add_argument("--cache")
    v.add_argument("--out", required=True)
    v.set_defaults(run=lambda a: __import__("sheetwalk.survey", fromlist=["survey"]).survey(a))
    q = s.add_parser("rows", help="test whether the marks stand in rows")
    q.add_argument("folder")
    q.set_defaults(run=rows)
    a = p.parse_args(argv)
    if a.cmd == "walk" and not (a.seed or a.start or a.atlas):
        p.error("walk needs --seed, --start or --atlas")
    if a.cmd == "check" and not a.scroll and "sheetwalk" not in (Path(a.folder) / "meta.json").read_text():
        p.error("check needs --scroll for a surface of another tool")
    if a.cmd == "read" and not (a.v5 or a.hecate or a.flat):
        p.error("read needs --v5, --hecate or --flat")
    a.run(a)


if __name__ == "__main__":
    main()
