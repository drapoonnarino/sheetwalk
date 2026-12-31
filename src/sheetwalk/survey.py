"""A first look at a scroll nobody has traced: many places, one small surface each, papyrus and ink side by side."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

from .bricks import Bricks, find_volume
from .field import Field
from .surface import along, coarse, crop, flip, full, layers, save_tifxyz
from .walk import Walker


def places(surface: str, S: Bricks, level: int, cache, tries: int = 260, apart: float = 1300, seed: int = 0) -> list[dict]:
    """Points where the sheets of the prediction run parallel and are not packed tightly, best first, in voxels of the full scan."""
    coarse = Bricks(surface, 5, cache, 3000)
    a = coarse.box([0, 0, 0], coarse.shape)
    inside = np.argwhere(nd.binary_erosion(nd.uniform_filter(a.astype(np.float32), 5) > 0.05 * 255, iterations=3))
    out = []
    for p in inside[np.random.default_rng(seed).permutation(len(inside))[:tries]]:
        c = p * 32 + 16
        box = S.box(c - 64, c + 64)
        if box.shape != (128,) * 3:
            continue
        share, g = float((box > 127).mean()), nd.gaussian_filter(box.astype(np.float32) / 255, 1.5)[::2, ::2, ::2]
        t = np.stack([np.gradient(g, axis=k)[4:-4, 4:-4, 4:-4].ravel() for k in range(3)])
        w = np.linalg.eigvalsh(t @ t.T / t.shape[1])
        if w[2] > 0 and 0.05 < share < 0.32:
            out.append({"xyz": full(c[::-1], level).tolist(), "parallel": round(float(1 - w[1] / w[2]), 3), "share": round(share, 3)})
    out.sort(key=lambda r: abs(r["share"] - 0.13) - r["parallel"])
    keep = []
    for r in out:
        if all(np.linalg.norm(np.subtract(r["xyz"], k["xyz"])) > apart * 2 ** level for k in keep):
            keep.append(r)
    return keep


def sheet(folder: Path, rows: list[dict], width: int = 600, height: int = 430, per_row: int = 3) -> None:
    """Contact sheet: papyrus above, ink below."""
    def fit(path):
        a, b = cv2.imread(str(path), 0), np.full((height, width), 255, np.uint8)
        if a is not None:
            k = min(width / a.shape[1], height / a.shape[0])
            a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            b[: a.shape[0], : a.shape[1]] = a
        return b
    cards = []
    for r in rows:
        d = folder / r["name"]
        c = np.vstack([fit(d / "papyrus.jpg"), fit(d / "ink_v5.png")])
        for colour, thick in ((0, 3), (255, 1)):
            two = f"  two readers r {r['agreement']['r']:.2f}" if "agreement" in r else ""
            cv2.putText(c, f"{r['name']}  {r['area_cm2']} cm2  x y z {' '.join(str(round(v)) for v in r['xyz'])}{two}", (6, 18), 0, 0.5, colour, thick, cv2.LINE_AA)
        cards.append(c)
    while cards and len(cards) % per_row:
        cards.append(np.full_like(cards[0], 255))
    if cards:
        cv2.imwrite(str(folder / "contact_sheet.jpg"), np.vstack([np.hstack(cards[i : i + per_row]) for i in range(0, len(cards), per_row)]))


def survey(a) -> None:
    from .agree import agreement
    from .cli import picture
    from .readers import V5, Hecate
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scan, level, surf = find_volume(a.scroll, a.volume or "")
    um = float(scan.split("um-")[0].split("-")[-1]) * 2 ** level
    S = Bricks(surf, 0, a.cache, 16_000, binary=True)      # half a gigabyte: the reader needs the rest
    f = out / "places.json"
    if not f.exists():
        f.write_text(json.dumps(places(surf, S, level, a.cache), indent=1))
    todo, rows, reader, second = json.loads(f.read_text())[: a.count], [], None, None
    for n, p in enumerate(todo):
        d = out / f"{n:02d}"
        if (d / "result.json").exists():
            rows.append(json.loads((d / "result.json").read_text()))
            continue
        t = time.time()
        w = Walker(S, Field(S), int(a.size[0] // 8), int(a.size[1] // 8), 8, voxel_um=um)
        try:
            w.seed_point(coarse(p["xyz"][::-1], level))
        except SystemExit:
            continue
        w.run(log=None)
        r = w.report()
        if r["area_cm2"] < 0.35:
            print(f"{n:02d}: no sheet to follow at x y z {p['xyz']}", flush=True)
            continue
        c = crop(w.K)
        G, K = w.G[c], w.K[c]
        del w
        C = Bricks(scan, level, a.cache, 2500)
        st, M = layers(C, G, K, 8)
        r["along_scan"] = along(C, G, K)
        del C
        reader = reader or V5(a.v5)
        side = reader.side(st, M, 16)
        if side[1] > side[0]:
            (G, K), st, M = flip(G, K), np.ascontiguousarray(st[::-1, :, ::-1]), M[:, ::-1]
        ink = np.where(M, reader(st, M), 0).astype(np.float32)
        meta = {"scroll": a.scroll, "scan": scan, "surface_prediction": surf, "seed": p["xyz"], "walk": r, "side": [round(float(v), 3) for v in side]}
        save_tifxyz(d, G, K, 8, um, level, **meta)
        np.save(d / "ink_v5.npy", ink.astype(np.float16))
        picture(d / "ink_v5.png", ink, M, 0.2, 0.7, True, um)
        picture(d / "papyrus.jpg", st[12], M, voxel_um=um)
        r = {"name": d.name, "xyz": p["xyz"], **r, "side": meta["side"], "ink_share": round(float((ink[M] > 0.5).mean()), 4)}
        if a.hecate:
            second = second or Hecate(a.hecate)
            other = np.where(M, second(st, M), 0).astype(np.float32)
            np.save(d / "ink_hecate.npy", other.astype(np.float16))
            picture(d / "ink_hecate.png", other, M, 0.1, 0.8, True, um)
            r["agreement"] = agreement(ink, other, M, um)
        r["seconds"] = round(time.time() - t)
        (d / "result.json").write_text(json.dumps(r))
        print(json.dumps(r), flush=True)
        rows.append(r)
        sheet(out, rows)
    sheet(out, rows)
    print(f"wrote {out}/contact_sheet.jpg")
