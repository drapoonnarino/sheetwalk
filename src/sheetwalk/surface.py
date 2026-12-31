"""Surfaces on disk (tifxyz) and the layers of the scan around them."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .bricks import N


def normals(G, K):
    """cross(columns, rows) in z, y, x and where it exists. Next to an edge or a hole only the neighbours that exist count."""
    def slope(axis):
        a, k = np.moveaxis(np.where(K[..., None], G, 0), axis, 0), np.moveaxis(K, axis, 0)
        both = k[1:] & k[:-1]
        d, s, w = (a[1:] - a[:-1]) * both[..., None], np.zeros(a.shape), np.zeros(k.shape)
        for part in (np.s_[:-1], np.s_[1:]):
            s[part] += d
            w[part] += both
        return np.moveaxis(s / np.maximum(w, 1)[..., None], 0, axis), np.moveaxis(w > 0, 0, axis)

    (u, a), (v, b) = slope(0), slope(1)
    n = np.cross(v, u)
    size = np.linalg.norm(n, axis=-1)
    ok = K & a & b & (size > 1e-6)
    n[ok] /= size[ok][:, None]
    n[~ok] = 0
    return n, ok


def crop(K):
    r, c = np.flatnonzero(K.any(1)), np.flatnonzero(K.any(0))
    return np.s_[r[0] : r[-1] + 1, c[0] : c[-1] + 1]


def full(p, level: int):
    """From voxels of a level of the scan to voxels of the full scan, centres on centres."""
    return np.asarray(p, float) * 2 ** level + (2 ** level - 1) / 2


def coarse(p, level: int):
    return (np.asarray(p, float) - (2 ** level - 1) / 2) / 2 ** level


OURS = ("type", "format", "uuid", "scale", "bbox", "area_vx2", "area_cm2", "source", "level", "voxels", "grid_um")


def save_tifxyz(folder, G, K, step: float, voxel_um: float, level: int = 0, **meta) -> None:
    """x.tif, y.tif, z.tif (-1 where empty) and meta.json as VC3D reads them, in voxels of the full scan.

    G, `step` and `voxel_um` are those of `level`, on which the surface was grown.
    """
    folder, f = Path(folder), 2 ** level
    folder.mkdir(parents=True, exist_ok=True)
    G = np.where(K[..., None], full(G, level), -1).astype(np.float32)
    for k, name in enumerate("zyx"):
        tifffile.imwrite(folder / f"{name}.tif", G[..., k], compression="zlib")
    p = G[K]
    meta = {"type": "seg", "format": "tifxyz", "uuid": folder.name, "scale": [1 / (step * f), 1 / (step * f)],
            "bbox": [[float(v) for v in p.min(0)[::-1]], [float(v) for v in p.max(0)[::-1]]],
            "area_vx2": float(K.sum() * (step * f) ** 2), "area_cm2": float(K.sum() * (step * voxel_um * 1e-4) ** 2), "source": "sheetwalk",
            "level": level, "voxels": "full scan", "grid_um": voxel_um, **meta}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def load_tifxyz(folder):
    """Positions, where they exist, voxels between grid points, and meta.json.

    Our own surfaces come back in voxels of the level they were grown on, all others as they are.
    """
    folder = Path(folder)
    G = np.stack([tifffile.imread(folder / f"{k}.tif").astype(np.float64) for k in "zyx"], -1)
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
    K, step = (G > 0).all(-1), round(1 / meta["scale"][0]) if meta.get("scale") else 20
    if meta.get("voxels") == "full scan":
        G, step = coarse(G, meta["level"]), round(step / 2 ** meta["level"])
    elif meta.get("area_vx2"):
        meta.setdefault("grid_um", 1e4 * (meta.get("area_cm2", 0) / meta["area_vx2"]) ** 0.5)
    return G, K, step, meta


def dense(G, K, step: int):
    """Positions and normals with one pixel per voxel."""
    n, ok = normals(G, K)
    i = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    g, n = np.where(ok[..., None], G, G[tuple(i)]), n[tuple(i)]              # continue over the edge, so nothing is mixed with an empty value
    H, W = K.shape
    X, Y = np.meshgrid(np.arange((W - 1) * step + 1, dtype=np.float32) / step, np.arange((H - 1) * step + 1, dtype=np.float32) / step)
    big = lambda a, f: np.stack([cv2.remap(a[..., k].astype(np.float32), X, Y, f, borderMode=cv2.BORDER_REPLICATE) for k in range(3)], -1)
    p, q = big(g, cv2.INTER_CUBIC), big(n, cv2.INTER_LINEAR)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-9
    return p, q, cv2.remap(ok.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0.999


def regrid(G, K, step: float, new: int):
    """The same surface with `new` voxels between grid points."""
    i = nd.distance_transform_edt(~K, return_distances=False, return_indices=True)
    H, W = K.shape
    X, Y = np.meshgrid(np.arange(0, (W - 1) * step, new, np.float32) / step, np.arange(0, (H - 1) * step, new, np.float32) / step)
    big = lambda a, f: cv2.remap(a.astype(np.float32), X, Y, f, borderMode=cv2.BORDER_REPLICATE)
    g = G[tuple(i)]
    return np.stack([big(g[..., k], cv2.INTER_CUBIC) for k in range(3)], -1).astype(float), big(K, cv2.INTER_LINEAR) > 0.999


def layers(scan, G, K, step: int, half: int = 12, block: int = 512):
    """(2 * half + 1, H, W) layers of the scan along the normal, the surface in the middle, and the mask."""
    p, q, M = dense(G, K, step)
    H, W = M.shape
    out = np.zeros((2 * half + 1, H, W), np.uint8)
    for y in range(0, H, block):
        for x in range(0, W, block):
            m = M[y : y + block, x : x + block]
            if not m.any():
                continue
            a, b = p[y : y + block, x : x + block][m].astype(np.float64), q[y : y + block, x : x + block][m]
            scan.ensure(scan.keys(a[::3], half + 3))
            for k in range(-half, half + 1):
                t = np.zeros(m.shape, np.uint8)
                t[m] = np.clip(scan.sample(a + k * b, False) + 0.5, 0, 255)
                out[k + half, y : y + block, x : x + block] = t
    return out, M


FAR, NEAR = 20, 0.7                                    # cells apart on the page, steps apart in the scroll


def twice(G, K, step: float):
    """Where a page meets itself: pairs of cells far apart on the page and in the same place of the scroll. On a real sheet there are none."""
    cells, tree = np.argwhere(K), cKDTree(G[K])
    p = tree.query_pairs(NEAR * step, output_type="ndarray")
    return cells, tree, p[np.abs(cells[p[:, 0]] - cells[p[:, 1]]).max(1) > FAR]


def flip(G, K):
    """The same surface seen from the other side: columns reversed, so the normal turns around and writing reads the right way."""
    return G[:, ::-1].copy(), K[:, ::-1].copy()


def along(scan, G, K, count: int = 700, within: float = 20.0) -> float | None:
    """Share of random spots where the papyrus in the scan itself runs along the surface, within `within` degrees.

    The walk follows the prediction and never looks at the scan, so this is a check from outside. The direction of
    the papyrus is the main axis of the structure tensor of the scan within about 10 voxels of the spot. A surface at
    a random angle gets 0.06. A slow slide from one sheet to the next stays below the angle and is not seen.
    Only spots well inside one brick are taken, which keeps the reading small.
    """
    r = 12
    n, ok = normals(G, K)
    p, n = np.round(G[ok]).astype(int), n[ok]
    one = ((p % N >= r) & (p % N < N - r)).all(1)
    p, n = p[one], n[one]
    if len(p) < 20:
        return None
    t = np.arange(-r, r + 1) ** 2
    w, good = np.exp(-(t[:, None, None] + t[:, None] + t) / 50), []
    chosen = np.random.default_rng(0).permutation(len(p))[:count]
    scan.ensure([tuple(k) for k in np.unique(p[chosen] // N, axis=0).tolist()])            # all at once is much faster than one by one
    for i in chosen:
        d = np.stack(np.gradient(nd.gaussian_filter(scan.box(p[i] - r, p[i] + r + 1).astype(np.float32), 1.2)))
        axis = np.linalg.eigh(np.einsum("izyx,jzyx,zyx->ij", d, d, w))[1][:, 2]
        good.append(abs(axis @ n[i]) > np.cos(np.radians(within)))
    return float(np.mean(good))
