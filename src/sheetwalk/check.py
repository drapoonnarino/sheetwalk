"""Is it one sheet? Walk again from points along the page and see whether the new walks lie on it.

A walk that slips onto the neighbouring sheet looks fine on every local measure. But a walk that starts beyond the
slip and comes back does not slip at the same place, so the two part. Where walks from other starts agree with the
page it can be trusted, and where they do not, one of them has changed sheets and the text should not be read across.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from .surface import normals
from .walk import Walker

SAME = 5.0                                            # voxels, less than half the distance between two pressed sheets


def starts(K, on, count: int, first=None, clean: float = 8) -> np.ndarray:
    """`count` cells spread as evenly as possible, each with nothing but confirmed cells within `clean` steps."""
    room = nd.distance_transform_edt(np.pad(K & on, 1))[1:-1, 1:-1]
    q = np.argwhere(room > min(clean, 0.7 * room.max()))
    if not len(q):
        return q
    d, out = np.linalg.norm(q - (q.mean(0) if first is None else np.asarray(first)), axis=1), []
    for _ in range(min(count, len(q))):
        i = int(d.argmax())
        out.append(q[i])
        d = np.minimum(d, np.linalg.norm(q - q[i], axis=1))
    return np.array(out)


def compare(G, K, other_G, other_K, at=None) -> np.ndarray:
    """For every cell of the page: 1 the other page lies on it, 2 it runs above or below it, 0 it does not come here.

    `at` is the cell where the other walk began. Then the same place of the next turn of the roll does not count as "above".
    """
    n, ok = normals(G, K)
    out, cells = np.zeros(K.shape, np.uint8), np.argwhere(other_K)
    p, here = G[ok], np.argwhere(ok)
    d, i = cKDTree(other_G[other_K]).query(p, distance_upper_bound=200, workers=-1)
    near = np.isfinite(d)
    v, there = np.zeros_like(p), np.zeros_like(here)
    v[near], there[near] = other_G[other_K][i[near]] - p[near], cells[i[near]]
    above = np.where(near, np.abs((v * n[ok]).sum(1)), 99.0)
    beside = np.sqrt(np.maximum(np.where(near, d, 99.0) ** 2 - np.where(near, above, 0) ** 2, 0))
    here_too = near & (beside < 9)
    if at is not None:
        r = np.linalg.norm(here - np.asarray(at), axis=1)
        a = np.column_stack([here, np.ones(len(here))])
        fit = here_too & (above < SAME) & (r < 40)
        if fit.sum() > 50:                               # where the cells of one grid lie on the other
            to = a @ np.linalg.lstsq(a[fit], there[fit], rcond=None)[0]
            here_too &= np.linalg.norm(to - there, axis=1) < 15 + 0.2 * r
    out[ok] = np.where(here_too, np.where(above < SAME, 1, 2), 0)
    return out


def check(S, F, G, K, on, step: int, voxel_um: float, count: int = 16, size=(1600, 1600), first=None, log=print):
    """Counts for every cell: how many new walks lie on the page, how many run on another sheet there."""
    same, other = np.zeros(K.shape, np.uint8), np.zeros(K.shape, np.uint8)
    for k, q in enumerate(starts(K, on, count, first)):
        w = Walker(S, F, int(size[0] // step), int(size[1] // step), step, voxel_um=voxel_um)
        try:
            w.seed_point(G[tuple(q)])
        except SystemExit:
            continue
        w.run(log=None)
        s = compare(G, K, w.G, w.K, q)
        same += s == 1
        other += s == 2
        if log:
            log(f"start {k + 1} of {count}: {w.report()['area_cm2']} cm2, {(s == 1).sum() / max((s > 0).sum(), 1):.0%} of it on the page")
    return same, other


def trusted(K, same, other, at) -> np.ndarray:
    """The part of the page around `at` that no majority of the new walks contradicts."""
    k = nd.binary_opening(K & (other <= same), iterations=2) & K
    L, n = nd.label(k)
    if not n:
        return k
    c = np.argwhere(k)
    return L == L[tuple(c[np.linalg.norm(c - np.asarray(at), axis=1).argmin()])]


def drawing(papyrus, same, other, K, step: int, scale: int = 4):
    """The papyrus, green where new walks lie on the page, red where most of them run on another sheet, grey where none came."""
    import cv2
    h, w = K.shape
    size = (w * step // scale, h * step // scale)
    big = lambda a: cv2.resize(a.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    grey = cv2.resize(papyrus, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.repeat(grey[..., None], 3, -1)
    for m, colour in ((big(K & (same > 0) & (same >= other)), (110, 200, 90)), (big(K & (other > same)), (60, 60, 235))):
        out[m] = 0.55 * out[m] + 0.45 * np.array(colour, np.float32)
    out[~big(K)] = 235
    return out.clip(0, 255).astype(np.uint8)
