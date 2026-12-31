"""Do the ink marks stand in rows?

Writing on a papyrus runs along the horizontal fibres in lines a few millimetres apart. The page is first
straightened along its own fibres (measured on the scan, not on the ink). Then the marks of an ink map are
projected across the lines, and their alignment is compared with the same number of marks thrown at random
on the same page. A low p is not a reading. It says that the marks are laid out like lines of text.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as nd


def fibre_slope(layer, M, stride: int = 192, window: int = 384, limit: int = 28):
    """Slope of the near-horizontal fibres on a grid: rows of y, x, tan(angle), clearness."""
    f = layer.astype(np.float32)
    g = cv2.GaussianBlur(f, (0, 0), 1.5) - cv2.GaussianBlur(f, (0, 0), 14)
    g[~M] = 0
    g, m = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.resize(M.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST) > 0
    w, A, out = window // 2, np.arange(-limit, limit + 1), []
    for y in range(w // 2, g.shape[0] - w // 2, stride // 2):
        for x in range(w // 2, g.shape[1] - w // 2, stride // 2):
            at = np.s_[y - w // 2 : y + w // 2, x - w // 2 : x + w // 2]
            if m[at].mean() < 0.7:
                continue
            e = np.array([cv2.warpAffine(g[at], cv2.getRotationMatrix2D((w / 2, w / 2), float(a), 1), (w, w))[w // 5 : -w // 5, w // 5 : -w // 5].mean(1).var() for a in A])
            out.append((2 * y, 2 * x, np.tan(np.deg2rad(A[e.argmax()])), e.max() / np.median(e)))
    return np.array(out).reshape(-1, 4)


def straighten(layer, M):
    """height(y, x) across the fibres, in pixels, from a smooth fit of their slope."""
    F, (H, W) = fibre_slope(layer, M), M.shape
    if len(F) < 12:
        return (lambda y, x: y), F
    y, x, t, q = F.T
    u, v, q = (x - W / 2) / 1000, (y - H / 2) / 1000, np.clip(q - 1, 0, 3)
    X, w = np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], 1), q
    for _ in range(12):
        c = np.linalg.lstsq(X * w[:, None], t * w, rcond=None)[0]
        w = q / (1 + ((t - X @ c) / 0.06) ** 2)

    def height(y, x):
        u, v = (x - W / 2) / 1000, (y - H / 2) / 1000
        return y - 1000 * (c[0] * u + c[1] * u ** 2 / 2 + c[2] * u * v + c[3] * u ** 2 / 2 * v + c[4] * u ** 3 / 3 + c[5] * u * v ** 2)

    return height, F


def marks(ink, M, level: float = 0.45, area: int = 350):
    """Centres and areas of the marks: rows of y, x, area."""
    L, _ = nd.label((ink > level) & M)
    out = []
    for k, at in enumerate(nd.find_objects(L), 1):
        m = L[at] == k
        if m.sum() >= area:
            y, x = np.nonzero(m)
            w = ink[at][m]
            out.append((np.average(y, weights=w) + at[0].start, np.average(x, weights=w) + at[1].start, m.sum()))
    return np.array(out).reshape(-1, 3)


def test_rows(ink, layer, M, voxel_um: float, pitch_mm=(4.5, 8.5), trials: int = 4000, seed: int = 0, height=None):
    height = height or straighten(layer, M)[0]
    B = marks(ink, M)
    if len(B) < 8:
        return {"marks": len(B)}
    P = np.arange(pitch_mm[0], pitch_mm[1], 0.05) * 1000 / voxel_um
    w = np.sqrt(np.minimum(B[:, 2], 2500))
    w = w / w.sum()

    def alignment(h):
        z = np.abs((w[:, None] * np.exp(2j * np.pi * h[:, None] / P)).sum(0))
        return z.max(), P[z.argmax()]

    s, p = alignment(height(B[:, 0], B[:, 1]))
    yy, xx = np.nonzero(M)
    rng = np.random.default_rng(seed)
    null = np.array([alignment(height(yy[i].astype(float), xx[i].astype(float)))[0] for i in rng.integers(0, len(yy), (trials, len(B)))])
    return {"marks": len(B), "alignment": round(float(s), 3), "pitch_mm": round(float(p * voxel_um / 1000), 2), "chance_median": round(float(np.median(null)), 3),
            "chance_95": round(float(np.percentile(null, 95)), 3), "p": float(((null >= s).sum() + 1) / (trials + 1))}
