"""Do two different ink readers mark the same places?

A reader alone also draws marks on blank papyrus. Two networks trained by different people mostly make different
mistakes, so where both draw the same strokes something is really there: ink, or now and then a crack or a crystal. The yardstick is the agreement of
the same two maps after one of them was moved by a few millimetres.
"""
from __future__ import annotations

import cv2
import numpy as np


def agreement(a, b, M, voxel_um: float, smooth_mm: float = 0.2, shifts_mm=(2, 3, 4, 5, 6, 7, 8), f: int = 4) -> dict:
    """Correlation of two ink maps on the page M, and the same for copies moved by 2 to 8 mm in 12 directions."""
    s, unit = smooth_mm * 1000 / voxel_um / f, 1000 / voxel_um / f
    small = lambda x: cv2.resize(x.astype(np.float32), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    m = small(M) > 0.99
    w = np.maximum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), s), 0.05)
    soft = lambda x: cv2.GaussianBlur(np.where(m, small(np.where(M, x, 0)), 0), (0, 0), s) / w
    a, b = soft(a), soft(b)
    r = lambda x, y, k: float(np.corrcoef(x[k], y[k])[0, 1])
    (H, W), null = m.shape, []
    for d in shifts_mm:
        for t in np.arange(12) * np.pi / 6:
            y, x = int(round(d * unit * np.sin(t))), int(round(d * unit * np.cos(t)))
            if abs(y) >= H - 20 or abs(x) >= W - 20:
                continue
            p = np.s_[max(y, 0) : H + min(y, 0), max(x, 0) : W + min(x, 0)]
            q = np.s_[max(-y, 0) : H + min(-y, 0), max(-x, 0) : W + min(-x, 0)]
            k = m[p] & m[q]
            if k.sum() > 0.3 * m.sum():
                null.append(r(a[p], b[q], k))
    out = {"r": round(r(a, b, m), 3)}
    if null:
        out.update(moved_median=round(float(np.median(null)), 3), moved_largest=round(float(np.max(null)), 3), moved_copies=len(null))
    return out
