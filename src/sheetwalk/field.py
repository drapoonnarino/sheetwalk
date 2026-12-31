"""Local orientation of the papyrus sheets, measured on the surface prediction itself.

For every brick the structure tensor of the (binary) recto prediction is averaged over about 8 voxels.
Its main axis is the normal of the sheets around that spot, one vector every 4 voxels. Where the
prediction has a hole, the sheets above and below still give the direction, which is what lets the
walker cross small gaps without drifting onto the next sheet.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

from .bricks import N

MARGIN = 16
SIDE = N + 2 * MARGIN
Q = SIDE // 4


def _gauss(sigma: float, r: int) -> np.ndarray:
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


K1, K2 = _gauss(1.2, 3), _gauss(2.0, 4)


@nb.njit(cache=True, nogil=True, fastmath=True)
def _blur(a, k):
    r, n = len(k) // 2, a.shape[0]
    b, c = np.zeros_like(a), np.zeros_like(a)
    for i in range(n):
        for d in range(-r, r + 1):
            y, w = min(max(i + d, 0), n - 1), k[d + r]
            for j in range(n):
                for l in range(n):
                    b[i, j, l] += w * a[y, j, l]
    for i in range(n):
        for j in range(n):
            for d in range(-r, r + 1):
                y, w = min(max(j + d, 0), n - 1), k[d + r]
                for l in range(n):
                    c[i, j, l] += w * b[i, y, l]
    line = np.zeros(n + 2 * r, a.dtype)
    for i in range(n):
        for j in range(n):
            line[:r], line[r : r + n], line[r + n :] = c[i, j, 0], c[i, j], c[i, j, n - 1]
            b[i, j] = 0
            for d in range(2 * r + 1):
                w = k[d]
                for l in range(n):
                    b[i, j, l] += w * line[l + d]
    return b


@nb.njit(cache=True, nogil=True)
def _box(pool, slots, out):
    """A brick with its margins from the 27 bricks around it, one bit per voxel, as 0 or 255."""
    for a in range(3):
        z0, z1 = (0, MARGIN) if a == 0 else ((MARGIN, MARGIN + N) if a == 1 else (MARGIN + N, SIDE))
        for b in range(3):
            y0, y1 = (0, MARGIN) if b == 0 else ((MARGIN, MARGIN + N) if b == 1 else (MARGIN + N, SIDE))
            for c in range(3):
                x0, x1 = (0, MARGIN) if c == 0 else ((MARGIN, MARGIN + N) if c == 1 else (MARGIN + N, SIDE))
                u = slots[a, b, c]
                if u < 0:
                    continue
                dz, dy, dx = MARGIN + (a - 1) * N, MARGIN + (b - 1) * N, MARGIN + (c - 1) * N
                for z in range(z0, z1):
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            q = x - dx
                            if (pool[u, z - dz, y - dy, q >> 3] >> (7 - (q & 7))) & 1:
                                out[z, y, x] = 255.0


@nb.njit(cache=True, nogil=True)
def _tensor(S, out, coh):
    """Main axis and its share of the tensor (0.33 = no direction, 1 = one plane) on a grid of 4 voxels."""
    a = _blur(S, K1)
    T = np.zeros((6, Q, Q, Q), np.float32)
    n = a.shape[0]
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            for l in range(1, n - 1):
                gz, gy, gx = a[i + 1, j, l] - a[i - 1, j, l], a[i, j + 1, l] - a[i, j - 1, l], a[i, j, l + 1] - a[i, j, l - 1]
                if gz * gz + gy * gy + gx * gx < 1.0:
                    continue
                u, v, w = i >> 2, j >> 2, l >> 2
                T[0, u, v, w] += gz * gz
                T[1, u, v, w] += gy * gy
                T[2, u, v, w] += gx * gx
                T[3, u, v, w] += gz * gy
                T[4, u, v, w] += gz * gx
                T[5, u, v, w] += gy * gx
    for c in range(6):
        T[c] = _blur(T[c], K2)
    o, A = MARGIN // 4, np.zeros((3, 3))
    for u in range(N // 4):
        for v in range(N // 4):
            for w in range(N // 4):
                d0, d1, d2 = T[0, u + o, v + o, w + o], T[1, u + o, v + o, w + o], T[2, u + o, v + o, w + o]
                tr = d0 + d1 + d2
                if tr < 50.0:
                    coh[u, v, w] = 0
                    continue
                A[0, 0], A[1, 1], A[2, 2] = d0, d1, d2
                A[0, 1] = A[1, 0] = T[3, u + o, v + o, w + o]
                A[0, 2] = A[2, 0] = T[4, u + o, v + o, w + o]
                A[1, 2] = A[2, 1] = T[5, u + o, v + o, w + o]
                m = 0 if d0 >= d1 and d0 >= d2 else (1 if d1 >= d2 else 2)
                x0, x1, x2, q = A[m, 0] + 1e-3, A[m, 1] + 1e-3, A[m, 2] + 1e-3, 1.0
                for t in range(24):                    # power iteration
                    y0 = A[0, 0] * x0 + A[0, 1] * x1 + A[0, 2] * x2
                    y1 = A[1, 0] * x0 + A[1, 1] * x1 + A[1, 2] * x2
                    y2 = A[2, 0] * x0 + A[2, 1] * x1 + A[2, 2] * x2
                    q = np.sqrt(y0 * y0 + y1 * y1 + y2 * y2) + 1e-9
                    x0, x1, x2 = y0 / q, y1 / q, y2 / q
                out[u, v, w, 0], out[u, v, w, 1], out[u, v, w, 2] = x0, x1, x2
                coh[u, v, w] = q / tr


@nb.njit(parallel=True, cache=True)
def _read(P, R, V, C, idx, o, out, ok, cmin):
    s0, s1, s2 = idx.shape
    for i in nb.prange(P.shape[0]):
        ok[i] = False
        z, y, x = (P[i, 0] - 1.5) / 4, (P[i, 1] - 1.5) / 4, (P[i, 2] - 1.5) / 4
        if z < 0 or y < 0 or x < 0:
            continue
        a, b, c = int(z), int(y), int(x)
        fz, fy, fx = z - a, y - b, x - c
        v0 = v1 = v2 = W = 0.0
        for d in range(2):
            wz, A = (fz if d else 1 - fz), a + d
            ia = (A >> 4) - o[0]
            if ia < 0 or ia >= s0:
                continue
            for e in range(2):
                wy, B = (fy if e else 1 - fy), b + e
                ib = (B >> 4) - o[1]
                if ib < 0 or ib >= s1:
                    continue
                for f in range(2):
                    wx, X = (fx if f else 1 - fx), c + f
                    ic = (X >> 4) - o[2]
                    if ic < 0 or ic >= s2:
                        continue
                    k = idx[ia, ib, ic]
                    if k < 0:
                        continue
                    q = C[k, A & 15, B & 15, X & 15]
                    if q < cmin:
                        continue
                    n0, n1, n2 = V[k, A & 15, B & 15, X & 15, 0], V[k, A & 15, B & 15, X & 15, 1], V[k, A & 15, B & 15, X & 15, 2]
                    w = wz * wy * wx * q
                    if n0 * R[i, 0] + n1 * R[i, 1] + n2 * R[i, 2] < 0:
                        w = -w                          # an axis has no sign: take the side of the reference
                    v0 += w * n0
                    v1 += w * n1
                    v2 += w * n2
                    W += abs(w)
        l = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        if W > 0.15 and l > 0.6 * W:
            out[i, 0], out[i, 1], out[i, 2], ok[i] = v0 / l, v1 / l, v2 / l, True


class Field:
    def __init__(self, surface, min_coherence: float = 0.55):
        self.S, self.cmin, self.slot, self.used = surface, min_coherence, {}, 0
        self.V, self.C = np.zeros((256, 16, 16, 16, 3), np.int8), np.zeros((256, 16, 16, 16), np.uint8)      # a vector in steps of 1/127, its clearness in steps of 1/255
        self.ex = ThreadPoolExecutor(nb.get_num_threads())

    def ensure(self, P, margin: float = 6) -> None:
        S = self.S
        new = [k for k in S.keys(P, margin) if k not in self.slot and all(k[i] * N < S.shape[i] for i in range(3))]
        if not new:
            return
        need = self.used + len(new)
        if need > len(self.V):
            m = int(need * 1.5)
            for name in "VC":
                old = getattr(self, name)
                big = np.zeros((m, *old.shape[1:]), old.dtype)
                big[: self.used] = old[: self.used]
                setattr(self, name, big)
        around = lambda k: [(k[0] + a, k[1] + b, k[2] + c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        for j in range(0, len(new), 600):
            part = new[j : j + 600]
            S.ensure({q for k in part for q in around(k) if min(q) >= 0})

            def one(item):
                i, k = item
                lo, box = np.array(k) * N - MARGIN, np.zeros((SIDE,) * 3, np.float32)
                if S.binary:
                    _box(S.pool, np.array([S.slot.get(q, -1) for q in around(k)]).reshape(3, 3, 3), box)
                else:
                    for q in around(k):
                        u = S.slot.get(q)
                        if u is not None:
                            st = np.array(q) * N
                            a, b = np.maximum(lo, st), np.minimum(lo + SIDE, st + N)
                            box[tuple(map(slice, a - lo, b - lo))] = S.brick(u)[tuple(map(slice, a - st, b - st))]
                v, c = np.zeros((16, 16, 16, 3), np.float32), np.zeros((16, 16, 16), np.float32)
                _tensor(box, v, c)
                self.V[i], self.C[i] = np.round(127 * v), np.round(255 * np.minimum(c, 1))

            list(self.ex.map(one, [(self.used + j + i, k) for i, k in enumerate(part)]))
        for i, k in enumerate(new):
            self.slot[k] = self.used + i
        self.used = need
        K = np.array(list(self.slot))
        self.lo = K.min(0).astype(np.int64)
        self.idx = np.full(K.max(0) - self.lo + 1, -1, np.int32)
        self.idx[tuple((K - self.lo).T)] = np.fromiter(self.slot.values(), np.int32, len(K))

    def normals(self, P, R) -> tuple[np.ndarray, np.ndarray]:
        """Unit normals at points P, pointing to the same side as the reference vectors R, and where they are known."""
        self.ensure(P)
        out, ok = np.zeros((len(P), 3)), np.zeros(len(P), bool)
        _read(np.ascontiguousarray(P, np.float64), np.ascontiguousarray(R, np.float64), self.V, self.C, self.idx, self.lo, out, ok, int(round(255 * self.cmin)))
        return out, ok
