"""Follow one papyrus sheet from a seed.

The surface is a regular grid with one point every `step` voxels. New points are added at the edge:
each one continues the sheet along the local orientation at the distance its neighbours ask for and
then settles on the middle of the nearest band of the recto prediction. Four rules keep the walk on
one sheet:

* safest first: a doubtful spot (no band, two bands close together, a neighbourhood with holes) waits
  until nothing safe is left to grow, so it is entered from all sides at once and never by a thread;
* papyrus does not stretch: distances along the grid stay at `step`, and every edge stays at right
  angles to the normal of the sheets;
* where two paths meet on different sheets the grid tears. Tears are cut, on the less certain side;
* a page cannot be in one place twice. Where it meets itself, the part that came first stays.
"""
from __future__ import annotations

import time

import numba as nb
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import sheets
from .surface import FAR, NEAR, twice

D = np.arange(-8, 9).astype(float)                    # where the profile along the normal is read
FULL = nd.generate_binary_structure(2, 1)
# largest distance to the band, how far from the last confirmed point, share of confirmed points around
LEVELS = [(3.0, 0, 0.90), (3.5, 0, 0.75), (3.5, 3, 0.75), (4.0, 6, 0.65), (4.0, 10, 0.55)]
DI = np.array([0, 1, 0, -1, 1, 1, -1, -1])
DJ = np.array([1, 0, -1, 0, 1, -1, 1, -1])
DL = np.array([1.0, 1.0, 1.0, 1.0, 2 ** 0.5, 2 ** 0.5, 2 ** 0.5, 2 ** 0.5])


@nb.njit(parallel=True, cache=True)
def _front(K, closed):
    """Free cells with at least three known ones around them, and how many of the 25 cells around each are known."""
    H, W = K.shape
    n = np.zeros(H + 1, np.int64)
    c = np.zeros((H, W), np.int16)
    for i in nb.prange(H):
        for j in range(W):
            if K[i, j] or closed[i, j]:
                continue
            a = 0
            for y in range(max(0, i - 1), min(H, i + 2)):
                for x in range(max(0, j - 1), min(W, j + 2)):
                    a += K[y, x]
            if a >= 3:
                for y in range(max(0, i - 2), min(H, i + 3)):
                    for x in range(max(0, j - 2), min(W, j + 3)):
                        c[i, j] += K[y, x]
                n[i + 1] += 1
    n = np.cumsum(n)
    F, count = np.zeros((n[H], 2), np.int64), np.zeros(n[H], np.int64)
    for i in nb.prange(H):
        k = n[i]
        for j in range(W):
            if c[i, j]:
                F[k, 0], F[k, 1], count[k] = i, j, c[i, j]
                k += 1
    return F, count


@nb.njit(parallel=True, cache=True)
def _around(F, K, on, conf, age, turn):
    """For each cell: distance to the last confirmed one (99 beyond 11), share confirmed within 5 steps, best certainty next to it."""
    H, W = K.shape
    far, share, best = np.full(len(F), 99.0), np.zeros(len(F)), np.zeros(len(F))
    for q in nb.prange(len(F)):
        i, j = F[q]
        a = b = 0
        d = 122
        for y in range(max(0, i - 11), min(H, i + 12)):
            for x in range(max(0, j - 11), min(W, j + 12)):
                r = (y - i) ** 2 + (x - j) ** 2
                if on[y, x] and r < d:
                    d = r
                if abs(y - i) <= 5 and abs(x - j) <= 5 and K[y, x]:
                    a += 1
                    b += on[y, x]
                    if r <= 2 and age[y, x] < turn:
                        best[q] = max(best[q], conf[y, x])
        if d < 122:
            far[q] = np.sqrt(d)
        share[q] = b / max(a, 1)
    return far, share, best


@nb.njit(parallel=True, cache=True)
def _normals(G, K, A):
    """sheetwalk.surface.normals for the cells A only."""
    H, W = K.shape
    out, ok = np.zeros((len(A), 3)), np.zeros(len(A), np.bool_)
    for q in nb.prange(len(A)):
        i, j = A[q]
        s, w = np.zeros((2, 3)), np.zeros(2)
        for axis in range(2):
            for d in (-1, 1):
                y, x = (i + d, j) if axis == 0 else (i, j + d)
                if 0 <= y < H and 0 <= x < W and K[y, x]:
                    w[axis] += 1
                    for c in range(3):
                        s[axis, c] += d * (G[y, x, c] - G[i, j, c])
        if w[0] == 0 or w[1] == 0:
            continue
        u, v = s[0] / w[0], s[1] / w[1]
        n0, n1, n2 = v[1] * u[2] - v[2] * u[1], v[2] * u[0] - v[0] * u[2], v[0] * u[1] - v[1] * u[0]
        l = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        if l > 1e-6:
            out[q, 0], out[q, 1], out[q, 2], ok[q] = n0 / l, n1 / l, n2 / l, True
    return out, ok


@nb.njit(cache=True)
def _bridges(G, L, Nf, s):
    """Pairs of pieces (as one number) that face each other across a gap and lie on one smooth surface there, one entry for each two cells."""
    H, W = L.shape
    out, n = [], L.max() + 1
    for i in range(H):
        for j in range(W):
            if L[i, j] == 0:
                continue
            for di, dj in ((0, 2), (0, 3), (2, 0), (3, 0), (2, 2), (2, -2)):
                y, x = i + di, j + dj
                if y >= H or x < 0 or x >= W or L[y, x] == 0 or L[y, x] == L[i, j]:
                    continue
                e, m = G[i, j] - G[y, x], Nf[i, j] + Nf[y, x]
                d, l = np.sqrt((e * e).sum()), np.sqrt(float(di * di + dj * dj)) * s
                if 0.75 * l < d < 1.25 * l and abs((e * m).sum()) < 2.5 * np.sqrt((m * m).sum()):
                    a, b = L[i, j], L[y, x]
                    out.append(min(a, b) * n + max(a, b))
    return np.array(out, np.int64)


@nb.njit(parallel=True, cache=True)
def _plane(G, K, F, r, sigma, P, Nn, ok):
    """Continue the plane fitted to the known points within r cells of each new cell."""
    H, W = K.shape
    for q in nb.prange(len(F)):
        i, j = F[q]
        A, B, n = np.zeros((3, 3)), np.zeros((3, 3)), 0
        for a in range(max(0, i - r), min(H, i + r + 1)):
            for b in range(max(0, j - r), min(W, j + r + 1)):
                if not K[a, b]:
                    continue
                di, dj = float(a - i), float(b - j)
                r2 = di * di + dj * dj
                if r2 > r * r + 0.5:
                    continue
                w, v = np.exp(-r2 / (2 * sigma * sigma)), (1.0, di, dj)
                n += 1
                for x in range(3):
                    for y in range(3):
                        A[x, y] += w * v[x] * v[y]
                        B[x, y] += w * v[x] * G[a, b, y]
        ok[q] = False
        if n < 6:
            continue
        A[0, 0] += 1e-9
        A[1, 1] += 1e-6
        A[2, 2] += 1e-6
        d = A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0]) + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
        if abs(d) < 1e-6:
            continue
        X = np.linalg.solve(A, B)
        u, v2 = X[1], X[2]
        c0, c1, c2 = v2[1] * u[2] - v2[2] * u[1], v2[2] * u[0] - v2[0] * u[2], v2[0] * u[1] - v2[1] * u[0]
        l = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if l < 1e-6:
            continue
        P[q] = X[0]
        Nn[q, 0], Nn[q, 1], Nn[q, 2], ok[q] = c0 / l, c1 / l, c2 / l, True


@nb.njit(parallel=True, cache=True)
def _band(V, c, width, second):
    """Middle and width of the band nearest to the surface, and the middle of the next nearest one."""
    n, m = V.shape
    h = m // 2
    for q in nb.prange(n):
        best, w, b2, a = 99.0, 0.0, 99.0, 0
        while a < m:
            if V[q, a] > 127:
                b = a
                while b + 1 < m and V[q, b + 1] > 127:
                    b += 1
                mid = (a + b) / 2 - h
                if abs(mid) < abs(best):
                    b2, best, w = best, mid, b - a + 1
                elif abs(mid) < abs(b2):
                    b2 = mid
                a = b + 1
            else:
                a += 1
        c[q], width[q], second[q] = best, w, b2


@nb.njit(parallel=True, cache=True)
def _extend(G, K, Nf, wf, F, P, Nn, s, it):
    """Place new points: right distance to the known neighbours, every edge at right angles to the mean normal."""
    H, W = K.shape
    for q in nb.prange(len(F)):
        i, j = F[q]
        px, py, pz = P[q, 0], P[q, 1], P[q, 2]
        n0, n1, n2 = Nn[q, 0], Nn[q, 1], Nn[q, 2]
        for t in range(it):
            dx = dy = dz = w = fx = 0.0
            for a in range(-2, 3):
                for b in range(-2, 3):
                    y, x = i + a, j + b
                    if (a == 0 and b == 0) or not (0 <= y < H and 0 <= x < W) or not K[y, x]:
                        continue
                    l = np.sqrt(float(a * a + b * b))
                    k = 1.0 / (l * l)
                    ex, ey, ez = px - G[y, x, 0], py - G[y, x, 1], pz - G[y, x, 2]
                    d = np.sqrt(ex * ex + ey * ey + ez * ez) + 1e-9
                    f = (l * s - d) / d
                    dx += k * f * ex
                    dy += k * f * ey
                    dz += k * f * ez
                    w += k
                    a0, a1, a2 = n0, n1, n2
                    if wf[y, x] > 0:
                        a0 += Nf[y, x, 0]
                        a1 += Nf[y, x, 1]
                        a2 += Nf[y, x, 2]
                    r = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2) + 1e-9
                    fx -= k * (ex * a0 + ey * a1 + ez * a2) / r
            if w == 0:
                break
            px += dx / w * 0.7 + n0 * fx / w
            py += dy / w * 0.7 + n1 * fx / w
            pz += dz / w * 0.7 + n2 * fx / w
        P[q, 0], P[q, 1], P[q, 2] = px, py, pz


@nb.njit(parallel=True, cache=True)
def _relax(G, K, A, T, Nt, wd, Nf, wf, s, it, kn, kb, kc, torn=False):
    """Jacobi steps on the cells A: distances, normals (kn), band (kb), a little smoothing (kc). `torn`: no pull across a tear."""
    H, W = K.shape
    X = np.zeros((len(A), 3))
    for t in range(it):
        for c in nb.prange(len(A)):
            i, j = A[c]
            px, py, pz = G[i, j, 0], G[i, j, 1], G[i, j, 2]
            n0, n1, n2 = Nf[i, j, 0], Nf[i, j, 1], Nf[i, j, 2]
            dx = dy = dz = w = fx = wfx = 0.0
            for m in range(8):
                l, y, x = DL[m], i + DI[m], j + DJ[m]
                if 0 <= y < H and 0 <= x < W and K[y, x]:
                    ex, ey, ez = px - G[y, x, 0], py - G[y, x, 1], pz - G[y, x, 2]
                    d = np.sqrt(ex * ex + ey * ey + ez * ez) + 1e-9
                    if torn and not 0.5 * l * s < d < 1.5 * l * s:
                        continue
                    f, k = (l * s - d) / d, (1.0 if l == 1.0 else 0.6)
                    dx += k * f * ex
                    dy += k * f * ey
                    dz += k * f * ez
                    w += k
                    if wf[i, j] > 0 and wf[y, x] > 0:
                        a0, a1, a2 = n0 + Nf[y, x, 0], n1 + Nf[y, x, 1], n2 + Nf[y, x, 2]
                        q = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2) + 1e-9
                        fx -= k * (ex * a0 + ey * a1 + ez * a2) / q
                        wfx += k
            if w > 0:
                dx /= w
                dy /= w
                dz /= w
            bx = by = bz = 0.0
            nbm = 0
            for m in range(2):
                y, x, y2, x2 = i + m, j + 1 - m, i - m, j - 1 + m
                if y < H and x < W and y2 >= 0 and x2 >= 0 and K[y, x] and K[y2, x2]:
                    bx += (G[y, x, 0] + G[y2, x2, 0]) / 2 - px
                    by += (G[y, x, 1] + G[y2, x2, 1]) / 2 - py
                    bz += (G[y, x, 2] + G[y2, x2, 2]) / 2 - pz
                    nbm += 1
            if nbm and not torn:
                dx += kc * bx / nbm
                dy += kc * by / nbm
                dz += kc * bz / nbm
            if wfx > 0:
                o = kn * fx / wfx
                dx += o * n0
                dy += o * n1
                dz += o * n2
            if wd[i, j] > 0:
                o = (T[i, j, 0] - px) * Nt[i, j, 0] + (T[i, j, 1] - py) * Nt[i, j, 1] + (T[i, j, 2] - pz) * Nt[i, j, 2]
                o = max(-1.5, min(1.5, o)) * kb * wd[i, j]
                dx += o * Nt[i, j, 0]
                dy += o * Nt[i, j, 1]
                dz += o * Nt[i, j, 2]
            X[c, 0], X[c, 1], X[c, 2] = px + dx, py + dy, pz + dz
        for c in nb.prange(len(A)):
            i, j = A[c]
            G[i, j, 0], G[i, j, 1], G[i, j, 2] = X[c, 0], X[c, 1], X[c, 2]


@nb.njit(parallel=True, cache=True)
def _own_side(G, K, Nf, wf, F, A, r, sigma, s, P, Nn, ok):
    """Place each cell F next to its known neighbour A from the known points on A's side of a tear only.

    Points on the same side are as far from A in space as they are on the grid. Plane fit first, then distances and
    right angles to the sheets, as in _plane and _extend.
    """
    H, W = K.shape
    for q in nb.prange(len(F)):
        i, j = F[q]
        ai, aj = A[q]
        S, B, n = np.zeros((3, 3)), np.zeros((3, 3)), 0
        near = np.zeros((2 * r + 1, 2 * r + 1), np.bool_)
        for a in range(max(0, i - r), min(H, i + r + 1)):
            for b in range(max(0, j - r), min(W, j + r + 1)):
                if not K[a, b]:
                    continue
                g = np.sqrt(float((a - ai) ** 2 + (b - aj) ** 2)) * s
                d = np.sqrt((G[a, b, 0] - G[ai, aj, 0]) ** 2 + (G[a, b, 1] - G[ai, aj, 1]) ** 2 + (G[a, b, 2] - G[ai, aj, 2]) ** 2)
                if d > 1.2 * g + 1.5 or d < 0.7 * g - 1.5:
                    continue
                near[a - i + r, b - j + r] = True
                di, dj = float(a - i), float(b - j)
                w, v = np.exp(-(di * di + dj * dj) / (2 * sigma * sigma)), (1.0, di, dj)
                n += 1
                for x in range(3):
                    for y in range(3):
                        S[x, y] += w * v[x] * v[y]
                        B[x, y] += w * v[x] * G[a, b, y]
        ok[q] = False
        if n < 6:
            continue
        S[0, 0] += 1e-9
        S[1, 1] += 1e-6
        S[2, 2] += 1e-6
        d = S[0, 0] * (S[1, 1] * S[2, 2] - S[1, 2] * S[2, 1]) - S[0, 1] * (S[1, 0] * S[2, 2] - S[1, 2] * S[2, 0]) + S[0, 2] * (S[1, 0] * S[2, 1] - S[1, 1] * S[2, 0])
        if abs(d) < 1e-6:
            continue
        X = np.linalg.solve(S, B)
        u, v2 = X[1], X[2]
        c0, c1, c2 = v2[1] * u[2] - v2[2] * u[1], v2[2] * u[0] - v2[0] * u[2], v2[0] * u[1] - v2[1] * u[0]
        l = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if l < 1e-6:
            continue
        n0, n1, n2 = c0 / l, c1 / l, c2 / l
        px, py, pz = X[0, 0], X[0, 1], X[0, 2]
        for t in range(8):
            dx = dy = dz = w = fx = 0.0
            for a in range(-2, 3):
                for b in range(-2, 3):
                    if (a == 0 and b == 0) or not near[a + r, b + r]:
                        continue
                    y, x = i + a, j + b
                    l = np.sqrt(float(a * a + b * b))
                    k = 1.0 / (l * l)
                    ex, ey, ez = px - G[y, x, 0], py - G[y, x, 1], pz - G[y, x, 2]
                    d = np.sqrt(ex * ex + ey * ey + ez * ez) + 1e-9
                    f = (l * s - d) / d
                    dx += k * f * ex
                    dy += k * f * ey
                    dz += k * f * ez
                    w += k
                    a0, a1, a2 = n0, n1, n2
                    if wf[y, x] > 0:
                        a0, a1, a2 = Nf[y, x, 0], Nf[y, x, 1], Nf[y, x, 2]
                    fx -= k * (ex * a0 + ey * a1 + ez * a2)
            if w == 0:
                break
            px += dx / w * 0.7 + n0 * fx / w
            py += dy / w * 0.7 + n1 * fx / w
            pz += dz / w * 0.7 + n2 * fx / w
        P[q, 0], P[q, 1], P[q, 2] = px, py, pz
        Nn[q, 0], Nn[q, 1], Nn[q, 2], ok[q] = n0, n1, n2, True


class Walker:
    """`G` (H, W, 3) holds the grid in z, y, x voxels, `K` where it exists, `on` where a band confirms it."""

    def __init__(self, surface, field, H: int, W: int, step: int = 8, levels=LEVELS, z_range=None, voxel_um: float = 9.362):
        self.S, self.F, self.H, self.W, self.s, self.levels, self.z_range, self.um = surface, field, H, W, step, levels, z_range, voxel_um
        z = lambda *a: np.zeros((H, W) + a)
        self.G, self.T, self.Nt, self.Nf = z(3), z(3), z(3), z(3)
        self.wd, self.wf, self.conf = z(), z(), z()
        self.K, self.on, self.closed = z().astype(bool), z().astype(bool), z().astype(bool)
        self.age, self.turn, self.memo, self.last = np.zeros((H, W), np.int32), 0, {}, 0
        self.came, self.twice, self.places = np.zeros((H, W), np.int32), z().astype(bool), None
        self.links = sheets.Links(H, W)

    # ---- seeds

    def _start(self, g, ok, at):
        h, w = ok.shape
        i, j = at if at else ((self.H - h) // 2, (self.W - w) // 2)
        self.seed = (i, j, h, w)
        b = np.s_[i : i + h, j : j + w]
        self.G[b][ok] = g[ok]
        for a in (self.K, self.on):
            a[b] |= ok
        self.conf[b][ok] = 1
        self.settle(3)

    def seed_patch(self, g, spacing: float, at=None):
        """Start from an existing surface, (h, w, 3) in z, y, x voxels with `spacing` voxels between points."""
        p = max(1, int(round(self.s / spacing)))
        g = np.asarray(g, float)[p // 2 :: p, p // 2 :: p]
        self._start(g, nd.binary_erosion(np.isfinite(g).all(-1) & (g >= 0).all(-1)), at)

    def _square(self, p, at, k: int = 6) -> float:
        """Start with a small flat square on the band through p, let it settle, and say which share of it the prediction confirms."""
        for r in ((0, 1.0, 0), (0, 0, 1.0), (1.0, 0, 0)):
            n, ok = self.F.normals(p[None], np.array([r]))
            if ok[0]:
                break
        else:
            return 0.0
        n = n[0]
        c, w, e = np.zeros(1), np.zeros(1), np.zeros(1)
        _band(self.S.sample(p + D[:, None] * n)[None], c, w, e)
        p = p + (c[0] if abs(c[0]) < 8 else 0) * n
        v = np.cross(n, [0, 1.0, 0]) if abs(n[0]) > 0.9 else np.cross([1.0, 0, 0], n)     # columns run around the scroll, rows along it
        v /= np.linalg.norm(v)
        u = np.cross(v, n)
        i, j = np.mgrid[-k : k + 1, -k : k + 1]
        self.K[:] = self.on[:] = False
        self.wd[:] = self.wf[:] = self.conf[:] = 0
        self._start(p + (i[..., None] * u + j[..., None] * v) * self.s, np.ones((2 * k + 1,) * 2, bool), at)
        return float(self.on[self.K].mean())

    def seed_point(self, zyx, at=None, reach: int = 24, around: int = 100, enough: float = 0.7) -> float:
        """Start from one clicked point: a small square on the band nearest to it.

        Where that spot is so torn or crowded that no walk can begin, the nearest clean spot within `around` voxels is
        taken. Returns how far the start was moved, in voxels.
        """
        z = np.array(zyx, float)
        near = lambda r: np.argwhere(self.S.box(z.astype(int) - r, z.astype(int) + r + 1) > 127) + np.maximum(z.astype(int) - r, 0)
        q = near(reach)
        q = q[np.abs(q[:, 0] - z[0]) < 2]
        if not len(q):
            raise SystemExit(f"no papyrus surface within {reach} voxels of z {z[0]:.0f} y {z[1]:.0f} x {z[2]:.0f}")
        p = q[np.argmin(np.linalg.norm(q - z, axis=1))].astype(float)
        best = (self._square(p, at), *p)
        if best[0] < enough:
            q = near(around)
            q = q[np.random.default_rng(0).permutation(len(q))[:150]].astype(float)
            for p in q[np.linalg.norm(q - z, axis=1).argsort()]:
                best = max(best, (self._square(p, at), *p))
                if best[0] > 0.9:
                    break
            if best[0] == 0:
                raise SystemExit("the sheets have no clear direction at the seed, choose another point")
            self._square(np.array(best[1:]), at)
        return float(np.linalg.norm(np.array(best[1:]) - z))

    # ---- one step

    def _profile(self, P, n):
        self.S.ensure(self.S.keys(P, 12))
        V = self.S.sample((P[:, None] + D[None, :, None] * n[:, None]).reshape(-1, 3), False).reshape(len(P), -1)
        c, w, e = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
        _band(V, c, w, e)
        return c, w, e

    def _edge(self):
        """New cells along the edge with their place and what the prediction says there. Kept until the surroundings change."""
        K = self.K
        F, count = _front(K, self.closed)
        if not len(F):
            return None
        count, cells = count.tolist(), list(map(tuple, F.tolist()))
        new = [k for k, q in enumerate(cells) if self.memo.get(q, (None, -1))[1] != count[k]]
        if new:
            Q = F[new]
            m = len(Q)
            P, n, ok = np.zeros((m, 3)), np.zeros((m, 3)), np.zeros(m, bool)
            _plane(self.G, K, Q, 4, 2.2, P, n, ok)
            ok &= ((P >= 12) & (P < np.array(self.S.shape) - 12)).all(1)
            if self.z_range:
                ok &= (P[:, 0] > self.z_range[0]) & (P[:, 0] < self.z_range[1])
            c, w, e, known = np.full(m, 99.0), np.zeros(m), np.full(m, 99.0), np.zeros(m, bool)
            i = np.flatnonzero(ok)
            if len(i):
                p, r = P[i].copy(), n[i]
                self.S.ensure(self.S.keys(p, 26))
                f, h = self.F.normals(p, r)
                h &= (f * r).sum(1) > 0.5
                f[~h] = r[~h]
                _extend(self.G, K, self.Nf, self.wf, Q[i], p, f, float(self.s), 8)
                c[i], w[i], e[i] = self._profile(p, f)
                P[i], n[i], known[i] = p, f, h
                t = self._taken(Q[i], P[i] + np.where(np.abs(c[i]) < 4, c[i], 0)[:, None] * n[i])
                ok[i[t]], self.twice[tuple(Q[i[t]].T)] = False, True
            for k, a in enumerate(new):
                self.memo[cells[a]] = ((ok[k], P[k], n[k], known[k], c[k], w[k], e[k]), count[a])
        return F, *(np.array(a) for a in zip(*(self.memo[q][0] for q in cells)))

    def grow(self) -> int:
        """Add the safest cells of the edge."""
        r = self._edge()
        if r is None:
            return 0
        F, ok, P, n, known, c, w, e = r
        far, share, best = _around(F, self.K, self.on, self.conf, self.age, self.turn)
        for level, (tol, gap, part) in enumerate(self.levels):
            band = ok & (np.abs(c) <= tol) & (w <= 8) & ((np.abs(e) > 5.5) | (level > 1))
            a = (band | (ok & (gap > 0) & (far <= gap))) & (share > part)
            if a.any():
                break
        else:
            return 0
        F, P, n, known, c, band = F[a], P[a], n[a], known[a], c[a], band[a]
        i = tuple(F.T)
        self.G[i] = P + np.where(band, 0.7 * c, 0)[:, None] * n
        self.K[i], self.on[i], self.age[i], self.came[i], self.Nf[i], self.wf[i], self.wd[i] = True, band, self.turn, self.turn, n, known, 0
        self.conf[i] = np.minimum(best[a], 1 - 0.12 * level) * (1 if level < 2 else 0.985)
        for q in map(tuple, F.tolist()):
            self.memo.pop(q, None)
        self.last = level
        return len(F)

    def _look(self, M) -> None:
        """Read normals and bands again on the cells M.

        A cell without a neighbour on one of the two axes has no normal and keeps the target it had, often none. Links from there do not
        fit, so `sort_sheets` takes out many of these threads. That is welcome: a walk should not enter anywhere by a thread.
        """
        self.links.known &= ~M
        self.wd[M] = self.wf[M] = 0
        A = np.argwhere(M & self.K)
        q, ok = _normals(self.G, self.K, A)
        ok, q = tuple(A[ok].T), q[ok]
        p = self.G[ok]
        if not len(p):
            return
        f, known = self.F.normals(p, q)
        f[~known] = q[~known]
        m = 0.6 * f + 0.4 * q
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        c, w, _ = self._profile(p, m)
        band = (np.abs(c) <= 4.5) & (w <= 9)
        self.Nf[ok], self.wf[ok], self.Nt[ok], self.wd[ok], self.on[ok] = f, known, m, band, band
        self.T[ok] = p + np.where(band, c, 0)[:, None] * m

    def settle(self, rounds: int, M=None, it: int = 60) -> None:
        for _ in range(rounds):
            M2 = self.K if M is None else M
            self._look(M2)
            _relax(self.G, self.K, np.argwhere(M2), self.T, self.Nt, self.wd, self.Nf, self.wf, float(self.s), it, 0.5, 0.35, 0.03)

    def cut_tears(self, limit: float = 1.45) -> int:
        """Remove cells where two paths arrive on different sheets, on the side reached with less certainty.

        Paths that meet on the same sheet but a little out of step along it are left to `settle`, which spreads the difference.
        """
        K, bad = self.K, np.zeros_like(self.K)
        for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
            e = self.G[a] - self.G[b]
            d = np.linalg.norm(e, axis=-1) / self.s
            n = self.Nf[a] + self.Nf[b]
            off = np.abs((e * n).sum(-1)) / (np.linalg.norm(n, axis=-1) + 1e-9)      # voxels across the sheets
            m = K[a] & K[b] & (((d > limit) & (off > 3)) | (d > 2.5) | (d < 0.2))
            bad[a] |= m & (self.conf[a] <= self.conf[b])
            bad[b] |= m & (self.conf[b] <= self.conf[a])
        if not bad.any():
            return 0
        i, j, h, w = self.seed
        bad = nd.binary_dilation(bad) & K
        bad[i : i + h, j : j + w] = False
        self.closed |= bad
        K[bad] = False
        self._main_piece()
        return int(bad.sum())

    def sort_sheets(self) -> tuple[int, int]:
        """Put every part of the page on the sheet of the seed and open the tears that remain. (cells moved, cells cut)"""
        on = self.on & self.K
        P, n = self.T, self.Nt
        I, J, k, w, R = self.links.get(self.S, P, n, on)
        node = sheets.blocks(on.shape, on, I, J, k, w, R)
        m = sheets.Graph(node, I, J, k, w).solve()[node]
        i, j, h, v = self.seed
        b = np.zeros_like(on)
        b[i : i + h, j : j + v] = True
        if not (b & on).any():
            return 0, 0
        m -= int(np.median(m[(b & on).ravel()]))
        rest = (k != m[J] - m[I]) & (w == 2)                 # these links still cross a tear
        H, W = on.shape
        bad = np.zeros(H * W, bool)
        bad[I[rest & (R == 1)]] = bad[J[rest & (R == 1)]] = True
        far = rest & (R > 1)
        for t in range(1, int(R.max())):                     # cells without a band between the two ends of a longer link
            c = I[far] + (J[far] - I[far]) // int(R.max()) * t
            bad[c[~on.ravel()[c]]] = True
        bad = bad.reshape(H, W) & self.K
        bad[b] = False
        m = m.reshape(H, W)
        near = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
        m = np.where(on, m, m[tuple(near)]) * self.K
        move = (m != 0) & on
        if move.any():
            p, ok = P[move].copy(), np.zeros(int(move.sum()), bool)
            self.S.ensure(self.S.keys(p, 60))
            idx, o = self.S._table()
            sheets._shift(self.S.pool, idx, o, p, n[move], m[move], 45.0, 8.0, ok)
            self.G[move] = p
            gone = np.zeros_like(on)
            gone[move] = ~ok
            self.K[gone | ((m != 0) & ~on)] = False
            self.age[move] = self.turn
        self.closed[:] = False
        self.closed |= bad
        self.K[bad] = False
        self._main_piece()
        return int(move.sum()), int(bad.sum())

    def fill(self, width: int = 16) -> int:
        """Grow into the gaps that cut tears leave, each side on its own, until only the tear itself is open."""
        r, before = width // 2, int(self.K.sum())
        disc = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3
        gap = nd.binary_closing(np.pad(self.K, width), disc)[width:-width, width:-width] & ~self.K
        for _ in range(width):
            K = self.K
            edge = gap & ~K & nd.binary_dilation(K, FULL)
            F = np.argwhere(edge)
            if not len(F):
                break
            gap &= ~edge                                 # one try for each cell
            best, A = np.full(len(F), -1.0), np.zeros_like(F)
            for m in range(4):                           # the surest known neighbour decides which side a cell belongs to
                Q = F + (DI[m], DJ[m])
                inside = ((Q >= 0) & (Q < K.shape)).all(1)
                c = np.full(len(F), -1.0)
                c[inside] = np.where(K[tuple(Q[inside].T)], self.conf[tuple(Q[inside].T)] + 0.5 * self.on[tuple(Q[inside].T)], -1)
                A[c > best] = Q[c > best]
                best = np.maximum(best, c)
            P, n, ok = np.zeros((len(F), 3)), np.zeros((len(F), 3)), np.zeros(len(F), bool)
            _own_side(self.G, K, self.Nf, self.wf, F, A, 4, 2.2, float(self.s), P, n, ok)
            ok &= ((P >= 12) & (P < np.array(self.S.shape) - 12)).all(1)
            ok[ok] = ~self._taken(F[ok], P[ok])
            F, A, P, n = F[ok], A[ok], P[ok], n[ok]
            if not len(F):
                break
            f, known = self.F.normals(P, n)
            known &= (f * n).sum(1) > 0.5
            f[~known] = n[~known]
            c, w, _ = self._profile(P, f)
            band = (np.abs(c) <= 3.5) & (w <= 8)
            far = nd.distance_transform_edt(~(self.on & K))[tuple(F.T)]
            a = band | (far <= 2.3)
            i = tuple(F[a].T)
            self.G[i] = P[a] + np.where(band[a], 0.7 * c[a], 0)[:, None] * f[a]
            self.K[i], self.on[i], self.Nf[i], self.wf[i], self.conf[i], self.age[i] = True, band[a], f[a], known[a], 0.9 * self.conf[tuple(A[a].T)], self.turn + 1
            self.came[i] = self.came[tuple(A[a].T)]
        new = self.K & (self.age > self.turn)
        for _ in range(2):
            self._look(new)
            _relax(self.G, self.K, np.argwhere(new), self.T, self.Nt, self.wd, self.Nf, self.wf, float(self.s), 20, 0.5, 0.35, 0.03, True)
        self._open_tears(new)
        return int(self.K.sum()) - before

    def _open_tears(self, new) -> None:
        """Take out the new cells whose edge crosses a tear, so the two sides stay apart by one cell."""
        for _ in range(3):
            K, bad = self.K, np.zeros_like(self.K)
            for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
                e, n = self.G[a] - self.G[b], self.Nf[a] + self.Nf[b]
                d = np.linalg.norm(e, axis=-1)
                off = np.abs((e * n).sum(-1)) / (np.linalg.norm(n, axis=-1) * d + 1e-9)
                m = K[a] & K[b] & ((d > 1.4 * self.s) | (d < 0.6 * self.s) | (off > 0.45))
                first = new[a] & (~new[b] | (self.conf[a] < self.conf[b]))
                bad[a] |= m & first
                bad[b] |= m & ~first & new[b]
            if not bad.any():
                break
            K[bad] = False
        self._main_piece()

    def _main_piece(self, enough: int = 8):
        """Keep the piece that holds the seed and those that go on from it across a gap of one or two cells."""
        i, j, h, w = self.seed
        L, n = nd.label(self.K)
        if n > 1:
            pair, count = np.unique(_bridges(self.G, L, self.Nf, float(self.s)), return_counts=True)
            a, b = np.divmod(pair[count >= enough], n + 1)
            group = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n + 1, n + 1)), directed=False)[1]
            self.K &= group[L] == group[L[i + h // 2, j + w // 2]]
        self.on &= self.K
        self.wd[~self.K] = self.wf[~self.K] = 0
        self.memo = {}

    def _taken(self, F, P):
        """Which of these new cells would lie where a distant part of the page already is."""
        if self.places is None or not len(F):
            return np.zeros(len(F), bool)
        tree, cells = self.places
        d, k = tree.query(P, distance_upper_bound=NEAR * self.s)
        hit = np.isfinite(d)
        hit[hit] = np.abs(cells[k[hit]] - F[hit]).max(1) > FAR
        return hit

    def _once(self) -> None:
        """Where two distant parts of the page lie in the same place, take out the one that came later."""
        cells, tree, pairs = twice(self.G, self.K, self.s)
        if len(pairs):
            came = nd.median_filter(np.where(self.K, self.came, self.turn), 7)[self.K]      # gaps closed later do not count
            a, b = pairs.T
            i = tuple(cells[np.where(came[a] > came[b], a, b)].T)
            self.K[i], self.twice[i] = False, True
            self._main_piece()
            cells, tree, _ = twice(self.G, self.K, self.s)
        self.places = tree, cells

    def tidy(self, since: int = 0) -> int:
        """Settle what was added since that turn, put it on the right sheet and cut the tears. Returns the number of cells."""
        self.settle(2, self.K & (self.age >= since))
        self.moved = self.sort_sheets()[0]
        if self.moved:
            self.settle(2, self.K & (self.age >= since))
        self.cut_tears()
        self.fill(8)                                     # both sides up to the tear, so the next look still sees across it
        self._once()
        self.memo = {}
        return int(self.K.sum())

    def run(self, turns: int = 8000, area_cm2: float | None = None, log=print):
        t0, before, since, stuck, levels, mark, idle = time.time(), int(self.K.sum()), 0, 0, {}, 0, 0
        cell = (self.s * self.um * 1e-4) ** 2
        for _ in range(turns):
            self.turn += 1
            n = self.grow()
            if not n:                                    # sheets that moved can open new ways
                before, since = self.tidy(since), self.turn - 10
                if before < 1.01 * stuck:
                    break
                stuck = before
                continue
            levels[self.last] = levels.get(self.last, 0) + n
            M = self.K & (self.age >= self.turn - 10)
            if self.turn % 2 == 0:
                self._look(M)
            _relax(self.G, self.K, np.argwhere(M), self.T, self.Nt, self.wd, self.Nf, self.wf, float(self.s), 10, 0.5, 0.35, 0.03)
            total = int(self.K.sum())
            if self.turn - since >= 70 + total // 2000 or total > before * 1.2:       # less often on large pages, where it takes longer
                before, since = self.tidy(since), self.turn - 10
            if log and self.turn % 100 == 0:
                log(f"turn {self.turn}: {total * cell:.2f} cm2, {self.on[self.K].mean():.0%} confirmed, cells per level {dict(sorted(levels.items()))}, {time.time() - t0:.0f} s")
            if area_cm2 and total * cell > area_cm2:
                break
            if self.turn % 100 == 0:
                if total > 1.005 * mark:
                    mark, idle = total, 0
                else:                                    # only crumbs left at the edges, or what is added is cut again
                    idle += 1
                    if idle == 3:
                        break
        for _ in range(4):                               # only what is new or has moved is settled: the rest already lies well
            self.tidy(since)
            since, self.turn = self.turn, self.turn + 1
            if self.moved < 0.002 * self.K.sum():
                break
        self.fill()
        self._once()
        return self

    def report(self) -> dict:
        K, e = self.K, []
        for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
            e.append((np.linalg.norm(self.G[a] - self.G[b], axis=-1) / self.s)[K[a] & K[b]])
        e = np.concatenate(e)
        on = self.S.sample(np.floor(self.G[K] + 0.5)) > 0        # the measure of villa pull request 1906: nearest voxel of the prediction is set
        return {"area_cm2": round(float(K.sum() * (self.s * self.um * 1e-4) ** 2), 2), "confirmed": round(float(self.on[K].mean()), 3), "on_prediction": round(float(on.mean()), 3),
                "stretch_1_50_99": np.percentile(e, [1, 50, 99]).round(3).tolist(), "met_itself_cm2": round(float((self.twice & ~K).sum() * (self.s * self.um * 1e-4) ** 2), 2)}
