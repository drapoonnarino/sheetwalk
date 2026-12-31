"""Which sheet is each part of a page on? Settled for the whole page at once.

A walk decides step by step and can slip onto the next sheet, for example where two sheets touch. Locally nothing looks
wrong then. But seen from a few cells away the slip shows: follow the band of the prediction from one cell to the place of
another, and it arrives one sheet above or below. Along a slip these links form a line that ends somewhere on the page, so
going around its end leads to another sheet than going across. The way out is that of phase unwrapping: give every cell a
whole number, the sheets it has to move, so that the links fit as well as possible. Then the tears that remain are as short
as possible. The best numbers are found exactly, by a series of minimum cuts.
"""
from __future__ import annotations

import numba as nb
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

LOST = 99


@nb.njit(cache=True)
def _bit(pool, idx, o, z, y, x):
    """The prediction at the nearest voxel."""
    if z < 0 or y < 0 or x < 0:
        return False
    a, b, c = int(z + 0.5), int(y + 0.5), int(x + 0.5)
    i, j, k = (a >> 6) - o[0], (b >> 6) - o[1], (c >> 6) - o[2]
    if i < 0 or j < 0 or k < 0 or i >= idx.shape[0] or j >= idx.shape[1] or k >= idx.shape[2]:
        return False
    s = idx[i, j, k]
    return s >= 0 and (pool[s, a & 63, b & 63, (c & 63) >> 3] >> (7 - (c & 7))) & 1 == 1


@nb.njit(cache=True)
def _centre(pool, idx, o, p0, p1, p2, n0, n1, n2, reach, wide):
    """Offset of the middle of the nearest band along the normal and its width, 0 when there is none within reach."""
    m = int(wide * 2) + 2
    for a in range(int(reach * 2) + 1):
        for s in (0.5, -0.5):
            if not _bit(pool, idx, o, p0 + a * s * n0, p1 + a * s * n1, p2 + a * s * n2):
                continue
            hi = lo = a
            while hi - a < m and _bit(pool, idx, o, p0 + (hi + 1) * s * n0, p1 + (hi + 1) * s * n1, p2 + (hi + 1) * s * n2):
                hi += 1
            if a == 0:
                while -lo < m and _bit(pool, idx, o, p0 + (lo - 1) * s * n0, p1 + (lo - 1) * s * n1, p2 + (lo - 1) * s * n2):
                    lo -= 1
            c = (hi + lo) / 2 * s
            if abs(c) <= reach:
                return c, (hi - lo + 1) * 0.5
            if a == 0:
                return 0.0, 0.0
    return 0.0, 0.0


@nb.njit(parallel=True, cache=True)
def _follow(pool, idx, o, P, Nn, I, J, step, reach, wide, out):
    """Follow the band from cell I to the place of cell J. out: 0 when it arrives on J, 1 on the next band along the normal, ..."""
    for q in nb.prange(len(I)):
        i, j = I[q], J[q]
        p0, p1, p2, n0, n1, n2, e0, e1, e2 = P[i, 0], P[i, 1], P[i, 2], Nn[i, 0], Nn[i, 1], Nn[i, 2], P[j, 0], P[j, 1], P[j, 2]
        out[q], last, ok = LOST, 1e9, True
        for t in range(40):
            d0, d1, d2 = e0 - p0, e1 - p1, e2 - p2
            s = d0 * n0 + d1 * n1 + d2 * n2
            d0, d1, d2 = d0 - s * n0, d1 - s * n1, d2 - s * n2                      # towards J, along the sheet
            l = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            if l < 1.0 or l > last - 0.1:
                break
            last, k = l, min(step, l) / l
            r0, r1, r2 = p0 + k * d0, p1 + k * d1, p2 + k * d2
            f, w = _centre(pool, idx, o, r0, r1, r2, n0, n1, n2, reach, wide)
            if w == 0 or w > wide:                                                  # a hole, or sheets that run into each other
                ok = False
                break
            r0, r1, r2 = r0 + f * n0, r1 + f * n1, r2 + f * n2
            u0, u1, u2 = r0 - p0, r1 - p1, r2 - p2
            g = np.sqrt(u0 * u0 + u1 * u1 + u2 * u2) + 1e-9
            h = 0.5 * (n0 * u0 + n1 * u1 + n2 * u2) / g                              # the normal leans with the way it came
            n0, n1, n2 = n0 - h * u0 / g, n1 - h * u1 / g, n2 - h * u2 / g
            g = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            n0, n1, n2, p0, p1, p2 = n0 / g, n1 / g, n2 / g, r0, r1, r2
        if not ok:
            continue
        d0, d1, d2 = e0 - p0, e1 - p1, e2 - p2
        x = -(d0 * (n0 + Nn[j, 0]) + d1 * (n1 + Nn[j, 1]) + d2 * (n2 + Nn[j, 2]))   # above or below J
        l = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        m, bands, was = max(int(l * 2), 1), 0, True
        for t in range(min(m, 80_000) + 1):                                          # farther out no scan goes on
            b = _bit(pool, idx, o, p0 + t / m * d0, p1 + t / m * d1, p2 + t / m * d2)
            bands += b and not was
            was = b
        if bands:
            out[q] = bands if x > 0 else -bands
        elif l < 4:
            out[q] = 0


@nb.njit(parallel=True, cache=True)
def _shift(pool, idx, o, P, Nn, m, far, wide, ok):
    """Move each point m bands along its normal."""
    for q in nb.prange(len(P)):
        s, a, inside, n, start = (1.0 if m[q] > 0 else -1.0), 0.0, True, 0, 0.0
        ok[q] = m[q] == 0
        while not ok[q] and a < far * abs(m[q]):
            b = _bit(pool, idx, o, P[q, 0] + s * a * Nn[q, 0], P[q, 1] + s * a * Nn[q, 1], P[q, 2] + s * a * Nn[q, 2])
            if b and not inside:
                n, start = n + 1, a
            if inside and not b and n == abs(m[q]):
                if a - start > wide:
                    break
                c = s * (start + a - 0.5) / 2
                P[q, 0], P[q, 1], P[q, 2], ok[q] = P[q, 0] + c * Nn[q, 0], P[q, 1] + c * Nn[q, 1], P[q, 2] + c * Nn[q, 2], True
            inside, a = b, a + 0.5


class Links:
    """Links between cells 1 and 3 steps apart, along rows, columns and diagonals. Those between unchanged cells are kept."""

    WAYS = [(a * r, b * r, r) for r in (1, 3) for a, b in ((0, 1), (1, 0), (1, 1), (1, -1))]

    def __init__(self, H: int, W: int):
        self.known = np.zeros((H, W), bool)              # cells that have not changed since the links were made
        self.k, self.w = np.zeros((len(self.WAYS), H, W), np.int8), np.full((len(self.WAYS), H, W), -1, np.int8)

    def get(self, S, P, n, on, step: float = 2.0, reach: float = 2.0, wide: float = 8.0):
        """(I, J, k, weight, cells apart): seen from cell I, the sheet of I lies k sheets above cell J. Weight 2 when both ways say so."""
        H, W = on.shape
        num, new, have = np.arange(H * W).reshape(H, W), [], []
        for q, (a, b, r) in enumerate(self.WAYS):
            u, v = np.s_[: H - a, max(0, -b) : W - max(0, b)], np.s_[a:, max(0, b) : W + min(0, b)]
            k = on[u] & on[v]
            self.w[q][u][~(self.known[u] & self.known[v])] = -1
            i, j = num[u][k], num[v][k]
            have.append((q, i, j, np.full(len(i), r)))
            stale = self.w[q].ravel()[i] < 0
            new.append((np.full(int(stale.sum()), q), i[stale], j[stale]))
        self.known[:] = True
        Q, I, J = (np.concatenate(x) for x in zip(*new))
        if len(I):
            p, m, x, y = P.reshape(-1, 3), n.reshape(-1, 3), np.zeros(len(I), np.int64), np.zeros(len(I), np.int64)
            S.ensure(S.keys(p[np.unique(np.concatenate([I, J]))], 40))
            idx, o = S._table()
            _follow(S.pool, idx, o, p, m, I, J, step, reach, wide, x)
            _follow(S.pool, idx, o, p, m, J, I, step, reach, wide, y)
            y = np.where(y == LOST, LOST, -y)
            k, w = np.where(x == LOST, y, x), np.where((x == LOST) & (y == LOST), 0, 1)
            both = (x != LOST) & (y != LOST)
            w[both] = np.where((x == y) | (x == 0) | (y == 0), 2, 0)[both]
            k[both & (x == 0)] = y[both & (x == 0)]      # where a sheet splits, the way back from either branch leads to the same
            self.k.reshape(len(self.WAYS), -1)[Q, I] = np.where(w > 0, k, 0)       # sheet, but the way forth tells which of the two goes on
            self.w.reshape(len(self.WAYS), -1)[Q, I] = w
        I, J, R = (np.concatenate([h[c] for h in have]) for c in (1, 2, 3))
        k = np.concatenate([self.k[h[0]].ravel()[h[1]] for h in have]).astype(np.int64)
        return I, J, k, np.concatenate([self.w[h[0]].ravel()[h[1]] for h in have]).astype(np.int64), R


def blocks(shape, on, I, J, k, w, R, sizes=(8, 4, 2)) -> np.ndarray:
    """One node for each block of cells that all lie on one sheet, one for each other cell. Makes the cuts much faster."""
    H, W = shape
    y, x = np.divmod(np.arange(H * W), W)
    node, first = np.full(H * W, -1), 0
    near = R == 1
    I, J, fine = I[near], J[near], (k[near] == 0) & (w[near] == 2)
    for size in sizes:
        b = (y // size) * (W // size + 1) + x // size
        n = int(b.max()) + 1
        inside = b[I] == b[J]
        good = (np.bincount(b, on.ravel(), n) == size * size) & (np.bincount(b[I[inside]], fine[inside], n) == 2 * size * (size - 1) + 2 * (size - 1) ** 2)
        node = np.where((node < 0) & good[b], first + b, node)
        first += n
    node = np.where(node < 0, first + np.arange(H * W), node)
    return np.unique(node, return_inverse=True)[1].reshape(-1)


def _minimum_cut(tail, head, capacity, n: int, source: int, sink: int):
    """(value, nodes on the side of the source). With ortools when it is installed, which is several times faster on large pages."""
    group = np.zeros(n, bool)
    try:
        from ortools.graph.python.max_flow import SimpleMaxFlow
    except ImportError:
        g = csr_matrix((capacity.astype(np.int32), (tail, head)), shape=(n, n))
        flow = maximum_flow(g, source, sink)
        rest = g - flow.flow
        rest.data = np.maximum(rest.data, 0)
        rest.eliminate_zeros()
        group[breadth_first_order(rest, source, return_predecessors=False)] = True
        return int(flow.flow_value), group
    s = SimpleMaxFlow()
    s.add_arcs_with_capacity(tail, head, capacity)
    s.solve(source, sink)
    group[s.get_source_side_min_cut()] = True
    return int(s.optimal_flow()), group


class Graph:
    """The links between nodes, summed up. `m` holds the whole numbers found so far."""

    def __init__(self, node, I, J, k, w, limit: int = 3):
        use = (w > 0) & (np.abs(k) <= limit) & (node[I] != node[J])
        n, a, b, k, w = int(node.max()) + 1, node[I[use]].astype(np.int64), node[J[use]].astype(np.int64), k[use], w[use]
        turn = a > b
        a, b, k = np.where(turn, b, a), np.where(turn, a, b), np.where(turn, -k, k)
        key, inv = np.unique((a * n + b) * 8 + k + limit, return_inverse=True)
        self.w = np.bincount(inv.reshape(-1), w, len(key)).astype(np.int64)
        self.k, self.a, self.b, self.n, self.m = key % 8 - limit, key // 8 // n, key // 8 % n, n, np.zeros(n, np.int64)

    def cost(self, m) -> int:
        return int((self.w * np.abs(m[self.b] - m[self.a] - self.k)).sum())

    def cut(self, sign: int):
        """The group of nodes to move by `sign` sheets that shortens the tears most, and by how much the cost changes."""
        n, a, b, w = self.n, self.a, self.b, self.w
        d = sign * (self.m[b] - self.m[a] - self.k)
        up, dn, z = d >= 1, d <= -1, d == 0
        u = (np.bincount(b[up], w[up], n) - np.bincount(a[up], w[up], n) - np.bincount(b[dn], w[dn], n) + np.bincount(a[dn], w[dn], n)).astype(np.int64)
        go, stay = np.flatnonzero(u < 0), np.flatnonzero(u > 0)
        if not len(go):
            return np.zeros(n, bool), 0
        r = np.concatenate([np.full(len(go), n), stay, a[z], b[z]]).astype(np.int32)
        c = np.concatenate([go, np.full(len(stay), n + 1), b[z], a[z]]).astype(np.int32)
        v = np.concatenate([-u[go], u[stay], w[z], w[z]]).astype(np.int64)
        value, group = _minimum_cut(r, c, v, n + 2, n, n + 1)
        return group[:n], value + int(u[go].sum())

    def solve(self):
        """Whole numbers with m[J] - m[I] = k for as much of the weight as possible: move any group by one sheet while that helps."""
        sign, still = 1, 0
        while still < 2:
            group, change = self.cut(sign)
            if change < 0:
                self.m, still = self.m + sign * group, 0
            else:
                sign, still = -sign, still + 1
        return self.m
