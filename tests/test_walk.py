"""Offline tests on a rolled-up sheet made from a formula: 6 turns, 20 voxels apart, dented, with holes."""
import numpy as np
import pytest
import tifffile
from scipy import ndimage as nd

from sheetwalk.agree import agreement
from sheetwalk.bricks import N, Bricks
from sheetwalk.check import check
from sheetwalk.field import Field
from sheetwalk.rows import test_rows as rows_test
from sheetwalk.surface import along, dense, flip, layers, load_tifxyz, regrid, save_tifxyz
from sheetwalk.walk import Walker

PITCH, SIZE = 20.0, 320


def radius(angle, z):
    """Distance of the sheet from the axis at a turning angle that keeps counting over the turns."""
    return 40 + PITCH * angle / (2 * np.pi) + 3 * np.sin(z / 45) + 2 * np.sin(3 * angle + z / 60)


def turn_of(p):
    """Which turn each point lies on, and how far from it (voxels)."""
    z, y, x = np.asarray(p).T
    a, r = np.arctan2(y - SIZE / 2, x - SIZE / 2) % (2 * np.pi), np.hypot(y - SIZE / 2, x - SIZE / 2)
    d = np.stack([r - radius(a + 2 * np.pi * k, z) for k in range(8)])
    k = np.abs(d).argmin(0)
    return k + a / (2 * np.pi), np.take_along_axis(d, k[None], 0)[0]


class Array(Bricks):
    """A volume in memory in place of a scan online."""

    def __init__(self, a, binary=True):
        self.a, self.shape, self.slot, self.used, self.max, self.idx, self.received, self.binary = a, a.shape, {}, 0, 300, None, 0, binary
        self.pool = np.zeros((300, N, N, N // 8 if binary else N), np.uint8)

    def ensure(self, keys):
        for k in keys:
            if k not in self.slot and all(0 <= k[i] * N < self.shape[i] for i in range(3)):
                t = self.a[tuple(slice(v * N, v * N + N) for v in k)]
                self.pool[self.used] = np.packbits(t > 127, axis=-1) if self.binary else t
                self.slot[k] = self.used
                self.used, self.idx = self.used + 1, None


@pytest.fixture(scope="module")
def roll():
    z, y, x = np.mgrid[0:SIZE, 0:SIZE, 0:SIZE].astype(np.float32)
    a, r = np.arctan2(y - SIZE / 2, x - SIZE / 2) % (2 * np.pi), np.hypot(y - SIZE / 2, x - SIZE / 2)
    s = np.zeros((SIZE,) * 3, np.uint8)
    for k in range(6):
        s[np.abs(r - radius(a + 2 * np.pi * k, z)) < 1.8] = 255
    rng = np.random.default_rng(1)
    for c in rng.integers(40, SIZE - 40, (40, 3)):       # holes in the prediction, 24 voxels across
        b = np.s_[c[0] - 12 : c[0] + 12, c[1] - 12 : c[1] + 12, c[2] - 12 : c[2] + 12]
        s[b] = 0
    return s


def test_one_bit_per_voxel_gives_the_same_values(roll):
    P = np.random.default_rng(3).uniform(20, SIZE - 20, (5000, 3))
    a, b = Array(roll, True), Array(roll, False)
    assert np.allclose(a.sample(P), b.sample(P), atol=1e-3)
    assert (a.box([30, 40, 50], [130, 140, 150]) == roll[30:130, 40:140, 50:150]).all()


def test_a_volume_on_disk(roll, tmp_path):
    """Zarr 2 in a local folder: chunks of 64 and of 128 voxels, plain and compressed, some of them missing."""
    import json
    import numcodecs
    P = np.random.default_rng(4).uniform(20, SIZE - 70, (5000, 3))
    for n, codec in ((64, None), (128, numcodecs.Blosc())):
        v = tmp_path / f"v{n}.zarr" / "0"
        v.mkdir(parents=True)
        (v / ".zarray").write_text(json.dumps({"shape": [SIZE] * 3, "chunks": [n] * 3, "dtype": "|u1", "dimension_separator": "/", "compressor": codec and codec.get_config()}))
        for k in np.ndindex(*[-(-SIZE // n)] * 3):
            c = np.zeros((n,) * 3, np.uint8)
            part = roll[tuple(slice(i * n, i * n + n) for i in k)]
            c[tuple(map(slice, part.shape))] = part
            if c.any():
                (v / str(k[0]) / str(k[1])).mkdir(parents=True, exist_ok=True)
                (v / str(k[0]) / str(k[1]) / str(k[2])).write_bytes(codec.encode(c) if codec else c.tobytes())
        assert np.allclose(Bricks(str(v.parent), 0, str(tmp_path / "cache"), binary=True).sample(P), Array(roll).sample(P), atol=1e-3)


def test_stays_on_one_turn(roll):
    S = Array(roll)
    w = Walker(S, Field(S), 36, 60, step=8)
    start = np.array([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.seed_point(start + [0, 3, 0])
    w.run(log=None)
    turns, off = turn_of(w.G[w.K])
    angle = turns - turn_of(start[None])[0]
    assert w.K.mean() > 0.6
    assert np.percentile(np.abs(off), 99) < 2.0
    assert np.abs(angle).max() < 0.75                    # the window is about one turn wide, so nothing may lie further away
    lo, mid, hi = w.report()["stretch_1_50_99"]
    assert 0.9 < lo and abs(mid - 1) < 0.02 and hi < 1.12


def test_neighbour_is_not_mixed_in(roll):
    """Grid neighbours are neighbours on the sheet: no jump of a turn anywhere."""
    S = Array(roll)
    w = Walker(S, Field(S), 36, 60, step=8)
    w.seed_point([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 6 * np.pi, SIZE / 2), SIZE / 2])
    w.run(log=None)
    t = np.full(w.K.shape, np.nan)
    t[w.K] = turn_of(w.G[w.K])[0]
    step = np.abs(np.diff(t, axis=1))
    step = np.minimum(step, np.abs(step - 1)) if np.nanmax(step) > 0.9 else step      # the count itself jumps where the angle passes 0
    assert np.nanmax(step) < 0.08


def test_a_page_is_never_in_one_place_twice():
    """On a closed ring a walk comes back to its start. It must stop there and not go round again."""
    z, y, x = np.mgrid[0:192, 0:192, 0:192].astype(np.float32)
    S = Array(np.where(np.abs(np.hypot(y - 96, x - 96) - 60) < 1.8, 255, 0).astype(np.uint8))
    w = Walker(S, Field(S), 14, 110, step=8)
    w.seed_point([96, 96, 156])
    w.run(log=None)
    around = 2 * np.pi * 60 / 8                          # 47 cells
    assert 0.85 * around < w.K.sum() / 14 < 1.1 * around
    assert w.twice.any()


def test_gaps_are_filled_and_tears_stay_open(roll):
    S = Array(roll)
    w = Walker(S, Field(S), 36, 60, step=8)
    w.seed_point([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.run(log=None)
    there = w.K.copy()
    gap = np.zeros_like(there)
    gap[:, 20:26] = there[:, 20:26]
    w.K[gap] = w.on[gap] = False
    w.K[0, 20:26] = there[0, 20:26]                      # both sides stay in one piece
    w.fill()
    assert (w.K & gap).sum() > 0.9 * gap.sum()
    assert np.percentile(np.abs(turn_of(w.G[w.K & gap])[1]), 95) < 2.5
    w.K[:, 20:26] = w.on[:, 20:26] = False
    w.K[0, 20:26] = there[0, 20:26]
    right = w.K.copy()
    right[:, :26] = False
    n = w.Nf[right]
    w.G[right] += PITCH * n / np.linalg.norm(n, axis=1, keepdims=True)      # the right side now lies on the next turn
    w.fill()
    e = np.linalg.norm(np.diff(w.G, axis=1), axis=-1)[w.K[:, 1:] & w.K[:, :-1]]
    assert np.percentile(e, 99) < 1.45 * 8               # nothing was stretched across


def test_a_part_on_the_next_sheet_is_brought_back(roll):
    S = Array(roll)
    w = Walker(S, Field(S), 36, 60, step=8)
    start = np.array([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.seed_point(start)
    w.run(log=None)
    right = w.K.copy()
    right[:, :42] = False
    n = w.Nf[right]
    w.G[right] += PITCH * n / np.linalg.norm(n, axis=1, keepdims=True)
    w._look(w.K)
    slipped = np.abs(turn_of(w.G[w.K])[0] - turn_of(start[None])[0]).max()
    moved, _ = w.sort_sheets()
    w.settle(1)
    w.cut_tears()
    angle = turn_of(w.G[w.K])[0] - turn_of(start[None])[0]
    assert slipped > 1.2 and moved > 0.8 * right.sum()
    assert np.abs(angle).max() < 0.75 and w.K.mean() > 0.55


def test_walks_from_other_points_find_the_same_sheet(roll):
    S = Array(roll)
    F = Field(S)
    w = Walker(S, F, 36, 60, step=8)
    w.seed_point([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.run(log=None)
    same, other = check(S, F, w.G, w.K, w.on, 8, 9.6, count=3, size=(240, 320), log=None)
    seen = w.K & (same + other > 0)
    assert seen.sum() > 0.6 * w.K.sum() and (same >= other)[seen].mean() > 0.95


def test_a_coarser_grid_from_another_tool():
    a, z = np.meshgrid(np.arange(0, 2, 0.1), np.arange(0, 300, 20.0))         # a bent sheet, 20 voxels between points
    G = np.stack([z + 50, 200 * np.sin(a), 200 * np.cos(a)], -1)
    K = np.ones(a.shape, bool)
    K[3:5, 6:9] = False
    g, k = regrid(G, K, 20, 8)
    assert g.shape[:2] == (35, 48) and np.abs(np.hypot(g[k][:, 1], g[k][:, 2]) - 200).max() < 0.5
    assert abs(np.linalg.norm(np.diff(g, axis=1), axis=-1)[k[:, 1:] & k[:, :-1]].mean() - 8) < 0.1 and 0.85 < k.mean() < 0.98


def test_files_and_layers(tmp_path, roll):
    S = Array(roll)
    w = Walker(S, Field(S), 30, 30, step=8)
    w.seed_point([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.run(log=None)
    save_tifxyz(tmp_path / "s", w.G, w.K, 8, 9.362, note="test")
    G, K, step, meta = load_tifxyz(tmp_path / "s")
    assert step == 8 and meta["note"] == "test" and (K == w.K).all() and np.abs(G[K] - w.G[w.K]).max() < 1e-2
    save_tifxyz(tmp_path / "t", w.G, w.K, 8, 9.6, level=2)          # grown on level 2 of a finer scan
    x, z = (tifffile.imread(tmp_path / "t" / f"{k}.tif") for k in "xz")
    assert np.allclose(x[w.K], 4 * w.G[w.K][:, 2] + 1.5, atol=1e-2) and (z[~w.K] == -1).all()
    G, K, step, meta = load_tifxyz(tmp_path / "t")
    assert step == 8 and meta["scale"] == [1 / 32, 1 / 32] and meta["grid_um"] == 9.6 and np.abs(G[K] - w.G[w.K]).max() < 1e-2
    G, K = w.G, w.K
    st, M = layers(S, G, K, 8, half=6)
    assert st.shape == (13, 233, 233) and st[6][M].mean() > 180 > 40 > st[0][M].mean()
    n0, n1 = dense(G, K, 8)[1], dense(*flip(G, K), 8)[1]
    assert np.allclose(n0[116, 116], -n1[116, 116], atol=0.05)


def test_check_on_the_scan_sees_a_cut_through_the_layers(roll):
    S = Array(roll)
    w = Walker(S, Field(S), 30, 30, step=8)
    w.seed_point([SIZE / 2, SIZE / 2 + radius(np.pi / 2 + 4 * np.pi, SIZE / 2), SIZE / 2])
    w.run(log=None)
    scan = Array(nd.gaussian_filter(roll.astype(np.float32), 1).astype(np.uint8), binary=False)
    assert along(scan, w.G, w.K) > 0.9
    z, y = np.meshgrid(np.arange(40, 280, 8.0), np.arange(SIZE / 2 + 45, SIZE / 2 + 150, 8.0), indexing="ij")
    assert along(scan, np.stack([z, y, np.full_like(z, SIZE / 2)], -1), np.ones(z.shape, bool)) < 0.1      # through the axis of the roll


def test_rows_tell_lines_from_noise():
    rng, um = np.random.default_rng(2), 9.362
    layer = np.repeat(rng.integers(0, 255, (2400, 1)), 2400, 1).astype(np.uint8)
    M, line, noise = np.ones((2400, 2400), bool), np.zeros((2400, 2400), np.float32), np.zeros((2400, 2400), np.float32)
    for y in range(300, 2400, 640):
        for x in range(100, 2300, 330):
            q = y + int(rng.normal(0, 40))
            line[q : q + 60, x : x + 60] = 1
    for y, x in rng.integers(0, 2300, (28, 2)):
        noise[y : y + 60, x : x + 60] = 1
    a, b = rows_test(line, layer, M, um, trials=1000), rows_test(noise, layer, M, um, trials=1000)
    assert a["p"] < 0.005 and abs(a["pitch_mm"] - 640 * um / 1000) < 0.3
    assert b["p"] > 0.02


def test_two_readers_agree_only_on_shared_strokes():
    rng = np.random.default_rng(4)

    def strokes(n):
        a = np.zeros((1200, 1800), np.float32)
        for y, x in np.stack([rng.integers(0, 1100, n), rng.integers(0, 1700, n)], 1):
            a[y : y + 40, x : x + 90] = 1
        return a

    M, shared = np.ones((1200, 1800), bool), strokes(25)
    same = agreement(np.maximum(shared, strokes(10)), np.maximum(shared, strokes(10)), M, 9.6)
    other = agreement(strokes(30), strokes(30), M, 9.6)
    assert same["r"] > 0.5 > same["moved_largest"]
    assert other["r"] < 0.25
