"""Random access to a scan that stays online.

A scan is read as bricks of 64 voxels. Bricks come from the open-data bucket, by default from the
losslessly compressed copies (`*.vcd3d.zarr`: zarr 3 shards with vc-delta3d inside), one HTTP range
request per run of neighbouring bricks. Uncompressed or blosc zarr 2 volumes work too, and so do volumes
on another server or on disk. Everything that was fetched is kept in one sqlite file per volume, so a second
run is offline.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
N = 64                                   # brick size
_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_maxsize=2, max_retries=Retry(total=8, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])))
        _local.s = s
    return _local.s


def listdir(prefix: str) -> list[str]:
    """Folders directly below a prefix of the bucket."""
    out, token = [], None
    while True:
        q = {"list-type": 2, "prefix": prefix, "delimiter": "/"}
        if token:
            q["continuation-token"] = token
        t = session().get(BUCKET + "?" + urllib.parse.urlencode(q), timeout=60).text
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", t)
        m = re.search(r"<NextContinuationToken>([^<]+)<", t)
        if not m:
            return out
        token = m.group(1)


def find_volume(scroll: str, key: str = "") -> tuple[str, int, str]:
    """(scan, level of the scan that matches the surface prediction, surface prediction) of a scroll.

    `key` picks one volume when a scroll has several, for example the volume id "20250821151531".
    """
    surf = [p for p in listdir(f"{scroll}/representations/predictions/surfaces/") if p.rstrip("/").endswith(".zarr") and key in p]
    surf = [p for p in surf if "vcd3d" in p] or surf
    if not surf:
        raise SystemExit(f"no surface prediction for {scroll} {key}")
    vol_id = surf[0].split("/")[-2].split("-")[0]
    scans = [p for p in listdir(f"{scroll}/volumes/") if vol_id in p]
    scans = [p for p in scans if "vcd3d" in p] or scans
    level = int(re.search(r"-L(\d)-", surf[0]).group(1))       # predictions of 2.4 um scans were made on level 2, 9.6 um
    return scans[0].rstrip("/"), level, surf[0].rstrip("/")


@nb.njit(parallel=True, fastmath=True, cache=True)
def _trilinear(P, pool, idx, o, out):
    s0, s1, s2 = idx.shape
    for i in nb.prange(P.shape[0]):
        z, y, x = P[i, 0], P[i, 1], P[i, 2]
        out[i] = 0
        if not (z >= 0 and y >= 0 and x >= 0):
            continue
        a, b, c = int(z), int(y), int(x)
        fz, fy, fx = z - a, y - b, x - c
        v = 0.0
        for d in range(2):
            wz = fz if d else 1 - fz
            A = a + d
            ia = (A >> 6) - o[0]
            if ia < 0 or ia >= s0:
                continue
            for e in range(2):
                wy = fy if e else 1 - fy
                B = b + e
                ib = (B >> 6) - o[1]
                if ib < 0 or ib >= s1:
                    continue
                for f in range(2):
                    wx = fx if f else 1 - fx
                    C = c + f
                    ic = (C >> 6) - o[2]
                    if ic < 0 or ic >= s2:
                        continue
                    k = idx[ia, ib, ic]
                    if k >= 0:
                        v += wz * wy * wx * pool[k, A & 63, B & 63, C & 63]
        out[i] = v


@nb.njit(parallel=True, fastmath=True, cache=True)
def _trilinear_bits(P, pool, idx, o, out):
    """The same on a yes/no volume that keeps one bit per voxel."""
    s0, s1, s2 = idx.shape
    for i in nb.prange(P.shape[0]):
        z, y, x = P[i, 0], P[i, 1], P[i, 2]
        out[i] = 0
        if not (z >= 0 and y >= 0 and x >= 0):
            continue
        a, b, c = int(z), int(y), int(x)
        fz, fy, fx = z - a, y - b, x - c
        v = 0.0
        for d in range(2):
            wz = fz if d else 1 - fz
            A = a + d
            ia = (A >> 6) - o[0]
            if ia < 0 or ia >= s0:
                continue
            for e in range(2):
                wy = fy if e else 1 - fy
                B = b + e
                ib = (B >> 6) - o[1]
                if ib < 0 or ib >= s1:
                    continue
                for f in range(2):
                    wx = fx if f else 1 - fx
                    C = c + f
                    ic = (C >> 6) - o[2]
                    if ic < 0 or ic >= s2:
                        continue
                    k = idx[ia, ib, ic]
                    if k >= 0 and (pool[k, A & 63, B & 63, (C & 63) >> 3] >> (7 - (C & 7))) & 1:
                        v += wz * wy * wx
        out[i] = 255 * v


class Bricks:
    """One level of one volume. Points and boxes are in z, y, x voxels of that level.

    `binary` is for yes/no volumes such as a surface prediction: one bit per voxel, 32 kB per brick.
    """

    def __init__(self, path: str, level: int = 0, cache: str | None = None, max_bricks: int = 9000, binary: bool = False):
        self.local = os.path.isdir(path)
        self.url = (path if self.local or path.startswith("http") else BUCKET + path.strip("/")).rstrip("/") + f"/{level}"
        cache = cache or os.environ.get("SHEETWALK_CACHE", os.path.expanduser("~/.cache/sheetwalk"))
        os.makedirs(cache, exist_ok=True)
        m = self._get("zarr.json", missing=(403, 404))
        self.v3 = m is not None
        if self.v3:
            m = json.loads(m)
            codec = m["codecs"][0]
            if codec["name"] != "sharding_indexed" or codec["configuration"]["chunk_shape"] != [N] * 3:
                raise SystemExit(f"{self.url}: zarr 3 without shards of {N} voxel bricks is not supported")
            self.shape, self.big = tuple(m["shape"]), m["chunk_grid"]["configuration"]["chunk_shape"][0]
        else:
            m = self._get(".zarray", missing=(403, 404))
            if m is None:
                raise SystemExit(f"{self.url}: no zarr volume there")
            m = json.loads(m)
            self.shape, self.big, self.sep = tuple(m["shape"]), m["chunks"][0], m.get("dimension_separator", ".")
            if self.big % N or m["dtype"] != "|u1":
                raise SystemExit(f"{self.url}: needs uint8 chunks that are a multiple of {N} voxels")
            import numcodecs
            self.codec = numcodecs.get_codec(m["compressor"]) if m["compressor"] else None
        self.n = self.big // N
        self.db = os.path.join(cache, re.sub(r"\W+", "_", self.url.split("amazonaws.com/")[-1])[-150:] + ".sqlite")
        with sqlite3.connect(self.db) as c:
            c.execute("create table if not exists b(k text primary key, v blob)")
            c.execute("create table if not exists i(k text primary key, v blob)")
        self.binary, self.max, self.used, self.slot = binary, max_bricks, 0, {}
        self.pool = np.zeros((max_bricks, N, N, N // 8 if binary else N), np.uint8)       # taken from the system only when it is filled
        self.ind, self.idx, self.lo = {}, None, None
        self.ex, self.lock, self.received = ThreadPoolExecutor(24), threading.Lock(), 0

    # ---- download

    def _get(self, key: str, first: int | None = None, last: int | None = None, missing=(404,)) -> bytes | None:
        """A file of the volume or the bytes first to last of it (first < 0: its end). None when there is no such file: all zero."""
        if self.local:
            try:
                with open(os.path.join(self.url, *key.split("/")), "rb") as f:
                    if first is not None:
                        f.seek(first, os.SEEK_SET if first >= 0 else os.SEEK_END)
                    return f.read(-1 if last is None else last - first + 1)
            except FileNotFoundError:
                return None
        part = {} if first is None else {"Range": f"bytes={first}" if first < 0 else f"bytes={first}-{last}"}
        r = session().get(f"{self.url}/{key}", headers=part, timeout=120)
        if r.status_code in missing:
            return None
        r.raise_for_status()
        return r.content

    def _index(self, shard):
        if shard not in self.ind:
            k = "/".join(map(str, shard))
            with sqlite3.connect(self.db, timeout=60) as c:
                row = c.execute("select v from i where k=?", (k,)).fetchone()
            if row:
                v = row[0]
            else:
                v = self._get("c/" + k, -(self.n ** 3 * 16 + 4)) or b""
                with self.lock, sqlite3.connect(self.db, timeout=60) as c:
                    c.execute("insert or replace into i values(?,?)", (k, v))
            self.ind[shard] = np.frombuffer(v[: self.n ** 3 * 16], "<u8").reshape(self.n, self.n, self.n, 2) if v else None
        return self.ind[shard]

    def _fetch(self, missing):
        out, by = {}, {}
        for k in missing:
            by.setdefault(tuple(v // self.n for v in k), []).append(k)
        if not self.v3:
            def whole(item):
                big, ks = item
                a = self._get(self.sep.join(map(str, big)))
                if a is None:
                    return [(k, b"") for k in ks]
                self.received += len(a)
                raw = self.codec.decode(a) if self.codec else a
                box = np.frombuffer(raw, np.uint8).reshape((self.big,) * 3)
                import vc_delta3d
                cut = lambda k: np.ascontiguousarray(box[tuple(slice((v % self.n) * N, (v % self.n + 1) * N) for v in k)])
                return [(k, bytes(vc_delta3d.compress_array(cut(k), 1, "fast"))) for k in ks]
            for part in self.ex.map(whole, by.items()):
                out.update(part)
            return out
        list(self.ex.map(self._index, by))
        runs = []
        for shard, ks in by.items():
            ind, rows = self.ind[shard], []
            for k in ks:
                o, l = (2 ** 64 - 1, 0) if ind is None else ind[tuple(v % self.n for v in k)]
                if o == 2 ** 64 - 1 or l == 0:
                    out[k] = b""                       # empty brick
                else:
                    rows.append((int(o), int(l), k))
            run = []
            for r in sorted(rows):
                if run and (r[0] - run[-1][0] - run[-1][1] > 60_000 or r[0] + r[1] - run[0][0] > 3_000_000):
                    runs.append((shard, run))
                    run = []
                run.append(r)
            if run:
                runs.append((shard, run))

        def get(item):
            shard, run = item
            o0, o1 = run[0][0], run[-1][0] + run[-1][1] - 1
            r = self._get("c/" + "/".join(map(str, shard)), o0, o1)
            self.received += len(r)
            return [(k, r[o - o0 : o - o0 + l]) for o, l, k in run]

        for part in self.ex.map(get, runs):
            out.update(part)
        return out

    def ensure(self, keys) -> None:
        """Bring bricks (z, y, x) // 64 into memory."""
        import vc_delta3d
        wanted = [k for k in keys if all(0 <= k[i] * N < self.shape[i] for i in range(3))]
        new = [k for k in wanted if k not in self.slot]
        if not new:
            return
        if self.used + len(new) > self.max:           # full: start again with everything that is asked for now
            self.slot.clear()
            self.used, new = 0, wanted
        have = {}
        with sqlite3.connect(self.db, timeout=60) as c:
            for j in range(0, len(new), 400):
                q = ["/".join(map(str, k)) for k in new[j : j + 400]]
                for k, v in c.execute(f"select k,v from b where k in ({','.join('?' * len(q))})", q):
                    have[tuple(map(int, k.split("/")))] = v
        missing = [k for k in new if k not in have]
        if missing:
            got = self._fetch(missing)
            have.update(got)
            with self.lock, sqlite3.connect(self.db, timeout=60) as c:
                c.executemany("insert or replace into b values(?,?)", [("/".join(map(str, k)), got[k]) for k in missing])
        need = self.used + len(new)
        if need > len(self.pool):
            pool = np.zeros((need, *self.pool.shape[1:]), np.uint8)
            pool[: self.used] = self.pool[: self.used]
            self.pool = pool

        def unpack(item):
            j, k = item
            if not have[k]:
                self.pool[j] = 0
                return
            a = np.frombuffer(vc_delta3d.decompress(bytes(have[k]), N ** 3), np.uint8).reshape(N, N, N)
            self.pool[j] = np.packbits(a > 127, axis=-1) if self.binary else a

        list(self.ex.map(unpack, [(self.used + i, k) for i, k in enumerate(new)]))
        for i, k in enumerate(new):
            self.slot[k] = self.used + i
        self.used, self.idx = need, None

    # ---- reading

    @staticmethod
    def keys(P, margin: float = 1.0):
        """Bricks that contain the points or lie within `margin` voxels of them."""
        def rows(a):                                      # the different rows of a
            a = np.floor(a).astype(np.int64) + 1024
            v = np.unique((a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2])
            return np.stack([v >> 42, (v >> 21) & 0x1FFFFF, v & 0x1FFFFF], 1) - 1024

        u = rows(np.asarray(P) / 16) * 16
        out = rows(np.concatenate([(u - margin + np.array(d) * (16 + 2 * margin)) / N for d in np.ndindex(2, 2, 2)]))
        return list(map(tuple, out[(out >= 0).all(1)].tolist()))

    def _table(self):
        if self.idx is None:
            K = np.array(list(self.slot)) if self.slot else np.zeros((1, 3), int)
            self.lo = K.min(0).astype(np.int64)
            self.idx = np.full(K.max(0) - self.lo + 1, -1, np.int32)
            if self.slot:
                self.idx[tuple((K - self.lo).T)] = np.fromiter(self.slot.values(), np.int32, len(K))
        return self.idx, self.lo

    def sample(self, P, load: bool = True) -> np.ndarray:
        """Trilinear values at points (n, 3). With load=False only bricks already in memory count."""
        P = np.ascontiguousarray(P, np.float64)
        if load:
            self.ensure(self.keys(P))
        idx, lo = self._table()
        out = np.zeros(len(P), np.float32)
        (_trilinear_bits if self.binary else _trilinear)(P, self.pool, idx, lo, out)
        return out

    def brick(self, slot: int) -> np.ndarray:
        a = self.pool[slot]
        return np.unpackbits(a, axis=-1) * np.uint8(255) if self.binary else a

    def box(self, lo, hi) -> np.ndarray:
        lo, hi = np.maximum(np.asarray(lo, int), 0), np.minimum(np.asarray(hi, int), self.shape)
        K = [k for k in np.ndindex(*((hi - 1) // N + 1 - lo // N))]
        K = [tuple(int(v) for v in np.array(k) + lo // N) for k in K]
        self.ensure(K)
        out = np.zeros(hi - lo, np.uint8)
        for k in K:
            st = np.array(k) * N
            a, b = np.maximum(lo, st), np.minimum(hi, st + N)
            out[tuple(map(slice, a - lo, b - lo))] = self.brick(self.slot[k])[tuple(map(slice, a - st, b - st))]
        return out
