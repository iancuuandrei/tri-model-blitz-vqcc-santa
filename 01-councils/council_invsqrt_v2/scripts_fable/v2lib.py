# SPDX-License-Identifier: Apache-2.0
"""Shared helpers, Fable chair, Council #6 Round 1.  CPU only, one thread, peak RSS < 250 MB.

- exact verifier reference (target, tol) for every x, memory-mapped (same integers as
  verify_submission_invsqrt.reference_values: r = isqrt(2^130 // x), target = (r+1)>>1, tol = r>>25)
- chunk iterator giving x, k, n (n = x * 4^k in [2^20, 2^22))
- exact uint64 phase check (verifier arithmetic) and the verifier's rotation price
- bit-packed reversible gate simulator with Gidney temporary ANDs (HMR uncompute = 0 Toffoli)
"""
import json
import math
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

MAX_X = 3133452
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CH = 1 << 18
TOLREL = 2.0 ** -24


_REF = None


def reference():
    """one shared read-only mapping (several mappings of the same file each count in the working set)"""
    global _REF
    if _REF is None:
        _REF = _reference()
    return _REF


def _reference():
    ft, fo = CACHE / "target_u64.npy", CACHE / "tol_i64.npy"
    if not (ft.exists() and fo.exists()):
        CACHE.mkdir(exist_ok=True)
        tgt = np.empty(MAX_X, dtype=np.uint64)
        tol = np.empty(MAX_X, dtype=np.int64)
        for i in range(MAX_X):
            r = math.isqrt((1 << 130) // (i + 1))
            tgt[i] = ((r + 1) >> 1) & ((1 << 64) - 1)
            tol[i] = r >> 25
        np.save(ft, tgt)
        np.save(fo, tol)
    return np.load(ft, mmap_mode="r"), np.load(fo, mmap_mode="r")


def chunks(step=CH):
    """yield (lo, x, k, n) with x int64 in [lo+1, ...], n = x << 2k in [2^20, 2^22)."""
    for lo in range(0, MAX_X, step):
        x = np.arange(lo + 1, min(lo + step, MAX_X) + 1, dtype=np.int64)
        n = x.copy()
        k = np.zeros(len(x), dtype=np.int64)
        for _ in range(10):
            m = n < (1 << 20)
            n[m] <<= 2
            k += m
        yield lo, x, k, n


def isqrt_vec(n):
    s = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
    s = np.where(s * s > n, s - 1, s)
    s = np.where((s + 1) * (s + 1) <= n, s + 1, s)
    return s


def c_rot(n_rot, margin, t_direct=0.0):
    """Verifier price in Toffoli equivalents; margin in units of 2^-64 turn."""
    if margin <= 0 or n_rot <= 0:
        return float("inf")
    eps = math.pi * margin / 2.0 ** 64 / n_rot
    return (t_direct + n_rot * (0.56 * math.log2(1 / eps) + 5.3)) / 4


class ExactCheck:
    """Accumulates the exact verifier comparison for a phase given as uint64 units of 2^-64 turn."""

    def __init__(self):
        self.tgt, self.tol = reference()
        self.margin = 1 << 62
        self.fails = 0
        self.worst = 0.0
        self.xw = 0

    def add(self, lo, theta_u64):
        m = len(theta_u64)
        t = np.asarray(self.tgt[lo:lo + m])
        a = np.asarray(self.tol[lo:lo + m])
        err = (theta_u64.astype(np.uint64) - t).view(np.int64)
        used = np.abs(err)
        sl = a - used
        self.fails += int((sl < 0).sum())
        i = int(np.argmin(sl))
        if int(sl[i]) < self.margin:
            self.margin = int(sl[i])
            self.xw = lo + 1 + i
        r = float((used / np.maximum(a, 1)).max())
        self.worst = max(self.worst, r)

    def result(self, n_rot=None, t_direct=0.0):
        d = dict(fails=self.fails, margin=self.margin, worst_err_over_tol=round(self.worst, 5), x_min=self.xw)
        if n_rot:
            d["n_rot"] = n_rot
            d["c_rot"] = round(c_rot(n_rot, self.margin, t_direct), 3) if self.fails == 0 else None
        return d


def rel_err_units(approx, k, n):
    """float: (approx * sqrt(n) / 2^k - 1) / 2^-24 for approx ~ 2^k / sqrt(n) (double precision is
    2^-29 of the tolerance, enough for truncation-error sweeps; finalists use ExactCheck)."""
    return (approx * np.sqrt(n.astype(np.float64)) / np.exp2(k.astype(np.float64)) - 1.0) / TOLREL


def rss_mb():
    try:
        import psutil
        p = psutil.Process()
        mi = p.memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1)
    except Exception:
        return -1.0


def dump(name, obj):
    obj = dict(obj)
    obj["peak_rss_mb"] = rss_mb()
    with open(HERE / name, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"[{name}] peak RSS {obj['peak_rss_mb']} MB", flush=True)


# ---------------------------------------------------------------------------------------------
# Bit-packed reversible simulator.  One uint64 word column per wire, one bit per test input.
# Costs follow the verifier: CCX / CCZ / CSWAP executed = 1.  A temporary AND computed into a
# clean wire costs 1; its measurement-based uncompute (HMR + classically controlled CZ) costs 0.
# and_un() asserts the wire really equals a&b at that moment and that a, b are what the CZ would
# read, i.e. the uncompute is legal for every input.
# ---------------------------------------------------------------------------------------------
class Sim:
    def __init__(self, nwires, ninputs):
        self.N = ninputs
        self.W = (ninputs + 63) // 64
        self.w = np.zeros((nwires, self.W), dtype=np.uint64)
        self.tof = 0.0
        self.cost = {}
        self.tag = "-"
        self.peak_live = 0

    def load(self, wire, bits_bool):
        pad = np.zeros(self.W * 64, dtype=np.uint8)
        pad[: self.N] = bits_bool
        self.w[wire] = np.packbits(pad, bitorder="little").view(np.uint64)

    def get(self, wire):
        return np.unpackbits(self.w[wire].view(np.uint8), bitorder="little")[: self.N].astype(bool)

    def value(self, wires, dtype=np.int64):
        v = np.zeros(self.N, dtype=dtype)
        for i, q in enumerate(wires):
            v |= self.get(q).astype(dtype) << dtype(i)
        return v

    def _c(self, c=1.0):
        self.tof += c
        self.cost[self.tag] = self.cost.get(self.tag, 0.0) + c

    def x(self, t):
        self.w[t] = ~self.w[t]

    def cx(self, c, t):
        self.w[t] ^= self.w[c]

    def ccx(self, a, b, t):
        self.w[t] ^= self.w[a] & self.w[b]
        self._c()

    def and_c(self, a, b, t):
        assert not self.nonzero(t), f"AND target {t} not clean"
        self.w[t] ^= self.w[a] & self.w[b]
        self._c()

    def and_un(self, a, b, t):
        chk = self.w[t] ^ (self.w[a] & self.w[b])
        assert not self._any(chk), f"illegal HMR uncompute on wire {t}"
        self.w[t][:] = 0

    def cswap(self, c, a, b):
        d = (self.w[a] ^ self.w[b]) & self.w[c]
        self.w[a] ^= d
        self.w[b] ^= d
        self._c()

    def _any(self, col):
        if self.N % 64:
            col = col.copy()
            col[-1] &= np.uint64((1 << (self.N % 64)) - 1)
        return bool(col.any())

    def nonzero(self, t):
        return self._any(self.w[t])
