"""Shared exact reference + pricing for the zero-division reinvention study.

Everything here mirrors data/official/verifiers/invsqrt/verify_submission_invsqrt.py
(read-only reference): target/tol in units of 2^-64 turns, rotation pricing, score.
CPU only, < 100 MB.
"""
import math, os
import numpy as np

MAX_X = 3 * (2**10 - 2) ** 2          # 3,133,452
HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(HERE, "ref_cache.npz")


def reference():
    """(target, tol) uint64 arrays indexed by x-1, exactly as the official verifier."""
    if os.path.exists(_CACHE):
        z = np.load(_CACHE)
        return z["target"], z["tol"]
    num = 1 << 130
    rs = [math.isqrt(num // x) for x in range(1, MAX_X + 1)]
    target = np.array([((r + 1) >> 1) & ((1 << 64) - 1) for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    np.savez_compressed(_CACHE, target=target, tol=tol)
    return target, tol


CHUNK = 1 << 19


class MarginAcc:
    """Streaming min_x (tol - |err|) in 2^-64 turn units, worst x and worst |err|/tol."""

    def __init__(self, target, tol):
        self.target, self.tol = target, tol
        self.slack, self.worst_x, self.ratio = float("inf"), 0, 0.0

    def add(self, theta, start):
        tg = self.target[start:start + len(theta)]
        tl = self.tol[start:start + len(theta)].astype(np.float64)
        used = np.abs((theta.astype(np.uint64) - tg).view(np.int64)).astype(np.float64)
        slack = tl - used
        i = int(np.argmin(slack))
        if slack[i] < self.slack:
            self.slack, self.worst_x = float(slack[i]), start + i + 1
        self.ratio = max(self.ratio, float((used / tl).max()))

    def result(self):
        return self.slack, self.worst_x, self.ratio


def margin_units(theta_units, target, tol):
    """min_x (tol - |err|) in 2^-64 turn units (negative => FAIL), worst x, worst ratio."""
    acc = MarginAcc(target, tol)
    for a in range(0, len(theta_units), CHUNK):
        acc.add(theta_units[a:a + CHUNK], a)
    return acc.result()


def word_margin(word, e, Br, target, tol):
    """Margin of the phase  word * 2^-Br * 2^-e  turns (word, e integer arrays)."""
    acc = MarginAcc(target, tol)
    for a in range(0, len(word), CHUNK):
        w = word[a:a + CHUNK].astype(np.uint64)
        sh = (64 - Br - e[a:a + CHUNK]).astype(np.uint64)
        acc.add(w << sh, a)
    return acc.result()


def rot_toffoli_eq(n_rot, margin_units_, n_t=0):
    """Toffoli-equivalents of n_rot arbitrary rotations + n_t direct T gates."""
    if n_rot == 0:
        return n_t / 4.0
    if margin_units_ <= 0:
        return float("inf")
    eps = math.pi * margin_units_ / 2**64 / n_rot
    return (n_t + n_rot * (0.56 * math.log2(1 / eps) + 5.3)) / 4.0


def normalise(xs):
    """x = 2^L (1 + f/2^21), L in 0..21.  Returns (L, f) as int32; f is a 21-bit fraction."""
    xs = np.asarray(xs, dtype=np.int32)
    L = np.zeros(len(xs), dtype=np.int32)
    for b in range(1, 22):
        L += (xs >> b) > 0
    f = np.empty(len(xs), dtype=np.int32)
    for a in range(0, len(xs), CHUNK):
        sl = slice(a, a + CHUNK)
        f[sl] = (xs[sl].astype(np.int64) << (21 - L[sl])) - (1 << 21)
    return L, f


def mantissa(L, f):
    """g = (2^s (1 + f/2^21))^(-1/2) in (1/2, 1] for a chunk of (L, f)."""
    return (np.exp2(L & 1) * (1.0 + f / 2.0 ** 21)) ** -0.5


def all_x():
    return np.arange(1, MAX_X + 1, dtype=np.int32)


# Certified stage prices of the current record chassis (round trip, expected Toffolis).
RECORD = dict(Q=36, T=1476.25, score=61604.70)
V30 = dict(Q=36, T=1388.65625, rot=239.1, score=58583.97)
NORM_CREDIT = 83.78      # V30-grade NORM round trip (46 / 37.78)
END_CREDIT = 126.0       # V30-grade END round trip
