# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Fable chair's Round 2 scripts (CPU only, one thread, < 350 MB).

- exact verifier reference (target, tol) for all x, cached as .npy
- lut_lp(): full-domain max-margin angle fit for ANY set of R <= 44 Boolean rotation masks,
  evaluated exactly in integers modulo 2^61 (phases modulo one eighth of a turn, i.e. the
  Clifford+T part is free, as in the verifier's pricing).  Cutting planes with HiGHS; the
  returned margin is the exact integer margin of the rounded angles on all 3,133,452 inputs.
"""
import math
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.optimize import linprog

MAX_X = 3133452
MOD61 = 1 << 61
MASK61 = MOD61 - 1
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
CH = 1 << 19


def load_reference():
    CACHE.mkdir(exist_ok=True)
    ft, fo = CACHE / "target_u64.npy", CACHE / "tol_i64.npy"
    if not (ft.exists() and fo.exists()):
        tgt = np.empty(MAX_X, dtype=np.uint64)
        tol = np.empty(MAX_X, dtype=np.int64)
        for i in range(MAX_X):
            r = math.isqrt((1 << 130) // (i + 1))
            tgt[i] = ((r + 1) >> 1) & ((1 << 64) - 1)
            tol[i] = r >> 25
        np.save(ft, tgt)
        np.save(fo, tol)
    return np.load(ft), np.load(fo)


def norm_k_n():
    x = np.arange(1, MAX_X + 1, dtype=np.int32)
    k = np.zeros(MAX_X, dtype=np.int8)
    for _ in range(10):
        lo = x < (1 << 20)
        x[lo] <<= 2
        k += lo
    return k, x


def root_d(n, m):
    a = (n >> (20 - 2 * m)).astype(np.int64)
    q = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    q = np.where(q * q > a, q - 1, q)
    q = np.where((q + 1) * (q + 1) <= a, q + 1, q)
    return (2 * q + 1).astype(np.int32)


def c_rot(n_rot, margin, t_direct=0.0):
    if margin <= 0:
        return float("inf")
    eps = math.pi * margin / 2.0**64 / n_rot
    return (t_direct + n_rot * (0.56 * math.log2(1 / eps) + 5.3)) / 4


def _luts(angs, R):
    out = []
    idx = np.arange(1 << 11, dtype=np.int64)
    for s in range(0, R, 11):
        lut = np.zeros(1 << 11, dtype=np.uint64)
        for b in range(min(11, R - s)):
            lut[((idx >> b) & 1) == 1] += np.uint64(int(angs[s + b]) & MASK61)
        out.append(lut & np.uint64(MASK61))
    return out


def _slack(ctrl, luts, tgt61, tol, out):
    """out[:] = tol - |phase - target| (signed, modulo 2^61), exact int64."""
    n = len(ctrl)
    for st in range(0, n, CH):
        c = ctrl[st:st + CH]
        ph = np.zeros(len(c), dtype=np.uint64)
        for i, lut in enumerate(luts):
            ph += lut[((c >> np.uint64(11 * i)) & np.uint64(2047)).astype(np.int64)]
        dif = ((ph - tgt61[st:st + CH]) & np.uint64(MASK61)).astype(np.int64)
        dif[dif >= (1 << 60)] -= MOD61
        out[st:st + CH] = dif


def lut_lp(ctrl, R, nom, tgt61, tol, max_iter=60, verbose=False):
    """ctrl: uint64 masks (bit b = control of rotation b); nom: R nominal integer angles mod 2^61."""
    n = len(ctrl)
    dif = np.empty(n, dtype=np.int64)
    _slack(ctrl, _luts(nom, R), tgt61, tol, dif)          # nominal signed error
    work = np.abs(dif)
    np.subtract(tol, work, out=work)
    raw = int(work.min())
    act = set(np.argpartition(work, 5000)[:5000].tolist())
    act.update(range(0, n, max(1, n // 1200)))
    act.update(range(0, 256))
    scale = 1e8
    best = None
    for it in range(max_iter):
        idx = np.fromiter(sorted(act), dtype=np.int64)
        ca = ctrl[idx]
        B = np.empty((len(idx), R + 1))
        for b in range(R):
            B[:, b] = ((ca >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        B[:, R] = 1.0
        d0 = dif[idx].astype(np.float64) / scale
        ta = tol[idx].astype(np.float64) / scale
        A = np.vstack([B, B])
        A[len(idx):, :R] *= -1.0
        cobj = np.zeros(R + 1)
        cobj[-1] = -1.0
        res = linprog(cobj, A_ub=A, b_ub=np.concatenate([ta - d0, ta + d0]),
                      bounds=[(-1e5, 1e5)] * R + [(None, None)], method="highs")
        del A, B
        if not res.success:
            break
        t_lp = res.x[-1] * scale
        cand = [(int(nom[b]) + int(round(res.x[b] * scale))) & MASK61 for b in range(R)]
        _slack(ctrl, _luts(cand, R), tgt61, tol, work)
        np.abs(work, out=work)
        np.subtract(tol, work, out=work)
        mn = int(work.min())
        if best is None or mn > best[0]:
            best = (mn, int(np.argmin(work)) + 1, int((work < 0).sum()), cand)
        viol = np.flatnonzero(work < t_lp - 0.5)
        if verbose:
            print(f"      it {it}: act {len(idx)} t_lp {t_lp:,.0f} min {mn:,} viol {len(viol)}", flush=True)
        if len(viol) == 0:
            break
        add = viol[np.argsort(work[viol])[:6000]]
        before = len(act)
        act.update(add.tolist())
        if len(act) == before:
            break
    if best is None:
        return dict(R=R, raw=raw, margin=raw, x_min=0, fails=-1, c_rot=float("inf"))
    return dict(R=R, raw=raw, margin=best[0], x_min=best[1], fails=best[2], c_rot=round(c_rot(R, best[0]), 3))


def dyadic_ctrl(W36, lo, R):
    """Positional word, bit j has weight 2^(j-36) turn; rotations on bits lo..lo+R-1 (top 3 bits Clifford+T)."""
    ctrl = W36.astype(np.uint64, copy=True)
    ctrl >>= np.uint64(lo)
    ctrl &= np.uint64((1 << R) - 1)
    nom = [(1 << (28 + lo + b)) & MASK61 for b in range(R)]
    return ctrl, nom


def tower_ctrl(w, L, f):
    """Neon's ternary Pascal tower (exp17 convention, centred trits).  w: uint64 word in units of
    2^61 / (3^L 2^(f+L)) of a 2^-64 turn; returns masks for R = 2L + f rotations and nominal angles."""
    nb = 3 ** L
    period = np.uint64(nb << (f + L))
    stepf = MOD61 / nb / float(1 << f)
    R = 2 * L + f
    nom = [0] * R
    for l in range(1, L + 1):
        Wl = int(round(MOD61 / 3.0**l))
        dl = int(round(stepf / 2.0**l))
        nom[2 * (l - 1)] = (-Wl) & MASK61
        nom[2 * (l - 1) + 1] = (Wl + dl) & MASK61
    for j in range(f):
        nom[2 * L + j] = int(round((1 << j) * stepf)) & MASK61
    min_sum = -sum(3 ** (L - l) for l in range(1, L + 1))
    bt = np.zeros((nb, L), dtype=np.int8)
    for qt in range(nb):
        rem = qt + min_sum
        for l in range(1, L + 1):
            p = 3 ** (L - l)
            dl = max(-1, min(1, int(round(rem / float(p)))))
            bt[qt, l - 1] = dl
            rem -= dl * p
    ctrl = np.empty(len(w), dtype=np.uint64)
    for st in range(0, len(w), CH):
        ww = w[st:st + CH].astype(np.uint64) % period
        qt = ((ww >> np.uint64(f + L)).astype(np.int64) - min_sum) % nb
        sub = (ww & np.uint64((1 << L) - 1)).astype(np.int64)
        cm = ((ww >> np.uint64(L)) & np.uint64((1 << f) - 1)) << np.uint64(2 * L)
        for l in range(1, L + 1):
            dl = bt[qt, l - 1]
            ul = (sub >> (L - l)) & 1
            a = np.where(dl == -1, 1, np.where(dl == 0, ul, 0)).astype(np.uint64)
            b = np.where(dl == 1, 1, np.where(dl == 0, ul, 0)).astype(np.uint64)
            cm |= (a << np.uint64(2 * (l - 1))) | (b << np.uint64(2 * (l - 1) + 1))
        ctrl[st:st + CH] = cm
    return ctrl, nom, R


def fmt(tag, r):
    ok = "PASS" if r["fails"] == 0 and r["margin"] > 0 else "FAIL"
    return f"{tag:46s} R={r['R']:2d} {ok} margin {r['margin']:>13,} C_rot {r['c_rot']:8.3f} (x {r['x_min']})"
