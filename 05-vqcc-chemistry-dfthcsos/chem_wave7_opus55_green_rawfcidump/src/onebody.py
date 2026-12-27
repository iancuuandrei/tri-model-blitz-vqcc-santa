# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""One-body rows: brot-bit words for the eigenvectors of h1_prime, polished on error_1.

error_1 = || sum_j lam_{pi(j)} v_j v_j^T - h1' ||_F (Hungarian |overlap| matching, as in the
official verifier).  For a single angle t of row j the decoded row is exactly a circle
v(theta) = a + b cos(theta) + c sin(theta) (each component of the closed-form product
contains cos(theta_t), sin(theta_t) or neither), so the exact change of error_1^2 for all
2^brot candidate words of that angle costs three mat-vecs and O(2^brot) scalars:

  d = 2 lam (v'Hv' - vHv) + 2 lam^2 (1 - (v.v')^2),   H = sum_j lam_j v_j v_j^T - h1'.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import N
from core import encode, factor_index, theta_to_words, words_to_theta


class Rows:
    """Decoded rows with leave-one-out factor products for exact single-angle moves."""

    def __init__(self, edges, brot=7):
        self.edges = np.asarray(edges)
        self.brot = brot
        self.q = 1 << (brot - 1)
        self.idx = factor_index(self.edges)  # (N, L) into [cos(75), sin(75), 1]
        T = N - 1
        # for each angle t: which (component, slot) hold cos / sin of t
        self.cos_slot = {t: [] for t in range(T)}
        self.sin_slot = {t: [] for t in range(T)}
        for k in range(N):
            for l, f in enumerate(self.idx[k]):
                if f < T:
                    self.cos_slot[int(f)].append((k, l))
                elif f < 2 * T:
                    self.sin_slot[int(f) - T].append((k, l))
        ang = np.pi * np.arange(2 * self.q) / self.q
        self.cand_c = np.cos(ang)
        self.cand_s = np.sin(ang)

    def factors(self, theta):
        cs = np.concatenate([np.cos(theta), np.sin(theta), np.ones(theta.shape[:-1] + (1,))], -1)
        return cs[..., self.idx]  # (..., N, L)

    def circle(self, theta_row, t):
        """a, b, c (N,) with v(x) = a + b cos x + c sin x for angle t of one row."""
        f = self.factors(theta_row)  # (N, L)
        T = N - 1
        a = np.prod(f, axis=-1)
        b = np.zeros(N)
        c = np.zeros(N)
        for k, l in self.cos_slot[t]:
            loo = np.prod(np.delete(f[k], l))
            b[k] = loo
            a[k] = 0.0
        for k, l in self.sin_slot[t]:
            loo = np.prod(np.delete(f[k], l))
            c[k] = loo
            a[k] = 0.0
        return a, b, c


def decode_rows(rows: Rows, theta):
    return np.prod(rows.factors(theta), axis=-1)


def e1_state(V, h1p):
    lam, vecs = np.linalg.eigh(h1p)
    ov = np.abs(V @ vecs)
    qi, ii = linear_sum_assignment(-ov)
    ml = np.empty(N)
    ml[qi] = lam[ii]
    H = (V.T * ml) @ V - h1p
    return ml, H, float(np.linalg.norm(H))


def polish_onebody(h1p, edges, words=None, brot=7, sweeps=20, log=None, tol=1e-12):
    """Coordinate descent over all one-body words with exact error_1 deltas."""
    rows = Rows(edges, brot)
    q = rows.q
    if words is None:
        lam, vecs = np.linalg.eigh(h1p)
        theta = encode(vecs.T, edges)
        words = theta_to_words(theta, brot)
    words = np.array(words, dtype=np.int64)
    theta = words_to_theta(words, brot)
    V = decode_rows(rows, theta)
    ml, H, e = e1_state(V, h1p)
    if log:
        log(f"[onebody] start e1 {1e3*e:.4f} mHa")
    T = N - 1
    for sw in range(sweeps):
        changed = 0
        for j in range(N):
            lj = ml[j]
            if lj == 0.0:
                continue
            for t in range(T):
                a, b, c = rows.circle(theta[j], t)
                v = V[j]
                Ha, Hb, Hc = H @ a, H @ b, H @ c
                aHa, bHb, cHc = a @ Ha, b @ Hb, c @ Hc
                aHb, aHc, bHc = a @ Hb, a @ Hc, b @ Hc
                av, bv, cv = a @ v, b @ v, c @ v
                cc, ss = rows.cand_c, rows.cand_s
                vHv_new = aHa + cc * cc * bHb + ss * ss * cHc + 2 * cc * aHb + 2 * ss * aHc + 2 * cc * ss * bHc
                vHv_old = v @ H @ v
                dot = av + cc * bv + ss * cv
                d = 2 * lj * (vHv_new - vHv_old) + 2 * lj * lj * (1 - dot * dot)
                m = int(np.argmin(d))
                if d[m] < -tol and m != words[j, t]:
                    words[j, t] = m
                    theta[j, t] = np.pi * m / q
                    vn = a + b * rows.cand_c[m] + c * rows.cand_s[m]
                    H += lj * (np.outer(vn, vn) - np.outer(v, v))
                    V[j] = vn
                    changed += 1
        ml_new, H, e = e1_state(V, h1p)
        reassigned = int(np.sum(ml_new != ml))
        ml = ml_new
        if log:
            log(f"[onebody] sweep {sw} changed {changed} e1 {1e3*e:.4f} mHa (reassigned {reassigned})")
        if changed == 0:
            break
    return words, e
