# SPDX-License-Identifier: Apache-2.0
"""Classical exploration: x-domain continued-fraction BM, shifted evaluator, statistics."""
from __future__ import annotations

import sys
import time
from gfmodel import GF, peval, pderiv, pmul, padd, ptrim, pinvmod, pdivmod, sample, syndromes


def bm_regular(F, h, t):
    """Determinant-normalised CF denominators.  Returns (U, V, ds, status)."""
    Q_prev, Q = [0], [1]
    d_prev, f_prev = 1, 0
    ds = []
    for j in range(t):
        d = 0
        f = 0
        for l, c in enumerate(Q):
            if c:
                d ^= F.mul(c, h[j + l])
                f ^= F.mul(c, h[j + 1 + l])
        ds.append(d)
        if d == 0:
            return Q, Q_prev, ds, ("zero", j, f)
        alpha = F.div(d_prev, d)
        beta = F.div(f_prev, d) ^ F.div(F.mul(d_prev, f), F.mul(d, d))
        q = [beta, alpha]
        Qn = padd(pmul(F, q, Q), Q_prev)
        Q_prev, Q = Q, Qn
        d_prev, f_prev = d, f
    return Q, Q_prev, ds, ("ok", t, 0)


def main(num=2000, seed=1):
    F = GF(12)
    t = 35
    shots = sample(4095, 70, 12, num, seed)
    stats = {}
    t0 = time.time()
    for s, err in enumerate(shots):
        k = len(err)
        h = syndromes(F, err, 70)
        U, V, ds, st = bm_regular(F, h, t)
        if st[0] == "zero":
            j = st[1]
            key = "exhausted" if j == k else "gap"
            stats[key] = stats.get(key, 0) + 1
            if j != k:
                continue
        else:
            stats["full"] = stats.get("full", 0) + 1
        # U should vanish exactly on the error positions.
        roots = [p for p in range(4095) if peval(F, U, F.alpha(p)) == 0]
        if sorted(roots) != sorted(err):
            stats["badroots"] = stats.get("badroots", 0) + 1
            continue
        # Shifted evaluator Y = U * W mod x^t with W_k = h_{2t-1-k}.
        W = [h[2 * t - 1 - i] for i in range(t)]
        Y = pmul(F, U, W)[:t]
        dU = pderiv(U)
        ok = True
        for p, v in err.items():
            a = F.alpha(p)
            lhs = peval(F, Y, a)
            rhs = F.mul(F.mul(F.pow(a, 2 * t + 1), v), peval(F, dU, a))
            if lhs != rhs:
                ok = False
        stats["Y_ok" if ok else "Y_bad"] = stats.get("Y_ok" if ok else "Y_bad", 0) + 1
        # Interpolant E = Y / U' mod U.
        I = pinvmod(F, dU, U)
        E = ptrim(pdivmod(F, pmul(F, Y, I), U)[1]) if I is not None else None
        if E is not None:
            good = all(peval(F, E, F.alpha(p)) == F.mul(F.pow(F.alpha(p), 2 * t + 1), v)
                       for p, v in err.items())
            stats["E_ok" if good else "E_bad"] = stats.get("E_ok" if good else "E_bad", 0) + 1
    print(stats, f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
