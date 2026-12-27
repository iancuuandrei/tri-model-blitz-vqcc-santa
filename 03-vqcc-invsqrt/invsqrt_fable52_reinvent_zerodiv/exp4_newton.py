"""Paradigm 2: one Newton / Householder step from a QROM seed, best case.

Cheapest algebraic form (all table-driven, one fewer product than the textbook):
    r(j) ~ 1/n_mid, y0(j) = n_mid^(-1/2);   h = 1 - n r(j) = -r(j) (n - n_mid)   [one product]
    y = y0(j) * (1 + h/2 [+ 3h^2/8 [+ 5h^3/16]])                                   [second product]
Accuracy: the *ideal real* value of that formula is rounded to the Br-bit mantissa and the
phase is checked on all 3,133,452 inputs (so a FAIL here is a failure of the mathematics,
not of any width choice).  Cost: +/- row products at information-minimal widths, no undo
discount, compared with the piecewise polynomial of the same address width p.
"""
import json
import numpy as np
import common

xs = common.all_x()
L, f = common.normalise(xs)
tgt, tol = common.reference()
NEED = 0.10 * float(tol[-1])
NORM, END = common.NORM_CREDIT, common.END_CREDIT
COEF = [0.5, 0.375, 0.3125]


def rows(Wa, n, g=0):
    return sum(min(Wa, max(Wa - i + g, 2)) + 1 for i in range(n))


out = {}
for order in (1, 2, 3):
    for p in range(5, 15):
        D = 22 - p
        accs = {Br: common.MarginAcc(tgt, tol) for Br in (25, 26)}
        for a0 in range(0, len(f), common.CHUNK):
            Lc, fc = L[a0:a0 + common.CHUNK], f[a0:a0 + common.CHUNK]
            sc, ec = Lc & 1, Lc >> 1
            nmid = np.exp2(sc) * (1.0 + ((fc >> D) + 0.5) / 2.0 ** (p - 1))
            h = 1.0 - np.exp2(sc) * (1.0 + fc / 2.0 ** 21) / nmid
            y = nmid ** -0.5 * (1.0 + sum(COEF[k] * h ** (k + 1) for k in range(order)))
            for Br in (25, 26):
                Rw = np.floor(y * 2.0 ** Br + 0.5).astype(np.uint64)
                accs[Br].add(Rw << (64 - Br - ec).astype(np.uint64), a0)
        best = None
        for Br in (25, 26):
            m, wx, ratio = accs[Br].result()
            if m >= NEED and (best is None or m > best[0]):
                best = (m, wx, ratio, Br)
        key = f"order{order}_p{p}"
        if best is None:
            out[key] = dict(status="FAIL", ratio=ratio)
            continue
        m, wx, ratio, Br = best
        Wr = 27 - p + 3                         # slope-like table r(j), with guard bits
        hb = 27 - p                             # significant bits of h and of w
        prod = rows(Wr, D)                      # h = r(j) * (n - n_mid)
        if order >= 2:
            prod += rows(min(hb, 2 * (27 - 2 * p) + 4), min(hb, 27 - 2 * p + 2))   # h^2 (top part)
        if order >= 3:
            prod += rows(max(27 - 3 * p + 4, 2), max(27 - 3 * p + 2, 2))           # h^3
        prod += rows(hb + 3, hb)                # y0(j) * w
        nrot = 10 + Br - 3
        crot = common.rot_toffoli_eq(nrot, m, 1)
        qrom = 2 ** p - 2
        T_h = NORM + END + qrom + 2 * (2 ** (p // 2) - 2) + 2 * prod
        Q_h = 26 + (Br + 6) + Wr + (hb + 3) + hb + 3      # x, acc, r, y0, h, carries
        out[key] = dict(status="PASS", margin=m, ratio=ratio, Br=Br, products_fwd=prod, qrom=qrom,
                        T_honest=T_h, Q_honest=Q_h, score_honest=Q_h * (T_h + crot),
                        score_absurd_Q53=53 * (NORM + END + qrom + prod + crot))
        print(key, "PASS ratio %.3f prod %d QROM %d  T %.0f Q %d  honest %.0f  absurd(Q53,no undo) %.0f"
              % (ratio, prod, qrom, T_h, Q_h, out[key]["score_honest"], out[key]["score_absurd_Q53"]))
        break                                   # smallest passing p for this order
    fails = [k for k, v in out.items() if k.startswith(f"order{order}_") and v["status"] == "FAIL"]
    print(f"  order {order}: fails for p in", [int(k.split('_p')[1]) for k in fails])
json.dump(out, open("exp4_newton.json", "w"), indent=1)
