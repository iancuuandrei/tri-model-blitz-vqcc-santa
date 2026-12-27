# SPDX-License-Identifier: Apache-2.0
"""Classical model of the reversible locator sweep, step by step as the circuit runs it.

State before step j: U (nominal degree j, list of j+1 coeffs), V (nominal degree j-1),
flag `gap` (U is one degree short: its top slot is zero), flag `stop` (exhausted).
Moments h_j..h_{69} are live; h_0..h_{j-1} were released.

Forward step j:
  D, F, G = mu(x^j U), mu(x^{j+1} U), mu(x^{j+2} U)
  (a, b, c) = top three *actual* coefficients of U (slots j-gap, j-1-gap, j-2-gap)
  d_prev = 1/a, f_prev = b d_prev^2, g_prev = d_prev^2 c + f_prev^2 d_prev
  t = 1/D;  A = d_prev t;  B = (A F + f_prev) t;  C = gap ? (A G + B F + g_prev) t : 0
  normal/quadratic:  U' = (A x^2? ...) U + V, V' = U
  D == 0:  frozen (U' = U, V' = V); gap' = (F != 0), stop' = (F == 0)
Reverse step j reconstructs h_j from mu(x^j U') = 0 with the first nonzero low pivot.
"""
from __future__ import annotations

import sys
import time
from gfmodel import GF, pmul, padd, ptrim, peval, sample, syndromes


def mu_dot(F, U, h, shift):
    acc = 0
    for l, c in enumerate(U):
        if c:
            acc ^= F.mul(c, h[shift + l])
    return acc


def forward(F, h, t):
    U = [1]          # nominal degree 0
    V = []           # nominal degree -1
    gap = 0
    stop = 0
    trace = []
    for j in range(t):
        assert len(U) == j + 1 and len(V) == j
        D = mu_dot(F, U, h, j)
        Fv = mu_dot(F, U, h, j + 1)
        Gv = mu_dot(F, U[:j], h, j + 2)
        top = j - gap
        a = U[top] if top >= 0 else 0
        b = U[top - 1] if top - 1 >= 0 else 0
        c = U[top - 2] if top - 2 >= 0 else 0
        if j == 0:
            a, b, c = 1, 0, 0   # Q_0 = 1 with virtual predecessor pivot d_{-1} = 1
        case = None
        if stop or D == 0:
            if stop or Fv == 0:
                case = "stop"
                stop = 1
                gap_new = 0
            else:
                if gap:
                    case = "double"   # unhandled: quadratic pivot vanished
                    return None, None, trace + [case]
                case = "gap"
                gap_new = 1
            Un = U + [0]
            Vn = V + [0]
            trace.append(case)
            U, V, gap = Un, Vn, gap_new
            continue
        d_prev = F.inv(a)
        f_prev = F.mul(b, F.mul(d_prev, d_prev))
        g_prev = F.mul(F.mul(d_prev, d_prev), c) ^ F.mul(F.mul(f_prev, f_prev), a)
        tt = F.inv(D)
        A = F.mul(d_prev, tt)
        B = F.mul(F.mul(A, Fv) ^ f_prev, tt)
        C = F.mul(F.mul(A, Gv) ^ F.mul(B, Fv) ^ g_prev, tt) if gap else 0
        if gap:
            q = [C, B, A]
            case = "quad"
        else:
            q = [B, A]
            case = "norm"
        Un = padd(pmul(F, q, U), V)
        Un = (Un + [0] * (j + 2))[: j + 2]
        assert all(x == 0 for x in padd(pmul(F, q, U), V)[j + 2:])
        Vn = U
        trace.append(case)
        U, V, gap = Un, Vn, 0
    return U, V, trace


def reconstruct(F, U_new, h, j):
    """Recover h_j from mu(x^j U_new) = 0 using the first nonzero of U_new[0..2]."""
    for p in range(3):
        if j - p < 0:
            break
        if U_new[p] != 0:
            # mu(x^{j-p} U_new) = sum_l U_new[l] h_{j-p+l} = 0; h_j has coefficient U_new[p]
            acc = 0
            for l, cf in enumerate(U_new):
                if l == p or not cf:
                    continue
                idx = j - p + l
                if idx < j:
                    return None   # needs an older (released) moment
                acc ^= F.mul(cf, h[idx])
            return F.div(acc, U_new[p])
    return None


def main(num=3000, seed=7):
    F = GF(12)
    t = 35
    shots = sample(4095, 70, 12, num, seed)
    stats = {}
    t0 = time.time()
    for err in shots:
        k = len(err)
        h = syndromes(F, err, 70)
        U, V, trace = forward(F, h, t)
        for c in set(trace):
            stats[c] = stats.get(c, 0) + trace.count(c)
        if U is None:
            stats["FAIL_double"] = stats.get("FAIL_double", 0) + 1
            continue
        ok = all(peval(F, U, F.alpha(p)) == 0 for p in err) and len(ptrim(U)) == k + 1
        if not ok:
            stats["FAIL_locator"] = stats.get("FAIL_locator", 0) + 1
            continue
        # replay forward to capture intermediate U_new for reconstruction checks
        Uc = [1]
        Vc = []
        gap = 0
        stop = 0
        bad = 0
        for j in range(t):
            D = mu_dot(F, Uc, h, j)
            Fv = mu_dot(F, Uc, h, j + 1)
            Gv = mu_dot(F, Uc[:j], h, j + 2)
            top = j - gap
            a = Uc[top] if top >= 0 else 0
            b = Uc[top - 1] if top >= 1 else 0
            c = Uc[top - 2] if top >= 2 else 0
            if j == 0:
                a, b, c = 1, 0, 0
            if stop or D == 0:
                if stop or Fv == 0:
                    stop, gnew = 1, 0
                else:
                    gnew = 1
                Un, Vn = Uc + [0], Vc + [0]
                gap = gnew
            else:
                d_prev = F.inv(a)
                f_prev = F.mul(b, F.mul(d_prev, d_prev))
                g_prev = F.mul(F.mul(d_prev, d_prev), c) ^ F.mul(F.mul(f_prev, f_prev), a)
                tt = F.inv(D)
                A = F.mul(d_prev, tt)
                B = F.mul(F.mul(A, Fv) ^ f_prev, tt)
                C = F.mul(F.mul(A, Gv) ^ F.mul(B, Fv) ^ g_prev, tt) if gap else 0
                q = [C, B, A] if gap else [B, A]
                Un = (padd(pmul(F, q, Uc), Vc) + [0] * (j + 2))[: j + 2]
                Vn = Uc
                gap = 0
            # check mu(x^j Un) == 0 and reconstruction
            if mu_dot(F, Un, h, j) != 0:
                bad |= 1
            rec = reconstruct(F, Un, h, j) if j > 0 else None
            if j == 0:
                rec = 0 if (Un[1] == 0) else F.inv(Un[1])
            if rec != h[j]:
                bad |= 2
                stats[f"rec_fail_j{j if j < 3 else 'x'}"] = stats.get(f"rec_fail_j{j if j < 3 else 'x'}", 0) + 1
            Uc, Vc = Un, Vn
        if bad:
            stats[f"FAIL_rev{bad}"] = stats.get(f"FAIL_rev{bad}", 0) + 1
        else:
            stats["PASS"] = stats.get("PASS", 0) + 1
    print(stats, f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000, int(sys.argv[2]) if len(sys.argv) > 2 else 7)
