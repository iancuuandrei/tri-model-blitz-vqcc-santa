# SPDX-License-Identifier: Apache-2.0
"""Q4 / exact objective physics for Benchmark II (DQI RS [4095,4025,71] over GF(2^12)).

Everything here is a closed-form or exact numerical evaluation of formulas copied from
verify_submission_dqi.py (optimal_dqi_weights, clopper_pearson_upper_bound, repetition_overhead).
No circuit is loaded.  Run:  python -I -B s1_objective.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc  # sets single-thread env before numpy

import math
from decimal import Decimal, getcontext

import numpy as np

M_POS, N_SYN, DEG, R_ACC = 4095, 70, 12, 2016
L_MAX = N_SYN // 2
SHOTS = 400 * 256
LOG2_DELTA = -128.0
BASE_Q, BASE_T = 889, 326578.200456          # official 3-draw mean of #47
BASE_STATIC = 327469


# ---- verbatim numerical logic of the official verifier ---------------------------------------
def repetition_overhead(eps):
    if eps == 0.0:
        return 1.0
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def clopper_pearson_upper_bound(k, n, log2_delta=LOG2_DELTA):
    if k == n or log2_delta == 0.0:
        return 1.0 if k == n else k / n
    log_delta = log2_delta * math.log(2.0)
    if k == 0:
        return -math.expm1(log_delta / n)
    j = np.arange(k + 1, dtype=np.float64)
    log_comb = np.r_[0.0, np.cumsum(np.log(n - j[1:] + 1.0) - np.log(j[1:]))]

    def log_tail(p):
        terms = log_comb + j * math.log(p) + (n - j) * math.log1p(-p)
        m = float(terms.max())
        return m + math.log(float(np.exp(terms - m).sum()))

    lo = k / n if log_tail(k / n) >= log_delta else 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if log_tail(mid) > log_delta:
            lo = mid
        else:
            hi = mid
    return hi


def optimal_dqi_weights(m, max_errors, degree, r):
    q = 1 << degree
    k = np.arange(max_errors + 1, dtype=np.float64)
    off = np.sqrt(k[1:] * (m - k[1:] + 1))
    d = (q - 2 * r) / math.sqrt(r * (q - r))
    _, vecs = np.linalg.eigh(np.diag(k * d) + np.diag(off, 1) + np.diag(off, -1))
    w = np.abs(vecs[:, -1])
    return w / np.linalg.norm(w)


# ---- independent 60-digit cross-check: Sturm bisection + three-term recurrence ---------------
def weights_decimal(m, l, degree, r, digits=60):
    getcontext().prec = digits
    q = 1 << degree
    d = Decimal(q - 2 * r) / (Decimal(r) * Decimal(q - r)).sqrt()
    diag = [Decimal(k) * d for k in range(l + 1)]
    off2 = [Decimal(k * (m - k + 1)) for k in range(1, l + 1)]   # squares of the off-diagonal

    def count_below(x):
        """Number of eigenvalues below x (Sturm / LDL^T inertia)."""
        cnt = 0
        p = diag[0] - x
        if p < 0:
            cnt += 1
        for i in range(1, l + 1):
            if p == 0:
                p = Decimal(10) ** (-(digits - 5))
            p = diag[i] - x - off2[i - 1] / p
            if p < 0:
                cnt += 1
        return cnt

    hi = max(diag) + 2 * max(off2).sqrt() + 1
    lo = Decimal(0)
    for _ in range(4 * digits):
        mid = (lo + hi) / 2
        if count_below(mid) >= l + 1:     # all eigenvalues below mid -> top eigenvalue < mid
            hi = mid
        else:
            lo = mid
    lam = (lo + hi) / 2
    off = [x.sqrt() for x in off2]
    v = [Decimal(1)]
    v.append((lam - diag[0]) * v[0] / off[0])
    for i in range(1, l):
        v.append(((lam - diag[i]) * v[i] - off[i - 1] * v[i - 1]) / off[i])
    nrm = sum(x * x for x in v).sqrt()
    return [abs(x / nrm) for x in v], lam


def poisson(mu, kmax):
    p = [math.exp(-mu)]
    for k in range(1, kmax + 1):
        p.append(p[-1] * mu / k)
    return p


def main():
    res = {}
    w = optimal_dqi_weights(M_POS, L_MAX, DEG, R_ACC)
    p = w ** 2
    wd, lam = weights_decimal(M_POS, L_MAX, DEG, R_ACC)
    pd = [float(x * x) for x in wd]
    max_dev = max(abs(a - b) for a, b in zip(p, pd))
    assert max_dev < 1e-13, max_dev
    mean_w = float(np.arange(L_MAX + 1) @ p)
    print("== exact DQI weight law w_k^2 (verifier formula; cross-checked to %.1e by 60-digit Sturm bisection)" % max_dev)
    print(f"   principal eigenvalue = {str(lam)[:24]}   mean error weight = {mean_w:.6f}")
    cum = 0.0
    rows = []
    print("    k        w_k^2        P(weight<=k)   expected shots of weight k in one 102,400-shot draw")
    for k in range(L_MAX + 1):
        cum += pd[k]
        rows.append(dict(k=k, p=pd[k], cdf=cum, shots=SHOTS * pd[k]))
        print(f"   {k:2d}   {pd[k]:.6e}   {cum:.6e}   {SHOTS * pd[k]:14.4f}")
    res["weights"] = rows
    res["mean_weight"] = mean_w

    # ---- information content of the syndrome register ------------------------------------------
    lg = lambda n: math.lgamma(n + 1) / math.log(2.0)
    bits_k = [lg(M_POS) - lg(k) - lg(M_POS - k) + k * math.log2(M_POS) for k in range(L_MAX + 1)]
    log_total = max(bits_k) + math.log2(sum(2.0 ** (b - max(bits_k)) for b in bits_k))
    entropy = sum(pk * (bk - math.log2(pk)) for pk, bk in zip(pd, bits_k) if pk > 0)
    print("\n== information content of the 840-qubit syndrome register")
    print(f"   correctable patterns (weight <= 35): 2^{log_total:.2f} of the 2^840 syndromes; weight-35 patterns alone"
          f" 2^{bits_k[35]:.2f}")
    print(f"   the deficit 840 - {bits_k[35]:.1f} = {840 - bits_k[35]:.1f} bits is log2(35!) = {lg(35):.1f}: error positions"
          f" are an unordered set.")
    print(f"   entropy of the verifier's test distribution: {entropy:.1f} bits.")
    print("   The slack is arithmetic (the locator splits over GF(2^12)); no representation reached by the decoder")
    print("   exposes it as idle |0> wires, so it does not lower the 840-qubit floor or lend clean ancillas.")
    res["valid_log2"] = log_total
    res["weight35_log2"] = bits_k[35]
    res["test_entropy_bits"] = entropy

    # ---- R(eps_plus) versus observed failures ------------------------------------------------
    print("\n== R(eps+) as a function of observed failures k in N = 102,400 shots (delta = 2^-128)")
    r_tab = []
    r0 = repetition_overhead(clopper_pearson_upper_bound(0, SHOTS))
    unit = r0 * BASE_Q ** 2                      # score per charged Toffoli at zero failures
    print(f"   zero failures: eps+ = {clopper_pearson_upper_bound(0, SHOTS):.15f}  R = {r0:.12f}")
    print(f"   one charged Toffoli/shot = {unit:,.2f} score units at Q = {BASE_Q}")
    print("    k     eps+           R(eps+)       score factor    T-equivalent at (889, 326,578)")
    for k in range(0, 13):
        e = clopper_pearson_upper_bound(k, SHOTS)
        r = repetition_overhead(e)
        r_tab.append(dict(k=k, eps_plus=e, R=r, factor=r / r0, t_equiv=BASE_T * (r / r0 - 1)))
        print(f"   {k:2d}   {e:.9f}   {r:.9f}   {r / r0:.6f}   {BASE_T * (r / r0 - 1):12.1f}")
    res["R_table"] = r_tab
    res["R0"] = r0
    res["base_score"] = r0 * BASE_Q ** 2 * BASE_T
    print(f"   check: R0 * 889^2 * {BASE_T} = {res['base_score'] / 1e9:.6f} B")

    # expected price of a per-shot failure probability pf (failures ~ Poisson(N pf))
    print("\n== expected T-equivalent of a per-shot failure probability pf (Poisson mixture of the table above)")
    rk = [repetition_overhead(clopper_pearson_upper_bound(k, SHOTS)) for k in range(0, 60)]
    price = []
    for mu in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0):
        pk = poisson(mu, 59)
        er = sum(a * b for a, b in zip(pk, rk)) / sum(pk)
        price.append(dict(expected_failures=mu, pf=mu / SHOTS, t_equiv=BASE_T * (er / r0 - 1)))
        print(f"   E[failures/draw] = {mu:5.2f}  (pf = {mu / SHOTS:.2e})  ->  +{BASE_T * (er / r0 - 1):9.1f} T-equivalent")
    res["failure_price"] = price
    slope = BASE_T * (rk[1] / r0 - 1)
    print(f"   marginal price near zero: {slope:.1f} T per expected failure per draw "
          f"= {slope * SHOTS:.3e} T per unit failure probability")

    # ---- which weights may be abandoned? -------------------------------------------------------
    print("\n== abandoning all weights < tau: expected failures per draw and T-equivalent price")
    aband = []
    for tau in range(1, L_MAX + 1):
        ptail = sum(pd[:tau])
        mu = SHOTS * ptail
        pk = poisson(mu, 59) if mu < 30 else None
        if pk:
            er = sum(a * b for a, b in zip(pk, rk)) / sum(pk)
            te = BASE_T * (er / r0 - 1)
        else:
            te = float("inf")
        aband.append(dict(tau=tau, p_tail=ptail, exp_failures=mu, t_equiv=te))
        if tau >= 14:
            print(f"   tau = {tau:2d}: P(weight < tau) = {ptail:.3e}  E[fail/draw] = {mu:10.4f}  price = +{te:10.1f} T")
    res["abandon"] = aband

    # ---- Q/T exchange and targets --------------------------------------------------------------
    print("\n== exchange rates at the #47 operating point")
    per_q = BASE_T * (1 - ((BASE_Q - 1) / BASE_Q) ** 2)
    print(f"   removing one qubit at Q = 889 is worth {per_q:.1f} T/shot; adding one costs "
          f"{BASE_T * ((BASE_Q + 1) ** 2 / BASE_Q ** 2 - 1):.1f}")
    print(f"   the 49 ancillas above the 840 syndrome qubits cost a factor (889/840)^2 = {(889 / 840) ** 2:.5f}"
          f" = {BASE_T * (1 - (840 / 889) ** 2):,.0f} T-equivalent")
    res["per_qubit_T"] = per_q
    print("\n== mean T/shot required for a target score (zero observed failures)")
    print("     Q     304.332B    300B      290B      280B      270B   | allowed dT vs 326,578 for 290B / 270B")
    targets = []
    for qq in (840, 841, 845, 852, 853, 857, 861, 864, 865, 869, 873, 877, 881, 885, 889, 895, 901, 913):
        row = dict(Q=qq)
        cells = []
        for tgt in (304.332e9, 300e9, 290e9, 280e9, 270e9):
            t = tgt / (r0 * qq * qq)
            row[f"T_{tgt / 1e9:g}B"] = t
            cells.append(f"{t:9.0f}")
        targets.append(row)
        print(f"   {qq:4d}  " + " ".join(cells) +
              f"   | {row['T_290B'] - BASE_T:+9.0f} / {row['T_270B'] - BASE_T:+9.0f}")
    res["targets"] = targets

    # ---- mean T is input independent -----------------------------------------------------------
    print("\n== mean-T law")
    print("   Gate set (op_type.h): the only measurement is HMR (X basis + reset); classical bits are written only")
    print("   by BIT_STORE*/BIT_INVERT, HMR outcomes and the E_j input registers.  An HMR outcome is a fair coin")
    print("   independent of the computational value.  Therefore every classical condition, and hence the number")
    print("   of executed Toffoli-like gates, is a function of (M, coins) only: E[T | syndrome] is the same for")
    print("   every syndrome and every error weight.  w_k^2 enters the score only through the failure count.")
    stat = dict(extract=(55588, 60743, 2530), terminal=(6347, 7747, 602), synthesis=(27720, 36135, 132),
                converter=(41979, 47364, 2022))
    cond = sum(v[2] for v in stat.values())
    print(f"   #47 interim ledger: {cond} of the return-pass gates sit under a classical condition; "
          f"static - mean = {BASE_STATIC - BASE_T:.1f}.")
    print(f"   Even if every conditioned gate fired with probability 1/2 the saving would be {cond / 2:.0f} T "
          f"({100 * cond / 2 / BASE_T:.2f}% of T).")
    res["conditioned_gates_return"] = cond
    # a fix-up with a shared nonlinear core of cost C guarded by a k-bit mask fires with prob 1 - 2^-k
    print("   shared-core fix-up guarded by a k-bit mask: expected fraction executed = 1 - 2^-k:",
          ", ".join(f"k={k}: {1 - 2.0 ** -k:.6f}" for k in (1, 2, 6, 12, 24)))
    fc.finish(res, "s1_objective.json")


if __name__ == "__main__":
    main()
