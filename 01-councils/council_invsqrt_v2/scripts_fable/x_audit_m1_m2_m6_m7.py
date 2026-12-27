# SPDX-License-Identifier: Apache-2.0
"""Cross-audit of the sharpest killer risk of M1, M2, M6, M7 (each block < 5 min, < 250 MB).

M2  gate-exact tick  R -> 2R mod D  (odd k-bit D, zero quotient wires), exhaustive over all
    (D, R < D) for k = 6..11: Toffolis per tick forward and backward; ANF degree of the quotient bit
M1  sparse power-of-two preconditioning: best achievable eps = max_n min_combo |M^2 n / 4^K - 1|
    for j factors (1 +- 2^-s), against the information bound, and the price per normalisation bit
M6  is v recomputable from the other live registers (needed for a spooky deletion)?  break-even
    price of one wire
M7  degree / precision of the polynomial inverse n = c^2 (1 + t)^-2, t = Y c / 2^36 - 1
"""
import itertools
import math
import time
import numpy as np
import v2lib as L

t0 = time.time()
OUT = {}

# =============================================================== M2
def tick(k):
    Ds = np.arange((1 << (k - 1)) + 1, 1 << k, 2, dtype=np.int64)
    D = np.repeat(Ds, Ds)                                   # each D with R = 0..D-1
    R = np.concatenate([np.arange(d, dtype=np.int64) for d in Ds])
    n = len(D)
    # wires: X[0..k] (X[0] clean, X[i] = R bit i-1), Dw[0..k-1], borrows b[2..k+1]
    X = list(range(0, k + 1)); Dw = list(range(k + 1, 2 * k + 1)); B = list(range(2 * k + 1, 3 * k + 1))
    sim = L.Sim(3 * k + 1, n)
    for i in range(k):
        sim.load(X[i + 1], ((R >> i) & 1).astype(bool))
        sim.load(Dw[i], ((D >> i) & 1).astype(bool))
    b = {1: Dw[0]}
    for i in range(2, k + 2):
        b[i] = B[i - 2]

    def fwd():
        for i in range(1, k):                                # b_{i+1} = MAJ(~X_i, D_i, b_i)
            sim.x(X[i]); sim.cx(b[i], X[i]); sim.cx(b[i], Dw[i])
            sim.and_c(X[i], Dw[i], b[i + 1]); sim.cx(b[i], b[i + 1])
        sim.x(X[k]); sim.and_c(X[k], b[k], b[k + 1]); sim.x(X[k])
        q = b[k + 1]; sim.x(q)                               # q = [2R >= D]
        sim.and_un(q, b[k], X[k])                            # top wire is q & b_k: free HMR
        for i in range(k - 1, 0, -1):
            sim.cx(b[i], b[i + 1]); sim.and_un(X[i], Dw[i], b[i + 1]); sim.cx(b[i], Dw[i])
            sim.x(X[i]); sim.cx(b[i], X[i])                  # X_i restored
            sim.cx(Dw[i], b[i]); sim.ccx(q, b[i], X[i]); sim.cx(Dw[i], b[i])
        sim.cx(q, X[0])                                      # D odd: new LSB = q
        sim.cx(X[0], q)                                      # quotient wire cleared, zero wires kept

    fwd()
    out = sim.value(X[:k])
    ok = bool((out == (2 * R) % D).all()) and not any(sim.nonzero(w) for w in [X[k]] + B)
    ok = ok and bool((sim.value(Dw) == D).all())
    return dict(k=k, cases=n, correct=ok, toffoli_fwd=sim.tof, toffoli_rev_dagger=sim.tof,
                round_trip_per_output_bit=2 * sim.tof)


def anf_degree(k):
    """degree of q(R, D) = [2R >= D] on the full cube of 2k bits (Moebius transform)."""
    nv = 2 * k
    idx = np.arange(1 << nv)
    Rv, Dv = idx & ((1 << k) - 1), idx >> k
    f = (2 * Rv >= Dv).astype(np.uint8)
    for i in range(nv):
        f ^= np.where((idx >> i) & 1, np.roll(f, 1 << i), 0).astype(np.uint8)
    pc = np.array([bin(i).count("1") for i in idx])
    return int(pc[f == 1].max())


m2 = [tick(k) for k in range(6, 12)]
for r_ in m2:
    print("M2", r_, flush=True)
deg = {f"k={k}": anf_degree(k) for k in (3, 4, 5, 6)}
OUT["M2"] = dict(ticks=m2, quotient_bit_anf_degree_full_cube=deg,
                 note="degree k+1 => at least k ANDs per tick on the unrestricted domain; construction 2k-1",
                 end_to_end={f"k={k}": {f"{t} ticks": (4 * k - 2) * t for t in (26, 30, 36)} for k in (7, 8, 10, 11)})
print("M2 degree", deg, flush=True)

# =============================================================== M1
cand = [(s, +1) for s in range(1, 9)] + [(s, -1) for s in range(1, 9)]
ln4 = math.log(4.0)


def cover_eps(logs):
    """logs: array of 2 ln M over the available combos.  M^2 n must land on 4^K: eps from the
    largest gap of the points on the circle of circumference ln 4."""
    p = np.sort(np.mod(logs, ln4))
    gaps = np.diff(np.concatenate([p, [p[0] + ln4]]))
    return float(np.exp(gaps.max() / 2) - 1)


m1 = {}
for j in range(2, 7):
    best = (9, None)
    for combo in itertools.combinations(cand, j):            # binary on/off per listed factor
        lf = np.array([2 * math.log(1 + sg * 2.0 ** -s) for s, sg in combo])
        sums = np.zeros(1)
        for a in lf:
            sums = np.concatenate([sums, sums + a])
        e = cover_eps(sums)
        if e < best[0]:
            best = (e, combo)
    bt = (9, None)
    for shifts in itertools.combinations(range(1, 9), j):     # ternary: off / + / - per shift
        sums = np.zeros(1)
        for s in shifts:
            sums = np.concatenate([sums, sums + 2 * math.log(1 + 2.0 ** -s), sums + 2 * math.log(1 - 2.0 ** -s)])
        e = cover_eps(sums)
        if e < bt[0]:
            bt = (e, shifts)
    m1[f"{j} factors"] = dict(
        binary_best_eps=round(best[0], 6), binary_log2_eps=round(math.log2(best[0]), 2),
        binary_bound_log2=round(math.log2(math.exp(ln4 / 2 / 2 ** j) - 1), 2), binary_factors=str(best[1]),
        ternary_best_eps=round(bt[0], 6), ternary_log2_eps=round(math.log2(bt[0]), 2),
        ternary_bound_log2=round(math.log2(math.exp(ln4 / 2 / 3 ** j) - 1), 2), ternary_shifts=str(bt[1]),
        quad_term_tol_units_binary=round(0.375 * best[0] ** 2 * 2 ** 24, 1),
        quad_term_tol_units_ternary=round(0.375 * bt[0] ** 2 * 2 ** 24, 1))
    print("M1", j, m1[f"{j} factors"], flush=True)
OUT["M1"] = dict(
    sweep=m1,
    eps_needed_for_no_HO_log2=round(math.log2(math.sqrt(0.25 / (0.375 * 2 ** 24))), 2),
    factors_needed_for_no_HO=dict(binary=math.ceil(math.log2(ln4 / 2 / math.sqrt(0.25 / (0.375 * 2 ** 24)))),
                                  ternary=math.ceil(math.log(ln4 / 2 / math.sqrt(0.25 / (0.375 * 2 ** 24)), 3))),
    price_per_normalisation_bit=dict(
        isqrt_digit_j="j ANDs (verified, m3b): 2..8 for the first 7 variable digits, 35 in all",
        sparse_factor="(1 +- 2^-s)^2 on a 22+guard-bit word = two controlled shift-adds >= 2*(22-s) ANDs, "
                      ">= 30..40 per factor, i.e. per bit (binary) or per 1.58 bits (ternary)"))

# =============================================================== M6
m6 = {}
for m in (6, 7):
    def distinct(which):                                     # one key at a time: < 120 MB
        key = np.empty(L.MAX_X, dtype=np.int64)
        for lo, x, k, n in L.chunks():
            d = L.isqrt_vec(n >> (20 - 2 * m)) | 1            # odd (m+1)-bit divisor
            c = d << (10 - m)
            v = (d >> 1) & ((1 << m) - 1)
            if which in ("kP", "kvP"):
                P = np.floor((n - c * c) / (2.0 * c * c) * 2.0 ** 26).astype(np.int64)   # X = delta/2c^2 at 2^-26
                kk = (k << 40) | (P + (1 << 30))
                if which == "kvP":
                    kk |= v << 32
            elif which == "n":
                kk = n
            else:
                Y = np.floor(2.0 ** 36 / np.sqrt(n.astype(np.float64))).astype(np.int64)   # 26-bit word
                kk = (Y << 8) | v if which == "Yv" else Y
            key[lo:lo + len(x)] = kk
        key.sort()
        return int(1 + np.count_nonzero(key[1:] != key[:-1]))

    n_kP, n_kvP, n_n, n_Y, n_Yv = (distinct(w_) for w_ in ("kP", "kvP", "n", "Y", "Yv"))
    m6[f"m={m}"] = dict(distinct_k_P=n_kP, distinct_k_v_P=n_kvP,
                        v_is_function_of_k_P=bool(n_kP == n_kvP),
                        inputs_whose_v_is_lost=int(n_kvP - n_kP),
                        distinct_n=n_n, distinct_Y26=n_Y, distinct_Y26_v=n_Yv,
                        v_is_function_of_Y26=bool(n_Y == n_Yv), Y26_injective_in_n=bool(n_Y == n_n))
    print("M6", m, m6[f"m={m}"], flush=True)
ledger = dict(champion=(36, 1476.25, 234.99), V30=(36, 58583.97 / 36 - 239.0, 239.0),
              DD6_Q35_Neon_emitted=(35, 1578.25, 235.53), DD6_Q35_Astra_no_HO=(35, 1255.25, 227.45))
be = {}
for nm, (Q, tof, rot) in ledger.items():
    be[nm] = dict(Q=Q, toffoli=round(tof, 2), rot=rot, score=round(Q * (tof + rot), 1),
                  one_wire_is_worth_toffoli=round((tof + rot) / (Q - 1), 1),
                  toffoli_budget_at={f"{tgt // 1000}k": {f"Q={q}": round(tgt / q - rot, 1) for q in (33, 34, 35, 36)}
                                     for tgt in (52000, 48000, 45000)})
OUT["M6"] = dict(recomputability=m6, break_even=be,
                 measured_prices_of_one_wire=dict(V155_MAIN_one_clean_wire="+197 Toffoli",
                                                  DD7_F23_fold_Neon_r3_exp15="+74.25 Toffoli",
                                                  DD7_Q36_to_DD6_Q35_Neon_emitted="+83.0 Toffoli"))
print("M6 break-even", {k_: v_["one_wire_is_worth_toffoli"] for k_, v_ in be.items()}, flush=True)

# =============================================================== M7
m7 = {}
for m in (6, 7):
    worst = {D: 0.0 for D in range(1, 7)}
    tmax = 0.0
    for yb in (26, 27):
        worst_y = {D: 0.0 for D in range(1, 7)}
        for lo, x, k, n in L.chunks():
            d = L.isqrt_vec(n >> (20 - 2 * m)) | 1
            c = (d << (10 - m)).astype(np.float64)
            Y = np.floor(2.0 ** (yb + 10) / np.sqrt(n.astype(np.float64)))
            t = Y * c / 2.0 ** (yb + 10) - 1.0
            tmax = max(tmax, float(np.abs(t).max()))
            s = np.zeros(len(x)); p = np.ones(len(x))
            for D in range(0, 7):
                s += (-1) ** D * (D + 1) * p
                p *= t
                if D >= 1:
                    worst_y[D] = max(worst_y[D], float(np.abs(c * c * s - n).max()))
        m7[f"m={m} Y{yb}"] = dict(max_abs_n_error_by_degree={str(D): round(e, 3) for D, e in worst_y.items()},
                                  min_degree_exact=min([D for D, e in worst_y.items() if e < 0.5], default=None))
    m7[f"m={m} widths"] = dict(t_max_log2=round(math.log2(tmax), 2),
                               t_fraction_bits_needed=24, t_register_bits=int(24 + math.log2(tmax) + 2),
                               first_product_Y_times_d=f"26 x {m + 1} = {26 * (m + 1)} partial products",
                               last_product_times_d_squared=f"22 x {2 * m + 2} = {22 * (2 * m + 2)} partial products")
    print("M7", m, {k_: v_ for k_, v_ in m7.items() if k_.startswith(f"m={m}")}, flush=True)
OUT["M7"] = m7
OUT["seconds"] = round(time.time() - t0, 1)
L.dump("x_audit_results.json", OUT)
