# SPDX-License-Identifier: Apache-2.0
"""Track 1 BREAKTHROUGH TEST: General 1-Toffoli Controlled-Transvection Zero-Supported Shift Networks!
A CSWAP(s, a, b) is merely the weight-2 special case u = v = e_a + e_b of a general 1-Toffoli
controlled transvection:
    T_{u, v}(s):  x  -->  x ^ (s & (v^T x)) * u,   with v^T u = 0 (mod 2).
Every transvection costs EXACTLY 1.00 T (1 and_compute + CNOTs + 0-T and_erase, since v^T u = 0
preserves v^T x identically!).
Test if T(L, K) strictly beats the CSWAP bound 2L - 5 on:
  - L=4, K=3 (CSWAP=4 -> test M=3!)
  - L=5, K=4 (CSWAP=5 -> test M=4!)
  - L=6, K=5 (CSWAP=7 -> test M=5, 6!)
  - L=7, K=6 (CSWAP=9 -> test M=6, 7, 8!)
  - L=8, K=7 (CSWAP=11 -> test M=8, 9, 10!)
  - L=10, K=9 (CSWAP=15 -> test M=10..14!)
  - L=11, K=9 (CSWAP=17 -> test M=11..16!)
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pysat.solvers import Solver

def solve_transvection_shift(L, K, M, max_conf=200000, allow_cnot_pre_post=False, label=""):
    """Exact CaDiCaL SAT synthesis of an M-transvection zero-supported shift network on L wires, k=0..K!
    Wait: ALSO allow arbitrary 0-T fixed CNOT basis changes before/after (no, at k=0 identity means
    if CNOT_pre = P and CNOT_post = P^-1, that's just a conjugation of all u_t, v_t -> already captured
    by arbitrary u_t, v_t!!).
    So arbitrary (u_t, v_t) with v_t^T u_t = 0 ALREADY captures ALL possible 0-T CNOT layers between Toffolis!!
    Wait: DOES IT?! YES!! Because moving all fixed CNOTs to the end conjugates each transvection
    T_{u, v}(s) -> P T_{u, v}(s) P^-1 = T_{Pu, (P^-T)v}(s), which is STILL a transvection with (Pu)^T (P^-T v) = u^T v = 0,
    and at k=0 all s=0 so the product of all fixed CNOTs MUST be I!!
    OH MY GOD!! THAT MEANS THIS SAT MODEL IS **100% COMPLETE OVER ALL LINEAR-IN-X {CNOT, CCX, HMR} SHIFT CIRCUITS!!**
    """
    t0 = time.time()
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []

    def add_and(a, b):
        z = new_v()
        clauses.extend([[-a, -b, z], [a, -z], [b, -z]])
        return z

    def add_xor(lits):
        if not lits:
            z = new_v(); clauses.append([-z]); return z
        cur = lits[0]
        for nxt in lits[1:]:
            z = new_v()
            clauses.extend([[-cur, -nxt, -z], [-cur, nxt, z], [cur, -nxt, z], [cur, nxt, -z]])
            cur = z
        return cur

    def add_xor_zero(lits):
        if not lits:
            return
        if len(lits) == 1:
            clauses.append([-lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            z = new_v()
            clauses.extend([[-cur, -nxt, -z], [-cur, nxt, z], [cur, -nxt, z], [cur, nxt, -z]])
            cur = z
        last = lits[-1]
        clauses.extend([[-cur, last], [cur, -last]])

    # Variables: u[t][i], v[t][i] for t in 0..M-1, i in 0..L-1; act[k][t] for k in 1..K, t in 0..M-1
    u = [[new_v() for _ in range(L)] for _ in range(M)]
    v = [[new_v() for _ in range(L)] for _ in range(M)]
    act = {k: [new_v() for _ in range(M)] for k in range(1, K + 1)}

    # Enforce v[t]^T u[t] == 0 (mod 2) for every t!
    for t in range(M):
        prods = [add_and(u[t][i], v[t][i]) for i in range(L)]
        add_xor_zero(prods)

    # For each k in 1..K and each live basis vector src in 0..L-1-k:
    # Track state vector w[t][i] (t = 0..M, i = 0..L-1)
    # w[0] = e_src, w[M] = e_{src+k}
    for k in range(1, K + 1):
        for src in range(L - k):
            dst = src + k
            # Represent w[t][i] as bool (True/False) at t=0, M, and SAT var for 1 <= t <= M-1
            w = [[None] * L for _ in range(M + 1)]
            for i in range(L):
                w[0][i] = (i == src)
                w[M][i] = (i == dst)
            for t in range(1, M):
                for i in range(L):
                    w[t][i] = new_v()
            for t in range(M):
                # dot = sum_i (v[t][i] & w[t][i]) mod 2
                terms = []
                for i in range(L):
                    wi = w[t][i]
                    if wi is False: continue
                    elif wi is True: terms.append(v[t][i])
                    else: terms.append(add_and(v[t][i], wi))
                dot = add_xor(terms)
                # p = act[k][t] & dot
                p = add_and(act[k][t], dot)
                # w[t+1][i] == w[t][i] ^ (p & u[t][i])
                for i in range(L):
                    wi = w[t][i]
                    wn = w[t + 1][i]
                    pu = add_and(p, u[t][i])
                    if wi is False and wn is False:
                        clauses.append([-pu])
                    elif wi is False and wn is True:
                        clauses.append([pu])
                    elif wi is True and wn is False:
                        clauses.append([pu])
                    elif wi is True and wn is True:
                        clauses.append([-pu])
                    elif wi is False:
                        # wn <=> pu
                        clauses.extend([[-wn, pu], [wn, -pu]])
                    elif wi is True:
                        # wn <=> -pu
                        clauses.extend([[-wn, -pu], [wn, pu]])
                    elif wn is False:
                        # wi <=> pu
                        clauses.extend([[-wi, pu], [wi, -pu]])
                    elif wn is True:
                        # wi <=> -pu
                        clauses.extend([[-wi, -pu], [wi, pu]])
                    else:
                        # wn <=> wi ^ pu
                        clauses.extend([[-wi, -pu, -wn], [-wi, pu, wn], [wi, -pu, wn], [wi, pu, -wn]])

    with Solver(name="cadical195", bootstrap_with=clauses) as slv:
        slv.conf_budget(max_conf)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  [TRANSV {label:12s}] L={L:2d} K={K} M={M:2d}: {st:7s} ({dt:.2f}s, vars={nv}, cls={len(clauses)})", flush=True)
        if res is True:
            mod = set(slv.get_model())
            net = []
            for t in range(M):
                um = sum((1 << i) for i in range(L) if u[t][i] in mod)
                vm = sum((1 << i) for i in range(L) if v[t][i] in mod)
                km = sum((1 << k) for k in range(1, K + 1) if act[k][t] in mod)
                assert (um & vm).bit_count() % 2 == 0
                net.append((um, vm, km))
            # EXACT VERIFICATION on EVERY k in 0..K and EVERY 2^(L-k) bitstrings (or basis vectors)!
            for k in range(K + 1):
                for src in range(L - k):
                    vec = 1 << src
                    for um, vm, km in net:
                        if (km >> k) & 1:
                            if (vec & vm).bit_count() & 1:
                                vec ^= um
                    assert vec == (1 << (src + k)), f"FAIL k={k} src={src}: got {bin(vec)}"
            print(f"      *** VERIFIED 100% EXACT {M}-TOFFOLI TRANSVECTION SHIFT FOR L={L}, K={K}!! ***")
            for idx, (um, vm, km) in enumerate(net):
                print(f"        t={idx:2d}: u={um:0{L}b} v={vm:0{L}b} mask_k={km:0{K+1}b}")
            return net
    return None

def main():
    print("=== TESTING GENERAL 1-TOFFOLI CONTROLLED TRANSVECTION SHIFTS vs CSWAP (2L-5)! ===", flush=True)
    # 1. L=4, K=3: CSWAP min = 4! Can transvections do M = 3?!
    solve_transvection_shift(4, 3, 3, max_conf=200000, label="T(4,3)<=3")
    # 2. L=5, K=4: CSWAP min = 5! Can transvections do M = 4?!
    solve_transvection_shift(5, 4, 4, max_conf=200000, label="T(5,4)<=4")
    # 3. L=6, K=5: CSWAP min = 7! Can transvections do M = 5 or 6?!
    sol6_5 = solve_transvection_shift(6, 5, 5, max_conf=150000, label="T(6,5)<=5")
    sol6_6 = solve_transvection_shift(6, 5, 6, max_conf=250000, label="T(6,5)<=6")
    # 4. L=6, K=4: CSWAP min = 7! Can transvections do M = 6?!
    solve_transvection_shift(6, 4, 6, max_conf=250000, label="T(6,4)<=6")
    # 5. L=7, K=6: CSWAP min = 9! Can transvections do M = 7 or 8?!
    solve_transvection_shift(7, 6, 7, max_conf=150000, label="T(7,6)<=7")
    solve_transvection_shift(7, 6, 8, max_conf=250000, label="T(7,6)<=8")

if __name__ == "__main__":
    main()
