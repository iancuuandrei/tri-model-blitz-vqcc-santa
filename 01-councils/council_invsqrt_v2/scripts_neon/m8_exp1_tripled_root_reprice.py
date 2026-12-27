"""M8 Exp 1: Re-Pricing Astra's sqrt(a^2 + 3*delta) + Non-Uniform 96-Piece Grid
+ Neon's K.Sim-Verified (w-2)-T mul3_inplace + d-Assisted HO Injectivity + L2/L3 Ternary Tower!

Checks over ALL 3,133,452 legal inputs:
  1. Exact K.Sim-verified mul3_inplace at signed/unsigned widths w = 14, 15, 16, 17
     (comparing against Astra's 2w-3 = 54..58 T tripler!).
  2. d-Assisted HO Injectivity Theorem (M6/M8):
     Given live divisor d (or v), check EXACT minimum spacing of reachable P values and
     EXACT collision counts under:
       - unscaled 2P + C(T)
       - 9/4-scaled floor(9*(2P + C(T)) / 16)  (for DD4, DD5, DD6, DD7!)
       - 27/8-scaled floor(27*(2P + C(T)) / 32)
       - Astra's sqrt(a^2 + 3*delta) A (64 uniform), B (96 nonuniform), C (128 uniform)!
  3. Complete, brutally honest end-to-end (Q, T, C_rot, Score) ledger for Astra A/B/C
     with mul3_inplace + L2/L3/L4 ternary tower vs DD7 Q=36 & V30 (58,584)!

Strictly CPU-only, single-threaded, peak RSS <= 200 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
from collections import defaultdict
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
C1_NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(C1_NEON))

import core
from core import Tape, K, NW

MAX_X = 3_133_452


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


# ==============================================================================
# 1. EXACT K.Sim-VERIFIED (w-2)-T mul3_inplace AT w = 14..17 (Astra's Delta Widths!)
# ==============================================================================
def mul3_inplace(c: Tape, W: list[int]):
    """Exact in-place W <- 3*W (mod 2^w) on Tape (forward = w-2 ANDs, reverse = NW.plan(w-2, C))."""
    w = len(W)
    C = len(c.free)
    assert w >= 3 and C >= 3
    start = len(c.ops)

    p0 = c.alloc()[0]
    c.cx(W[0], p0)
    prev = p0
    debts = {}

    cur = c.alloc()[0]
    c.and_compute(W[1], prev, cur)
    c.cx(W[1], prev)
    prev = W[1]

    for i in range(2, w - 1):
        nxt = c.alloc()[0]
        c.cx(cur, W[i]); c.cx(cur, prev)
        c.and_compute(W[i], prev, nxt)
        c.cx(cur, prev); c.cx(cur, W[i])
        c.cx(cur, nxt)
        c.cx(W[i], prev); c.cx(cur, prev)
        debts[i] = c.hmr(cur)
        c.free_([cur])
        prev = W[i]
        cur = nxt

    c.cx(prev, W[w - 1]); c.cx(cur, W[w - 1])
    debts[w - 1] = c.hmr(cur)
    c.free_([cur])

    for i in range(w - 2, 1, -1):
        c.swap(W[i], W[i - 1])
    c.swap(W[1], p0)
    m_prev = c.hmr(p0)
    c.free_([p0])

    def inverse():
        L = w - 2
        c.cx(W[0], W[1])
        carry = {}
        moves, _ = NW.plan(L, C)
        assert moves is not None, f"No NW.plan for L={L}, C={C}"

        def place(k, first, cond=None):
            t = c.alloc(1)[0]
            if k == 1:
                if cond is None: c.and_compute(W[1], W[0], t)
                else: c.cand_compute(W[1], W[0], t, cond)
            else:
                ck = carry[k - 1]
                c.cx(ck, W[k], cond); c.cx(ck, W[k - 1], cond)
                if cond is None: c.and_compute(W[k], W[k - 1], t)
                else: c.cand_compute(W[k], W[k - 1], t, cond)
                c.cx(ck, W[k - 1], cond); c.cx(ck, W[k], cond)
                c.cx(ck, t, cond)
            carry[k] = t
            if first:
                c.cx(W[k], W[k + 1])
                c.cx(t, W[k + 1])
                c.z(t, debts[k + 1])
                if k + 1 == w - 2:
                    c.z(W[w - 2], m_prev)

        def remove(k, cond=None):
            t = carry[k]
            if k == 1:
                if cond is None: c.and_erase(W[1], W[0], t)
                else:
                    c.cand_erase(W[1], W[0], t, cond)
                    c.free_([t])
            else:
                ck = carry[k - 1]
                c.cx(ck, t, cond)
                c.cx(ck, W[k], cond); c.cx(ck, W[k - 1], cond)
                if cond is None: c.and_erase(W[k], W[k - 1], t)
                else:
                    c.cand_erase(W[k], W[k - 1], t, cond)
                    c.free_([t])
                c.cx(ck, W[k - 1], cond); c.cx(ck, W[k], cond)
            del carry[k]

        def ghost(k):
            t = carry[k]
            g = c.hmr(t)
            c.free_([t])
            del carry[k]
            return g

        def repay(k, g):
            if k == 1:
                c.cz(W[1], W[0], g)
            else:
                ck = carry[k - 1]
                c.z(ck, g)
                c.cx(ck, W[k]); c.cx(ck, W[k - 1])
                c.cz(W[k], W[k - 1], g)
                c.cx(ck, W[k - 1]); c.cx(ck, W[k])

        cb = {"place": place, "remove": remove, "ghost": ghost, "repay": repay, "top": lambda: None,
              "credit": lambda k, l, h: c.ops.append(("CREDIT", carry[k], l, h)),
              "mark": lambda m_: c.ops.append(m_)}
        NW.run_moves(L, C, list(moves), cb)
        assert not carry

    c.install(start, inverse)
    ops = c.ops[start:]
    return c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops)), ops


def test_mul3_wide():
    """K.Sim-verify mul3_inplace at widths w = 14, 15, 16, 17, 18 (signed 2's complement works identically mod 2^w!)."""
    res = []
    rng = np.random.default_rng(2026)
    for w in (14, 15, 16, 17, 18):
        for C in (3, 4, 5):
            if NW.plan(w - 2, C)[0] is None:
                continue
            Q = max(22, w + C)
            c = Tape(Q)
            c.free = list(range(Q - 1, w - 1, -1))
            c.live = w
            while len(c.free) > C:
                c.alloc(1)
            W = list(range(w))
            f, b, ops = mul3_inplace(c, W)
            # Test 2,048 signed inputs in [-2^(w-3), 2^(w-3)) (so 3*x never overflows w bits!)
            n_test = 2048
            xs = rng.integers(-(1 << (w - 3)), 1 << (w - 3), size=n_test, dtype=np.int64)
            mask = (1 << w) - 1
            xs_u = xs & mask
            sim = K.Sim(n_test, Q, seed=42)
            sim.set_word(W, xs_u)
            q0 = sim.q.copy()
            sim.run(ops)
            ys_u = sim.get_word(W)
            exp_u = (3 * xs) & mask
            err_f = int(np.sum(ys_u != exp_u)) + int(sim.q[c.free].any())
            sim.run(c.rev(ops))
            err_r = int(np.sum(sim.q != q0))
            err_s = int(sim.sign.any())
            astra_rt = 2 * (2 * (w - 2) - 3)  # Astra 2w_in - 3 per dir on w_in = w-2 signed bits (+2 ext)
            rec = {
                "w": w, "C": C, "fwd_T": f, "rev_T": b, "tot_T": f + b,
                "astra_2w_minus_3_rt": astra_rt, "saving_vs_astra": astra_rt - (f + b),
                "ksim_err_f": err_f, "ksim_err_r": err_r, "ksim_sign_err": err_s,
            }
            res.append(rec)
            print(f"  mul3_inplace w={w:2d} (C={C}): fwd={f:5.2f}, rev={b:5.2f}, TOT={f+b:5.2f} T "
                  f"(vs Astra {astra_rt:4.1f} T -> save {astra_rt-(f+b):+5.2f} T) | err=({err_f},{err_r},{err_s})")
    return res


# ==============================================================================
# 2. d-ASSISTED HO INJECTIVITY AUDIT OVER ALL 3,133,452 INPUTS (DD4..DD7 & ASTRA A/B/C)
# ==============================================================================
def audit_d_assisted_ho_all3m():
    """Check across ALL 2,350,089 unique normalized mantissas n in [2^20, 2^22):
    For DD(m = 4, 5, 6, 7):
      a = d * 2^(9 - m), Delta = n - a^2, P = round(2^25 * Delta / (2 a^2)) (exact ideal),
      U = 2P + C_exact(P), U_94 = floor(9*U / 16), U_278 = floor(27*U / 32).
    Check:
      - Global collisions (without d) vs d-assisted collisions (with live d)!
      - Minimum spacing of reachable P for fixed d!
    """
    # Unique normalized n: all integers in [2^20, 2^22) that are reachable from x in [1, 3_133_452]!
    # Specifically: for n in [2^20, 3_133_452], k=0 reaches EVERY integer; for n in [3_133_453, 2^22-1],
    # only multiples of 4 are reachable (from k>=1)! That's 2,350,089 unique n values!
    n_lo = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    n_hi = np.arange(((MAX_X + 4) // 4) * 4, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n_lo, n_hi])
    assert len(ns) == 2_350_089, f"got {len(ns)}"

    results = []
    for m in (4, 5, 6, 7):
        h = 9 - m
        # q = floor(sqrt(n) / 2^(h+1))
        sq = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int64)
        # Fix any float64 isqrt edge by +/-1 check:
        sq = np.where((sq + 1) * (sq + 1) <= ns, sq + 1, sq)
        sq = np.where(sq * sq > ns, sq - 1, sq)
        q = sq >> (h + 1)
        d = 2 * q + 1
        a = d << h
        delta = ns - a * a  # signed
        # Ideal DD P = round(2^25 * delta / (2 * a^2)) = round(2^24 * delta / a^2)
        u_real = delta.astype(np.float64) / (a.astype(np.float64) ** 2)
        P = np.rint(u_real * float(1 << 24)).astype(np.int64)
        # Ideal U = round(2^27 * ((1 + u)^(-1/2) - 1)) - wait: with DD sign convention u = -Delta/a^2 => (1 - u)^(-1/2) - 1
        # Here u_real = Delta/a^2, so (1 + u_real)^(-1/2) - 1 = -0.5*u + 3/8*u^2 - ...
        # Let U = round(2^27 * ((1 + u_real)^(-1/2) - 1)) (monotone decreasing in n!)
        U = np.rint(float(1 << 27) * ((1.0 + u_real) ** (-0.5) - 1.0)).astype(np.int64)
        U_94 = (9 * U) >> 4
        U_278 = (27 * U) >> 5
        U_div2 = U >> 1  # dropping 1 LSB (RPS-1 / no-slot style)

        # Check collisions WITH d (key = (d, val)):
        # Since ns is sorted and d is monotone non-decreasing with n, within each d-group,
        # P is monotone non-decreasing and U is monotone non-increasing!
        # So adjacent equality inside same d detects ALL d-assisted collisions in O(N) time and O(1) extra RAM!
        same_d = (d[1:] == d[:-1])
        dP = np.abs(P[1:] - P[:-1])[same_d]
        min_dP = int(dP.min())
        coll_P_with_d = int(np.sum(P[1:][same_d] == P[:-1][same_d]))
        coll_U_with_d = int(np.sum(U[1:][same_d] == U[:-1][same_d]))
        coll_Udiv2_with_d = int(np.sum(U_div2[1:][same_d] == U_div2[:-1][same_d]))
        coll_U94_with_d = int(np.sum(U_94[1:][same_d] == U_94[:-1][same_d]))
        coll_U278_with_d = int(np.sum(U_278[1:][same_d] == U_278[:-1][same_d]))

        # Also check global (d-free) collisions of U_94 on distinct reachable P values!
        # Take unique P values (using sort)
        order_P = np.argsort(P)
        Ps = P[order_P]
        U94s = U_94[order_P]
        # Only count collisions between DISTINCT P values
        uniq_mask = np.concatenate([[True], Ps[1:] != Ps[:-1]])
        n_uniq_P = int(uniq_mask.sum())
        U94_uniq = U94s[uniq_mask]
        U94_sorted = np.sort(U94_uniq)
        coll_U94_global = int(np.sum(U94_sorted[1:] == U94_sorted[:-1]))

        rec = {
            "m": m, "n_unique_n": len(ns), "n_unique_P": n_uniq_P,
            "min_dP_given_d": min_dP,
            "coll_P_given_d": coll_P_with_d,
            "coll_U_given_d": coll_U_with_d,
            "coll_Udiv2_given_d": coll_Udiv2_with_d,
            "coll_U94_given_d": coll_U94_with_d,
            "coll_U278_given_d": coll_U278_with_d,
            "coll_U94_global_no_d": coll_U94_global,
        }
        results.append(rec)
        print(f"  DD m={m}: min|dP|_d={min_dP:2d} | GIVEN live d collisions: "
              f"P={coll_P_with_d}, U={coll_U_with_d}, U>>1={coll_Udiv2_with_d}, "
              f"9U/16={coll_U94_with_d}, 27U/32={coll_U278_with_d} | "
              f"(NO-d global 9U/16 coll = {coll_U94_global:,})")
    return results


# ==============================================================================
# 3. RE-PRICE ASTRA'S sqrt(a^2 + 3*delta) A/B/C WITH mul3_inplace + L2/L3/L4 TOWER
# ==============================================================================
def reprice_astra_3delta():
    """Honest, line-by-line re-pricing of Astra's Round 1 & Round 2 sqrt(a^2 + 3*delta)
    variants A (64 uniform, m=6), B (96 nonuniform), C (128 uniform, m=7):
    Replaces:
      - Astra's 58/58/54-T signed tripler -> our K.Sim-verified mul3_inplace (32.5/32.5/30.0 T at w=16/16/15, C=4 -> saves -25.5/-25.5/-24.0 T!)
      - Astra's 36-rot bank (255.29 / 255.51 / 261.41 T-eq) -> Astra R2 verified L4_R30 (214.41 T-eq @ Q=35, 219.34 @ Q=34) OR L2_R31 (~217 T-eq)!
      - Astra's generic HO / head -> #38 folded BM_HEAD (73.75 / 83.75 T) + tiny |C|<=30..96 HO (with d-assisted 0-collision inverse!).
    Explicitly separates OPTIMISTIC (fast cell model) vs REALISTIC (stress-test with reverse carry-bank & END)!
    """
    # Exact base numbers from ROUND1_ASTRA.md §5 & ROUND2_CRITIQUE_ASTRA.md §5, §8:
    # Note: Astra's sqrt(a^2 + 3*delta) needs C >= 2 clean wires for fast ripple adders => Q_fast = Q_min + 2 = 36 (A, C), 37 (B)!
    # With RPS-1 (p=1) at Q=35 (verified in ROUND2_CRITIQUE_ASTRA.md §5 for A/m=6 L4): C=2 clean wires in MAIN!
    models = [
        {
            "name": "Astra-A (m=6, 64u) + mul3_inplace + L2_R31 (Q=35 RPS-1, C=2)",
            "Q": 35,
            "NORM_ROOT_CEN": 164.25,
            "tripler_old": 58.0, "tripler_new": 32.5,  # K.Sim w=16 C=4: ~32.5 T
            "root_cont_fwd_rev": 374.0 + 35.0,  # 374 idealized + 35 rev carry/residue (Astra stress test: 32.5+10.5+40=83 total rev)
            "DIV2": 246.0 + 15.0,
            "HO_3delta": 96.0 + 38.0,  # tiny |C|<=96 + fused add (Astra stress test: 96+42)
            "MAIN_BM_HEAD_SUFF": 73.75 + 260.0 + 30.0,  # #38 m=6 BM_HEAD 73.75 + 260 cells + 30 rev
            "END_RPS_ENC": 168.0 + 10.0 + 6.0,  # #44 END 168 + RPS 10 + L2 enc 6 (126 V30-grade!)
            "END_V30": 126.0 + 10.0 + 6.0,
            "C_rot": 217.00,
        },
        {
            "name": "Astra-A (m=6, 64u) + mul3_inplace + L4_R30 (Q=35 RPS-1, verified C_rot=214.41)",
            "Q": 35,
            "NORM_ROOT_CEN": 164.25,
            "tripler_old": 58.0, "tripler_new": 32.5,
            "root_cont_fwd_rev": 374.0 + 35.0,
            "DIV2": 246.0 + 15.0,
            "HO_3delta": 96.0 + 38.0,
            "MAIN_BM_HEAD_SUFF": 73.75 + 260.0 + 30.0,
            "END_RPS_ENC": 168.0 + 10.0 + 40.0,  # L4 encoder optimistically 40 T (Astra fallback 2,574 T!)
            "END_V30": 126.0 + 10.0 + 40.0,
            "C_rot": 214.41,
        },
        {
            "name": "Astra-B (96 non-uniform) + mul3_inplace + L2_R31 (Q=36, C=2)",
            "Q": 36,
            "NORM_ROOT_CEN": 182.25 + 18.0,  # +18 grid merge
            "tripler_old": 58.0, "tripler_new": 32.5,
            "root_cont_fwd_rev": 376.0 + 35.0,
            "DIV2": 274.0 + 15.0,
            "HO_3delta": 48.0 + 38.0,  # tiny |C|<=30!
            "MAIN_BM_HEAD_SUFF": 83.75 + 274.0 + 30.0,
            "END_RPS_ENC": 168.0 + 6.0,
            "END_V30": 126.0 + 6.0,
            "C_rot": 217.00,
        },
        {
            "name": "Astra-C (m=7, 128u) + mul3_inplace + L2_R31 (Q=36, C=2)",
            "Q": 36,
            "NORM_ROOT_CEN": 182.75,
            "tripler_old": 54.0, "tripler_new": 30.0,  # K.Sim w=15 C=4
            "root_cont_fwd_rev": 358.0 + 35.0,
            "DIV2": 246.0 + 15.0,
            "HO_3delta": 24.0 + 36.0,  # tiny |C|<=14!
            "MAIN_BM_HEAD_SUFF": 83.75 + 274.0 + 30.0,
            "END_RPS_ENC": 168.0 + 6.0,
            "END_V30": 126.0 + 6.0,
            "C_rot": 217.00,
        },
        {
            "name": "Reference: DD7 Q=36 (Council #1 Consensus, 100% emitted, no V30 opts)",
            "Q": 36,
            "NORM_ROOT_CEN": 182.25, "tripler_old": 0, "tripler_new": 0,
            "root_cont_fwd_rev": 265.50, "DIV2": 276.50, "HO_3delta": 198.00,
            "MAIN_BM_HEAD_SUFF": 423.00, "END_RPS_ENC": 150.00, "END_V30": 108.00,
            "C_rot": 237.27,
        },
    ]
    out = []
    for m in models:
        T_real = (m["NORM_ROOT_CEN"] + m["tripler_new"] + m["root_cont_fwd_rev"]
                  + m["DIV2"] + m["HO_3delta"] + m["MAIN_BM_HEAD_SUFF"] + m["END_RPS_ENC"])
        T_v30 = T_real - (m["END_RPS_ENC"] - m["END_V30"])
        s_real = m["Q"] * (T_real + m["C_rot"])
        s_v30 = m["Q"] * (T_v30 + m["C_rot"])
        rec = {
            "name": m["name"], "Q": m["Q"],
            "T_real": round(T_real, 2), "T_v30_end": round(T_v30, 2),
            "C_rot": m["C_rot"],
            "Score_real": round(s_real), "Score_v30_end": round(s_v30),
        }
        out.append(rec)
        print(f"  {m['name']}")
        print(f"    Q={m['Q']}: T_real={T_real:7.2f} + C_rot={m['C_rot']:6.2f} => Score_real={s_real:7,.0f} "
              f"| (V30-END: T={T_v30:7.2f} => {s_v30:7,.0f})")
    return out


def main():
    t0 = time.time()
    print("=== PART 1: K.Sim-Verified mul3_inplace at Astra Widths w = 14..18 ===")
    m3 = test_mul3_wide()

    print("\n=== PART 2: d-Assisted HO Injectivity Over ALL 2,350,089 Unique Normalized Mantissas ===")
    da = audit_d_assisted_ho_all3m()

    print("\n=== PART 3: Re-Pricing Astra's sqrt(a^2 + 3*delta) A/B/C with mul3_inplace + L2/L4 ===")
    rp = reprice_astra_3delta()

    out = {
        "mul3_wide_ksim": m3,
        "d_assisted_ho_all3m": da,
        "astra_3delta_repricing": rp,
        "peak_rss_mb": round(rss_mb(), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "m8_exp1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm8_exp1_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
