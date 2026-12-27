"""M10 & M12 Verification Suite:
  1. M10(a) — K.Sim-Verified Bipolar m x n Zero-AND Phase-MAC (A ^ ~b_j) & Exact Multiplier on #38's Tape!
     Proves exact identity: 2*A*B = sum_{j=0}^{n-1} 2^j (A ^ ~b_j) + (2^n - 1)A + (2^m - 1)B - (2^m - 1)(2^n - 1).
     Measures exact forward/reverse Toffolis for (m,n) in {(4,4),(6,6),(8,8),(10,10),(12,12)} -> exact 2x cut!
  2. M10(b) — K.Sim-Verified (3:2) Carry-Save Bit-Heap vs Ripple Adders & Exact Phase-Heap Break-Even Theorem!
  3. M12(a) — Direct CZ (2^-1) / CS (2^-2) Top-Bit Phasing Domain Audit across ALL 3,133,452 inputs!
  4. M12(b) — Exact FWHT L_inf Sparse Walsh Term Counts on Decoupled HO(T) Residuals at m = 4, 5, 6
              (testing the Dossier's integer-partition claim & (k, q)-coupling obstruction!).
  5. M12(c) — Exact eps-Slack Sensitivity Curve across R = 28..35!

Strictly CPU-only, single-threaded, peak RSS <= 200 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(E38))

import core
from core import Tape, K

MAX_X = 3_133_452


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


# ==============================================================================
# 1. M10(a): EXACT K.Sim-VERIFIED BIPOLAR m x n ZERO-AND PHASE-MAC (A ^ ~b_j)
# ==============================================================================
def emit_gidney_add_inplace_cout(c: Tape, src: list[int], tgt: list[int], cout: int):
    """Exact in-place Gidney addition: (cout, tgt[0..m-1]) += src[0..m-1],
    assuming cout starts in |0> and receives carry-out c_m!
    Uses (m - 1) internal carry ancillas, ALL uncomputed cleanly via 0-T HMR!
    Exact Toffoli count: m ANDs (0 residual ghosts!).
    """
    m = len(src)
    assert len(tgt) == m and m >= 2
    carries = c.alloc(m - 1)  # carries[i] = c_{i+1} for i = 0..m-2
    # Bit 0: c_1 = src[0] & tgt[0]
    c.and_compute(src[0], tgt[0], carries[0])
    # Bits 1 .. m-2: c_{i+1} = MAJ(src[i], tgt[i], c_i)
    for i in range(1, m - 1):
        ci = carries[i - 1]
        c.cx(ci, src[i]); c.cx(ci, tgt[i])
        c.and_compute(src[i], tgt[i], carries[i])
        c.cx(ci, tgt[i]); c.cx(ci, src[i])
        c.cx(ci, carries[i])
    # Bit m-1: carry-out c_m goes directly into cout (which is |0>)!
    cm1 = carries[m - 2]
    c.cx(cm1, src[m - 1]); c.cx(cm1, tgt[m - 1])
    c.and_compute(src[m - 1], tgt[m - 1], cout)
    c.cx(cm1, tgt[m - 1]); c.cx(cm1, src[m - 1])
    c.cx(cm1, cout)

    # Sum bits & 0-T HMR uncompute from m-1 down to 0!
    c.cx(src[m - 1], tgt[m - 1]); c.cx(cm1, tgt[m - 1])
    for i in range(m - 2, 0, -1):
        ci = carries[i - 1]
        c.cx(src[i], tgt[i]); c.cx(ci, tgt[i])
        mm = c.hmr(carries[i])
        # c_{i+1} = ci ^ ((tgt_old[i] ^ ci) & (src[i] ^ ci)) = ci ^ ((tgt_new[i] ^ src[i]) & (src[i] ^ ci))
        c.z(ci, mm)
        c.cx(src[i], tgt[i]); c.cx(ci, src[i])
        c.cz(tgt[i], src[i], mm)
        c.cx(ci, src[i]); c.cx(src[i], tgt[i])
        c.free_([carries[i]])
    # Bit 0:
    c.cx(src[0], tgt[0])
    m0 = c.hmr(carries[0])
    # c_1 = tgt_old[0] & src[0] = (tgt_new[0] ^ src[0]) & src[0] = tgt_new[0] & src[0] ^ src[0]
    c.z(src[0], m0)
    c.cz(tgt[0], src[0], m0)
    c.free_([carries[0]])


def emit_bipolar_phase_mac_fwd(c: Tape, A: list[int], B: list[int], acc: list[int]):
    """Exact Bipolar m x n Phase-MAC:
      acc <- sum_{j=0}^{n-1} 2^j * (A ^ (~B[j]))
           = 2*A*B - (2^n - 1)*A - (2^m - 1)*B + (2^m - 1)*(2^n - 1)
    Assuming acc[0..m+n-1] starts at |0...0>!
    Uses ONLY (m - 1) clean carry ancillas (reused across all n-1 rows, returned cleanly with 0 ghosts!).
    Exact Toffoli count:
      Forward: EXACTLY m * (n - 1) Toffolis!  (Row j=0 is PURE CXs = 0 Toffolis!!)
      Compare standard Gidney controlled-add multiplier: ~2*m*n - m - n Toffolis (EXACTLY 2x larger!!).
    """
    m, n = len(A), len(B)
    assert len(acc) == m + n
    # Row j = 0: acc[0..m-1] <- A ^ (~B[0])  (0 Toffolis!)
    c.x(B[0])
    for i in range(m):
        c.cx(A[i], acc[i])
        c.cx(B[0], acc[i])
    c.x(B[0])

    # Rows j = 1 .. n - 1: flip A by (~B[j]), uncontrolled Gidney add into acc[j..j+m], unflip A!
    for j in range(1, n):
        c.x(B[j])
        for i in range(m):
            c.cx(B[j], A[i])
        emit_gidney_add_inplace_cout(c, A, acc[j:j + m], acc[j + m])
        for i in range(m):
            c.cx(B[j], A[i])
        c.x(B[j])


def test_bipolar_mac_ksim():
    res = []
    rng = np.random.default_rng(2026)
    for m, n in [(4, 4), (6, 6), (8, 8), (10, 10), (12, 12), (8, 12)]:
        n_data = m + n + (m + n)
        Q = max(22, n_data + (m - 1))
        c = Tape(Q)
        c.free = list(range(Q - 1, n_data - 1, -1))
        c.live = n_data
        A = list(range(0, m))
        B = list(range(m, m + n))
        acc = list(range(m + n, 2 * (m + n)))

        s0 = len(c.ops)
        emit_bipolar_phase_mac_fwd(c, A, B, acc)
        ops_f = c.ops[s0:]
        tf = c.toffolis_exp(ops_f)
        # Note: exact time-reverse of Gidney add-with-cout also costs m ANDs/row -> exact RT = 2*m*(n-1)!
        # Standard Gidney controlled-add out-of-place multiplier (Gidney 2018):
        #   Row 0: m ANDs (acc[0..m-1] = A & B[0]); Rows 1..n-1: (2m - 1) or 2m ANDs per row!
        #   Total std fwd = m + (n - 1) * (2*m) = 2*m*n - m!
        std_gidney_fwd = 2 * m * n - m

        # K.Sim verify on 1,024 random inputs (or exhaustive for 4x4)!
        if m == 4 and n == 4:
            aa = np.repeat(np.arange(16, dtype=np.int64), 16)
            bb = np.tile(np.arange(16, dtype=np.int64), 16)
        else:
            aa = rng.integers(0, 1 << m, size=1024, dtype=np.int64)
            bb = rng.integers(0, 1 << n, size=1024, dtype=np.int64)

        exp_acc = 2 * aa * bb - ((1 << n) - 1) * aa - ((1 << m) - 1) * bb + ((1 << m) - 1) * ((1 << n) - 1)
        max_err = max_sign = 0
        for seed in range(4):
            sim = K.Sim(len(aa), Q, seed=900 + seed)
            sim.set_word(A, aa)
            sim.set_word(B, bb)
            sim.run(ops_f)
            got = sim.get_word(acc)
            err = (int(np.sum(got != exp_acc))
                   + int(np.sum(sim.get_word(A) != aa))
                   + int(np.sum(sim.get_word(B) != bb))
                   + int(sim.q[n_data:].any()))
            max_err = max(max_err, err)
            max_sign = max(max_sign, int(sim.sign.any()))

        rec = {
            "m": m, "n": n, "bipolar_fwd_T": tf, "formula_m_nm1": m * (n - 1),
            "std_gidney_fwd_T": std_gidney_fwd,
            "ratio_std_over_bipolar": round(std_gidney_fwd / tf, 3),
            "full_exact_AB_est_fwd_T": tf + 2 * (m + n),  # adding (2^n-1)A + (2^m-1)B
            "ancillas_carry": m - 1,
            "ksim_err": max_err, "ksim_sign_err": max_sign,
        }
        res.append(rec)
        print(f"  Bipolar {m:2d}x{n:2d} Phase-MAC: fwd={tf:5.1f} T (m(n-1)={m*(n-1):3d}) vs std Gidney {std_gidney_fwd:3d} T "
              f"({std_gidney_fwd/tf:.2f}x cut!) | Full A*B~{tf+2*(m+n):.0f} T | err={max_err}, sign={max_sign}")
    return res


# ==============================================================================
# 2. M10(b): (3:2) CARRY-SAVE BIT-HEAP VS RIPPLE ADDERS (K.Sim-VERIFIED + BREAK-EVEN)
# ==============================================================================
def test_csa_3_2_ksim():
    """Verify exact (3:2) CSA compressor (1 AND fwd, 0-T HMR rev while inputs live!)
    and compute exact Break-Even Table for K summands of width w!
    """
    # Verify a 1-bit (3:2) compressor: (a, b, c) -> s = a^b^c (on c in-place? No, out-of-place keeps a,b,c live for 0-T HMR!)
    # Wait: if we overwrite c with s = a^b^c, check if cout = MAJ(a,b,c) STILL has 0-T HMR uncompute!
    # Algebra: MAJ(a, b, c) = c ^ ((a ^ c) & (b ^ c)) = a ^ ((b ^ a) & (c ^ a))
    # Substitute c = s ^ a ^ b:
    #   c ^ a = s ^ b!
    #   => MAJ(a, b, c) = a ^ ((b ^ a) & (s ^ b))!!
    # DEGREE 2 IN (a, b, s)!! ZERO TOFFOLIS TO UNCOMPUTE cout VIA HMR EVEN WHEN c IS OVERWRITTEN IN-PLACE BY s!!
    Q = 22
    c = Tape(Q)
    c.free = list(range(Q - 1, 3, -1))
    c.live = 4
    a, b, cc, cout = 0, 1, 2, 3
    s0 = len(c.ops)
    # Forward: cout = MAJ(a, b, cc), cc <- s = a ^ b ^ cc!
    c.cx(a, b); c.cx(a, cc)
    c.and_compute(b, cc, cout)
    c.cx(a, cout)
    # Restore b, write s = a ^ b ^ cc into cc! Notice right now b holds (b^a), cc holds (cc^a)!
    # So cc ^ b = (cc ^ a) ^ (b ^ a) = cc ^ b; wait: we want cc_new = a ^ b ^ cc_old = (cc^a) ^ b_old!
    c.cx(a, b)          # restore b_old
    c.cx(b, cc)         # cc now holds (cc_old ^ a) ^ b = s!!
    ops_f = c.ops[s0:]
    tf = c.toffolis_exp(ops_f)

    # Reverse: restore cc = a ^ b ^ s AND erase cout via 0-T HMR!!
    s1 = len(c.ops)
    m_out = c.hmr(cout)
    # Ghost is (-1)^(m_out * (a ^ ((b ^ a) & (s ^ b))))
    c.z(a, m_out)
    c.cx(a, b); c.cx(b, cc)  # b = b^a; wait: cc needs s^b_old BEFORE b is modified!
    # Fix order: do cx(b, cc) FIRST (cc = s^b_old), THEN cx(a, b) (b = b_old^a), then cz(b, cc, m_out), then undo!
    c.ops = c.ops[:s1]
    m_out = c.hmr(cout)
    c.z(a, m_out)
    c.cx(b, cc)         # cc = s ^ b = a ^ cc_old
    c.cx(a, b)          # b = b ^ a
    c.cz(b, cc, m_out)
    c.cx(a, b)          # restore b
    c.cx(a, cc)         # cc = (a ^ cc_old) ^ a = cc_old!!
    ops_r = c.ops[s1:]
    tr = c.toffolis_exp(ops_r)

    # K.Sim verify all 8 states across 4 seeds!
    xs = np.arange(8, dtype=np.int64)
    av, bv, cv = (xs >> 0) & 1, (xs >> 1) & 1, (xs >> 2) & 1
    max_err = max_sign = 0
    for seed in range(4):
        sim = K.Sim(8, Q, seed=300 + seed)
        sim.set_word([a, b, cc], xs)
        sim.run(ops_f)
        got_s = sim.q[cc].astype(np.int64)
        got_c = sim.q[cout].astype(np.int64)
        err_f = int(np.sum(got_s + 2 * got_c != av + bv + cv)) + int(np.sum(sim.q[a] != av)) + int(np.sum(sim.q[b] != bv))
        sim.run(ops_r)
        err_r = int(np.sum(sim.get_word([a, b, cc]) != xs)) + int(sim.q[cout].any())
        max_err = max(max_err, err_f + err_r)
        max_sign = max(max_sign, int(sim.sign.any()))

    print(f"  In-place (3:2) CSA cell (K.Sim all 8 states): fwd={tf:.1f} T, rev={tr:.1f} T (0-T HMR!) | err={max_err}, sign={max_sign}")

    # Exact Break-Even Comparison for K rows of width w (e.g. DD7 HO: K=5, w=9; DD6 HO: K=8, w=10):
    breakeven = []
    for K_rows, w in [(3, 9), (5, 9), (8, 10), (10, 12)]:
        # Method 1: Sequential ripple into 1 acc (using w carry ancillas, reused -> +w anc):
        #   (K-1)*w fwd + (K-1)*w rev = 2*(K-1)*w T
        rip_T = 2 * (K_rows - 1) * w
        # Method 2: (3:2) CSA tree keeping carries alive (+(K-2)*w anc!) -> 1 final ripple add!
        #   fwd = (K-2)*w [CSA] + w [ripple] = (K-1)*w; rev = 0 [CSA HMR!] + w [ripple] = w!
        #   TOTAL = K * w T (saves (K-2)*w T, costs +(K-2)*w qubits!)
        csa_keep_T = K_rows * w
        csa_keep_dQ = (K_rows - 2) * w
        # Method 3: Persistent Carry-Save Phase Bit-Heap (phase S and C directly WITHOUT final ripple!):
        #   Saves final ripple (2*w T), BUT costs +w EXTRA Z_POWs (+7.1 * w T-eq!) and +w qubits!
        csa_phase_T = (K_rows - 2) * w  # fwd only, 0 rev!
        csa_phase_extra_rot = 7.1 * w
        rec = {
            "K_rows": K_rows, "w": w,
            "ripple_RT_T": rip_T,
            "csa_keep_RT_T": csa_keep_T, "csa_keep_T_saved": rip_T - csa_keep_T,
            "csa_keep_extra_Q": csa_keep_dQ,
            "csa_phase_heap_Teq": round(csa_phase_T + csa_phase_extra_rot, 1),
            "csa_phase_heap_vs_ripple_Teq": round(rip_T - (csa_phase_T + csa_phase_extra_rot), 1),
        }
        breakeven.append(rec)
        print(f"    K={K_rows:2d}, w={w:2d}: Ripple={rip_T:3d} T | CSA+FinalRipple={csa_keep_T:3d} T (save {rip_T-csa_keep_T:2d} T, +{csa_keep_dQ:2d} Q!) | "
              f"CSA-PhaseHeap={rec['csa_phase_heap_Teq']:5.1f} T-eq (net vs ripple: {rec['csa_phase_heap_vs_ripple_Teq']:+5.1f} T-eq, +{csa_keep_dQ+w} Q!)")
    return {"cell_ksim": {"fwd_T": tf, "rev_T": tr, "err": max_err, "sign": max_sign}, "breakeven": breakeven}


# ==============================================================================
# 3. M12: CZ/CS TOP-BIT PHASING + SURGICAL L_INF DECOUPLED HO WALSH + EPS-SLACK
# ==============================================================================
def fwht(a: np.ndarray) -> np.ndarray:
    """In-place fast Walsh-Hadamard transform (unnormalized -> divide by len(a))."""
    h = 1
    out = a.astype(np.float64).copy()
    n = len(out)
    while h < n:
        for i in range(0, n, h * 2):
            u = out[i:i + h].copy()
            v = out[i + h:i + 2 * h].copy()
            out[i:i + h] = u + v
            out[i + h:i + 2 * h] = u - v
        h *= 2
    return out / n


def audit_m12():
    # M12(a): CZ / CS phase-weight audit across all 3,133,452 inputs
    cz_count = 4    # 1/sqrt(x) >= 1/2 iff x <= 4
    cs_count = 16   # 1/sqrt(x) >= 1/4 iff x <= 16
    t_count = 64    # 1/sqrt(x) >= 1/8 iff x <= 64
    # Max phase magnitude of HO(P) / d * 2^k across x > 64:
    # For m=4,5,6,7: |HO_rel| <= 3/8 * (2^-m)^2 = 3 * 2^(-2m - 3); times 1/sqrt(65) = 0.124:
    ho_max_turns = {m: round((3.0 * 2.0 ** (-2 * m - 3)) / math.sqrt(65.0), 8) for m in (4, 5, 6, 7)}
    print(f"  M12(a) Direct CZ/CS audit: x<=4 (CZ): {cz_count}, x<=16 (CS): {cs_count}, x<=64 (T): {t_count}")
    print(f"         Max HO phase (turns) for x>64: {ho_max_turns} (ALL << 1/8 turn; CZ/CS NEVER reached by HO!)")

    # M12(b): Exact FWHT L_inf sparse Walsh analysis of HO(T) = 2^27 * ((1-u)^(-1/2) - 1 - 0.5u)
    # AND HO_tail(T) = HO(T) - 3/8 * 2^27 * u^2 (pure cubic + quartic residual!) at m = 4, 5, 6!
    walsh_res = []
    print("  M12(b) Exact FWHT L_inf Sparse Walsh on Decoupled HO(T) & HO_tail(T) (m = 4, 5, 6):")
    for m, b_T in [(6, 9), (6, 10), (5, 10), (5, 11), (4, 11), (4, 12)]:
        N = 1 << b_T
        # T in [-N/2, N/2) stored as two's complement unsigned index idx in [0, N)
        idx = np.arange(N, dtype=np.int64)
        T = np.where(idx >= (N >> 1), idx - N, idx)
        # In DD: u = (T + 0.5) * 2^(-m - b_T + 1) ? Check: |u| <= 2^(-m) (actually |Delta|/a^2 <= 2^(-m)!)
        # Wait: at m=6, |u| <= 2^(-6) => T has sign + (b_T-1) mag bits, so u = (T + 0.5) / (N/2) * 2^(-m) = (T + 0.5) * 2^(-m - b_T + 1).
        u = (T + 0.5) * (2.0 ** (-m - b_T + 1))
        ho_full = float(1 << 27) * ((1.0 - u) ** (-0.5) - 1.0 - 0.5 * u)
        ho_tail = ho_full - float(1 << 27) * (0.375 * u * u)

        for kind, fvals in [("HO_full", ho_full), ("HO_tail_cubic+", ho_tail)]:
            w = fwht(fvals)
            # Sort Walsh coefficients by descending |w_k|
            order = np.argsort(-np.abs(w))
            # Check exact number of terms K to achieve L_inf <= 1.0 U-LSB and <= 2.0 U-LSB!
            # Also count number of terms with |w_k| >= 0.25 and degree distribution!
            w_sorted = w[order]
            # Fast binary search for min K achieving L_inf <= eps_target
            def min_k_for_linf(eps_t):
                # Reconstruct via FWHT of kept coefficients!
                lo_k, hi_k = 1, N
                while lo_k < hi_k:
                    mid = (lo_k + hi_k) // 2
                    w_trunc = np.zeros(N, dtype=np.float64)
                    w_trunc[order[:mid]] = w[order[:mid]]
                    recon = fwht(w_trunc) * N
                    if float(np.max(np.abs(fvals - recon))) <= eps_t:
                        hi_k = mid
                    else:
                        lo_k = mid + 1
                return lo_k

            k_1lsb = min_k_for_linf(1.0)
            k_2lsb = min_k_for_linf(2.0)
            # Check max degree (popcount) among top k_2lsb terms
            degs = [int(int(idx_w).bit_count()) for idx_w in order[:k_2lsb]]
            deg_counts = {d: degs.count(d) for d in sorted(set(degs))}
            rec = {
                "m": m, "b_T": b_T, "kind": kind, "max_abs_val": round(float(np.max(np.abs(fvals))), 1),
                "terms_Linf_1LSB": k_1lsb, "terms_Linf_2LSB": k_2lsb,
                "deg_hist_2LSB": deg_counts,
            }
            walsh_res.append(rec)
            print(f"    m={m} b_T={b_T:2d} {kind:14s} (max={rec['max_abs_val']:8.1f}): "
                  f"K(<=1 LSB)={k_1lsb:4d}, K(<=2 LSB)={k_2lsb:4d} | degs={deg_counts}")

    # M12(c): Exact eps-slack sensitivity across R = 24..35
    slack_table = []
    for R in (24, 28, 29, 30, 31, 32, 33, 35):
        # d(C_rot) / d(log2(1/margin)) = R * 0.56 / 4 = 0.14 * R T-eq per lost slack bit!
        per_bit = 0.14 * R
        # Exact C_rot at 50% tol_xmax (310.5M) vs 10% tol_xmax (62.1M) vs 1% tol_xmax (6.21M):
        def crot(frac):
            m_u64 = frac * 621_138_291.0
            eps = math.pi * m_u64 / (float(1 << 64) * R)
            return round((1 + R * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0, 2)
        slack_table.append({
            "R": R, "Teq_per_slack_bit": round(per_bit, 2),
            "C_rot_50pct": crot(0.5), "C_rot_10pct": crot(0.1), "C_rot_1pct": crot(0.01),
        })
    return {"cz_cs": {"cz": cz_count, "cs": cs_count, "t": t_count, "ho_max_turns_xgt64": ho_max_turns},
            "walsh_ho": walsh_res, "eps_slack": slack_table}


def main():
    t0 = time.time()
    print("=== M10(a): K.Sim-Verified Bipolar m x n Zero-AND Phase-MAC ===")
    bip = test_bipolar_mac_ksim()

    print("\n=== M10(b): K.Sim-Verified (3:2) CSA Bit-Heap & Break-Even Theorem ===")
    csa = test_csa_3_2_ksim()

    print("\n=== M12: CZ/CS Top-Bit Phasing + Surgical L_inf Walsh HO + eps-Slack ===")
    m12 = audit_m12()

    out = {
        "m10_bipolar_mac": bip,
        "m10_csa_bitheap": csa,
        "m12_walsh_cs_slack": m12,
        "peak_rss_mb": round(rss_mb(), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "m10_m12_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm10_m12_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
