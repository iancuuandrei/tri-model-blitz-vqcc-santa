#!/usr/bin/env python3
"""5-SECOND VERIFICATION OF OUR 2-PHASE ZERO-HELD-c0, ZERO-u(T), C_top in {0,1,2} H1_m6 BREAKTHROUGH!
Phase 1: slot = M5[0]^par; add F1(Z, M5) into [Gd, L7, c_lo]; [M5, Z8] += c_lo; clear c_lo = M5'[0]^slot^par! (0 held!)
Phase 2: add F0(Z1, s1) into [L12, c_top0, c_top1]; Z2 = Z1 + C_top; X-measure BOTH c_top0, c_top1 (rebuilt from Z2 + L12_top)!
Checks:
  1) Exact 33r and 32r LP margins across ALL 3,133,452 inputs!
  2) Exact 0-conflict support of C_top (c_top0, c_top1) from (Z2_top, L12_new_top)!
  3) Exact bijectivity (inj=True), U in [-2^20, 2^20), c_lo_bad = 0!
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, invsqrt_fc_gen as G, r37_inv_40_model as RM, r54_inv_tail_dc as DC

t0 = time.time()
x = np.arange(1, 3133452 + 1, dtype=np.int64)
cache_full = WORK / "m6_full_cache.npz"
if cache_full.exists():
    d = np.load(cache_full)
    tgt, tol, d6, k6, y_st, y_ex, y_5 = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_st"], d["y_ex"], d["y_5"]
else:
    tgt, tol = G.target_tol(x)
    _, k6, _, d6, _ = F8.ref_chain(x, 6)
    d0 = np.load(WORK / "m6_div_cache.npz")
    y_st, y_ex, y_5 = d0["y_st"], d0["y_ex"], d0["y_5"]
    np.savez(cache_full, tgt=tgt, tol=tol, d6=d6, k6=k6, y_st=y_st, y_ex=y_ex, y_5=y_5)
print(f"Loaded full cache in {time.time()-t0:.1f}s", flush=True)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0: return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire, ang = fire[1:], ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
    return mg, conv, rot_eq(mg, fire.shape[0])

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 9999, dtype=np.int64)
    np.maximum.at(mx, inv, vals); np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def test_2phase(label, y, z_bits=7, par=1, slot_mode=True, K1=7):
    """2-Phase H1_m6:
      slot_mode=True (F1=4, y is 20-bit signed, U = 2*y_out + slot):
        Split y into L_K1 = y[0..K1-1], M = y[K1..19-z_bits-1], Z8 = y[19-z_bits..19] (z_bits folded + sign s).
        Actually let K2 = 19 - z_bits (so for z_bits=7, K2=12: L7 = y[0..6], M5 = y[7..11], Z8 = y[12..19]!).
        Wait: for z_bits=8, K2=11: L7 = y[0..6], M4 = y[7..10], Z9 = y[11..19] (C_top in [0, 3]!).
    """
    K2 = 19 - z_bits  # number of low bits below Z
    m_bits = K2 - K1  # width of M (between K1 and K2)
    L_K1 = y & ((1 << K1) - 1)
    M = (y >> K1) & ((1 << m_bits) - 1)
    Z_s = y >> K2  # signed (z_bits + 1)-bit integer!
    s0 = (Z_s < 0).astype(np.int64)
    Zf0 = np.where(s0 == 1, ~Z_s, Z_s) & ((1 << z_bits) - 1)
    Mf0 = np.where(s0 == 1, (~M) & ((1 << m_bits) - 1), M)

    # Exact h_ideal(2*y) in units of h_half (= U / 2):
    # y = 2^K2 * Z_s + 2^K1 * M + L_K1
    # Folded: |y| = 2^K2 * Zf0 + 2^K1 * Mf0 + L_f ≈ 2^K2 * Zf0 + 2^K1 * (Mf0 + 0.5)
    # In units of U (= 2*y), (3/2) * (2*y / 2^27)^2 * 2^27 = 3 * 2^{-26} * y^2
    # In units of h_half (= U / 2): (3 * 2^{-27}) * y^2!
    # Cross term: (3 * 2^{-27}) * 2 * (2^K2 * Zf0) * (2^K1 * (Mf0 + 0.5))
    #           = 3 * 2^{K1 + K2 - 26} * Zf0 * (Mf0 + 0.5)
    # For z_bits=7, K2=12, K1=7: K1 + K2 - 26 = -7 -> (3 / 128) * Zf0 * (Mf0 + 0.5)!
    # Notice: Phase 1 computes F1(Zf0, Mf0) in units of h_half (with 1 guard bit Gd = 1 U -> units of U!):
    # In units of U (1 guard bit Gd!): 3 * 2^{K1 + K2 - 25} * Zf0 * (Mf0 + 0.5)
    sh_f1_u = 25 - K1 - K2  # = 6 for K2=12, K1=7!
    W0 = 3 * Zf0
    F1_u = np.zeros_like(y)
    for b in range(m_bits):
        sh = sh_f1_u - b
        if sh > 0:
            term = (W0 >> sh) + ((W0 >> (sh - 1)) & 1)
        elif sh == 0:
            term = W0
        else:
            term = W0 << (-sh)
        F1_u += ((Mf0 >> b) & 1) * term
    # Add slot parity term -t_t inside Gd BEFORE >> 1!
    slot = (M & 1) ^ par
    # Wait: (F1_u - slot + 1) >> 1 in units of h_half!
    # Check if we even need -slot in Phase 1 (or put -slot in Phase 2? Putting -slot in Phase 1 is 1 CNOT into Gd!)
    F1_hh = (F1_u - slot + 1) >> 1
    # Check Phase 1 carry c_lo = (L_K1 + F1_hh) >> K1!
    c_lo = (L_K1 + F1_hh) >> K1
    assert c_lo.max() <= 1 and c_lo.min() >= 0, f"c_lo range [{c_lo.min()},{c_lo.max()}]!"
    # CRITICAL FIX: add c_lo into [M, c_top0] WITHOUT touching Z_s!!
    # So Z_s (Z0, s0) stays 100% UNCHANGED for Phase 2!
    L1_lo = (L_K1 + F1_hh) & ((1 << K1) - 1)
    M_plus = M + c_lo
    M1 = M_plus & ((1 << m_bits) - 1)
    c_m_ovf = M_plus >> m_bits  # added into c_top0!
    c_lo_bad = int((c_lo != ((M1 & 1) ^ slot ^ par)).sum())
    assert c_lo_bad == 0, f"c_lo_bad={c_lo_bad}!"

    # PHASE 2: Z_s (s0, Zf0) is 100% UNCHANGED!
    # Total lower-K2 sum before F0 is L1_full = (c_m_ovf << K2) + (M1 << K1) + L1_lo = (y & ((1<<K2)-1)) + F1_hh!
    L1_full = (y & ((1 << K2) - 1)) + F1_hh
    Z1, s1, Zf1 = Z_s, s0, Zf0

    # Optimal F0(Z0, s0) in units of h_half (depends ONLY on Z0, s0!):
    yt_real = 2.0 * y.astype(np.float64)
    h_id_real = RM.f_ideal(yt_real) - yt_real
    want_F0 = (h_id_real - slot) / 2.0 - F1_hh
    F0_tab = np.zeros((2, 1 << z_bits), dtype=np.int64)
    for si in (0, 1):
        for zi in range(1 << z_bits):
            mk = (s1 == si) & (Zf1 == zi)
            if mk.any():
                F0_tab[si, zi] = int(round(want_F0[mk].mean()))
    F0_val = F0_tab[s1, Zf1]
    y2 = y + F1_hh + F0_val
    while y2.max() >= (1 << 19):
        mx_i = int(np.argmax(y2))
        F0_tab[s1[mx_i], Zf1[mx_i]] -= 1
        F0_val = F0_tab[s1, Zf1]
        y2 = y + F1_hh + F0_val

    C_top = (L1_full + F0_val) >> K2
    L2 = (L1_full + F0_val) & ((1 << K2) - 1)
    Z2 = Z1 + C_top
    U = 2 * y2 + slot
    err_u = U - (2 * y + h_id_real)
    inj = len(np.unique(U)) == len(np.unique(y))

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # CHECK EXACT chi_2 (C_top in {0, 1, 2, ...}) FROM (Z2_top, s2, L2_top)!!
    s2 = (Z2 < 0).astype(np.int64)
    Zf2 = np.where(s2 == 1, ~Z2, Z2) & ((1 << z_bits) - 1)
    chi_info = "none"
    for kb in range(3, z_bits + 1):
        for lb in range(1, 5):
            # Test BOTH Z1 (fwd) and Z2 (bwd) — and check if SAME function works on both (cb==0)!
            k_in  = ((Zf1 >> (z_bits - kb)) << (lb + 1)) | (s1 << lb) | (L2 >> (K2 - lb))
            k_out = ((Zf2 >> (z_bits - kb)) << (lb + 1)) | (s2 << lb) | (L2 >> (K2 - lb))
            c_out = conf_count(k_out, C_top)
            if c_out == 0:
                c_both = conf_count(np.concatenate([k_in, k_out]), np.concatenate([C_top, C_top]))
                chi_info = f"Ztop{kb}+s+{lb}L ({kb+lb+1}b, bwd=0, both_conf={c_both})"
                break
        if chi_info != "none":
            break
    # Also check WITHOUT s (just Zf2_top + L2_top)!
    chi_nos = "none"
    for kb in range(3, z_bits + 1):
        for lb in range(1, 5):
            k_out = ((Zf2 >> (z_bits - kb)) << lb) | (L2 >> (K2 - lb))
            if conf_count(k_out, C_top) == 0:
                k_in = ((Zf1 >> (z_bits - kb)) << lb) | (L2 >> (K2 - lb))
                c_both = conf_count(np.concatenate([k_in, k_out]), np.concatenate([C_top, C_top]))
                chi_nos = f"Ztop{kb}+{lb}L ({kb+lb}b, no_s!, both_conf={c_both})"
                break
        if chi_nos != "none":
            break

    print(f"{label:22s} (z={z_bits}, K1={K1}, K2={K2}, F1_hh=[{F1_hh.min()},{F1_hh.max()}], F0=[{F0_val.min()},{F0_val.max()}]):", flush=True)
    print(f"   err=[{err_u.min():+.2f},{err_u.max():+.2f}] C_top=[{C_top.min()},{C_top.max()}] c_lo_bad={c_lo_bad} inj={inj}", flush=True)
    print(f"   33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32})", flush=True)
    print(f"   chi_2: {chi_info} | no_s: {chi_nos}", flush=True)

test_2phase("2P ex  z=7 K1=7 K2=12", y_ex, z_bits=7, K1=7)
test_2phase("2P std z=7 K1=7 K2=12", y_st, z_bits=7, K1=7)
test_2phase("2P ex  z=8 K1=7 K2=11", y_ex, z_bits=8, K1=7)
test_2phase("2P std z=8 K1=7 K2=11", y_st, z_bits=8, K1=7)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
