#!/usr/bin/env python3
"""15-second test of 2-Phase H1_m6 with K1=6 (half the L error -> huge margin!) AND exact 1-comparison chi_2!"""
import math, os, sys, time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM, r54_inv_tail_dc as DC

t0 = time.time()
d = np.load(WORK / "m6_full_cache.npz")
tgt, tol, d6, k6, y_st, y_ex, y_5 = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_st"], d["y_ex"], d["y_5"]
print(f"Loaded cache in {time.time()-t0:.1f}s", flush=True)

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

def test_2p(label, y, z_bits=7, K1=6, par=1):
    K2 = 19 - z_bits
    m_bits = K2 - K1
    L_K1 = y & ((1 << K1) - 1)
    M = (y >> K1) & ((1 << m_bits) - 1)
    Z_s = y >> K2
    s0 = (Z_s < 0).astype(np.int64)
    Zf0 = np.where(s0 == 1, ~Z_s, Z_s) & ((1 << z_bits) - 1)
    Mf0 = np.where(s0 == 1, (~M) & ((1 << m_bits) - 1), M)

    # Phase 1: F1(Zf0, Mf0) in units of U (1 guard bit Gd!), then >> 1 into h_half!
    sh_f1_u = 25 - K1 - K2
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
    # Notice: max(F1_hh) for K1=6, z=7 is ~92 (which can exceed 64 -> c_lo in {0, 1, 2}!)
    # Check c_lo range! For z=8, K2=11, K1=6: max(F1_hh) ~ 46 < 64 -> c_lo in {0, 1}!!
    # Wait: for z=7, K2=12, K1=6: if F1_hh up to 92, L_6 + F1_hh <= 63 + 92 = 155 -> c_lo in {0, 1, 2}!
    # If we split F1_hh = 64*(F1_hh >> 6) + (F1_hh & 63) or just use z=8 (F1_hh <= 46 -> c_lo in {0, 1} ALWAYS!)!
    slot = (M & 1) ^ par
    F1_hh = (F1_u - slot + 1) >> 1
    c_lo = (L_K1 + F1_hh) >> K1
    M_plus = M + c_lo
    M1 = M_plus & ((1 << m_bits) - 1)
    c_lo_bad = int(((c_lo & 1) != ((M1 & 1) ^ slot ^ par)).sum())
    c_lo_max = int(c_lo.max())

    # Phase 2: Z_s is 100% UNCHANGED!
    L1_full = (y & ((1 << K2) - 1)) + F1_hh
    yt_real = 2.0 * y.astype(np.float64)
    h_id_real = RM.f_ideal(yt_real) - yt_real
    want_F0 = (h_id_real - slot) / 2.0 - F1_hh
    F0_tab = np.zeros((2, 1 << z_bits), dtype=np.int64)
    for si in (0, 1):
        for zi in range(1 << z_bits):
            mk = (s0 == si) & (Zf0 == zi)
            if mk.any():
                F0_tab[si, zi] = int(round(want_F0[mk].mean()))
    F0_val = F0_tab[s0, Zf0]
    y2 = y + F1_hh + F0_val
    while y2.max() >= (1 << 19):
        mx_i = int(np.argmax(y2))
        F0_tab[s0[mx_i], Zf0[mx_i]] -= 1
        F0_val = F0_tab[s0, Zf0]
        y2 = y + F1_hh + F0_val

    C_top = (L1_full + F0_val) >> K2
    L2 = (L1_full + F0_val) & ((1 << K2) - 1)
    Z2 = Z_s + C_top
    U = 2 * y2 + slot
    err_u = U - (2 * y + h_id_real)
    inj = len(np.unique(U)) == len(np.unique(y))

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # CHECK EXACT 1-THRESHOLD FORMULA FOR C_top FROM (Z2, L2)!!
    # For each signed Z2 value, C_top takes at most 2 consecutive values {base(Z2), base(Z2)+1}!
    # Check if C_top == base(Z2) + [L2 < thresh(Z2)]!!
    uZ, invZ = np.unique(Z2, return_inverse=True)
    mxC = np.full(len(uZ), -1, dtype=np.int64)
    mnC = np.full(len(uZ), 99, dtype=np.int64)
    np.maximum.at(mxC, invZ, C_top)
    np.minimum.at(mnC, invZ, C_top)
    span = int((mxC - mnC).max())
    # Check exact threshold separability per Z2: max(L2 where C==base+1) < min(L2 where C==base)!
    bad_sep = 0
    min_gap = 99999
    for idx_z, zv in enumerate(uZ):
        if mxC[idx_z] == mnC[idx_z]:
            continue
        mk_z = (Z2 == zv)
        hi_L = L2[mk_z & (C_top == mxC[idx_z])]
        lo_L = L2[mk_z & (C_top == mnC[idx_z])]
        gap = int(lo_L.min()) - int(hi_L.max())
        if gap <= 0:
            bad_sep += 1
        if gap < min_gap:
            min_gap = gap

    # Also check how many top bits of L2 suffice!
    lb_ok = "none"
    for lb in range(1, K2 + 1):
        k_out = ((Z2 + (1 << z_bits)) << lb) | (L2 >> (K2 - lb))
        if conf_count(k_out, C_top) == 0:
            lb_ok = f"{lb}b (gap={min_gap})"
            break

    print(f"{label:24s} (z={z_bits}, K1={K1}, K2={K2}, c_lo_max={c_lo_max}, c_lo_bad={c_lo_bad}, inj={inj}):", flush=True)
    print(f"   err=[{err_u.min():+.2f},{err_u.max():+.2f}] C_top=[{C_top.min()},{C_top.max()}] span/Z2={span} bad_sep={bad_sep} min_gap={min_gap} lb_ok={lb_ok}", flush=True)
    print(f"   33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32})", flush=True)

test_2p("2P ex  z=8 K1=6 K2=11", y_ex, z_bits=8, K1=6)
test_2p("2P std z=8 K1=6 K2=11", y_st, z_bits=8, K1=6)
test_2p("2P ex  z=8 K1=5 K2=11", y_ex, z_bits=8, K1=5)
test_2p("2P ex  z=7 K1=6 K2=12", y_ex, z_bits=7, K1=6)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
