#!/usr/bin/env python3
"""Test our F_0(Z, s) + F_1(Z, z_lo) Zero-u(T) Parity-Slot H1_m6 AND exact q_0(Z,s) + 1-bit e chi decomposition!
Zero 0.5U guard bit needed, zero held c0, zero u(T)!"""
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
tgt, tol = G.target_tol(x)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)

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
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=50)
    return mg, conv, rot_eq(mg, fire.shape[0])

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 9999, dtype=np.int64)
    np.maximum.at(mx, inv, vals); np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def test_decomp(label, y, K_bits, nb, z_bits=7, par=1):
    """Split Tf (nb bits) = (Z << lo_bits) + z_lo, where Z has z_bits and z_lo has lo_bits = nb - z_bits.
    In units of h_half (= 2 U, i.e., L_K[0] = weight 1!):
      y = 2^K T + L_K, U = 2*(y + h_half) + slot, slot = (T & 1) ^ par.
      h_half_exact(T) = round((h_id(T) - slot) / 2).
    We approximate h_half(T) as:
      h_half(T) = F_0(Z, s) + F_1(Z, z_lo)   (NO t_t? Check with and without - (t_t & ...), wait: t_t is in {0,1} U = 0 or 0.5 h_half!)
    Where:
      F_0(Z, s) = exact 13-bit table of (3/8)*(Z << lo)^2 / 2^(2*lo - ...) + (1-2s)*cub(Z)/2 + quart(Z)/2
                  Wait: F_0(Z, s) is decomposed into:
                    - Q_0(Z, s) = F_0(Z, s) >> K_bits   (6 bits for K=7!)
                    - r_0(Z, s) = F_0(Z, s) & ((1<<K_bits)-1)
                  AND F_0(Z, s) can be computed cleanly by (3 * Z^2 >> ...) + signed cub_tab(Z) (NO big LUT!)
      F_1(Z, z_lo) = sum_{b=0}^{lo_bits-1} z_lo[b] * ((3 * Z) >> (sh_f1 - b))
    Let's test BOTH:
      (a) Pure hardware F_1(Z, z_lo) = sum_{b} z_b * ((3*Z) >> (sh_f1 - b)) + algebraic F_0(Z, s)
      (b) Exact check of chi = C >> 1 forward & backward!
    """
    lo_bits = nb - z_bits
    Lbits = K_bits + 1
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt  # in units of U
    t_t = (Tt & 1) ^ par        # in {0, 1} U
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True

    Z_t = Tf_t >> lo_bits
    zlo_t = Tf_t & ((1 << lo_bits) - 1)

    # Exact quadratic in units of h_half (= U / 2):
    # (3 / 2^{29 - 2*Lbits}) * (Tf + 0.5)^2
    # = (3 / 2^{29 - 2*Lbits - 2*lo_bits}) * Z^2
    # + (3 / 2^{28 - 2*Lbits - lo_bits}) * Z * (z_lo + 0.5)
    # + (3 / 2^{29 - 2*Lbits}) * (z_lo + 0.5)^2
    sh_z2 = 29 - 2 * Lbits - 2 * lo_bits
    sh_f1 = 28 - 2 * Lbits - lo_bits
    # Compute F_1(Z, z_lo) in hardware: W = 3 * Z (exact, z_bits+2 bits), sum_{b=0}^{lo-1} z_b * (W >> (sh_f1 - b))
    # (plus we can include a rounding bias bit or keep b where sh_f1 - b <= z_bits+1)
    W_t = 3 * Z_t
    F1_t = np.zeros_like(Tt)
    n_cadd_bits = 0
    for b in range(lo_bits):
        sh = sh_f1 - b
        if sh >= 0:
            term = (W_t >> sh)
            if term.max() > 0:
                F1_t += ((zlo_t >> b) & 1) * term
                n_cadd_bits += int(term.max()).bit_length()
        else:
            term = (W_t << (-sh))
            F1_t += ((zlo_t >> b) & 1) * term
            n_cadd_bits += int(term.max()).bit_length()

    # Now find the optimal integer F_0(Z, s) per (Z, s) bin!
    # Also check: F_0(Z, s) = F_even(Z) + (1 - 2*s) * F_odd(Z)  (so ONLY Z-tables, NO (Z, s) table!)
    target_hh = (h_id - t_t) / 2.0 - F1_t
    # Average over zlo for each (Z, s)
    idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
    even_hh = 0.5 * (target_hh[idx_p] + target_hh[idx_n])
    odd_hh  = 0.5 * (target_hh[idx_p] - target_hh[idx_n])

    # Notice even_hh is (3 * Z^2 >> sh_z2) + small offset! Check residual even_hh - (3 * Z^2 >> sh_z2)!
    q_z2 = (3 * Z_t * Z_t) >> sh_z2 if sh_z2 >= 0 else (3 * Z_t * Z_t) << (-sh_z2)
    res_even = even_hh - q_z2
    F_even_tab = np.zeros(1 << z_bits, dtype=np.int64)
    F_odd_tab  = np.zeros(1 << z_bits, dtype=np.int64)
    for zi in range(1 << z_bits):
        mk = (Z_t == zi)
        F_even_tab[zi] = int(round(res_even[mk].mean()))
        F_odd_tab[zi]  = int(round(odd_hh[mk].mean()))

    # Ensure U(x=4^k) never crosses +2^20 (exact boundary 1,048,576 -> clamp top bin by -1 so Tp <= 2^nb - 1!)
    h_half_t = np.maximum(q_z2 + F_even_tab[Z_t] + np.where(s_t == 1, -1, 1) * F_odd_tab[Z_t] + F1_t, 0)
    max_T_pos = int(T.max())
    max_L_at_top = int(L_K[T == max_T_pos].max())
    while max_T_pos + ((max_L_at_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
        F_even_tab[(max_T_pos >> lo_bits)] -= 1
        h_half_t = np.maximum(q_z2 + F_even_tab[Z_t] + np.where(s_t == 1, -1, 1) * F_odd_tab[Z_t] + F1_t, 0)
    err_u = (2 * h_half_t + t_t - h_id)[seen]

    hh = h_half_t[T + (1 << nb)]
    slot = (T & 1) ^ par
    Ls = L_K + hh
    C = Ls >> K_bits
    Lpp = Ls & ((1 << K_bits) - 1)
    c0 = C & 1
    Tp = T + C
    U = 2 * (y + hh) + slot
    c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
    inj = len(np.unique(U)) == len(np.unique(y))
    in_rng = (int(U.min()) >= -(1 << 20)) and (int(U.max()) < (1 << 20))

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # Check exact forward & undo chi = C >> 1 via Q_0(Z, s) + e!
    # Forward: Q_h = hh >> K_bits, C >> 1 = (Q_h + (1 - c0)) >> 1 (ALREADY 100% exact!)
    # Better: check C >> 1 - Q_base(Z, s) where Q_base(Z, s) = (F_0(Z, s) >> K_bits) >> 1!
    F0_t = q_z2 + F_even_tab[Z_t] + np.where(s_t == 1, -1, 1) * F_odd_tab[Z_t]
    Q0_in = F0_t[T + (1 << nb)] >> K_bits
    ch = C >> 1
    df_fwd = ch - (Q0_in >> 1)  # range of correction!
    # Undo: estimate T from T' using C_est(Tp) = (F0_t[Tp] >> K_bits) (only depends on Zp, sp!)
    s_p = (Tp < 0).astype(np.int64)
    Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
    Z_p = Tf_p >> lo_bits
    Q0_p = F0_t[Tp + (1 << nb)] >> K_bits
    # 1-step fixed point inverse: T_est = Tp - Q0_p!
    T_est = np.clip(Tp - Q0_p, -(1 << nb), (1 << nb) - 1)
    Q_est = F0_t[T_est + (1 << nb)] >> K_bits
    df_bwd = ch - (Q_est >> 1)

    # Even simpler: check C >> 1 - round_base(Z_p, s_p) directly (ONLY a function of Z_p, s_p!)
    ch_bwd_base = np.zeros((2, 1 << z_bits), dtype=np.int64)
    for si in (0, 1):
        for zi in range(1 << z_bits):
            mk = (s_p == si) & (Z_p == zi)
            if mk.any():
                ch_bwd_base[si, zi] = int(ch[mk].min())
    e_bwd = ch - ch_bwd_base[s_p, Z_p]

    ch_fwd_base = np.zeros((2, 1 << z_bits), dtype=np.int64)
    s_in = (T < 0).astype(np.int64)
    Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
    Z_in = Tf_in >> lo_bits
    for si in (0, 1):
        for zi in range(1 << z_bits):
            mk = (s_in == si) & (Z_in == zi)
            if mk.any():
                ch_fwd_base[si, zi] = int(ch[mk].min())
    e_fwd = ch - ch_fwd_base[s_in, Z_in]

    print(f"{label:22s} (z={z_bits}b, cadd={n_cadd_bits:2d}b, Fev=[{F_even_tab.min()},{F_even_tab.max()}], Fod=[{F_odd_tab.min()},{F_odd_tab.max()}]):", flush=True)
    print(f"   err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] Uok={in_rng} c0b={c0_bad} inj={inj}", flush=True)
    print(f"   33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32})", flush=True)
    print(f"   e_fwd in [{e_fwd.min()},{e_fwd.max()}] | e_bwd in [{e_bwd.min()},{e_bwd.max()}] | df_fwd=[{df_fwd.min()},{df_fwd.max()}] df_bwd=[{df_bwd.min()},{df_bwd.max()}]", flush=True)

cache_p = WORK / "m6_div_cache.npz"
if cache_p.exists():
    dat = np.load(cache_p)
    y_st, y_ex, y_5 = dat["y_st"], dat["y_ex"], dat["y_5"]
else:
    _, q1_st, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
    _, P_st, _ = DC.div_trace(q1_st, d6, 11, [0,0,0,1,2,3,4])
    y_st = -((P_st + 1) >> 1)
    _, q1_ex, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,0,1,2,3])
    _, P_ex, _ = DC.div_trace(q1_ex, d6, 11, [0,0,0,0,1,2,3])
    y_ex = -((P_ex + 1) >> 1)
    _, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, [0,0,1,2,3,4,5])
    _, P_5, _ = DC.div_trace(q1_5, d6, 12, [0,0,1,2,3,4,5])
    y_5 = -((P_5 + 1) >> 1)
    np.savez(cache_p, y_st=y_st, y_ex=y_ex, y_5=y_5)

test_decomp("F1=4 ex  K=7 z=7", y_ex, K_bits=7, nb=12, z_bits=7)
test_decomp("F1=4 ex  K=7 z=8", y_ex, K_bits=7, nb=12, z_bits=8)
test_decomp("F1=4 std K=7 z=8", y_st, K_bits=7, nb=12, z_bits=8)
test_decomp("F1=4 std K=6 z=7", y_st, K_bits=6, nb=13, z_bits=7)
test_decomp("F1=4 ex  K=6 z=7", y_ex, K_bits=6, nb=13, z_bits=7)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
