#!/usr/bin/env python3
"""Fast (uses m6_div_cache.npz!) test of clean 1-guard H1_m6 (NO 5x floor bug!) + exact 1-bit chi support!"""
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
dat = np.load(WORK / "m6_div_cache.npz")
y_st, y_ex, y_5 = dat["y_st"], dat["y_ex"], dat["y_5"]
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
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=40)
    return mg, conv, rot_eq(mg, fire.shape[0])

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 9999, dtype=np.int64)
    np.maximum.at(mx, inv, vals); np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def test_clean(label, y, K_bits, nb, z_bits=7, par=1, gd_bits=1):
    """Hardware-exact 1-guard-bit (Gd = 1 U = 0.5 h_half) or 0-guard-bit F_0(Z, s) + F_1(Z, z_lo)!
    In units of 2^{-gd_bits} h_half (for gd_bits=1: units of U = 0.5 h_half, ONLY 1 guard wire Gd!):
      W = 3 * Z
      F1_g = sum_{b=0}^{lo-1} z_b * ((W >> (sh_f1 - gd_bits - b))  [rounded by +1 on bit -1!])
      F0_g = (3 * Z^2 >> (sh_z2 - gd_bits)) + F_even(Z) + (1-2s)*F_odd(Z)
      h_half = (F0_g + F1_g - t_t + (1 << (gd_bits-1))) >> gd_bits
    NOTE: When gd_bits == 1, R = [Gd, L_K[0..K-1], c0] has ONLY ONE guard wire Gd (cleared by CNOTs!)
    AND F1_g adds into R starting at Gd!
    """
    lo_bits = nb - z_bits
    Lbits = K_bits + 1
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt  # in units of U!
    t_t = (Tt & 1) ^ par        # in {0, 1} U!
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True

    Z_t = Tf_t >> lo_bits
    zlo_t = Tf_t & ((1 << lo_bits) - 1)
    # In units of 2^{1 - gd_bits} U (gd_bits=1 -> 1 U; gd_bits=2 -> 0.5 U)
    sh_z2 = 29 - 2 * Lbits - 2 * lo_bits - gd_bits
    sh_f1 = 28 - 2 * Lbits - lo_bits - gd_bits
    W_t = 3 * Z_t
    F1_g = np.zeros_like(Tt)
    n_cadd_bits = 0
    for b in range(lo_bits):
        sh = sh_f1 - b
        if sh > 0:
            # Round-to-nearest by adding bit (sh-1) = just (W_t + (1<<(sh-1))) >> sh? Even simpler in HW:
            # just use (W_t >> sh) and keep the bias inside F_even_tab, OR add bit (sh-1) as carry-in!
            # Adding bit (sh-1) as carry-in to A.add is FREE (0 extra Tof!!)!
            term = (W_t >> sh) + ((W_t >> (sh - 1)) & 1)
            if term.max() > 0:
                F1_g += ((zlo_t >> b) & 1) * term
                n_cadd_bits += int(term.max()).bit_length()
        elif sh == 0:
            F1_g += ((zlo_t >> b) & 1) * W_t
            n_cadd_bits += int(W_t.max()).bit_length()
        else:
            term = W_t << (-sh)
            F1_g += ((zlo_t >> b) & 1) * term
            n_cadd_bits += int(term.max()).bit_length()

    # Exact target in Gd units (2^{gd_bits-1} * U)
    scale = float(1 << (gd_bits - 1))
    target_g = scale * (h_id - t_t) - F1_g
    idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
    even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
    odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])
    q_z2 = ((3 * Z_t * Z_t) >> sh_z2) if sh_z2 >= 0 else ((3 * Z_t * Z_t) << (-sh_z2))
    res_ev = even_g - q_z2
    F_ev = np.zeros(1 << z_bits, dtype=np.int64)
    F_od = np.zeros(1 << z_bits, dtype=np.int64)
    for zi in range(1 << z_bits):
        mk = (Z_t == zi)
        F_ev[zi] = int(round(res_ev[mk].mean()))
        F_od[zi] = int(round(odd_g[mk].mean()))

    # Notice: in HW with gd_bits=1 (Gd = 1 U), t_t is subtracted in Gd (1 CNOT into Gd before >> 1 = 0 Tof!)
    tot_g = q_z2 + F_ev[Z_t] + np.where(s_t == 1, -1, 1) * F_od[Z_t] + F1_g - (t_t << (gd_bits - 1)) + (1 << (gd_bits - 1))
    h_half_t = np.maximum(tot_g >> gd_bits, 0)
    # Clamp top bin so U <= 2^20 - 1 (Tp <= 2^nb - 1) on x=4^k!
    max_T_pos = int(T.max())
    max_L_top = int(L_K[T == max_T_pos].max())
    while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
        F_ev[max_T_pos >> lo_bits] -= (1 << gd_bits)
        tot_g = q_z2 + F_ev[Z_t] + np.where(s_t == 1, -1, 1) * F_od[Z_t] + F1_g - (t_t << (gd_bits - 1)) + (1 << (gd_bits - 1))
        h_half_t = np.maximum(tot_g >> gd_bits, 0)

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

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # Check exact 1-bit chi correction support!
    ch = C >> 1
    s_in = (T < 0).astype(np.int64); Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1); Z_in = Tf_in >> lo_bits
    s_p = (Tp < 0).astype(np.int64); Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1); Z_p = Tf_p >> lo_bits
    base_f = np.zeros((2, 1 << z_bits), dtype=np.int64)
    base_b = np.zeros((2, 1 << z_bits), dtype=np.int64)
    for si in (0, 1):
        for zi in range(1 << z_bits):
            m1 = (s_in == si) & (Z_in == zi)
            if m1.any(): base_f[si, zi] = int(ch[m1].min())
            m2 = (s_p == si) & (Z_p == zi)
            if m2.any(): base_b[si, zi] = int(ch[m2].min())
    ef = ch - base_f[s_in, Z_in]
    eb = ch - base_b[s_p, Z_p]
    # Check minimum bit support for ef and eb!
    # Forward: ch = ((hh >> K_bits) + 1 - c0) >> 1 -> depends ONLY on (T, c0), ZERO Lpp bits!
    # Check how many top bits of Tf_in + s_in + c0 determine ef!
    f_supp = "none"
    for kb in range(z_bits, nb + 1):
        kf = ((Tf_in >> (nb - kb)) << 2) | (s_in << 1) | c0
        if conf_count(kf, ef) == 0:
            f_supp = f"top{kb}+s+c0({kb+2}b,0L)"
            break
    b_supp = "none"
    for kb in range(z_bits, nb + 1):
        for lb in range(0, 4):
            kb_key = ((Tf_p >> (nb - kb)) << (2 + lb)) | (s_p << (1 + lb)) | ((Lpp >> (K_bits - lb)) << 1) | c0
            if conf_count(kb_key, eb) == 0:
                b_supp = f"top{kb}+s+{lb}L+c0({kb+lb+2}b)"
                break
        if b_supp != "none":
            break

    print(f"{label:22s} (gd={gd_bits}, z={z_bits}b, cadd={n_cadd_bits:2d}b, ev=[{F_ev.min()},{F_ev.max()}], od=[{F_od.min()},{F_od.max()}]):", flush=True)
    print(f"   err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] c0b={c0_bad} inj={inj}", flush=True)
    print(f"   33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32})", flush=True)
    print(f"   ef in [0,{ef.max()}] ({f_supp}) | eb in [0,{eb.max()}] ({b_supp})", flush=True)

test_clean("ex  K=7 z=7 gd=1", y_ex, 7, 12, z_bits=7, gd_bits=1)
test_clean("ex  K=7 z=8 gd=1", y_ex, 7, 12, z_bits=8, gd_bits=1)
test_clean("std K=7 z=7 gd=1", y_st, 7, 12, z_bits=7, gd_bits=1)
test_clean("std K=7 z=8 gd=1", y_st, 7, 12, z_bits=8, gd_bits=1)
test_clean("ex  K=6 z=7 gd=1", y_ex, 6, 13, z_bits=7, gd_bits=1)
test_clean("std K=6 z=7 gd=1", y_st, 6, 13, z_bits=7, gd_bits=1)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
