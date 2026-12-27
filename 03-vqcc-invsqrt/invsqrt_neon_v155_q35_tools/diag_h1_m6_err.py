#!/usr/bin/env python3
"""2-second exact error decomposition for H1_m6 (quadratic truncation vs cubic table vs quartic vs rounding)
+ check how much margin each piece buys!"""
import math, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, invsqrt_fc_gen as G, r37_inv_40_model as RM, r54_inv_tail_dc as DC

x = np.arange(1, 3133452 + 1, dtype=np.int64)
tgt, tol = G.target_tol(x)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)

def analyze(label, K_bits, nb, slot_mode=True):
    Lbits = K_bits + (1 if slot_mode else 0)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt

    # Exact mathematical Taylor series of h_id(yt):
    # Quad term: 3/2 * yt^2 / 2^27 = 3 * 2^{2*Lbits - 28} * (Tf + 0.5)^2
    # Wait: (Tf + 0.5)^2 = 2^nb * Tf - sum_{i<j} 2^{i+j} (Tf_i ^ Tf_j) + 0.25!
    # CHECK THAT IDENTITY!
    Tf_f = Tf_t.astype(np.float64)
    quad_exact = 3.0 * (2.0 ** (2 * Lbits - 28)) * ((Tf_f + 0.5) ** 2)
    pair_sum = np.zeros_like(Tf_f)
    for j in range(nb):
        for i in range(j):
            pair_sum += (2.0 ** (i + j)) * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
    quad_id = 3.0 * (2.0 ** (2 * Lbits - 28)) * ((2.0 ** nb) * Tf_f - pair_sum + 0.25)
    print(f"\n=== {label} (K={K_bits}, nb={nb}, Lbits={Lbits}, slot={slot_mode}) ===")
    print(f"  Exact quad identity max diff: {np.abs(quad_exact - quad_id).max():.3e}")

    # Residual h_id - quad_exact = odd (cubic + quintic) + even (quartic)!
    res = h_id - quad_exact
    idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
    odd = 0.5 * (res[idx_p] - res[idx_n])   # positive for s=0, negative for s=1 -> sign = (1-2s)
    even = 0.5 * (res[idx_p] + res[idx_n])
    print(f"  odd (cubic) range: [{odd.min():.2f}, {odd.max():.2f}] | even (quartic) range: [{even.min():.2f}, {even.max():.2f}]")

    # Truncation error of pair weights in HALF-U units vs U units!
    # Exact weight of pair (i,j) in U units is 3 * 2^{i+j + 2*Lbits - 28}.
    sh_u = 28 - 2 * Lbits
    for unit_name, scale in [("U-units (Gd=1U)", 1), ("half-U (Gd=0.5U)", 2)]:
        # Wait: exact linear coeff in scale*U is 3 * scale * 2^{nb - sh_u}
        # Exact pair coeff in scale*U is 3 * scale * 2^{i+j - sh_u}
        # Count errors for dropping i+j < cut!
        for cut in (sh_u, sh_u - 1, sh_u - 2):
            approx_q = np.zeros_like(Tf_f)
            # exact linear
            lin_exact = 3.0 * (2.0 ** (nb - sh_u)) * Tf_f
            # exact pairs >= cut rounded to nearest 1/scale
            psum = np.zeros_like(Tf_f)
            npairs = 0
            for j in range(nb):
                for i in range(j):
                    if i + j >= cut:
                        w = round(3.0 * scale * (2.0 ** (i + j - sh_u))) / scale
                        psum += w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                        npairs += 1
            qerr = (lin_exact - psum) - (quad_exact - 3.0 * (2.0 ** (-sh_u)) * 0.25)
            # Center qerr by mean!
            qerr -= 0.5 * (qerr.min() + qerr.max())
            print(f"    {unit_name:18s} cut=sh-{sh_u-cut} (np={npairs:2d}): max_quad_err = +/-{np.abs(qerr).max():.3f} U")

    # Cubic table error for cbits = 5, 6, 7, 8!
    for cb in (5, 6, 7, 8):
        tc = Tf_t >> (nb - cb)
        tab = np.zeros(1 << cb)
        for ci in range(1 << cb):
            mk = (tc == ci)
            tab[ci] = 0.5 * (odd[mk].min() + odd[mk].max())
        cerr = np.abs(odd - tab[tc]).max()
        print(f"    cubic {cb}-bit table (1<<{cb} entries): max_cub_err = +/-{cerr:.3f} U")

analyze("m6 F1=4 K=7", 7, 12, slot_mode=True)
analyze("m6 F1=4 K=6", 6, 13, slot_mode=True)
analyze("m6 F1=5 K=7", 7, 13, slot_mode=False)
