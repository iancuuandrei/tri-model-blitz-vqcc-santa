#!/usr/bin/env python3
"""Exact 3,133,452-input check of m=6 (Q=35/36!) H1 table truncation, parity slot (zero c0!), chi exactness, and 33r/32r LP!"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC

t0 = time.time()
x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire = fire[1:]
        ang = ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

# Test m=6 F1=4 std ([0,0,0,1,2,3,4], a=11, NO level rows!) and F1=4 plain ([0,0,1,2,3,4,5], a=11!)
for cname, s1, s2 in [
    ("m6 F1=4 plain", [0, 0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 3, 4, 5]),
    ("m6 F1=4 std  ", [0, 0, 0, 1, 2, 3, 4], [0, 0, 0, 1, 2, 3, 4]),
]:
    _, q1, _ = DC.div_trace(delta6 << 4, d6, 11, s1)
    _, P, _ = DC.div_trace(q1, d6, 11, s2)
    y = -((P + 1) >> 1)   # 20-bit signed! 2*y is 21-bit signed!
    print(f"\n=== {cname}: y in [{y.min()}, {y.max()}] ===", flush=True)
    for Lbits in (9, 8):
        # U = 2*y + hp(T), where T = (2*y) >> Lbits = y >> (Lbits - 1)
        T = y >> (Lbits - 1)
        nb = 21 - Lbits - 1  # folded bits of T: Lbits=9 -> nb=11; Lbits=8 -> nb=12
        L_in = (2 * y) & ((1 << Lbits) - 1)
        yt = (T.astype(np.float64) + 0.5) * float(1 << Lbits)
        h_id = np.round(RM.f_ideal(yt) - yt).astype(np.int64)
        for par in (0, 1):
            t_bit = (T & 1) ^ par
            # up(+b) rounding -> c0 = (T' & 1) ^ (U & 1) ^ par ALWAYS!
            hp = h_id + ((h_id ^ t_bit) & 1)
            U = 2 * y + hp
            Ls = L_in + hp
            C = Ls >> Lbits
            Lpp = Ls & ((1 << Lbits) - 1)
            c0 = C & 1
            Tp = U >> Lbits
            c0_bad = int((c0 != ((Tp & 1) ^ (U & 1) ^ par)).sum())
            inj = len(np.unique(U)) == len(np.unique(y))
            Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
            mg33, conv33, req33 = lp_eval(Y, k6, 26, False)
            mg32, conv32, req32 = lp_eval(Y, k6, 26, True)
            s33 = f"{req33:.2f}" if req33 else "FAIL"
            s32 = f"{req32:.2f}" if req32 else "FAIL"
            print(f"  L={Lbits} nb={nb} par={par} (no cross): C=[{C.min()},{C.max()}] c0_bad={c0_bad} inj={inj} | 33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32})", flush=True)

            # Check if C >> 1 is a function of (top k bits of Tf, top 2 bits of Lpp, c0) BOTH before and after T += C!
            if mg33 > 0 and par == 1:
                s_in = (T < 0).astype(np.int64)
                Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
                s_out = (Tp < 0).astype(np.int64)
                Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
                ch_tgt = C >> 1
                l_top2 = Lpp >> (Lbits - 2)
                for ktop in (5, 6, 7):
                    z_in = Tf_in >> (nb - ktop)
                    z_out = Tf_out >> (nb - ktop)
                    # Check if same (z, l_top2, c0) always gives same ch_tgt (jointly for in and out!)
                    key_in = (z_in << 3) | (l_top2 << 1) | c0
                    key_out = (z_out << 3) | (l_top2 << 1) | c0
                    # Check conflicts!
                    def conf(keys, vals):
                        u, inv = np.unique(keys, return_inverse=True)
                        # min and max val per unique key
                        mx = np.full(len(u), -1, dtype=np.int64)
                        mn = np.full(len(u), 999, dtype=np.int64)
                        np.maximum.at(mx, inv, vals)
                        np.minimum.at(mn, inv, vals)
                        return int((mx != mn).sum())
                    c_in = conf(key_in, ch_tgt)
                    c_out = conf(key_out, ch_tgt)
                    c_both = conf(np.concatenate([key_in, key_out]), np.concatenate([ch_tgt, ch_tgt]))
                    print(f"    chi check ktop={ktop} ({ktop+3} inputs): conf_in={c_in} conf_out={c_out} conf_both={c_both}", flush=True)

            # ALSO test L=9 + 1-bit cross term on L_in[8] (top bit of L, i.e., T_fine = y >> 7)!
            if Lbits == 9 and par == 1:
                # Linear cross term: (2*L8 - 1) * round(3 * yt * 128 / 2^27) -> adds at most ±3 units!
                # Even simpler: evaluate h_id on T_fine = (2*y) >> 8 (L=8 precision) while keeping L=9 carry!
                L8 = (L_in >> 8) & 1
                cross = np.round(3.0 * yt * (np.where(L8 == 1, 128.0, -128.0)) / float(1 << 27)).astype(np.int64)
                h_cr = h_id + cross
                hp_cr = h_cr + ((h_cr ^ t_bit) & 1)
                U_cr = 2 * y + hp_cr
                Y_cr = RM.main_rows(U_cr, d6, 6, 5, 1, "zero")
                mg33c, _, req33c = lp_eval(Y_cr, k6, 26, False)
                mg32c, _, req32c = lp_eval(Y_cr, k6, 26, True)
                s33c = f"{req33c:.2f}" if req33c else "FAIL"
                s32c = f"{req32c:.2f}" if req32c else "FAIL"
                print(f"  L=9 nb=11 par=1 (+L8 cross, |cr|<={np.abs(cross).max()}): | 33r mg={mg33c:11.0f} ({s33c}) | 32r mg={mg32c:11.0f} ({s32c})", flush=True)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
