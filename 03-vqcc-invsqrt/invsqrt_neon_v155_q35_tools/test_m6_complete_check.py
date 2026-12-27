#!/usr/bin/env python3
"""30-second comprehensive check of m=6 (Q=35/36!):
1. Exact 3.13M LP (33r & 32r) for m=6 F1=4 (L=7 no cross; L=8+L7 cross) and m=6 F1=5 (L=8 no cross; L=7 no cross).
2. Real measured Toffoli counts & stage peaks of invsqrt_fc_g8.py at m=6 (cap=36, 35) for NORM+ROOT+CENTRE+DIV1+DIV2+MAIN!
3. Check m=6 w25, w24, w23, q19, q20, q21 retire relations (exact on all 3.13M inputs)!
"""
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

print("=== PART 1: m=6 H1 L=7 (no cross!) AND F1=5 L=8/7 EXACT 3.13M LP ===", flush=True)
# A) m=6 F1=4 std ([0,0,0,1,2,3,4], a=11) with L=7 (T = (2y)>>7 = y>>6, nb=13)
s1_4 = [0, 0, 0, 1, 2, 3, 4]
_, q1_4, _ = DC.div_trace(delta6 << 4, d6, 11, s1_4)
_, P4, _ = DC.div_trace(q1_4, d6, 11, s1_4)
y4 = -((P4 + 1) >> 1)
T4 = y4 >> 6
yt4 = (T4.astype(np.float64) + 0.5) * 128.0
h4 = np.round(RM.f_ideal(yt4) - yt4).astype(np.int64)
for par in (1, 0):
    t_bit = (T4 & 1) ^ par
    hp = h4 + ((h4 ^ t_bit) & 1)
    U4 = 2 * y4 + hp
    c0_bad = int(((((2*y4)&127)+hp)>>7 & 1 != ((U4>>7)&1) ^ (U4&1) ^ par).sum())
    inj = len(np.unique(U4)) == len(np.unique(y4))
    Y4 = RM.main_rows(U4, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y4, k6, 26, False)
    mg32, _, r32 = lp_eval(Y4, k6, 26, True)
    print(f"  m6 F1=4 std L=7 par={par}: c0_bad={c0_bad} inj={inj} | 33r mg={mg33:11.0f} ({r33}) | 32r mg={mg32:11.0f} ({r32})", flush=True)

# B) m=6 F1=4 ex ([0,0,0,0,1,2,3], a=11) with L=7 and L=8!
s1_ex = [0, 0, 0, 0, 1, 2, 3]
_, q1_ex, _ = DC.div_trace(delta6 << 4, d6, 11, s1_ex)
_, Pex, _ = DC.div_trace(q1_ex, d6, 11, s1_ex)
yex = -((Pex + 1) >> 1)
for Lbits in (8, 7):
    Tex = yex >> (Lbits - 1)
    ytex = (Tex.astype(np.float64) + 0.5) * float(1 << Lbits)
    hex_ = np.round(RM.f_ideal(ytex) - ytex).astype(np.int64)
    t_bit = (Tex & 1) ^ 1
    hp = hex_ + ((hex_ ^ t_bit) & 1)
    Uex = 2 * yex + hp
    Yex = RM.main_rows(Uex, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Yex, k6, 26, False)
    mg32, _, r32 = lp_eval(Yex, k6, 26, True)
    print(f"  m6 F1=4 ex  L={Lbits} par=1: | 33r mg={mg33:11.0f} ({r33}) | 32r mg={mg32:11.0f} ({r32})", flush=True)

# C) m=6 F1=5 std ([0,0,1,2,3,4,5], a=12, ZERO level rows!) with L=8 and L=7!
s1_5 = [0, 0, 1, 2, 3, 4, 5]
_, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, s1_5)
_, P5, _ = DC.div_trace(q1_5, d6, 12, s1_5)
y5 = -((P5 + 1) >> 1)
for Lbits in (8, 7):
    T5 = y5 >> Lbits
    yt5 = (T5.astype(np.float64) + 0.5) * float(1 << Lbits)
    h5 = np.round(RM.f_ideal(yt5) - yt5).astype(np.int64)
    U5 = y5 + h5
    Y5 = RM.main_rows(U5, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y5, k6, 26, False)
    mg32, _, r32 = lp_eval(Y5, k6, 26, True)
    print(f"  m6 F1=5 std L={Lbits} (no slot): | 33r mg={mg33:11.0f} ({r33}) | 32r mg={mg32:11.0f} ({r32})", flush=True)

# Part 2: Check m=6 w25, w24, w23, q21, q20, q19, q18 exact relations on ALL 3.13M inputs!
print("\n=== PART 2: m=6 RETIRE RELATIONS (ALL 3,133,452 INPUTS) ===", flush=True)
v6 = (d6 >> 1) & 63  # q16..q21: v[0]=q16 .. v[5]=q21
q21 = (v6 >> 5) & 1
q20 = (v6 >> 4) & 1
w26 = (Y4 >> 26) & 1
w25 = (Y4 >> 25) & 1
w24 = (Y4 >> 24) & 1
w23 = (Y4 >> 23) & 1
w22 = (Y4 >> 22) & 1
w21 = (Y4 >> 21) & 1
print(f"  w26==1 always: {bool((w26 == 1).all())}", flush=True)
print(f"  w25 == 1 ^ q21 ^ (q20 & w24): bad={int((w25 != (1 ^ q21 ^ (q20 & w24))).sum())}", flush=True)
# Check if q21, q20, q19, q18 are functions of (w21..w25, q16..q20)!
for qi, qname in [(5, "q21"), (4, "q20"), (3, "q19"), (2, "q18")]:
    qbit = (v6 >> qi) & 1
    # Test against (w20..w25) + lower q's
    # Pack w20..w25 (6 bits) + q16..q(16+qi-1)
    code = ((Y4 >> 20) & 63) | ((v6 & ((1 << qi) - 1)) << 6)
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, qbit); np.minimum.at(mn, inv, qbit)
    bad = int((mx != mn).sum())
    print(f"  {qname} fn of (w20..w25, lower v): conflicts={bad} (distinct patterns={len(u)})", flush=True)

# Check if w24 is fn of (v6, w23) and w23 is fn of (v6, w22)
for wname, wtgt, wlow in [("w24", w24, w23), ("w23", w23, w22), ("w22", w22, w21)]:
    code = (v6 << 1) | wlow
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, wtgt); np.minimum.at(mn, inv, wtgt)
    print(f"  {wname} fn of (v[0..5], {wname[:-1]}{int(wname[1:])-1}): conflicts={int((mx!=mn).sum())} (patterns={len(u)})", flush=True)

# Part 3: Measure REAL Toffoli counts of invsqrt_fc_g8 at m=6 (cap=36) without H1 (just NORM+ROOT+CENTRE+DIV1+DIV2+MAIN)!
print("\n=== PART 3: REAL MEASURED invsqrt_fc_g8 AT m=6 (cap=36, 35) ===", flush=True)
F8.a_top = lambda cfg: {8: 8, 7: 10, 6: 12}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))
for cap in (36, 35):
    for F1, s1, s2 in [(5, [0,0,1,2,3,4,5], [0,0,1,2,3,4,5]), (4, [0,0,0,1,2,3,4], [0,0,0,1,2,3,4])]:
        os.environ["R56_LEV"] = "J" if F1 == 4 else ""
        cfg6 = dict(F8.CFG, m=6, F1=F1, fe=0, hx=0, tk=0, nocorr=1, bt=5, br=6, top0=1, narrow=1,
                    cuccaro_fwd=1, cap=cap, sched1=s1, sched2=s2, _fc2_blast=1)
        try:
            rel6 = F8.relations(cfg6)
            c, regs = F8.build(cfg6, ["root", "centre", "div1", "div2", "main"], relations=rel6)
            mir = F8.K.Circ.mirror_blocks(c.ops, c.blocks)
            print(f"  m=6 F1={F1} cap={cap}: fwd_exp={c.toffolis_exp():.1f} undo_exp={c.toffolis_exp(mir):.1f} total_noH1_noEND={c.toffolis_exp()+c.toffolis_exp(mir):.1f} peak={c.peak} stage_peaks={c.stage_peaks} stage_counts={c.stage_counts()}", flush=True)
        except Exception as e:
            print(f"  m=6 F1={F1} cap={cap}: EXC {type(e).__name__}: {e}", flush=True)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
