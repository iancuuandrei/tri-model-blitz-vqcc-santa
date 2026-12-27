"""JACKPOT HUNT: Test 0-AND carry rules (especially d6 and d7!) across ALL DIV1 rows j=7..16
both INDIVIDUALLY and STACKED TOGETHER on the FULL 3,133,452-input LP!
Each DIV1 row converted to a 0-AND carry saves -3.00 to -3.50 T!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from folded import correction
from exception import offset, target_x4
from numeric import M, main
from norm_root import SMALL_N
from angles import fit as rational

ch = Chart('root')
h_base = correction().copy()
N = len(ch.k)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q4, D4 = target_x4()
x255 = np.arange(1, 256, dtype=np.int64)
off255 = offset(x255).astype(np.uint64) << 61

ch.prepare(h_base, (0, 1, 3, 2), 4)
for i in range(0, 1048576, 65536):
    ix = slice(i, i + 65536)
    ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
ref = rational()
d_ang = np.array(ref['delta'], dtype=np.int64)

F1 = 5
def run_div1_rules(Q, delta, rules_dict):
    """rules_dict: {j: rule_name} where rule_name in ('d6','d7','0','1','sj','~sj','s6','d6^d7','d6^sj','d7^sj','d6^s6','d7^s6')."""
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j in rules_dict:
            rn = rules_dict[j]
            d7 = digit(-7, j); d6 = digit(-6, j); sj = s[j]; s6 = s[6]
            if rn == 'd6': cin = d6
            elif rn == 'd7': cin = d7
            elif rn == '0': cin = np.zeros_like(sj)
            elif rn == '1': cin = np.ones_like(sj)
            elif rn == 'sj': cin = sj
            elif rn == '~sj': cin = 1 - sj
            elif rn == 's6': cin = s6
            elif rn == 'd6^d7': cin = d6 ^ d7
            elif rn == 'd6^sj': cin = d6 ^ sj
            elif rn == 'd7^sj': cin = d7 ^ sj
            elif rn == 'd6^s6': cin = d6 ^ s6
            elif rn == 'd7^s6': cin = d7 ^ s6
            else: raise ValueError(rn)
        elif j <= 16: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s

# 1. Quick 19k screen for j=7..16 with rule=d6 and rule=d7!
sample_x = np.unique(np.r_[np.arange(256, 4096), np.linspace(4096, N, 16384, dtype=np.int64)])
ks, _, qs, drs = M.norm_root(sample_x)
s_ref, _ = M.div1(qs, drs)
D_ref = M.div2_dividend(s_ref, np.zeros_like(ks))
ix_s = sample_x - 1

print("=== 1. QUICK SCREEN OF DIV1 j=7..16 (rule=d6 and rule=d7) ===", flush=True)
for mod_j in range(16, 6, -1):
    for rn in ('d6', 'd7', '1', '0'):
        s_m = run_div1_rules(qs, drs, {mod_j: rn})
        D_m = M.div2_dividend(s_m, np.zeros_like(ks))
        dD = np.abs(D_m - D_ref)
        z_m, _ = M.div2(qs, D_m)
        _, P_m = M.quotient(z_m)
        u_m = 2 * P_m + h_base[(P_m >> 7) + 2048]
        ov = int(np.sum((u_m >= 524288) | (u_m < -524288) | ((u_m ^ P_m) < 0)))
        if ov > 0:
            if rn == 'd6': print(f"  j={mod_j:2d} {rn:4s}: WRAP/OV={ov}", flush=True)
            continue
        y_m, _ = main(qs, u_m)
        w_m = observable(y_m, ks)
        err_m = ((w_m.astype(np.uint64) << 28) - ch.tar[ix_s]).view(np.int64)
        corr = (((w_m[:, None] >> np.arange(33)) & 1) @ d_ang)
        sl = ch.tol[ix_s] - np.abs(err_m + corr)
        nbad = int(np.sum(sl <= 0))
        if rn == 'd6' or nbad <= 5:
            print(f"  j={mod_j:2d} {rn:4s}: max|dD|={dD.max():3d} bad(old_ang)={nbad:4d} min_sl={int(sl.min()):+14,d}", flush=True)

# 2. FULL 3,133,452-INPUT LP ON INDIVIDUAL & STACKED d6 RULES!
def full_lp_test(label, rules_dict, div2_j18_c5=False):
    t0 = time.time()
    P_all = np.empty(N, dtype=np.int32)
    P255_m = None
    CHUNK = 524288
    for lo in range(0, N, CHUNK):
        hi = min(N, lo + CHUNK)
        xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
        k_o, _, q, dr = M.norm_root(xs)
        s_m = run_div1_rules(q, dr, rules_dict)
        D_m = M.div2_dividend(s_m, np.zeros_like(k_o))
        if not div2_j18_c5:
            z_m, _ = M.div2(q, D_m)
        else:
            V = D_m.astype(np.int64) << 1
            z_m = {1: (V < 0).astype(np.int64)}
            def dig2(pos, j):
                i = pos - (9 - j)
                if i == 0 or i == 8: return 1
                if 1 <= i <= 7: return (q >> (i - 1)) & 1
                return 0
            for j in range(1, 19):
                p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
                T = np.zeros_like(V)
                for pos in range(p, 19): T = T + (dig2(pos, j) << (pos + 1))
                if j <= 9: cin = 0
                elif j == 10: cin = z_m[j]
                elif j == 11: cin = dig2(-1, j)
                elif j == 18: cin = dig2(p - 1, j)
                else: cin = np.where(z_m[j] == 1, dig2(p - 1, j), dig2(p - 2, j))
                ext = (z_m[11] ^ (q & 1)) if j == 12 else 0
                V = V + ext - (1 - 2 * z_m[j]) * (T + (cin << (p + 1)))
                V = M._wrap(V, (18 if j == 1 else 19 - j) + 1)
                z_m[j + 1] = (V < 0).astype(np.int64)
        _, P_m = M.quotient(z_m)
        P_all[lo:hi] = P_m.astype(np.int32)
        if lo == 0:
            q_2 = q[:255].copy(); dr_2 = dr[:255].copy(); k_2 = k_o[:255].copy()
            for j in range(1, 4):
                m = xs[:255] == j
                k_2[m] = 8; q_2[m] = q3[j-1]; dr_2[m] = dr3[j-1]
            s2 = run_div1_rules(q_2, dr_2, rules_dict)
            D2 = M.div2_dividend(s2, np.zeros_like(k_2)) ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_2 - 7)]
            q_2[3] = q4; D2[3] = D4
            z2, _ = M.div2(q_2, D2)
            _, P255_m = M.quotient(z2)
            q255_use, k255_use = q_2, k_2
    ch.p[:] = P_all; ch.raw[:] = P_all[:255]
    ch.prepare(h_base, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        print(f"  {label:40s}: WRAP={ch.wrap} ({time.time()-t0:.1f}s)", flush=True); return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    u255 = 2 * P255_m + h_base[(P255_m >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ P255_m) < 0)):
        print(f"  {label:40s}: x<=255 WRAP ({time.time()-t0:.1f}s)", flush=True); return None
    y255, _ = main(q255_use, u255)
    ch.w[:255] = observable(y255, k255_use)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=0, mask=0, stop=True)[0]
    if r['rejected']:
        print(f"  {label:40s}: REJECTED (bound={r.get('bound', 0):.0f}) ({time.time()-t0:.1f}s)", flush=True)
        return None
    drot = r['charge'] - 234.491391
    print(f"  *** PASS! {label:32s}: m={r['margin']:10,d} C_rot={r['charge']:.4f} dRot={drot:+6.3f} x={r['worst_x']} ({time.time()-t0:.1f}s) ***", flush=True)
    return r

print("\n=== 2. FULL 3,133,452-INPUT LP TESTS ===", flush=True)
full_lp_test("DIV1 j=16 d6 (-3.0 T!)", {16: 'd6'})
full_lp_test("DIV1 j=15 d6 (-3.0 T!)", {15: 'd6'})
full_lp_test("DIV1 j=14 d6 (-3.0 T!)", {14: 'd6'})
full_lp_test("DIV1 j=16+15 d6 (-6.0 T!)", {16: 'd6', 15: 'd6'})
full_lp_test("DIV1 j=16+15+14 d6 (-9.0 T!)", {16: 'd6', 15: 'd6', 14: 'd6'})
full_lp_test("DIV1 j=16+15+14+13 d6 (-12 T!)", {16: 'd6', 15: 'd6', 14: 'd6', 13: 'd6'})
full_lp_test("DIV1 j=16 d6 + DIV2 j=18 c5 (-6.5 T!)", {16: 'd6'}, div2_j18_c5=True)
