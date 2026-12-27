"""EXHAUSTIVE FULL 3,133,452-INPUT LP SWEEP OF ALL 0-AND CARRY RULES ACROSS DIV1 j=7..16!
WAIT: Remember earlier we saw j=16 d6 (-3.0 T!), j=11 d6 (-3.5 T!), j=10 d7 (-3.5 T!) ALL had
bad=0 and min_sl=+71,998,893 on the 19k screen!!
Let's test EVERY row j=7..16 (for BOTH d6, d7, ~d6, ~d7, 0, 1, sj, ~sj, s6, ~s6) on ALL 3,133,452 inputs,
then GREEDILY STACK all passing rows (plus DIV2 j=18 c5!) and compute EXACT net (dT + dRot)!!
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

# Cache norm_root(1..N) once in memory? Check RAM: 3.13M * int32 * 3 = 36 MB! TINY!
t0 = time.time()
Q_all = np.empty(N, dtype=np.int16)
DR_all = np.empty(N, dtype=np.int16)
K_all = np.empty(N, dtype=np.int8)
CHUNK = 524288
for lo in range(0, N, CHUNK):
    hi = min(N, lo + CHUNK)
    xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
    ko, _, qo, dro = M.norm_root(xs)
    K_all[lo:hi] = ko.astype(np.int8)
    Q_all[lo:hi] = qo.astype(np.int16)
    DR_all[lo:hi] = dro.astype(np.int16)
print(f"Cached norm_root(3.13M) in {time.time()-t0:.1f}s (RAM ~15 MB!)", flush=True)

F1 = 5
def run_div1_rules(Q, delta, rules_dict):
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
            elif rn == '~d6': cin = 1 - d6
            elif rn == 'd7': cin = d7
            elif rn == '~d7': cin = 1 - d7
            elif rn == '0': cin = np.zeros_like(sj)
            elif rn == '1': cin = np.ones_like(sj)
            elif rn == 'sj': cin = sj
            elif rn == '~sj': cin = 1 - sj
            elif rn == 's6': cin = s6
            elif rn == '~s6': cin = 1 - s6
            elif rn == 'd6^d7': cin = d6 ^ d7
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

def full_lp(label, rules_dict):
    t0 = time.time()
    P_all = np.empty(N, dtype=np.int32)
    P255_m = None
    for lo in range(0, N, CHUNK):
        hi = min(N, lo + CHUNK)
        q = Q_all[lo:hi].astype(np.int64)
        dr = DR_all[lo:hi].astype(np.int64)
        s_m = run_div1_rules(q, dr, rules_dict)
        D_m = M.div2_dividend(s_m, np.zeros(hi - lo, dtype=np.int64))
        z_m, _ = M.div2(q, D_m)
        _, P_m = M.quotient(z_m)
        P_all[lo:hi] = P_m.astype(np.int32)
        if lo == 0:
            q_2 = q[:255].copy(); dr_2 = dr[:255].copy(); k_2 = K_all[:255].astype(np.int64)
            for j in range(1, 4):
                q_2[j - 1] = q3[j - 1]; dr_2[j - 1] = dr3[j - 1]; k_2[j - 1] = 8
            s2 = run_div1_rules(q_2, dr_2, rules_dict)
            D2 = M.div2_dividend(s2, np.zeros_like(k_2)) ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_2 - 7)]
            q_2[3] = q4; D2[3] = D4
            z2, _ = M.div2(q_2, D2)
            _, P255_m = M.quotient(z2)
            q255_u, k255_u = q_2, k_2
    ch.p[:] = P_all; ch.raw[:] = P_all[:255]
    ch.prepare(h_base, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        print(f"  {label:38s}: WRAP={ch.wrap} ({time.time()-t0:.1f}s)", flush=True); return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    u255 = 2 * P255_m + h_base[(P255_m >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ P255_m) < 0)):
        print(f"  {label:38s}: x<=255 WRAP ({time.time()-t0:.1f}s)", flush=True); return None
    y255, _ = main(q255_u, u255)
    ch.w[:255] = observable(y255, k255_u)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=0, mask=0, stop=True)[0]
    if r['rejected']:
        print(f"  {label:38s}: REJECTED (bound={r.get('bound', 0):.0f}) ({time.time()-t0:.1f}s)", flush=True)
        return None
    drot = r['charge'] - 234.491391
    print(f"  *** PASS! {label:28s}: m={r['margin']:10,d} C_rot={r['charge']:.4f} dRot={drot:+6.3f} x={r['worst_x']} ({time.time()-t0:.1f}s) ***", flush=True)
    return r

# Test EVERY individual row j=7..16 with its best rule(s) on ALL 3,133,452 inputs!
print("\n=== 1. FULL 3.13M LP PER INDIVIDUAL DIV1 ROW (j=16 down to j=7) ===", flush=True)
winners = {}
for j in [16, 15, 14, 13, 12, 11, 10, 9, 8, 7]:
    best_r = None
    for rn in ('d6', 'd7'):
        r = full_lp(f"DIV1 j={j:2d} {rn}", {j: rn})
        if r is not None:
            if best_r is None or r['margin'] > best_r[1]['margin']:
                best_r = (rn, r)
    if best_r is not None:
        winners[j] = best_r[0]

print(f"\n=== 2. STACKING ALL PASSING DIV1 ROWS: {winners} ===", flush=True)
stacked = {}
for j in sorted(winners.keys(), reverse=True):
    cand = dict(stacked); cand[j] = winners[j]
    r = full_lp(f"STACK {sorted(cand.items())}", cand)
    if r is not None:
        stacked = cand

print(f"\nFINAL STACKED DIV1 0-AND RULES: {stacked}", flush=True)
