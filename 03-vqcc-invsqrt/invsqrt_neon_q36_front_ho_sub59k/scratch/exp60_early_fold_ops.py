"""Test 0-T and 1-T operations on (r[-5], r[-4], r[-3], r[-2]) for Early FOLD_K at DIV1 j=6 and j=7!
Tests:
  - Adding signed delta in {-4,-3,-2,-1,+1,+2,+3,+4} to low bits of U (1-T reversible!)
  - Conditional XOR on (r[-5], r[-4], r[-3])
Checks for ZERO bad inputs (or ONLY x=4) AND ZERO collisions with k=7!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main
from norm_root import SMALL_N
from folded import correction
from router import observable
from screen import Chart
from angles import fit as rational

F1 = 5
ch = Chart('root')
h_cor = correction()
ch.prepare(h_cor, (0, 1, 3, 2), 4)
for i in range(0, 1048576, 65536):
    ix = slice(i, i + 65536)
    ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
ref = rational()
d_ang = np.array(ref['delta'], dtype=np.int64)

x255 = np.arange(1, 256, dtype=np.int64)
k_orig, _, q, dr = M.norm_root(x255)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q_in = q.copy(); dr_in = dr.copy(); k_route = k_orig.copy()
for j in range(1, 4):
    m = x255 == j
    k_route[m] = 8; q_in[m] = q3[j-1]; dr_in[m] = dr3[j-1]
off0 = np.where(x255 == 1, 7, np.where(x255 == 2, 4, np.where(x255 == 3, 3, 0))).astype(np.uint64) << 61

def run_div1_fn(fold_j, fn_u):
    U = M._wrap(dr_in.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (q_in >> i) & 1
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
        elif j <= 16: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if j == fold_j:
            w = 15 - j + 1 + F1
            U = M._wrap(fn_u(U, s, k_route), w)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s

s0 = run_div1_fn(99, lambda U, s, k: U)
D0 = M.div2_dividend(s0, np.zeros_like(k_route))
z0, _ = M.div2(q_in, D0)
_, P0 = M.quotient(z0)
u0 = 2 * P0 + h_cor[(P0 >> 7) + 2048]
y0, r0 = main(q_in, np.clip(u0, -524288, 524287))
post0 = (y0 << 5) | (((q_in - 128) & 7) << 2) | (r0 & 3)
post_k7 = set(post0[k_route == 7].tolist())

def eval_op(label, fold_j, fn_u):
    s = run_div1_fn(fold_j, fn_u)
    D = M.div2_dividend(s, np.zeros_like(k_route))
    z, _ = M.div2(q_in, D)
    _, P = M.quotient(z)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    ov = (u >= 524288) | (u < -524288) | ((u ^ P) < 0)
    y, r_e = main(q_in, np.clip(u, -524288, 524287))
    w255 = observable(y, k_route)
    err255 = ((w255.astype(np.uint64) << 28) + off0 - ch.tar[:255]).view(np.int64)
    corr = (((w255[:, None] >> np.arange(33)) & 1) @ d_ang)
    sl = ch.tol[:255] - np.abs(err255 + corr)
    post = (y << 5) | (((q_in - 128) & 7) << 2) | (r_e & 3)
    for k_cls in (8, 9):
        m = (k_route == k_cls)
        bad = x255[m & ((sl <= 0) | ov)].tolist()
        col = sum(1 for v in post[m].tolist() if v in post_k7)
        uniq = len(set(post[m].tolist()))
        if col == 0 and uniq == int(m.sum()) and len(bad) <= 2:
            print(f"  *** HIT! j={fold_j} k={k_cls} {label:28s}: bad={bad} col=0 min_sl={int(sl[m & (x255!=4)].min()):+,d}", flush=True)
        elif col <= 2 and len(bad) <= 2:
            print(f"      near j={fold_j} k={k_cls} {label:28s}: bad={bad} col={col} uniq={uniq}/{int(m.sum())}", flush=True)

print("=== Testing reversible ops on low bits of U at j=6, 7, 8, 9 ===", flush=True)
for fold_j in (6, 7, 8, 9):
    # 1. Pure modular additions mod 8 (bits 0..2 = r[-5], r[-4], r[-3]) or mod 16 (bits 0..3):
    # Note: mod-4 add on (r[-4], r[-3]) is ONLY 1 CCX (1 T)!
    for dlt in (-3, -2, -1, 1, 2, 3):
        # Full add to U (or mod 8 on low 3 bits)
        eval_op(f"U_low3 + {dlt:+d} (mod 8)", fold_j, lambda U, s, k, d=dlt: np.where(k>=8, (U & ~7) | ((U + d) & 7), U))
        eval_op(f"U + {dlt:+d} (full)", fold_j, lambda U, s, k, d=dlt: np.where(k>=8, U + d, U))
    # 2. 1-T mod-4 add on bits (1,2) = (r[-4], r[-3]): (r[-3] ^= i & r[-4]; r[-4] ^= i) -> +2 mod 8!
    eval_op("mod4_inc(r[-4],r[-3]) [1T]", fold_j, lambda U, s, k: np.where(k>=8, (U & ~6) | ((((U>>1)+1)&3)<<1), U))
    eval_op("mod4_dec(r[-4],r[-3]) [1T]", fold_j, lambda U, s, k: np.where(k>=8, (U & ~6) | ((((U>>1)-1)&3)<<1), U))
    # 3. 0-T XOR on (r[-5..r[-2]]) with sign-dependent flip (still 1 CCX: flip r[-3] iff s[6]==0 or 1, or flip r[-3]^r[-4]!)
    # Wait: what about flipping r[-3] (0 T) + flipping r[-4] conditionally on r[-3] (1 T: r[-4] ^= i & r[-3])?
    # Note: if r[-3]==0 -> +4; if r[-3]==1 -> -4 + 2 = -2 (or -4 - 2 = -6)! Wait:
    #   If r[-3]==0 -> r[-3]=1 (+4); if we FIRST flip r[-4] when r[-3]==0 -> +4 +/- 2!
    #   What if we want +/-2 ALWAYS? That's mod4_inc/dec on (r[-4], r[-3])!
    #   What about mod-8 on (r[-5],r[-4],r[-3]) with 1 T: flip r[-3] (0 T), and conditionally flip r[-4] on (r[-3]^r[-5])?
    for m_cond in range(4):
        # flip r[-3] unconditionally, AND flip r[-4] when ((U>>2)&1)==(m_cond&1) and ((U>>1)&1)==((m_cond>>1)&1)?
        # Wait: invertible 1-T on (r[-4], r[-3]): apply any of the 24 perms of 2 bits (r[-4], r[-3])!
        pass
    # Test ALL 24 permutations of (r[-4], r[-3]) (2 bits: 0,1,2,3 -> 4!=24 perms, ALL <= 1 T!)
    from itertools import permutations
    for perm in permutations(range(4)):
        if perm == (0, 1, 2, 3): continue
        # Skip pure XORs already tested
        p_arr = np.array(perm, dtype=np.int64)
        eval_op(f"perm24(r[-4,-3])={perm}", fold_j, lambda U, s, k, pa=p_arr: np.where(k>=8, (U & ~6) | (pa[(U>>1)&3] << 1), U))
    # Also test flipping r[-3] ONLY conditioned on s[6], s[5], etc.? No, if conditional on s[6], half inputs don't change -> collisions!
    # What about flipping r[-3] ALWAYS, PLUS flipping r[-4] conditioned on s[j] (sign of current U!!)?!
    # Wait: if U < 0 (s[j]==1), we want U to move UP (+2) or DOWN (-2) toward 0!
    # Check: r[-3] ^= i (always flips bit 2), r[-4] ^= i & (r[-3] ^ s[j]) -> 1 T!
    for bj in (1, 2, 3, 4, 5, 6, 7):
        if bj > fold_j: continue
        for pol in (0, 1):
            # If s[bj]==pol, do U^4; else do U^6?
            eval_op(f"r[-3]^1, r[-4]^(s[{bj}]=={pol})", fold_j,
                    lambda U, s, k, b=bj, po=pol: np.where(k>=8, U ^ (4 | (2 * ((s[b] == po).astype(np.int64)))), U))
            # If (r[-3]==(s[bj]^pol))? No, try: shift toward 0 using sign s[fold_j]!
            eval_op(f"toward_s[{bj}]^{pol} (+/-2..4)", fold_j,
                    lambda U, s, k, b=bj, po=pol: np.where(k>=8, (U & ~6) | ((((U>>1) + np.where(s[b]==po, 1, -1)) & 3) << 1), U))
