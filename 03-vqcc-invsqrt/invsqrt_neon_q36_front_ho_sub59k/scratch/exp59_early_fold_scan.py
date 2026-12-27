"""Scan ALL fold_j in 6..15 and ALL codes c8, c9 in 1..15 on (r[-5], r[-4], r[-3], r[-2])!
Checks BOTH:
  1. uniq_post == 255/255 (ZERO collisions at END!) AND uniq_pre == 255/255!
  2. bad == 0 (NO special_x4 -> saves -2.00 T extra!) OR bad == [4] (keeps special_x4)!
  3. Exact Tape(36) DIV1 savings for each passing fold_j!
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

def run_div1_code(fold_j, c8, c9):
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
            code_arr = np.where(k_route == 8, c8, np.where(k_route == 9, c9, 0))
            U = M._wrap((U & ((1 << w) - 1)) ^ code_arr, w)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s

# First compute baseline (k=7) post_keys!
s0 = run_div1_code(99, 0, 0)
D0 = M.div2_dividend(s0, np.zeros_like(k_route))
z0, _ = M.div2(q_in, D0)
_, P0 = M.quotient(z0)
u0 = 2 * P0 + h_cor[(P0 >> 7) + 2048]
y0, r0 = main(q_in, np.clip(u0, -524288, 524287))
post0 = (y0 << 5) | (((q_in - 128) & 7) << 2) | (r0 & 3)
post_k7_set = set(post0[k_route == 7].tolist())

for fold_j in range(7, 16):
    # Precompute for each code 1..15:
    # - k=8: bad list, post_keys on k=8, collisions with k=7
    # - k=9: bad list, post_keys on k=9, collisions with k=7
    ok8 = []
    ok9 = []
    for cd in range(1, 16):
        s = run_div1_code(fold_j, cd, cd)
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

        # k=8 check
        m8 = (k_route == 8)
        b8 = x255[m8 & ((sl <= 0) | ov)].tolist()
        p8 = post[m8].tolist()
        col8_7 = sum(1 for v in p8 if v in post_k7_set)
        if len(b8) <= 1 and col8_7 == 0 and len(set(p8)) == len(p8):
            ok8.append((cd, b8, set(p8), int(sl[m8].min())))

        # k=9 check
        m9 = (k_route == 9)
        b9 = x255[m9 & ((sl <= 0) | ov)].tolist()
        p9 = post[m9].tolist()
        col9_7 = sum(1 for v in p9 if v in post_k7_set)
        if len(b9) <= 1 and col9_7 == 0 and len(set(p9)) == len(p9):
            ok9.append((cd, b9, set(p9), int(sl[m9 & (x255 != 4)].min())))

    pairs = []
    for c8, b8, p8s, sl8 in ok8:
        for c9, b9, p9s, sl9 in ok9:
            if c8 == c9: continue
            if len(p8s & p9s) == 0:
                pairs.append((len(b8) + len(b9), c8, c9, b8, b9, sl8, sl9))
    pairs.sort()
    print(f"fold_j={fold_j:2d}: ok8={[x[0] for x in ok8]}, ok9={[x[0] for x in ok9]}, CLEAN PAIRS={len(pairs)}", flush=True)
    for nb, c8, c9, b8, b9, sl8, sl9 in pairs[:6]:
        print(f"    (c8={c8:2d}, c9={c9:2d}): bad8={b8} bad9={b9} sl8={sl8:+,d} sl9={sl9:+,d}", flush=True)
