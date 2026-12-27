"""Exhaustive check of Early FOLD_K at DIV1 j=5, j=6, j=7 (showing EVERY failing x in 1..255!)
Also checks exact 3.13M LP margin when keeping special_x4 (if ONLY x=4 fails!) or with 0 patches!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main
from norm_root import SMALL_N
from folded import correction
from router import observable
from exception import target_x4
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

def div1_fold(Q, delta, k_r, fold_j, c8, c9):
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    shift = {5: 3, 6: 2, 7: 0}[fold_j]
    state_at_fold = None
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
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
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
            code_arr = np.where(k_r == 8, c8, np.where(k_r == 9, c9, 0)) << shift
            U = M._wrap((U & ((1 << w) - 1)) ^ code_arr, w)
            cols_st = [s[m] for m in range(1, j + 1)]
            for bp in range(shift, 15 - j + F1):
                cols_st.append((U >> bp) & 1)
            for bi in range(7):
                cols_st.append(((Q - 128) >> bi) & 1)
            state_at_fold = cols_st
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, state_at_fold

# Check EACH class (k=8 and k=9) INDEPENDENTLY first!
for fold_j, codes in [(5, range(1, 4)), (6, range(1, 8)), (7, range(1, 16))]:
    print(f"\n=== fold_j={fold_j} INDEPENDENT CLASS CHECK ===", flush=True)
    for k_cls in (8, 9):
        mask_cls = (k_route == k_cls)
        xs_cls = x255[mask_cls]
        for cd in codes:
            c8 = cd if k_cls == 8 else 0
            c9 = cd if k_cls == 9 else 0
            s, _, _ = div1_fold(q_in, dr_in, k_route, fold_j, c8, c9)
            D = M.div2_dividend(s, np.zeros_like(k_route))
            z, _ = M.div2(q_in, D)
            _, P = M.quotient(z)
            u = 2 * P + h_cor[(P >> 7) + 2048]
            ov = ((u >= 524288) | (u < -524288) | ((u ^ P) < 0)) & mask_cls
            y, r_end = main(q_in, np.clip(u, -524288, 524287))
            off0 = np.where(x255 == 1, 7, np.where(x255 == 2, 4, np.where(x255 == 3, 3, 0))).astype(np.uint64) << 61
            w255 = observable(y, k_route)
            err255 = ((w255.astype(np.uint64) << 28) + off0 - ch.tar[:255]).view(np.int64)
            corr = (((w255[:, None] >> np.arange(33)) & 1) @ d_ang)
            sl = ch.tol[:255] - np.abs(err255 + corr)
            bad = ((sl <= 0) | ov) & mask_cls
            nbad = int(bad.sum())
            bad_xs = x255[bad].tolist()
            # Check min slack excluding x=4 for k=9
            ok_mask = mask_cls & (x255 != 4)
            msl = int(sl[ok_mask].min()) if np.any(ok_mask) else 0
            if nbad <= 3:
                print(f"  k={k_cls} code={cd:2d}: bad={nbad:2d} {bad_xs[:5]}  min_slack(x!=4)={msl:+,d}", flush=True)
            elif cd <= 4:
                print(f"  k={k_cls} code={cd:2d}: bad={nbad:2d} {bad_xs[:5]}  min_slack(x!=4)={msl:+,d}", flush=True)
