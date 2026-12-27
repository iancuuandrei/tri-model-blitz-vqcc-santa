"""Test Early FOLD_K at DIV1 j=5 (and j=6)!
Checks:
  1. All nonzero (code8, code9) flips on (r[-2], r[-1]) at j=5 (and (r[-3], r[-2], r[-1]) at j=6) on x=1..255:
     - Does x=4 avoid h1 overflow WITHOUT special_x4 (-2.00 T!!)?!
     - Does EVERY x in 1..255 pass with ZERO collisions in pre (j=5 state) and post (END state) AND pass 3.13M LP at 71.998M margin?!
  2. Exact pre-state rank and FOLD_K split tree cost at j=5!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main, reference
from norm_root import SMALL_N
from folded import correction
from router import observable
from exception import offset
from screen import Chart

F1 = 5

def div1_with_early_fold(Q, delta, k_route, fold_j, c8, c9):
    """Exact M.div1 with early XOR of c8 (when k==8) and c9 (when k==9) into r[-2], r[-1] at j=5 (or r[-3], r[-2], r[-1] at j=6).
    Wait: in front.py, at j=5:
      r[-1] = ~(sig[4]^sig[3]) -> bit F1-1 = 4
      r[-2] = 1                -> bit F1-2 = 3
    At j=6:
      r[-3] = ~(sig[5]^sig[4]) -> bit F1-3 = 2
    XORing bit b of U directly matches c.cx(i, r[b-F1])!
    Returns (s, U, state_at_fold) where state_at_fold is the 24-bit (at j=5) or 25-bit (at j=6) register!
    """
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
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
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= 16:
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if j == fold_j:
            # XOR code into low bits of U (starting at bit F1-2=3 for j=5, bit F1-3=2 for j=6)
            shift = 3 if fold_j == 5 else 2
            code_arr = np.where(k_route == 8, c8, np.where(k_route == 9, c9, 0)) << shift
            U = M._wrap((U & ((1 << (15 - j + 1 + F1)) - 1)) ^ code_arr, 15 - j + 1 + F1)
            # Capture live register bits visible at FOLD_K rebuild (right BEFORE step(fold_j)):
            # Live wires: sig[1..j] (j bits) + r[p..14-j] (remaining U bits above p) + v (7 bits)!
            # Note: U bits from shift..(14-j+F1) are r[p..14-j], which is (15 - j - p) bits!
            # Wait: at j=5: p=-2 -> r[-2..9] = 12 bits + sig[1..5] (5 bits) + v (7 bits) = 24 bits!
            # At j=6: p=-3 -> r[-3..8] = 12 bits + sig[1..6] (6 bits) + v (7 bits) = 25 bits!
            cols_st = [s[m] for m in range(1, j + 1)]
            for bit_pos in range(shift, 15 - j + F1):
                cols_st.append((U >> bit_pos) & 1)
            for bi in range(7):
                cols_st.append(((Q - 128) >> bi) & 1)
            state_at_fold = cols_st
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U, state_at_fold

# Load reference chart once!
ch = Chart('root')
h_cor = correction()
ch.prepare(h_cor, (0, 1, 3, 2), 4)
for i in range(0, 1048576, 65536):
    ix = slice(i, i + 65536)
    ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
x255 = np.arange(1, 256, dtype=np.int64)
k_orig, _, q, dr = M.norm_root(x255)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q_in = q.copy(); dr_in = dr.copy(); k_route = k_orig.copy()
for j in range(1, 4):
    m = x255 == j
    k_route[m] = 8; q_in[m] = q3[j-1]; dr_in[m] = dr3[j-1]

# Test BOTH fold_j=5 (codes in 0..3 -> 2 bits r[-2], r[-1]) and fold_j=6 (codes in 0..7 -> 3 bits r[-3], r[-2], r[-1])!
# Also check BOTH with x=4 offset=1 (if x=4 doesn't overflow!) AND with x=4 offset=0!
for fold_j, max_c in [(5, 4), (6, 8)]:
    print(f"\n=== TESTING fold_j={fold_j} (codes 1..{max_c-1}, NO special_x4!) ===", flush=True)
    for c8 in range(1, max_c):
        for c9 in range(1, max_c):
            if c8 == c9: continue
            s, U, st_cols = div1_with_early_fold(q_in, dr_in, k_route, fold_j, c8, c9)
            D = M.div2_dividend(s, np.zeros_like(k_route))
            z, _ = M.div2(q_in, D)
            _, P = M.quotient(z)
            u = 2 * P + h_cor[(P >> 7) + 2048]
            ov = int(np.sum((u >= 524288) | (u < -524288) | ((u ^ P) < 0)))
            ov_xs = x255[(u >= 524288) | (u < -524288) | ((u ^ P) < 0)].tolist()
            # Check collisions in pre-state (st_cols) AND post-state (y, v[:3], r[:2])!
            st_keys = sum(col.astype(np.int64) << bi for bi, col in enumerate(st_cols))
            n_uniq_pre = len(np.unique(st_keys))
            if ov > 0:
                print(f"  (c8={c8}, c9={c9}): h1_overflow={ov} at x={ov_xs[:5]} (uniq_pre={n_uniq_pre}/255)", flush=True)
                continue
            y, r_end = main(q_in, u)
            # Check post uniqueness on x=1..255
            post_keys = (y << 5) | (((q_in - 128) & 7) << 2) | (r_end & 3)
            n_uniq_post = len(np.unique(post_keys))
            # Check error on x=1..255 with offset (0 for x>=4, 7,4,3 for x=1,2,3)!
            off0 = np.where(x255 == 1, 7, np.where(x255 == 2, 4, np.where(x255 == 3, 3, 0))).astype(np.uint64) << 61
            w255 = observable(y, k_route)
            err255 = ((w255.astype(np.uint64) << 28) + off0 - ch.tar[:255]).view(np.int64)
            # Check using existing baseline angles first!
            from angles import fit as rational
            ref = rational()
            d_ang = np.array(ref['delta'], dtype=np.int64)
            corr = (((w255[:, None] >> np.arange(33)) & 1) @ d_ang)
            tot_err = np.abs(err255 + corr)
            slacks = ch.tol[:255] - tot_err
            min_sl = int(slacks.min())
            worst_x = int(np.argmin(slacks) + 1)
            print(f"  (c8={c8}, c9={c9}): NO OVERFLOW!! uniq_pre={n_uniq_pre}/255 uniq_post={n_uniq_post}/255 min_slack={min_sl:+,d} (worst_x={worst_x})", flush=True)
            if min_sl > 0 and n_uniq_pre == 255 and n_uniq_post == 255:
                # Run FULL 3.13M LP!
                ch.w[:255] = w255
                ch.error[:255] = err255
                res = ch.lp(drop=0, mask=0, stop=True)[0]
                print(f"    *** FULL 3.13M LP: rejected={res['rejected']} margin={res.get('margin', 0):,} C_rot={res.get('charge', 0):.6f} worst_x={res.get('worst_x')} ***", flush=True)
