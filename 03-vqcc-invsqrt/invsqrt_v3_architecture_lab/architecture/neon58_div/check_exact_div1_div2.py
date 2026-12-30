import sys, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
import invsqrt_fc_narrow as NW
from prefix import solve as gf2_solve
from vendor.norm_root import SMALL_N

# 1. Exact check of c3(row 7) and c4(row 7) in j=6 wires, and r[-5](j=17) with s[18] included!
rng = np.random.default_rng(77)
x = np.unique(np.r_[np.arange(1, 2049, dtype=np.int64), rng.integers(1, 3133453, 8192, dtype=np.int64)])
k, n, q, delta = imodel.norm_root(x)
for idx_s, val in enumerate(SMALL_N, 1):
    m = (x == idx_s)
    if np.any(m):
        k[m] = 8; n[m] = val
        npr = val >> 6; rem = ((npr >> 14) & 3) - 1; qq = 1
        for j in range(6, -1, -1):
            pair = (npr >> (2 * j)) & 3
            rem = 4 * rem + pair + 4 * qq + 3 if rem < 0 else 4 * rem + pair - 4 * qq - 1
            qq = 2 * qq + int(rem >= 0)
        q[m] = qq; delta[m] = val - (8 * qq + 4) ** 2

# Trace DIV1 j=1..7 exact carries!
F1 = 5
U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
s = {1: (U < 0).astype(np.int64)}
b = {}
low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
v = [(q >> i) & 1 for i in range(7)]

def digit(pos, j):
    if pos == 13 - j: return np.ones_like(U)
    i = pos - 6 + j
    if 0 <= i <= 6: return (q >> i) & 1
    i = 6 - j - pos
    if 1 <= i <= j: return b[i]
    return np.zeros_like(U)

U_hist = {0: U.copy()}
carries = {}
for j in range(1, 18):
    b[j] = 1 - s[j]
    p = low.get(j, -F1)
    # Also compute bit-by-bit carries in the framed adder (exact match to front.py!)
    if j in (6, 7):
        # Compute framed adder carries exactly as NW.fwd!
        a = s[j]
        def dig_j(kk):
            if kk == 13 - j: return np.ones_like(U)
            ii = kk + j - 6
            return v[ii] if ii >= 0 else s[-ii]
        bits = [dig_j(kk) for kk in range(p, 14 - j)] + [np.zeros_like(U)]
        neg = [kk for kk in range(p, 6 - j)]
        # flip neg on bits
        f_bits = [ (1 ^ bits[idx]) if (p + idx) < 6 - j else bits[idx] for idx in range(len(bits)) ]
        if j == 6:
            # tgt before j=6: r[-3] = 1^s5^s4, r[-2..8] = U_hist[5] bits 3..13!
            tgt = [1 ^ s[5] ^ s[4]] + [ (U_hist[5] >> (kk + 5)) & 1 for kk in range(-2, 9) ]
            tgt_f = [ t ^ 1 ^ a for t in tgt ]
            cin_w = a
            src_f = f_bits
        else:
            # j == 7: [x] + bits, [y] + tgt
            x_w = 1 ^ dig_j(-7) # -7 + 7 = 0 < 6 so flipped!
            y_w = 1 ^ dig_j(-6) # -6 + 7 = 1 < 6 so flipped!
            # Wait: check front.py line 98: c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            # sig[6] is dig_j(-7)! So sig[6] in flip -> ONE!
            # cin_w = a ^ x_w ^ sig[6] ^ 1 = a ^ (1^s6) ^ s6 ^ 1 = a!
            tgt = [s[6] ^ s[5], s[6] ^ s[4]] + [ (U_hist[6] >> (kk + 5)) & 1 for kk in range(-3, 8) ]
            tgt_f = [y_w] + [ t ^ 1 ^ a for t in tgt ]
            src_f = [x_w] + f_bits
            cin_w = a
        cs = [cin_w]
        for idx in range(len(tgt_f) - 1):
            c_prev = cs[-1]
            c_next = (src_f[idx] & tgt_f[idx]) | (src_f[idx] & c_prev) | (tgt_f[idx] & c_prev)
            cs.append(c_next)
        carries[j] = cs

    T = np.zeros_like(U)
    for pos in range(p, 14 - j):
        T = T + (digit(pos, j) << (pos + F1))
    if j <= 2:
        T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
    elif j <= 5: cin = digit(p - 1, j)
    elif j == 6: cin = s[6]
    elif j <= 15: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
    else: cin = digit(-6, j)
    ext = 0
    if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
    elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
    elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
    U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
    U = imodel._wrap(U, 15 - j + F1)
    s[j + 1] = (U < 0).astype(np.int64)
    U_hist[j] = U.copy()

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder='little'), 'little')

def check_quad(cols, names, target, label):
    one = (1 << len(target)) - 1
    pk = [pack(c) for c in cols]
    basis = [one] + pk
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            basis.append(pk[i] & pk[j]); pairs.append((i, j))
    sol = gf2_solve(basis, pack(target))
    if sol is None:
        print(f"  {label}: NOT quadratic")
    else:
        nvar = len(cols)
        qterms = [(names[i], names[j]) for idx, (i, j) in enumerate(pairs) if (sol >> (1 + nvar + idx)) & 1]
        lterms = [names[i] for i in range(nvar) if (sol >> (1 + i)) & 1]
        if sol & 1: lterms.append("1")
        print(f"  {label}: QUADRATIC! {len(qterms)} qterms, {len(lterms)} lterms")
        if len(qterms) <= 15:
            print("    lin:", lterms, "quad:", qterms)

print("=== CHECK c2, c3, c4 OF ROW 7 IN ROW 6 LIVE WIRES (WITH c1_6, c2_6, c3_6!) ===")
# At row 6 reverse, live wires at r=2 are: v[0..6], s[1..7], r[-2..7] (post-j6 or pre-j6!), plus carries[6][1..3]!
w6_base = v + [s[i] for i in range(1, 8)] + [(U_hist[6] >> (kk + 5)) & 1 for kk in range(-2, 8)]
n6_base = [f"v{i}" for i in range(7)] + [f"s{i}" for i in range(1, 8)] + [f"r6[{kk}]" for kk in range(-2, 8)]
for k_car in (1, 2, 3, 4):
    w6 = w6_base + [carries[6][m] for m in range(1, k_car + 1)]
    n6 = n6_base + [f"c6_{m}" for m in range(1, k_car + 1)]
    if k_car == 2:
        check_quad(w6, n6, carries[7][2], "c7_2 in (j6 state + c6_1, c6_2)")
    if k_car in (2, 3, 4):
        check_quad(w6, n6, carries[7][3], f"c7_3 in (j6 state + c6_1..{k_car})")
        check_quad(w6, n6, carries[7][4], f"c7_4 in (j6 state + c6_1..{k_car})")

print("\n=== CHECK r[-5](j=17) WITH s[18] INCLUDED ===")
vs18 = v + [s[i] for i in range(1, 19)]
ns18 = [f"v{i}" for i in range(7)] + [f"s{i}" for i in range(1, 19)]
check_quad(vs18, ns18, (U_hist[17] >> 0) & 1, "r[-5](j=17) with s18")
check_quad(vs18, ns18, (U_hist[17] >> 1) & 1, "r[-4](j=17) with s18")

print("\n=== CHECK DIV1 PEBBLING SCHEDULE: CAN CREDIT/NESTED GHOSTS BEAT sched(L, 5)? ===")
for L in range(6, 13):
    print(f"L={L:2d}: C=5 -> {NW.plan(L,5)[1]:.3f} (extra={NW.plan(L,5)[1]-(L+1):.3f}), C=6 -> {NW.plan(L,6)[1]:.3f} (extra={NW.plan(L,6)[1]-(L+1):.3f}), C=7 -> {NW.plan(L,7)[1]:.3f}")
