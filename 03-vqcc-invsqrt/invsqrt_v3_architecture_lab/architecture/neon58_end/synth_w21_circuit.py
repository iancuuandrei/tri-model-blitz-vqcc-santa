import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from itertools import combinations
from prefix import solve
from logic import factors

# ------------------------------------------------------------------
# 1. Verify EXACT Q37 gross saving on fusion36!
# ------------------------------------------------------------------
import core, bm
from build import make
from oracle import config

coef = config("root")
coef.setdefault("complement", False)
c0, d0 = make(coef)

# Now grant 1 extra free wire (wire 36) during BM_TAIL and BM rows t=0..11 (i.e. all BM except t=12 where tgt[-1]==34)
orig_plus = core.plus
def plus_extra(c, src, tgt, *args, **kwargs):
    stage = c.tags[-1][1]
    old = c.extra
    # In fusion36, BM t=12 has tgt = reg[12:22], where tgt[-1] == 34 (let's check!)
    if stage == "BM_TAIL" or (stage == "BM" and tgt[-1] != 34):
        c.extra = old + [36]
    try:
        return orig_plus(c, src, tgt, *args, **kwargs)
    finally:
        c.extra = old

core.plus = bm.plus = plus_extra
try:
    c1, d1 = make(coef)
finally:
    core.plus = bm.plus = orig_plus

print(f"=== 1. fusion36 Q37 diagnostic (extra wire on BM_TAIL + BM t=0..11) ===")
print(f"  Base estimate:  {d0['estimate']:.3f} T")
print(f"  Extra estimate: {d1['estimate']:.3f} T")
print(f"  GROSS SAVING:   {d0['estimate'] - d1['estimate']:.3f} T  ({(d0['estimate'] - d1['estimate'])*36:.2f} pts at Q36)")
for (s0, s1) in zip(d0["stages"], d1["stages"]):
    if s0[3] != s1[3] or s0[4] != s1[4]:
        print(f"    stage {s0[0]:8s}: fwd {s0[3]}->{s1[3]}, rev {s0[4]}->{s1[4]} (delta {s0[4]-s1[4]:+.3f} T)")

# ------------------------------------------------------------------
# 2. Detailed symplectic rank of w21 on quarters & eighths & global!
# ------------------------------------------------------------------
print("\n=== 2. w21 quarter & eighth exact symplectic ranks ===")
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def symp_rank(n, pairs, qmask):
    rows = [0] * n
    mm = qmask
    while mm:
        lsb = mm & -mm
        i, j = pairs[lsb.bit_length() - 1]
        rows[i] |= 1 << j
        rows[j] |= 1 << i
        mm ^= lsb
    pivs = {}
    for rw in rows:
        while rw:
            p = rw.bit_length() - 1
            if p not in pivs:
                pivs[p] = rw
                break
            rw ^= pivs[p]
    return len(pivs) // 2

def quad_min_rank(cs, one, tt):
    n = len(cs)
    pairs = list(combinations(range(n), 2))
    all_cols = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
    basis = {}
    nulls = []
    for idx, w in enumerate(all_cols):
        m = 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = tt; part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        a, b = basis[p]
        z ^= a; part ^= b
    off = 1 + n
    qnulls = [nv for nv in nulls if (nv >> off)]
    best = (symp_rank(n, pairs, part >> off), part)
    if len(qnulls) <= 12:
        for cm in range(1 << len(qnulls)):
            sol = part
            for bi in range(len(qnulls)):
                if (cm >> bi) & 1: sol ^= qnulls[bi]
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]:
                best = (rk, sol)
    else:
        rng = random.Random(7)
        for _ in range(2000):
            sol = part
            for nv in qnulls:
                if rng.getrandbits(1): sol ^= nv
            rk = symp_rank(n, pairs, sol >> off)
            if rk < best[0]:
                best = (rk, sol)
    return best

def analyze_slice(mask_idx, in_names, label):
    keys = np.zeros(int(mask_idx.sum()), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm][mask_idx] << j
    vals = bits["w21"][mask_idx]
    mp = {}
    for k, val in zip(keys, vals):
        mp[int(k)] = int(val)
    pts = sorted(mp.keys())
    m = len(pts); nin = len(in_names)
    one = (1 << m) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(nin)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    lin = solve([one] + cs, tt)
    if lin is not None:
        print(f"  {label:24s}: cares={m:2d}, AFFINE (rank 0)!")
        return 0
    rk, sol = quad_min_rank(cs, one, tt)
    if rk is not None:
        print(f"  {label:24s}: cares={m:2d}, QUADRATIC min_rank={rk}")
        return rk
    # Try adding 1 product (m0 = A & B) on the nin inputs!
    rng = random.Random(42)
    best_r = 99
    for _ in range(800):
        a = one if rng.getrandbits(1) else 0
        b = one if rng.getrandbits(1) else 0
        for j in range(nin):
            if rng.getrandbits(1): a ^= cs[j]
            if rng.getrandbits(1): b ^= cs[j]
        p = a & b
        rk1, _ = quad_min_rank(cs + [p], one, tt)
        if rk1 is not None and rk1 < best_r:
            best_r = rk1
    print(f"  {label:24s}: cares={m:2d}, deg>=3, with 1 internal AND -> quad_rank={best_r} (total={1+best_r} T)")
    return 1 + best_r

for q21 in (0, 1):
    for q20 in (0, 1):
        m = (bits["q21"] == q21) & (bits["q20"] == q20)
        analyze_slice(m, ["q15","q16","q17","q18","q19","w20"], f"Q({q21},{q20})")

print("--- Eighths (q21, q20, q19) ---")
for top3 in range(8):
    m = ((v_arr >> 4) == top3)
    analyze_slice(m, ["q15","q16","q17","q18","w20"], f"E({top3:03b})")

print("--- Sixteenths (q21, q20, q19, q18) ---")
aff_cnt = 0
r1_cnt = 0
for top4 in range(16):
    m = ((v_arr >> 3) == top4)
    keys = np.zeros(int(m.sum()), dtype=np.int64)
    in_names = ["q15","q16","q17","w20"]
    for j, nm in enumerate(in_names):
        keys |= bits[nm][m] << j
    mp = {int(k): int(val) for k, val in zip(keys, bits["w21"][m])}
    pts = sorted(mp.keys()); mm = len(pts); one = (1 << mm) - 1
    cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(4)]
    tt = sum(mp[pt] << i for i, pt in enumerate(pts))
    lin = solve([one] + cs, tt)
    if lin is not None:
        aff_cnt += 1
        st = "AFFINE"
    else:
        rk, _ = quad_min_rank(cs, one, tt)
        if rk == 1: r1_cnt += 1
        st = f"quad_rk={rk}"
    print(f"  S({top4:04b}): cares={mm:2d} -> {st}")
print(f"Sixteenths summary: {aff_cnt}/16 AFFINE, {r1_cnt}/16 rank-1")
