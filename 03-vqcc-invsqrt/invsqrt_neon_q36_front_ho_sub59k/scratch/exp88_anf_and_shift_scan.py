"""Analyze exact ANF/complexity of (b1, b2, b3) and c1 across shift in -8..+8 AND constant offsets to L_new!
Checks if ANY shift gives 0 collisions on 6 bits (c0, ln6, z0..z3) or ultra-low ANF degree on 7 bits!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from hsearch import spec

d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\tmp\root.npz")
P = np.unique(d['p'])
T_old = P >> 7
L = P & 127
s_old = (T_old >> 11) & 1
zo = [((T_old >> (10 - k)) & 1) ^ s_old for k in range(6)]

def check_bad(cols, target):
    key = np.zeros(len(P), dtype=np.int64)
    for b, col in enumerate(cols):
        key |= (col.astype(np.int64) << b)
    order = np.argsort(key)
    ks = key[order]; ys = target[order]
    brk = np.nonzero(ks[1:] != ks[:-1])[0] + 1
    starts = np.r_[0, brk]; ends = np.r_[brk, len(ks)]
    bad = sum(1 for s, e in zip(starts, ends) if np.any(ys[s:e] != ys[s]))
    return len(starts), bad

print("=== 1. Scanning shift in -8..+8 (and phase in 0,1) for 6-bit / 7-bit 1-carry lift! ===")
for sh in range(-8, 9):
    h = spec(8, 13, 4, sh, 0)
    ht = h[T_old + 2048]
    N_reg = 2 * P + ht
    # Check no sign wrap!
    if np.any((N_reg >= 524288) | (N_reg < -524288) | ((N_reg ^ P) < 0)):
        print(f"  shift={sh:+3d}: WRAP!")
        continue
    L_new = (N_reg >> 1) & 127
    T_new = N_reg >> 8
    C_val = T_new - T_old
    negC = (-C_val) & 15
    c0 = C_val & 1
    ln6 = (L_new >> 6) & 1
    s_new = (T_new >> 11) & 1
    zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(6)]
    k6o, b6o = check_bad([c0, ln6] + zo[:4], negC)
    k7o, b7o = check_bad([c0, ln6] + zo[:5], negC)
    k7n, b7n = check_bad([c0, ln6] + zn[:5], negC)
    # Also check how many care points depend on ln6!
    mp = {}
    for i in range(len(P)):
        k_no_l = int(c0[i] | (zo[0][i]<<1) | (zo[1][i]<<2) | (zo[2][i]<<3) | (zo[3][i]<<4) | (zo[4][i]<<5))
        v = int(negC[i])
        mp.setdefault(k_no_l, set()).add(v)
    n_dep_l6 = sum(1 for vs in mp.values() if len(vs) > 1)
    # Check unified 7-bit bad!
    ko = c0 | (ln6<<1) | (zo[0]<<2) | (zo[1]<<3) | (zo[2]<<4) | (zo[3]<<5) | (zo[4]<<6)
    kn = c0 | (ln6<<1) | (zn[0]<<2) | (zn[1]<<3) | (zn[2]<<4) | (zn[3]<<5) | (zn[4]<<6)
    kb = np.concatenate([ko, kn]); yb = np.concatenate([negC, negC])
    ordb = np.argsort(kb); kbs = kb[ordb]; ybs = yb[ordb]
    brkb = np.nonzero(kbs[1:] != kbs[:-1])[0] + 1
    sb = np.r_[0, brkb]; eb = np.r_[brkb, len(kbs)]
    bu = sum(1 for s, e in zip(sb, eb) if np.any(ybs[s:e] != ybs[s]))
    print(f"  shift={sh:+3d}: 6bit_bad={b6o:2d} | 7bit_old={b7o:2d}({k7o:3d}) | 7bit_new={b7n:2d}({k7n:3d}) | unified7_bad={bu:2d}({len(sb):3d}) | dep_ln6={n_dep_l6:2d}/64 | C_range=[{C_val.min()},{C_val.max()}]")

# Also check WHICH 4 keys fail on 6 bits (c0, ln6, zo[0..3]) for shift=-3!
print("\n=== 2. Inspecting the 4 failing keys on 6 bits (c0, ln6, zo[0..3]) for shift=-3 ===")
h = spec(8, 13, 4, -3, 0)
ht = h[T_old + 2048]; N_reg = 2 * P + ht; L_new = (N_reg >> 1) & 127; C_val = (N_reg >> 8) - T_old
c0 = C_val & 1; ln6 = (L_new >> 6) & 1
mp6 = {}
for i in range(len(P)):
    k = int(c0[i] | (ln6[i]<<1) | (zo[0][i]<<2) | (zo[1][i]<<3) | (zo[2][i]<<4) | (zo[3][i]<<5))
    mp6.setdefault(k, set()).add(int(C_val[i]))
for k, vs in sorted(mp6.items()):
    if len(vs) > 1:
        print(f"  key c0={k&1} ln6={(k>>1)&1} z0..3={(k>>2)&1}{(k>>3)&1}{(k>>4)&1}{(k>>5)&1}: C in {sorted(vs)}")

# Also check adding a constant mask to L_new before taking bit 6 (i.e. taking (L_new + off) & 64, or linear comb of L_new[0..6])?
# Wait: ln6 is ONLY 1 wire! Could L_new[5] ^ L_new[6] help? Let's test all 127 linear combinations of L_new[0..6] on 6 bits!
print("\n=== 3. Can ANY linear bit of L_new[0..6] make 6-bit (c0, lin(L_new), z0..3) have 0 bad?! ===")
best_lin = (999, 0)
for m in range(1, 128):
    lb = np.zeros(len(P), dtype=np.int64)
    for b in range(7):
        if (m >> b) & 1: lb ^= (L_new >> b) & 1
    _, bd = check_bad([c0, lb] + zo[:4], (-C_val) & 15)
    if bd < best_lin[0]: best_lin = (bd, m)
print(f"  Best linear bit of L_new on 6 bits: bad={best_lin[0]} (mask={bin(best_lin[1])})")
