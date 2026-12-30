# SPDX-License-Identifier: Apache-2.0
"""Deep algebraic decomposition of w21(v0..6, w20) to find minimal-Toffoli reversible circuit."""
import sys, itertools, time
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from prefix import solve

v = np.repeat(np.arange(128, dtype=np.int64), 256)
u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d = 257 + 2 * v
use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
v, d, u = v[use], d[use], u[use]
acc = (1 << 27) + u - 3 * d * (1 << 17)
S = {}
for t in range(16, 8, -1):
    S[t] = (acc >= 0).astype(np.int64)
    acc = acc - np.where(acc >= 0, d << t, -(d << t))

# Build truth table of w21(v, w20) on all 191 care points
tab = {}
for vi, a, b in zip(v, S[11], S[12]):
    tab[(int(vi), int(a))] = int(b)
pts = sorted(tab.keys())
print(f"Total care points for w21(v, w20): {len(pts)}")

# Check linear-in-w20 decomposition: w21(v, w20) = f0(v) ^ (f1(v) & w20)
# For each v in 0..127:
#   if both (v,0) and (v,1) in tab: f0(v)=tab[v,0], f1(v)=tab[v,0]^tab[v,1]
#   if only (v,0): f0(v)=tab[v,0], f1(v)=DC
#   if only (v,1): f0(v)^f1(v)=tab[v,1] (coupled constraint!)
f0_care = {}
f1_care = {}
coupled = {}
for vi in range(128):
    h0 = (vi, 0) in tab
    h1 = (vi, 1) in tab
    if h0 and h1:
        f0_care[vi] = tab[(vi, 0)]
        f1_care[vi] = tab[(vi, 0)] ^ tab[(vi, 1)]
    elif h0:
        f0_care[vi] = tab[(vi, 0)]
    elif h1:
        coupled[vi] = tab[(vi, 1)]
print(f"f0 fixed: {len(f0_care)}, f1 fixed: {len(f1_care)}, coupled (f0^f1 fixed): {len(coupled)}")

def min_deg(care_dict, nbits):
    ks = sorted(care_dict.keys())
    y = sum(care_dict[k] << i for i, k in enumerate(ks))
    cols = []
    for deg in range(nbits + 1):
        for comb in itertools.combinations(range(nbits), deg):
            m = sum(1 << j for j in comb)
            c = 0
            for i, k in enumerate(ks):
                if (k & m) == m:
                    c |= 1 << i
            cols.append(c)
        if solve(cols, y) is not None:
            return deg
    return -1

print(f"min_deg of f1(v) alone (on {len(f1_care)} pts): {min_deg(f1_care, 7)}")
print(f"min_deg of f0(v) alone (on {len(f0_care)} pts): {min_deg(f0_care, 7)}")

# Check quadrants of (v6, v5) and octants of (v6, v5, v4) for w21(v, w20)!
print("\n=== Split w21 by (v6) ===")
for b6 in (0, 1):
    sub = {((vi & 63) | (a << 6)): val for (vi, a), val in tab.items() if (vi >> 6) == b6}
    print(f"  v6={b6}: care={len(sub)}/128, min_deg={min_deg(sub, 7)}")

print("\n=== Split w21 by (v6, v5) ===")
for q in range(4):
    sub = {((vi & 31) | (a << 5)): val for (vi, a), val in tab.items() if (vi >> 5) == q}
    print(f"  v6..5={q:02b} (v={q*32}..{q*32+31}): care={len(sub)}/64, min_deg={min_deg(sub, 6)}")

print("\n=== Split w21 by (v6, v5, v4) ===")
for o in range(8):
    sub = {((vi & 15) | (a << 4)): val for (vi, a), val in tab.items() if (vi >> 4) == o}
    print(f"  v6..4={o:03b} (v={o*16:3d}..{o*16+15:3d}): care={len(sub)}/32, min_deg={min_deg(sub, 5)}")

# Check if adding w19=S[10] or w18=S[9] lowers min_deg of w21!
for extra_name, extra_arrs in [
    ("v + w20", [S[11]]),
    ("v + w20 + w19", [S[11], S[10]]),
    ("v + w20 + w19 + w18", [S[11], S[10], S[9]]),
]:
    bits = [(v >> i) & 1 for i in range(7)] + extra_arrs
    key = np.zeros(len(v), dtype=np.int64)
    for j, b in enumerate(bits):
        key |= b << j
    uv = np.unique((key << 1) | S[12])
    pts_e = uv >> 1; y_e = uv & 1
    nb = len(bits)
    # Check deg up to 4
    yt = sum(int(y_e[i]) << i for i in range(len(pts_e)))
    cols = []
    md = ">4"
    for deg in range(5):
        for comb in itertools.combinations(range(nb), deg):
            m = sum(1 << j for j in comb)
            c = 0
            for i, z in enumerate(pts_e):
                if (int(z) & m) == m:
                    c |= 1 << i
            cols.append(c)
        if solve(cols, yt) is not None:
            md = deg; break
    print(f"min_deg({extra_name}): care={len(pts_e)}, min_deg={md}")

# Check exact integer formula: what is A(v) = floor((2^27 - 2^19) / (d * 2^11))?
# Wait: check exact relation between w21, w20, and floor(2^16 / (257 + 2v))!
print("\n=== Check exact arithmetic formula for w21 via integer division / approximation ===")
# Q = floor((2^27 + U) / d) in [2^18, 2^19)?? Let's check Q >> 11 and Q >> 12!
# In non-restoring division, w_{t+9} = S[t] = (R_t >= 0).
# Recall R_16 = 2^27 + U - 3*d*2^17.
# After t=16..11, R_11 = 2^27 + U - sum_{t=12}^{18} (2*S[t]-1)*d*2^t (where S[18]=1, S[17]=1).
# Wait: check the exact integer M = sum_{t=12}^{18} (2*S[t]-1)*2^(t-12) = 2*Q_odd + 1!
# Specifically, M_12(v, w20) = round_odd(2^15 / d) or floor(2^15 / d)!
# Let's check for each v, what exact value of N_12 = (2^27 + U) / (d * 2^12) gives S[12]!
for vi in range(16):
    di = 257 + 2 * vi
    # exact range of (2^27 + u) / (di * 2^11)
    lo = (1 << 27) - (1 << 27) // (di + 1) - 16
    hi = (1 << 27) + (1 << 27) // (di - 1) + 16
    # Wait: in verify_logic, u is in [-(2^27)/(d+1), +(2^27)/(d-1)]
    q11_lo = lo / (di * 2048)
    q11_hi = hi / (di * 2048)
    print(f"  v={vi:2d} d={di}: (2^27+u)/(d*2^11) in [{q11_lo:.3f}, {q11_hi:.3f}]  tab0={tab.get((vi,0))} tab1={tab.get((vi,1))}")
