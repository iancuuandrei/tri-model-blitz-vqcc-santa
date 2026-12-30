# SPDX-License-Identifier: Apache-2.0
"""Phase 1 deep synthesis probe:
  1) Minimum GF(2) degree & AND count of Q_0[0..5] using exact [Q_lo, Q_hi] don't-cares!
  2) Check if Q_0[0] (64 don't-cares!) can be degree 2 or 3, and check coupled Q_0[0..1] for END!
  3) Check ALL hybrid BM_HEAD architectures:
     - Direct R_0(v)[0..9] (greedy shared-AND / Boyar-Peralta / 4+3 / 3+4)
     - 5-row signed Head22 WITHOUT p(v)*d (testing {±16,±8,±4,±2,±1} variants & mod-8 avoidability)
     - Exact cost of Q_0(v) = Q_top + delta for k=1,2,3,4
     - Exact END/recode + END/restore cost for Centered BM_12 (34-wire Q36 & 33-wire Q35/Q36)!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

bd = json.loads((HERE / "q0_bounds.json").read_text())
Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

def gf2_solve(A, y):
    """Solve A x = y over GF(2). Returns x (uint8) or None."""
    M, N = A.shape
    aug = np.hstack([A.astype(np.uint8), y.reshape(-1, 1).astype(np.uint8)])
    r = 0
    pivs = []
    for c in range(N):
        piv = None
        for i in range(r, M):
            if aug[i, c]:
                piv = i; break
        if piv is None: continue
        if piv != r: aug[[r, piv]] = aug[[piv, r]]
        for i in range(M):
            if i != r and aug[i, c]:
                aug[i] ^= aug[r]
        pivs.append((r, c))
        r += 1
    for i in range(r, M):
        if aug[i, N]:
            return None
    x = np.zeros(N, dtype=np.uint8)
    for r_i, c_i in pivs:
        x[c_i] = aug[r_i, N]
    return x

def monomial_matrix(v_arr, max_deg):
    """Build GF(2) design matrix of all monomials of degree <= max_deg on 7 bits of v."""
    cols = []
    names = []
    for d in range(max_deg + 1):
        for comb in itertools.combinations(range(7), d):
            col = np.ones(len(v_arr), dtype=np.uint8)
            for b in comb:
                col &= ((v_arr >> b) & 1).astype(np.uint8)
            cols.append(col)
            names.append(comb)
    return np.column_stack(cols), names

print("=== 1. MINIMUM POSSIBLE GF(2) DEGREE OF EACH BIT Q_0[b] (EXPLOITING DON'T-CARES!) ===")
for b in range(6):
    care = []
    vals = []
    for v in range(128):
        s = {((Q >> b) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}
        if len(s) == 1:
            care.append(v)
            vals.append(next(iter(s)))
    care = np.array(care, dtype=np.int64)
    vals = np.array(vals, dtype=np.uint8)
    found_deg = None
    for deg in range(1, 8):
        A, names = monomial_matrix(care, deg)
        sol = gf2_solve(A, vals)
        if sol is not None:
            found_deg = (deg, int(sol.sum()), len(care))
            break
    print(f"  Q_0[{b}] ({len(care):3d}/128 cares): MIN GF(2) DEGREE = {found_deg[0]} ({found_deg[1]} ANF terms)")

# Also check if Q_hi_ext (allowing Q_0(0)=128!) lowers any degree!
print("\n  Check with Q_hi_ext (allowing Q_0(0) = 128, so Q_0(0)-64=64? Wait: Q_0-1 in [63..127]):")
# Wait: look at (Q_0(v) - 1) in [63..127] — bit 0..5 of (Q_0(v) - 1)!
for b in range(6):
    care = []
    vals = []
    for v in range(128):
        s = {(((Q - 1) >> b) & 1) for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1)}
        if len(s) == 1:
            care.append(v)
            vals.append(next(iter(s)))
    care = np.array(care, dtype=np.int64)
    vals = np.array(vals, dtype=np.uint8)
    for deg in range(1, 8):
        A, _ = monomial_matrix(care, deg)
        sol = gf2_solve(A, vals)
        if sol is not None:
            print(f"  (Q_0-1)[{b}] ({len(care):3d}/128 cares): MIN GF(2) DEGREE = {deg} ({int(sol.sum())} terms)")
            break

# Check if Q_0[0] has a tiny degree-3 or rank-k representation!
# Even better: check which v are forced to each residue mod 4 and mod 8!
print("\n=== 2. CHECK RESIDUE AVOIDABILITY FOR SIGNED-ROW HEAD22 WITHOUT p(v)*d ===")
for mod in (4, 8):
    for r in range(mod):
        forced = [int(v) for v in range(128) if all((Q % mod) == r for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1))]
        print(f"  Q_0 == {r} (mod {mod}) FORCED on {len(forced):2d} values of v: {forced[:12]}")

# Check: Can 96 + {±16} + {±8} + {±4} + {±2, ±1} + {±1} cover all 128 v (only misses 0 mod 8)?
# Check how many v are forced to 0 mod 8:
forced_0m8 = [int(v) for v in range(128) if all((Q % 8) == 0 for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1))]
print(f"\n  v forced to 0 mod 8: {forced_0m8} -> Q values = {[int(Q_lo[v]) for v in forced_0m8]}")
# Wait: what if center is 97 instead of 96?! (Center 97 shifts the missed residue to 1 mod 8! Center c shifts missed residue to c mod 8!)
# Check ALL centers c in 92..100 for {±16, ±8, ±4, ±2/1, ±1}!
for c0 in range(92, 100):
    r_miss = c0 % 8
    forced = [int(v) for v in range(128) if all((Q % 8) == r_miss for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1))]
    print(f"  Center {c0:2d} (misses {r_miss} mod 8): forced count = {len(forced)} -> v={forced}")

# Check: What about 4-row {±16, ±8, ±4, ±2} + {±1, ±2} (misses 2 mod 4)? No, too many forced.
# Check: What about 5-row with ONE shiftable row: c0 + {±16} + {±8} + {±4} + {±2, ±1} + {±1}:
# Wait: why did we only get 5 rows? Because 2^5 = 32 odd integers, and [64..128] has 65 integers!
# With 5 signed rows + 1 bit choice of shift {±2 vs ±1} on row 1, we get 2^6 = 64 combinations covering 56/64 integers!

print("\n=== 3. CHECK MINIMUM GF(2) DEGREE OF EACH BIT OF R_0(v) = (32768 - Q_0*d) mod 1024 ===")
# Wait: for each bit b of R_0(v), check which v have the SAME value of R_0[b] for ALL valid Q in [Q_lo[v], Q_hi[v]]!
for b in range(10):
    care = []
    vals = []
    for v in range(128):
        s = {(((32768 - Q * int(ds[v])) >> b) & 1) for Q in range(int(Q_lo[v]), int(Q_hi[v]) + 1)}
        if len(s) == 1:
            care.append(v)
            vals.append(next(iter(s)))
    care = np.array(care, dtype=np.int64)
    vals = np.array(vals, dtype=np.uint8)
    for deg in range(1, 8):
        A, _ = monomial_matrix(care, deg)
        sol = gf2_solve(A, vals)
        if sol is not None:
            print(f"  R_0[{b}] ({len(care):3d}/128 cares): MIN GF(2) DEGREE = {deg} ({int(sol.sum())} terms)")
            break

print("\n=== 4. CHECK 4-SEG & 8-SEG PIECEWISE-QUADRATIC R_0(v) WITHOUT ANY Q_0*d MULTIPLICATION! ===")
# Wait: suppose on each segment (nseg=8, seg=v[4..6], vl=v[0..3] in 0..15):
# Can we write Q_0(v) = A[seg] - B[seg] * vl + C[seg] * (vl >> 1) + D[seg] * (vl >> 2) ... NO!
# Check the EXACT number of distinct Q_0 values and check if Q_0 = A[seg] - B[seg]*vl (exact integer slope!) works on 16 segments (vl in 0..7)!
for nseg in (16, 32):
    w = 128 // nseg
    ok_segs = 0
    slopes = []
    for seg in range(nseg):
        lo_s = Q_lo[seg*w:(seg+1)*w]
        hi_s = Q_hi[seg*w:(seg+1)*w]
        sub_v = np.arange(w)
        found = None
        for b in (0, 1, 2):
            lo_a = int((lo_s + b * sub_v).max())
            hi_a = int((hi_s + b * sub_v).min())
            if lo_a <= hi_a:
                found = (b, lo_a, hi_a); break
        if found is not None:
            ok_segs += 1
        slopes.append(found)
    print(f"  EXACT integer-slope Q_0 = A[seg] - b*vl on {nseg} segments (vl in 0..{w-1}): {ok_segs}/{nseg} feasible!")
    if nseg == 16:
        for i, s in enumerate(slopes):
            print(f"    seg {i:2d} (v={i*w:3d}..{(i+1)*w-1:3d}): {s}")
    elif ok_segs == nseg:
        print(f"    slopes b in {sorted(set(s[0] for s in slopes))}, counts: { {b: sum(1 for s in slopes if s[0]==b) for b in (0,1,2)} }")
        for i in range(0, 32, 4):
            print(f"    segs {i:2d}..{i+3:2d}: {slopes[i:i+4]}")

print("\n=== 5. CHECK EXACT 32-SEGMENT (v[2..6] x v[0..1]) STRUCTURE OF R_0(v)!! ===")
# WAIT A SECOND!! If on EVERY ONE of the 32 segments (v = 4*h + l, h = v[2..6], l = v[0..1] in {0,1,2,3}):
#   Q_0(4h + l) = A(h) - b(h) * l,   where b(h) in {0, 1}!!
# THEN EXPAND R_0(4h + l) = 32768 - (A(h) - b(h)*l) * (8h + 2l + 257):
#   R_0(4h + l) = C_0(h) + C_1(h) * l + 2 * b(h) * l^2  !!
# WHERE l = v[0..1] IS ONLY 2 BITS (0, 1, 2, 3)!!
#   l^2 = l_0 + 4*l_1 + 4*(l_0 & l_1)  --> ONLY ONE AND GATE (v[0] & v[1])!!
#   b(h) is ONLY 1 BIT (1 for small h, 0 for large h!!)!
#   AND C_0(h), C_1(h) ONLY DEPEND ON h = v[2..6] (5 BITS = 32 VALUES!!)!!
# WAIT A SECOND!! CHECK IF b(h) IS A SINGLE THRESHOLD [h < H_cut] (i.e. 1-2 ANDs)!!
w = 4
b_lo = []
b_hi = []
for h in range(32):
    lo_s = Q_lo[4*h:4*h+4]
    hi_s = Q_hi[4*h:4*h+4]
    sub_v = np.arange(4)
    opts_b = []
    for b in (0, 1):
        if int((lo_s + b * sub_v).max()) <= int((hi_s + b * sub_v).min()):
            opts_b.append(b)
    b_lo.append(min(opts_b) if opts_b else -1)
    b_hi.append(max(opts_b) if opts_b else -1)
print("  For h=0..31 (v=4h+l), valid b(h) in {0, 1} for EXACT Q_0 = A(h) - b(h)*l:")
for h in range(32):
    print(f"    h={h:2d} (v={4*h:3d}..{4*h+3:3d}): b in [{b_lo[h]}, {b_hi[h]}]")
