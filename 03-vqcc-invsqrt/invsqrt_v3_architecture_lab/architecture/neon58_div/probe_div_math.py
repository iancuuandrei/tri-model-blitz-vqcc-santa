import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
from exception import adjust_pre_div2

# Sample inputs covering all edge cases + random
rng = np.random.default_rng(123)
x = np.unique(np.r_[
    np.arange(1, 2049, dtype=np.int64),
    rng.integers(1, 3133453, 8192, dtype=np.int64),
    [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
])
x = x[(x >= 1) & (x <= 3133452)]
print(f"Sample size: {len(x)}")

# Run exact norm_root with fusion36 small_n replacements
from vendor.norm_root import SMALL_N
k, n, q, delta = imodel.norm_root(x)
for idx_s, val in enumerate(SMALL_N, 1):
    m = (x == idx_s)
    if np.any(m):
        k[m] = 8
        n[m] = val
        # recompute q, delta from val
        npr = val >> 6
        rem = ((npr >> 14) & 3) - 1
        qq = 1
        for j in range(6, -1, -1):
            pair = (npr >> (2 * j)) & 3
            rem = 4 * rem + pair + 4 * qq + 3 if rem < 0 else 4 * rem + pair - 4 * qq - 1
            qq = 2 * qq + int(rem >= 0)
        q[m] = qq
        delta[m] = val - (8 * qq + 4) ** 2

# Trace DIV1 step-by-step and save U_j and s_j
F1 = 5
U = imodel._wrap(delta.astype(np.int64) << F1, 15 + F1)
s = {1: (U < 0).astype(np.int64)}
b = {}
low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
v = [(q >> i) & 1 for i in range(7)]

def digit(pos, j):
    if pos == 13 - j:
        return np.ones_like(U)
    i = pos - 6 + j
    if 0 <= i <= 6:
        return (q >> i) & 1
    i = 6 - j - pos
    if 1 <= i <= j:
        return b[i]
    return np.zeros_like(U)

U_hist = {0: U.copy()}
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
    elif j <= 15:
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
    U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
    U = imodel._wrap(U, 15 - j + F1)
    s[j + 1] = (U < 0).astype(np.int64)
    U_hist[j] = U.copy()

def pack(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder='little'), 'little')

from prefix import solve as gf2_solve

def check_affine(cols, names, target, tname):
    one = (1 << len(target)) - 1
    pk_cols = [pack(c) for c in cols] + [one]
    sol = gf2_solve(pk_cols, pack(target))
    if sol is not None:
        terms = [names[i] for i in range(len(cols)) if (sol >> i) & 1]
        if (sol >> len(cols)) & 1: terms.append('1')
        print(f"  [AFFINE] {tname} = {' ^ '.join(terms)}")
        return True
    return False

def check_quadratic(cols, names, target, tname):
    # Check if target is quadratic in cols!
    one = (1 << len(target)) - 1
    pk = [pack(c) for c in cols]
    basis_cols = [one] + pk
    bnames = ['1'] + list(names)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            basis_cols.append(pk[i] & pk[j])
            pairs.append((i, j))
    sol = gf2_solve(basis_cols, pack(target))
    if sol is not None:
        # Compute alternating rank of the quadratic form!
        nvar = len(cols)
        rows = [0] * nvar
        qcnt = 0
        for idx, (i, j) in enumerate(pairs):
            if (sol >> (1 + nvar + idx)) & 1:
                rows[i] |= 1 << j
                rows[j] |= 1 << i
                qcnt += 1
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        rk = len(pivs) // 2
        print(f"  [QUADRATIC] {tname}: YES! terms={qcnt}, rank={rk} (needs {rk} Toffolis to compute, 0 for phase!)")
        return rk
    else:
        print(f"  [QUADRATIC] {tname}: NO (degree >= 3)")
        return None

print("\n=== 1. CHECK r[-5], r[-4], r[-3], r[-2], r[-1] AT DIV1 j=13 and j=17 ===")
vars_17 = v + [s[i] for i in range(1, 19)]
names_17 = [f"v{i}" for i in range(7)] + [f"s{i}" for i in range(1, 19)]
for j_chk in (7, 8, 9, 10, 11, 12, 13, 17):
    rm5 = (U_hist[j_chk] >> 0) & 1
    rm4 = (U_hist[j_chk] >> 1) & 1
    rm3 = (U_hist[j_chk] >> 2) & 1
    vs = v + [s[i] for i in range(1, j_chk + 1)]
    ns = [f"v{i}" for i in range(7)] + [f"s{i}" for i in range(1, j_chk + 1)]
    print(f"--- DIV1 after j={j_chk} (using v + s[1..{j_chk}]) ---")
    if not check_affine(vs, ns, rm5, f"r[-5](j={j_chk})"):
        check_quadratic(vs, ns, rm5, f"r[-5](j={j_chk})")
    if j_chk in (7, 8, 9, 13, 17):
        if not check_affine(vs, ns, rm4, f"r[-4](j={j_chk})"):
            check_quadratic(vs, ns, rm4, f"r[-4](j={j_chk})")

print("\n=== 2. CHECK ALL AFFINE RELATIONS AMONG (v, r[-5..14]) AT DIV1 j=5,6,7,8,13,17 ===")
for j_chk in (5, 6, 7, 8, 13, 17):
    # State after j_chk: v[0..6], s[1..j_chk+1], U_hist[j_chk] bits 0..(14-j_chk+5-1)
    # Wait: U_hist[j_chk] has width 15-j_chk+5, MSB is s[j_chk+1]!
    lo_bit = 0 if j_chk >= 7 else (2 if j_chk == 6 else 3)
    wires = list(v)
    wnames = [f"v{i}" for i in range(7)]
    for i in range(1, j_chk + 1):
        wires.append(s[i])
        wnames.append(f"s{i}")
    top_bit = 15 - j_chk + 5  # MSB index is top_bit-1 which is s[j_chk+1]
    for bidx in range(lo_bit, top_bit):
        wires.append((U_hist[j_chk] >> bidx) & 1)
        wnames.append(f"r[{bidx-5}]")
    # Find linear dependencies among wires + 1!
    one = (1 << len(x)) - 1
    basis = {}
    deps = []
    for idx, (w, nm) in enumerate(zip(wires + [np.ones_like(x)], wnames + ['1'])):
        val = pack(w)
        mask = 1 << idx
        while val:
            p = val.bit_length() - 1
            if p not in basis:
                basis[p] = (val, mask)
                break
            bv, bm = basis[p]
            val ^= bv
            mask ^= bm
        else:
            terms = [ (wnames + ['1'])[k] for k in range(len(wnames)+1) if (mask >> k) & 1 ]
            deps.append(" ^ ".join(terms) + " == 0")
    print(f"DIV1 after j={j_chk} ({len(wires)} wires): {len(deps)} affine deps:")
    for d in deps[:10]:
        print("   ", d)

print("\n=== 3. CHECK AFFINE/QUADRATIC DEPENDENCIES IN DIV2! ===")
D_val = imodel.div2_dividend(s, k)
# Wait: fusion36 does D[0] ^= [k==8], D[1] ^= [k==9] via FOLD_K!
# Let's use adjust_pre_div2 from fusion36!
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
z_div2, V_div2 = imodel.div2(q_in, D_in, rows=18)
# Check V_div2 at every step of DIV2!
V = D_in.astype(np.int64) << 1
z = {1: (V < 0).astype(np.int64)}
def d2_digit(pos, j):
    i = pos - (9 - j)
    if i == 0 or i == 8: return np.ones_like(V)
    if 1 <= i <= 7: return (q_in >> (i - 1)) & 1
    return np.zeros_like(V)

V_hist = {0: V.copy()}
for j in range(1, 19):
    p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
    T = np.zeros_like(V)
    for pos in range(p, 19):
        T = T + (d2_digit(pos, j) << (pos + 1))
    if j <= 9: cin = 0
    elif j == 10: cin = z[j]
    elif j == 11: cin = d2_digit(-1, j)
    else: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
    ext = (z[11] ^ (q_in & 1)) if j == 12 else 0
    V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
    V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
    z[j + 1] = (V < 0).astype(np.int64)
    V_hist[j] = V.copy()

# Check u[-1] at j=18 in DIV2!
um1_18 = V_hist[18] & 1
vz = [(q_in >> i) & 1 for i in range(7)] + [z[i] for i in range(1, 20)]
nz = [f"v{i}" for i in range(7)] + [f"z{i}" for i in range(1, 20)]
print("--- DIV2 u[-1] after j=18 ---")
if not check_affine(vz, nz, um1_18, "u[-1](j=18)"):
    check_quadratic(vz, nz, um1_18, "u[-1](j=18)")

# Check affine deps in DIV2 after j=1, 11, 12, 18
for j_chk in (1, 11, 12, 18):
    wires = [(q_in >> i) & 1 for i in range(7)]
    wnames = [f"v{i}" for i in range(7)]
    for i in range(1, j_chk + 1):
        wires.append(z[i])
        wnames.append(f"z{i}")
    lo_b = 0 if j_chk >= 12 else 1
    top_b = (18 if j_chk == 1 else 19 - j_chk) + 1
    for bidx in range(lo_b, top_b):
        wires.append((V_hist[j_chk] >> bidx) & 1)
        wnames.append(f"u[{bidx-1}]")
    basis = {}
    deps = []
    for idx, (w, nm) in enumerate(zip(wires + [np.ones_like(x)], wnames + ['1'])):
        val = pack(w)
        mask = 1 << idx
        while val:
            p = val.bit_length() - 1
            if p not in basis:
                basis[p] = (val, mask)
                break
            bv, bm = basis[p]
            val ^= bv
            mask ^= bm
        else:
            terms = [(wnames + ['1'])[k] for k in range(len(wnames)+1) if (mask >> k) & 1]
            deps.append(" ^ ".join(terms) + " == 0")
    print(f"DIV2 after j={j_chk} ({len(wires)} wires): {len(deps)} affine deps:")
    for d in deps[:10]:
        print("   ", d)
