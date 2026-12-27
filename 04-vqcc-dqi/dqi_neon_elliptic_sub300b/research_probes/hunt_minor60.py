"""Multi-basis P^1(GF(8)) + multi-7-AND-formula + AVX-512 minor_circuits_fast hunt to break minor62 (< 62 T)!
Every -1 T off minor62 saves -920 T across all 460 half166 calls in DQI (Q=889, 0 extra qubits)!
"""
import itertools, random, subprocess, time
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\minor60_hunt")
OUT.mkdir(exist_ok=True)
MINOR_EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\minor_circuits_fast.exe"

MOD12 = 0x1053
def mul12(a, b):
    r = 0
    for i in range(12):
        if (b >> i) & 1: r ^= a << i
    for i in range(22, 11, -1):
        if (r >> i) & 1: r ^= MOD12 << (i - 12)
    return r

def pow12(a, e):
    r = 1
    while e:
        if e & 1: r = mul12(r, a)
        a = mul12(a, a); e >>= 1
    return r

def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

def sq8(a): return mul8(a, a)

# Load our verified 7-AND GF(8) (x*y, x*y^2) from tensors/best_pair_xy_xy2_gf8_R7.txt!
p7_file = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors\best_pair_xy_xy2_gf8_R7.txt")
lns = [ln.strip() for ln in p7_file.read_text().splitlines() if ln.strip()][1:]
PAIR7 = [(int(a, 16), int(b, 16)) for a, b, _ in (ln.split() for ln in lns)]
# Verify PAIR7 spans (x*y, x*y^2) in GF(8)
def solve_gf2(rows, rhs, nvars):
    piv = {}
    for r, y in zip(rows, rhs):
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = (r, y); break
            r ^= piv[p][0]; y ^= piv[p][1]
        if not r and y: return None
    sol = [0] * nvars
    for p in sorted(piv):
        r, y = piv[p]; rest = r ^ (1 << p)
        while rest:
            q = rest.bit_length() - 1; y ^= sol[q]; rest ^= 1 << q
        sol[p] = y
    return sol

# Verify PAIR7
r7 = [sum((((u>>i)&1)&((v>>j)&1))<<k for k,(u,v) in enumerate(PAIR7)) for i in range(3) for j in range(3)]
y7 = [mul8(1<<i, 1<<j) | (mul8(1<<i, sq8(1<<j))<<3) for i in range(3) for j in range(3)]
assert solve_gf2(r7, y7, 7) is not None
print(f"Verified 7-AND GF(8) (x*y, x*y^2): {PAIR7}", flush=True)

# 6-AND GF(8) mul forms:
SINGLES6 = [1, 2, 3, 4, 5, 6]

# Find GF(8) subfield generator g in GF(2^12) with g^3 + g + 1 = 0
prim = 2
while True:
    # check order 4095
    if all(pow12(prim, 4095 // p) != 1 for p in (3, 5, 7, 13)):
        break
    prim += 1
g_sub = pow12(prim, 4095 // 7)
g8 = next(pow12(g_sub, i) for i in range(1, 8) if (pow12(pow12(g_sub, i), 3) ^ pow12(g_sub, i) ^ 1) == 0)

def get_coords(t_elem):
    k = [mul12(pow12(g8, i), pow12(t_elem, j)) for j in range(4) for i in range(3)]
    # Check basis invertible
    piv = {}
    for idx, v in enumerate(k):
        x = v
        while x:
            p = x.bit_length() - 1
            if p not in piv: piv[p] = x; break
            x ^= piv[p]
    if len(piv) != 12: return None
    # Build inverse map: for each bit i=0..11, find its 12-bit coeff vector
    # Solve sum c_m k[m] = 1<<i
    mat = [sum(((k[c] >> r) & 1) << c for c in range(12)) | (1 << (12 + r)) for r in range(12)]
    for c in range(12):
        p = next(i for i in range(c, 12) if (mat[i] >> c) & 1)
        mat[c], mat[p] = mat[p], mat[c]
        for i in range(12):
            if i != c and ((mat[i] >> c) & 1): mat[i] ^= mat[c]
    return [sum((((mat[r] >> (12 + j)) & 1) << r) for r in range(12)) for j in range(12)]

# Target 144 equations for (x*y, x*y^2) in GF(2^12)
RHS144 = [mul12(1<<i, 1<<j) | (mul12(1<<i, mul12(1<<j, 1<<j)) << 12) for i in range(12) for j in range(12)]

def build_forms(co, common, singles, jet, swaps=()):
    def ev(word, p, op):
        cs = [(word >> (3*j)) & 7 for j in range(4)]
        if op == 'deriv': cs = [cs[1], 0, cs[3]]
        c = cs[-1] if p == 8 else 0
        if p != 8:
            for u in cs[::-1]: c = mul8(c, p) ^ u
        return sq8(c) if op == 'sq' else c
    def pull(m, p, op):
        return sum((((m & ev(v, p, op)).bit_count() & 1) << i) for i, v in enumerate(co))
    ret = []
    for p in common:
        A, B = swaps.get(p, (1, 1)) if swaps else (1, 1)
        aa = lambda a: sum((((a & mul8(A, 1<<i)).bit_count() & 1) << i) for i in range(3))
        bb = lambda a: sum((((a & mul8(B, 1<<i)).bit_count() & 1) << i) for i in range(3))
        ret += [(pull(aa(a), p, ''), pull(bb(b), p, '')) for a, b in PAIR7]
    for p in singles:
        ret += [(pull(a, p, ''), pull(a, p, 'sq')) for a in SINGLES6]
    ret += [(pull(a, jet, 'deriv'), pull(a, jet, 'sq')) for a in SINGLES6]
    return ret

# Step 1: Test different generators t_elem (including t with minimal poly t^4+t+1 in GF(2)[t]!)
# Find t with t^4 + t + 1 == 0 in GF(2^12)!
f2_t = [t for t in range(2, 4096) if (pow12(t, 4) ^ t ^ 1) == 0]
print("GF(2) minimal-poly t^4+t+1 roots in GF(2^12):", f2_t, flush=True)

# Check spanning rank of ALL 9 points of P^1(GF(8)) x PAIR7 (63 terms!!) + jets!
# WAIT A SECOND!! 9 points x 7 = 63 terms!! Does 9 points x PAIR7 + 1 jet (69 terms) or EVEN 9 points x PAIR7 ALONE (63 terms!) span?!
for label, t_elem in [("t^4+t+1", f2_t[0]), ("prim", prim), ("prim^3", pow12(prim, 3)), ("prim^5", pow12(prim, 5))]:
    co = get_coords(t_elem)
    if co is None: continue
    # Test 9 points x PAIR7 (63 terms) + 1 jet (6 terms) = 69 terms!
    # Also test standard 7 common + 2 singles + 1 jet = 67 terms!
    for s1, s2 in [(6, 7), (0, 1), (2, 3), (4, 8)]:
        common = [p for p in range(9) if p not in (s1, s2)]
        for jet in (0, 1, 6, 8):
            fs = build_forms(co, common, (s1, s2), jet)
            rows = [sum((((a>>i)&1)&((b>>j)&1))<<k for k,(a,b) in enumerate(fs)) for i in range(12) for j in range(12)]
            sol = solve_gf2(rows, RHS144, len(fs))
            if sol is not None:
                nnz = sum(bool(x) for x in sol)
                if nnz < 67:
                    print(f"  [{label}] singles={(s1,s2)} jet={jet}: nnz={nnz}/67!!", flush=True)

# Step 2: Check ALL 9 points x PAIR7 (63 terms) + 1 single jet (6 terms) = 69 terms AND compute exact rank-1 pool!
# Even better: check if taking ALL 9 points x PAIR7 + ALL 9 jets gives a HUGE matroid with a <= 60 circuit!
def outer(a, b):
    z = 0
    for i in range(12):
        if (a >> i) & 1: z |= b << (12 * i)
    return z

def complete_r1(fs):
    """Pure-Python exact rank-1 completion: find all (a, b) with a*b^T in span(fs) not in fs!"""
    # Build GF(2) basis of outer(fs) in 144-bit ints
    piv = {}
    for a, b in fs:
        z = outer(a, b)
        while z:
            k = z.bit_length() - 1
            if k not in piv: piv[k] = z; break
            z ^= piv[k]
    # Find nullspace of outer(fs)^T (equations M . vec(X) == 0)
    # Faster: for each nonzero a in 1..4095, solve for b in 1..4095 such that outer(a, b) in span(piv)!
    # A 12-variable GF(2) system per a: express each outer(a, 1<<j) reduced mod piv -> 12 residuals -> find nullspace!
    # Wait: even faster — use numpy or bitmasks! 4095 * 12 reductions is < 0.2s in Python!
    piv_items = sorted(piv.items(), reverse=True)
    # Actually pivot lookup by dict is O(rank) = O(70) per call; 4095*12 = 49k calls ~ 2s!
    # Optimize: precompute reduced basis rows or check only u in span of {a : (a,b) in fs} (usually <= 512 or full 4095!)
    fset = set(fs)
    new_dirs = []
    # Pre-reduce the 144 unit vectors e_{i,j} mod piv!
    # Each e_{i,j} reduces to a vector in the (144 - rank) non-pivot coordinates!
    piv_cols = sorted(piv.keys())
    piv_set = set(piv_cols)
    # RREF piv so every pivot bit appears ONLY in its own row!
    rref = dict(piv)
    for k in sorted(rref.keys()):
        v = rref[k]
        for k2 in list(rref.keys()):
            if k2 != k and ((rref[k2] >> k) & 1):
                rref[k2] ^= v
    # Non-pivot bits = parity-check matrix rows!
    nonpiv = [c for c in range(144) if c not in piv_set]
    # For each (i, j) (bit 12*i + j): its syndrome is a len(nonpiv)-bit int!
    # Wait: if bit c is non-pivot, its syndrome is 1<<idx(c). If bit c is pivot, its syndrome is rref[c] projected onto nonpiv!
    syn = [[0]*12 for _ in range(12)]
    np_map = {c: idx for idx, c in enumerate(nonpiv)}
    for i in range(12):
        for j in range(12):
            bit = 12 * i + j
            if bit in np_map:
                syn[i][j] = 1 << np_map[bit]
            else:
                v = rref[bit] ^ (1 << bit)
                s = 0
                for c, idx in np_map.items():
                    if (v >> c) & 1: s |= 1 << idx
                syn[i][j] = s
    # Now for any a in 1..4095, col_j(a) = XOR_{i: a>>i&1} syn[i][j]!
    # Compute via Gray code / incremental XOR in O(1) per a!
    col_cur = [0] * 12
    a_cur = 0
    for g in range(1, 4096):
        a = g ^ (g >> 1)
        diff = a ^ a_cur
        i_bit = diff.bit_length() - 1
        row_syn = syn[i_bit]
        for j in range(12):
            col_cur[j] ^= row_syn[j]
        a_cur = a
        # Find nullspace of the 12 ints col_cur[0..11] (finding all nonzero b with XOR_{j in b} col_cur[j] == 0)
        b_piv = {}
        null_vecs = []
        for j in range(12):
            v = col_cur[j]; m = 1 << j
            while v:
                k = v.bit_length() - 1
                if k not in b_piv: b_piv[k] = (v, m); break
                pv, pm = b_piv[k]; v ^= pv; m ^= pm
            else:
                null_vecs.append(m)
        if null_vecs:
            # Enumerate nonzero combos of null_vecs (usually 1 or 2 vecs)
            for mask in range(1, 1 << len(null_vecs)):
                b = 0
                for idx, nv in enumerate(null_vecs):
                    if (mask >> idx) & 1: b ^= nv
                if (a, b) not in fset:
                    new_dirs.append((a, b))
    return {'new_directions': new_dirs}

def matroid_hunt(label, t_elem, seed_terms):
    """Run rank-1 completion + minor_circuits_fast.exe (deg 3, 4, 5) on seed_terms!"""
    best_terms = list(seed_terms)
    rng = random.Random(42)
    for rnd in range(12):
        cur_fs = [(a, b) for a, b, _ in best_terms]
        cur_w  = [w for _, _, w in best_terms]
        # Sample 12 random minor pairs so nullity stays <= 38 (n + 24 <= 64!)
        add = []
        for _ in range(12):
            (a, b), (c, d) = rng.sample(cur_fs, 2)
            add.append((a ^ c, b))
            add.append((c, d ^ b))
        cand_fs = list(dict.fromkeys(cur_fs + add))
        comp = complete_r1(cand_fs)
        allf = list(dict.fromkeys(cand_fs + [tuple(t) for t in comp['new_directions']]))
        # Build independent basis starting with cur_fs!
        selected = []; features = []; ds = {}
        for i, (a, b) in enumerate(allf):
            z = outer(a, b); rg = 0
            while z:
                k = z.bit_length() - 1
                if k not in ds:
                    j = len(selected); ds[k] = (z, rg ^ (1 << j)); selected.append(i); rg = 1 << j; break
                y, g = ds[k]; z ^= y; rg ^= g
            features.append(rg)
        if selected[:len(cur_fs)] != list(range(len(cur_fs))):
            continue
        depend = [i for i in range(len(allf)) if i not in selected]
        # Cap depend to <= 38 so n + 24 <= 62 <= 64!
        if len(depend) > 38:
            keep = set(selected) | set(depend[:38])
            allf = [allf[i] for i in sorted(keep)]
            selected = []; features = []; ds = {}
            for i, (a, b) in enumerate(allf):
                z = outer(a, b); rg = 0
                while z:
                    k = z.bit_length() - 1
                    if k not in ds:
                        j = len(selected); ds[k] = (z, rg ^ (1 << j)); selected.append(i); rg = 1 << j; break
                    y, g = ds[k]; z ^= y; rg ^= g
                features.append(rg)
            depend = [i for i in range(len(allf)) if i not in selected]
        n = len(depend)
        if n == 0: continue
        ac = [0] * len(allf)
        for j, i in enumerate(depend):
            ac[i] = 1 << j
            for k, h in enumerate(selected):
                ac[h] |= ((features[i] >> k) & 1) << j
        rhs = cur_w + [0] * (len(allf) - len(cur_w))
        inp = OUT / f"{label}_r{rnd}.in"
        out = OUT / f"{label}_r{rnd}.out"
        inp.write_text(str(len(allf)+1) + "\n" + "".join(f"{a} {a|(c<<n)}\n" for a, c in zip(ac, rhs)) + "0 0\n")
        deg = 4 if n <= 26 else 3
        r = subprocess.run([MINOR_EXE, str(inp), str(out), str(deg), "50000"], capture_output=True, text=True)
        if r.returncode != 0 or not out.exists(): continue
        cs = [x | (y << 64) for x, y in (map(int, l.split()) for l in out.read_text().splitlines() if l.strip())]
        if not cs: continue
        # Try completing each circuit
        for c in cs[:300]:
            for _ in range(8):
                b = {}
                sel_ord = [i for i in range(len(ac)) if (c >> i) & 1] + rng.sample(range(len(ac)), len(ac))
                for i in sel_ord:
                    v = ac[i]; w = rhs[i]
                    while v:
                        j = v.bit_length() - 1
                        if j not in b: b[j] = (v, w); break
                        t, h = b[j]; v ^= t; w ^= h
                f = {}
                for j, (v, w) in sorted(b.items()):
                    for k, cc in f.items():
                        if (v >> k) & 1: w ^= cc
                    f[j] = w
                ww = [w ^ sum((cc for j, cc in f.items() if (v >> j) & 1), 0) for v, w in zip(ac, rhs)]
                # Fix xor reduction!
                ww = []
                for v, w in zip(ac, rhs):
                    acc = w
                    for j, cc in f.items():
                        if (v >> j) & 1: acc ^= cc
                    ww.append(acc)
                nnz = sum(bool(x) for x in ww)
                if nnz < len(best_terms):
                    best_terms = [(*allf[i], ww[i]) for i in range(len(allf)) if ww[i]]
                    # Verify!
                    for i in range(12):
                        for j in range(12):
                            acc = 0
                            for a, b0, w0 in best_terms:
                                if ((a>>i)&1) & ((b0>>j)&1): acc ^= w0
                            assert acc == RHS144[12*i + j]
                    print(f"  *** [{label} r={rnd}] NEW BEST minor = {len(best_terms)} (VERIFIED 144/144!) ***", flush=True)
                    (OUT / f"best_{label}_R{len(best_terms)}.txt").write_text(
                        f"12 12 24 {len(best_terms)}\n" + "\n".join(f"{a:x} {b0:x} {w0:x}" for a, b0, w0 in best_terms) + "\n"
                    )
                    break
            else:
                continue
            break
    print(f"[{label}] Final best = {len(best_terms)}", flush=True)

# Run on t^4+t+1 seed AND on existing minor62!
co_f2 = get_coords(f2_t[0])
fs_f2 = build_forms(co_f2, (0,1,2,3,4,5,8), (6,7), 0)
rows_f2 = [sum((((a>>i)&1)&((b>>j)&1))<<k for k,(a,b) in enumerate(fs_f2)) for i in range(12) for j in range(12)]
sol_f2 = solve_gf2(rows_f2, RHS144, len(fs_f2))
seed_f2 = [(*p, w) for p, w in zip(fs_f2, sol_f2) if w]
print(f"t^4+t+1 seed rank = {len(seed_f2)}", flush=True)
matroid_hunt("f2_poly", f2_t[0], seed_f2)
