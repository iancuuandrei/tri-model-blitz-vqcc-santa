"""Check exact disjoint-support switch records in fusion36 reverse NORM for c=1..8 (killing 2.75 T -> 0.0 T!).
Also check if U[4..6] (3 T) or switch count (34 T) can be reduced in reverse NORM!"""
import sys, itertools
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np

rng = np.random.default_rng(123)
xs_list = [np.arange(1, 256, dtype=np.int64)]
for k in range(0, 8):
    lo = 1 << (20 - 2 * k)
    hi = min(3133453, 1 << (22 - 2 * k))
    xs_list.append(rng.integers(lo, hi, size=400, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)

k_inv = np.zeros(N, dtype=np.int64)
for i, xv in enumerate(xs):
    if xv <= 3:
        k_inv[i] = 9
    else:
        k_inv[i] = (22 - int(xv).bit_length()) // 2
X_in = xs << (2 * k_inv)
X_bits = np.array([(X_in >> b) & 1 for b in range(22)], dtype=np.int64)
f0, f1, f2, f3 = (k_inv >> 0) & 1, (k_inv >> 1) & 1, (k_inv >> 2) & 1, (k_inv >> 3) & 1
U_bits = np.array([f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2], dtype=np.int64)
P_bits = {j: (k_inv >= j).astype(np.int64) for j in range(1, 10)}

routes = (
    (
        [0, 7, [0], []], [2, 5, [0], []], [4, 3, [0], []], [6, 1, [0], ['a8']],
        [8, 9, [0, 5], ['a2', 'a6']], [0, 4, [2], ['a7']], [0, 8, [0, 1, 2, 3, 4, 5], []],
        [0, 10, [0, 1, 4, 5], ['a6']], [2, 6, [0, 1, 2], []], [2, 8, [1], []],
        [2, 10, [2, 3, 4, 6], ['a8']], [4, 6, [1], []], [1, 3, [0, 1], ['hm']],
        [5, 7, [0, 1], []], [1, 5, [0, 1, 2], []], [1, 9, [1, 2, 3, 6], []], [3, 7, [0, 2], []],
    ),
    (
        [7, 3, [2, 4], ['b8']], [9, 1, [1, 2, 3, 6], []], [9, 5, [0, 1, 2, 4], []],
        [5, 3, [0, 1], ['b7', 'b8', 'hm']], [9, 7, [1], []], [4, 0, [1, 2], []],
        [6, 2, [2], ['hm']], [4, 2, [1], ['b6']], [8, 0, [1, 2, 3, 6], []],
        [8, 6, [0, 1], []], [10, 0, [0, 1, 5, 6], ['b2', 'b8']], [10, 2, [0, 2, 3], ['b8', 'hm']],
        [2, 1, [0, 5], []], [4, 5, [0, 6], ['hm']], [6, 9, [0], []], [8, 7, [0], []],
        [10, 3, [0], ['b7', 'b8', 'hm']],
    ),
)

curX = X_bits.copy()
sw_diffs = {}
for lane, rt in enumerate(routes):
    for i in range(16, -1, -1):
        a, b, idxs, _ = rt[i]
        ctrl = np.zeros(N, dtype=np.int64)
        for j in idxs:
            ctrl ^= U_bits[j]
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (curX[ya] ^ curX[yb])
        sw_diffs[(lane, i)] = d
        curX[ya] ^= d
        curX[yb] ^= d

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

def solve_subset(cols_arr, target_arr, mask_rows):
    cols_pk = [pack(c[mask_rows]) for c in cols_arr]
    t_pk = pack(target_arr[mask_rows])
    basis = {}
    for j, w in enumerate(cols_pk):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
    sol = 0
    z = t_pk
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        sol ^= b; z ^= a
    return sol

# Build symbolic representation: for each k in 0..9, every switch diff is a LINEAR combination of the 11 lane bits!
# That makes exact testing over ALL 2^22 inputs (algebraically exact!) take MICROSECONDS!!
# Let's represent each wire on lane l as an 11-bit mask for each k in 0..9 (where bit i = original x_i on that lane,
# with x_{11-k..10} = 0!).
def lane_symbolic(rt):
    # Start after shift: for each k, wire p (0..10) holds item p-k if p >= k else 0
    # Wait: in reverse shift, input at wire p is item p-k (if p>=k) else 0!
    # Output at wire p is item p (if p < 11-k) else 0!
    # Let's track sw_sym[i][k] = 11-bit mask of original items in sw_diff_i at class k!
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
        uv = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
        for i in range(len(rt) - 1, -1, -1):
            a, b, idxs, _ = rt[i]
            c = 0
            for j in idxs: c ^= uv[j]
            if c:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
        assert st == [1 << i for i in range(11 - k)] + [0]*k
    # Final X wires: x_sym[p][k] = (1 << p) if p < 11 - k else 0
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

ex, esw = lane_symbolic(routes[0])
ox, osw = lane_symbolic(routes[1])

def solve_lane_zero_set(x_sym, sw_sym, c_cls, zero_ks):
    """Find a combination of x_sym (11) + sw_sym (17) such that:
    - at k == c_cls: equals (1 << (10 - c_cls))  (the leading bit!)
    - at k > c_cls: equals 0 (automatic for x_sym[>=11-k] and checked explicitly)
    - at k in zero_ks: equals 0!
    Returns list of basis indices or None."""
    cols = x_sym + sw_sym  # 28 vectors, each is list of 10 11-bit ints
    check_ks = list(zero_ks) + list(range(c_cls, 10))
    # Pack each col over check_ks (11 bits per k)
    col_pk = []
    for col in cols:
        v = 0
        for idx_k, k in enumerate(check_ks):
            v |= col[k] << (11 * idx_k)
        col_pk.append(v)
    tgt = 0
    for idx_k, k in enumerate(check_ks):
        if k == c_cls:
            tgt |= (1 << (10 - c_cls)) << (11 * idx_k)
    # Solve over GF(2)
    basis = {}
    nulls = []
    for j, w in enumerate(col_pk):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    sol = 0
    z = tgt
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        sol ^= b; z ^= a
    # Minimize weight / prefer few sw_sym terms!
    best = sol
    # Quick local opt with nulls
    for nv in nulls:
        if (best ^ nv).bit_count() < best.bit_count():
            best ^= nv
    return best

def fmt_sol(sol, prefix):
    out = []
    for j in range(11):
        if (sol >> j) & 1: out.append(f"{prefix}x{j}")
    for j in range(17):
        if (sol >> (11 + j)) & 1: out.append(f"{prefix}sw{j}")
    return out

def eval_sym(x_sym, sw_sym, sol):
    cols = x_sym + sw_sym
    res = [0]*10
    for j in range(len(cols)):
        if (sol >> j) & 1:
            for k in range(10):
                res[k] ^= cols[j][k]
    return res

def is_deg2_in_P(sym_vec, max_P):
    """Check if sym_vec[k] (for k=0..9) is a linear combination of 1 and P_1..P_{max_P} for EACH bit i!
    If sym_vec[k] is in span(1, P_1..P_{max_P}), then the wire is degree <= 2 in (X, P_1..P_{max_P}),
    meaning it can be erased with ZERO TOFFOLIS (pure Z/CZ) once P_{max_P+1} is gone!!"""
    # Check each bit i in 0..10: the function f(k) = (sym_vec[k] >> i) & 1 must be constant on k >= max_P!
    # Wait: P_1..P_{max_P} span ALL functions of k in {0..9} that are CONSTANT on {max_P, max_P+1, ..., 9}!!
    # Check that!! For k in 0..max_P-1, each indicator [k==r] = P_r ^ P_{r+1} is LINEAR in P_1..P_{max_P}!
    # And [k >= max_P] = P_{max_P} is LINEAR in P_1..P_{max_P}!
    # Wait: in norm_root.py, P_3 is NOT kept as a wire! Only q['1'], q['2'], q['4'], q['5'], q['6']!
    # So let's check BOTH: (a) constant on k >= max_P (if all P_1..P_{max_P} available), AND
    # (b) constant on {2, 3} too if P_3 is missing!
    for i in range(11):
        vals = [(sym_vec[k] >> i) & 1 for k in range(10)]
        if len(set(vals[max_P:])) > 1:
            return False
    return True

print("=== Exact symbolic check for ZERO-TOFFOLI (a_c, b_c) records in fusion36 routes ===")
for c_cls in range(1, 9):
    found = []
    # Try all partitions of {0..c_cls-1} into zero_e (where a_c=0) and zero_o (where b_c=0)
    # Every k < c_cls must be in zero_e OR zero_o!
    for mask in range(1 << c_cls):
        ze = [k for k in range(c_cls) if (mask >> k) & 1]
        zo = [k for k in range(c_cls) if not ((mask >> k) & 1)]
        se = solve_lane_zero_set(ex, esw, c_cls, ze)
        if se is None:
            continue
        so = solve_lane_zero_set(ox, osw, c_cls, zo)
        if so is None:
            continue
        ve = eval_sym(ex, esw, se)
        vo = eval_sym(ox, osw, so)
        ok_e = is_deg2_in_P(ve, c_cls)
        ok_o = is_deg2_in_P(vo, c_cls)
        # Count number of aux wires needed (if sol only uses x_sym, 0 aux wires!)
        need_e = 1 if (se >> 11) else 0
        need_o = 1 if (so >> 11) else 0
        found.append((need_e + need_o, not (ok_e and ok_o), se.bit_count() + so.bit_count(), ze, zo, se, so, ok_e, ok_o))
    found.sort()
    print(f"\nc={c_cls} (to erase P_{c_cls+1}): {len(found)} valid (a_c, b_c) pairs!")
    for item in found[:3]:
        naux, bad, wt, ze, zo, se, so, ok_e, ok_o = item
        print(f"  aux={naux} erasable_deg2={not bad} (e:{ok_e},o:{ok_o}) ze={ze} zo={zo}")
        print(f"    a_{c_cls}={fmt_sol(se,'e_')}  |  b_{c_cls}={fmt_sol(so,'o_')}")
