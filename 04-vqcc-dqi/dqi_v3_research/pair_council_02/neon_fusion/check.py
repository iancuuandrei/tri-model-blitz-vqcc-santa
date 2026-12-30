# SPDX-License-Identifier: Apache-2.0
"""Self-contained verification for neon_fusion (DQI pair extraction council 2).

Verifies:
  Suite A: Exact Galois-tensor decompositions GF(2^12) tensor_{GF(2^d)} GF(2^12)
           for d in {1, 2, 3, 4, 6, 12} (144, 108, 96, 81, 60, 42 CCX), including
           unfused physical CX/CCX lowering with dirty targets and 0-T HMR uncomputation.
  Suite B: Full register-constrained Galois-Tensor Frobenius-Burst residual update
           replacing the chair's 194,208 T two-sweep update at peak Q=876 (<877) and Q=888 (<889),
           verified bit-exact across 47 directed cases (k=0..35, 34-zero-minor e_i=1/(x_i D'(x_i)))
           and 102,400 weighted w_k^2 samples with every HMR coefficient checked.
  Suite C: Algebraic checks & obstructions for 1-sweep Newton-basis deflation (99,960 T at Q=840),
           fraction-free reverse sweep, Bjorck-Pereyra Stage 2, Newton back-substitution,
           Separability Obstruction for transposed classical masks, and grouped deflation coupling.
"""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib, json, math, os, random, time
import numpy as np
import psutil

assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert all(
    os.environ.get(k) == "1"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
)

MOD = 0x1053
PS = psutil.Process()

# ---------------------------------------------------------------------------
# 1. GF(2^12) arithmetic (modulus 0x1053, primitive element 2)
# ---------------------------------------------------------------------------
def mul(a, b):
    v = 0
    for _ in range(12):
        if b & 1:
            v ^= a
        a = (a << 1) ^ (MOD if a >> 11 else 0)
        b >>= 1
    return v

def sq(a, k=1):
    for _ in range(k % 12):
        a = mul(a, a)
    return a

POWS_LIST = [0, 1]
for _ in range(4094):
    POWS_LIST.append(mul(POWS_LIST[-1], 2))
assert len(set(POWS_LIST[1:])) == 4095 and mul(POWS_LIST[-1], 2) == 1
POWS = np.asarray(POWS_LIST, dtype=np.uint16)
LG = np.zeros(4096, dtype=np.int32)
LG[POWS[1:]] = np.arange(4095, dtype=np.int32)

def inv(a):
    return 0 if a == 0 else int(POWS[1 + (-int(LG[a])) % 4095])

def gf_mul_fast(a, b):
    if a == 0 or b == 0:
        return 0
    return int(POWS[1 + (int(LG[a]) + int(LG[b])) % 4095])

def gf_pow(a, e):
    if e == 0:
        return 1
    if a == 0:
        return 0
    return int(POWS[1 + (int(LG[a]) * e) % 4095])

def gf_trace(a):
    t = 0
    cur = a
    for _ in range(12):
        t ^= cur
        cur = mul(cur, cur)
    assert t in (0, 1)
    return t

def build_subfield(d):
    elems = [x for x in range(4096) if sq(x, d) == x]
    assert len(elems) == (1 << d)
    return elems

def twist_form(mask, f):
    """Transpose of Frobenius^f on a 12-bit linear form mask."""
    out = 0
    for bit in range(12):
        img = sq(1 << bit, f)
        if (img & mask).bit_count() & 1:
            out |= 1 << bit
    return out

def mask_indices(mask):
    return [i for i in range(12) if (mask >> i) & 1]

# ---------------------------------------------------------------------------
# 2. Exact bilinear rank-1 tables for all subfields d in {1, 2, 3, 4, 6, 12}
# ---------------------------------------------------------------------------
def subfield_mul_terms(d, k_basis, K):
    if d == 1:
        assert k_basis == [1]
        return [(1, 1, 1)]
    if d == 2:
        b0, b1 = k_basis
        p00, p11, p01 = mul(b0, b0), mul(b1, b1), mul(b0, b1)
        return [(1, 1, p00 ^ p01), (2, 2, p11 ^ p01), (3, 3, p01)]
    if d == 3:
        diag = [mul(b, b) for b in k_basis]
        terms = []
        for i in range(3):
            for j in range(i):
                w = mul(k_basis[i], k_basis[j])
                diag[i] ^= w
                diag[j] ^= w
                m = (1 << i) | (1 << j)
                terms.append((m, m, w))
        for i in range(3):
            terms.append((1 << i, 1 << i, diag[i]))
        return terms
    if d == 4:
        gf4 = build_subfield(2)
        b4 = [1, next(x for x in gf4 if x not in (0, 1))]
        u = next(x for x in K if x not in gf4)
        nb = [b4[0], b4[1], mul(u, b4[0]), mul(u, b4[1])]
        tbl = {}
        for m in range(16):
            v = 0
            for bit in range(4):
                if (m >> bit) & 1:
                    v ^= nb[bit]
            tbl[v] = m
        nf = [0] * 4
        for r in range(4):
            code = tbl[k_basis[r]]
            for bit in range(4):
                if (code >> bit) & 1:
                    nf[bit] |= 1 << r
        gf4_t = subfield_mul_terms(2, b4, gf4)
        u2 = mul(u, u)
        terms = []
        for c0, c1, mult in ((1, 0, 1 ^ u), (0, 1, u2 ^ u), (1, 1, u)):
            for mx, my, res4 in gf4_t:
                fx = fy = 0
                for r in range(2):
                    if (mx >> r) & 1:
                        if c0: fx ^= nf[r]
                        if c1: fx ^= nf[2 + r]
                    if (my >> r) & 1:
                        if c0: fy ^= nf[r]
                        if c1: fy ^= nf[2 + r]
                terms.append((fx, fy, mul(res4, mult)))
        assert len(terms) == 9
        return terms
    if d == 6:
        # 5-point evaluation on P^1(GF(4)) for degree-3 extension GF(64)/GF(4): 5 * 3 = 15 CCX
        gf4 = build_subfield(2)
        w = next(x for x in gf4 if x not in (0, 1))
        b4 = [1, w]
        gf4_t = subfield_mul_terms(2, b4, gf4)
        t = next(x for x in K if x not in gf4)
        t2 = mul(t, t)
        nb = [1, w, t, mul(t, w), t2, mul(t2, w)]
        tbl = {}
        for m in range(64):
            v = 0
            for bit in range(6):
                if (m >> bit) & 1:
                    v ^= nb[bit]
            tbl[v] = m
        assert len(tbl) == 64
        nf = [0] * 6
        for r in range(6):
            code = tbl[k_basis[r]]
            for bit in range(6):
                if (code >> bit) & 1:
                    nf[bit] |= 1 << r
        pts = [0, 1, w, mul(w, w)]
        terms = []
        t4 = mul(t2, t2)
        inf_factor = t4 ^ t
        for mx, my, res4 in gf4_t:
            fx = fy = 0
            for r in range(2):
                if (mx >> r) & 1: fx ^= nf[4 + r]
                if (my >> r) & 1: fy ^= nf[4 + r]
            terms.append((fx, fy, mul(res4, inf_factor)))
        for p in pts:
            fac = 1
            for q in pts:
                if q != p:
                    fac = mul(fac, mul(t ^ q, inv(p ^ q)))
            p2 = mul(p, p)
            e_forms = [0, 0]
            for r in range(6):
                code = tbl[k_basis[r]]
                a0 = (1 if code & 1 else 0) ^ (w if code & 2 else 0)
                a1 = (1 if code & 4 else 0) ^ (w if code & 8 else 0)
                a2 = (1 if code & 16 else 0) ^ (w if code & 32 else 0)
                val = a0 ^ mul(p, a1) ^ mul(p2, a2)
                c0 = 1 if val in (1, 1 ^ w) else 0
                c1 = 1 if val in (w, 1 ^ w) else 0
                assert (c0 ^ (w if c1 else 0)) == val
                if c0: e_forms[0] ^= 1 << r
                if c1: e_forms[1] ^= 1 << r
            for mx, my, res4 in gf4_t:
                fx = fy = 0
                for r in range(2):
                    if (mx >> r) & 1: fx ^= e_forms[r]
                    if (my >> r) & 1: fy ^= e_forms[r]
                terms.append((fx, fy, mul(res4, fac)))
        assert len(terms) == 15
        return terms
    raise ValueError(d)

def build_rank42():
    """Chair's exact 7-point GF(8)* multiplication (42 CCX) for d=12."""
    B = [1, int(POWS[1 + 585]), int(POWS[1 + 1170])]
    def comb(i, base):
        z = 0
        for j, c in enumerate(base):
            if (i >> j) & 1:
                z ^= c
        return z
    sub = [comb(j, B) for j in range(8)]
    assert len(set(sub)) == 8
    basis = [mul(1 << j, b) for j in range(4) for b in B]
    to = {comb(j, basis): j for j in range(4096)}
    assert len(to) == 4096
    terms = []
    for z in sub[1:]:
        fac = 1
        for y in sub[1:]:
            if y != z:
                fac = mul(fac, mul(2 ^ y, inv(z ^ y)))
        forms = [0, 0, 0]
        for j in range(12):
            code = to[1 << j]
            y = 0
            for b in reversed(range(4)):
                y = mul(y, z) ^ sub[(code >> (3 * b)) & 7]
            idx = sub.index(y)
            for t in range(3):
                if (idx >> t) & 1:
                    forms[t] |= 1 << j
        diag = [mul(b, b) for b in B]
        for i in range(3):
            for j in range(i):
                w = mul(B[i], B[j])
                diag[i] ^= w
                diag[j] ^= w
                terms.append((forms[i] ^ forms[j], mul(fac, w)))
        for j in range(3):
            terms.append((forms[j], mul(fac, diag[j])))
    assert len(terms) == 42
    for i in range(12):
        for j in range(12):
            c = 0
            for f, dest in terms:
                if ((f >> i) & (f >> j) & 1):
                    c ^= dest
            assert c == mul(1 << i, 1 << j)
    return terms

RANK42 = build_rank42()

@lru_cache(maxsize=None)
def galois_tensor_table(d, b0):
    """Build exact bilinear terms (fv, fa, dests_tuple) for GF(2^12) tensor_{GF(2^d)} GF(2^12)
    computing (v * a^(2^(b0 + c*d))) for c = 0 .. (12//d - 1).
    """
    if d == 12:
        return tuple((f, twist_form(f, b0), (dest,)) for f, dest in RANK42)
    m = 12 // d
    K = build_subfield(d)
    k_basis = []
    span = {0}
    for x in K:
        if x not in span:
            k_basis.append(x)
            span = span | {s ^ x for s in span}
            if len(k_basis) == d:
                break
    ext_basis = []
    k_span = {0}
    for x in [1 << i for i in range(12)]:
        if x not in k_span:
            ext_basis.append(x)
            new_span = set()
            for s in k_span:
                for c in K:
                    new_span.add(s ^ mul(c, x))
            k_span = new_span
            if len(ext_basis) == m:
                break
    full_basis = [mul(k_basis[r], ext_basis[p]) for p in range(m) for r in range(d)]
    rows = []
    for bit in range(12):
        row = 0
        for idx in range(12):
            if (full_basis[idx] >> bit) & 1:
                row |= 1 << idx
        rows.append(row | (1 << (12 + bit)))
    for col in range(12):
        piv = next(r for r in range(col, 12) if (rows[r] >> col) & 1)
        rows[col], rows[piv] = rows[piv], rows[col]
        for r in range(12):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
    coord_form = [rows[idx] >> 12 for idx in range(12)]
    sub_terms = subfield_mul_terms(d, k_basis, K)
    terms = []
    for p in range(m):
        for q in range(m):
            ext_prods = [mul(ext_basis[p], sq(ext_basis[q], c * d)) for c in range(m)]
            for mx, my, res_k in sub_terms:
                fv = fa_prime = 0
                for r in range(d):
                    if (mx >> r) & 1: fv ^= coord_form[p * d + r]
                    if (my >> r) & 1: fa_prime ^= coord_form[q * d + r]
                fa = twist_form(fa_prime, b0)
                dests = tuple(mul(res_k, ep) for ep in ext_prods)
                terms.append((fv, fa, dests))
    return tuple(terms)

# ---------------------------------------------------------------------------
# 3. Suite A: Exhaustive basis + physical unfused lowering + physical HMR check
# ---------------------------------------------------------------------------
def verify_suite_a():
    res = {}
    # 4096 random dirty lanes
    lanes_n = 4096
    raw = [int.from_bytes(hashlib.shake_256(bytes([i])).digest(512), "little") for i in range(14 * 12)]
    for d, expected_ccx in ((12, 42), (6, 60), (4, 81), (3, 96), (2, 108), (1, 144)):
        m = 12 // d
        # Verify ALL cosets b0 = 0..d-1 on ALL 144 basis pairs
        for b0 in range(d):
            tbl = galois_tensor_table(d, b0)
            assert len(tbl) == expected_ccx
            for i in range(12):
                vi = 1 << i
                for j in range(12):
                    aj = 1 << j
                    accs = [0] * m
                    for fv, fa, dests in tbl:
                        if ((fv >> i) & 1) and ((fa >> j) & 1):
                            for c in range(m):
                                accs[c] ^= dests[c]
                    for c in range(m):
                        assert accs[c] == mul(vi, sq(aj, (b0 + c * d) % 12))
        # Physical unfused CX/CCX lowering verification on 4096 dirty lanes for b0=0
        tbl = galois_tensor_table(d, 0)
        # Wires: 0..11 = v, 12..23 = a, 24..24+12*m-1 = dirty targets
        W = raw[: 24 + 12 * m]
        before = W[:]
        cx_cnt = 0
        ccx_cnt = 0
        for fv, fa, dests in tbl:
            vi = mask_indices(fv)
            ai = [12 + k for k in mask_indices(fa)]
            ti = []
            for c in range(m):
                for bit in mask_indices(dests[c]):
                    ti.append(24 + 12 * c + bit)
            if not ti:
                continue
            ops = [(k, vi[0]) for k in vi[1:]] + [(k, ai[0]) for k in ai[1:]] + [(ti[0], k) for k in ti[1:]]
            for x, y in ops:
                W[y] ^= W[x]
            W[ti[0]] ^= W[vi[0]] & W[ai[0]]
            for x, y in reversed(ops):
                W[y] ^= W[x]
            cx_cnt += 2 * len(ops)
            ccx_cnt += 1
        assert W[:24] == before[:24]
        assert ccx_cnt == expected_ccx
        # Spot-check all 4096 lanes for all m outputs
        for lane in range(lanes_n):
            def word(arr, off):
                return sum(((arr[off + b] >> lane) & 1) << b for b in range(12))
            v_val = word(before, 0)
            a_val = word(before, 12)
            for c in range(m):
                got = word(W, 24 + 12 * c)
                exp = word(before, 24 + 12 * c) ^ gf_mul_fast(v_val, sq(a_val, c * d))
                assert got == exp
        res[f"d={d}"] = {
            "subfield": f"GF(2^{d})",
            "outputs": m,
            "CCX": ccx_cnt,
            "CX_full_fanout": cx_cnt,
            "extra_Q": 0,
            "cosets_basis_verified": d * 144,
            "dirty_lanes_verified": lanes_n,
        }

    # Verify physical unfused HMR uncomputation for both distinct (v != a, 0 extra Q)
    # and self-aliased (u3 = a * a^2, 1 parity wire) on 4096 lanes!
    hmr_stats = {}
    for label, aliased, f_b in (("distinct_mul", False, 3), ("self_mul_u3", True, 1)):
        v_w = raw[0:12]
        a_w = v_w if aliased else raw[12:24]
        out_w = [0] * 12
        # Build out_w = v * a^(2^f_b)
        twisted = [(mask_indices(f), mask_indices(twist_form(f, f_b)), mask_indices(dest)) for f, dest in RANK42]
        for lhs, rhs, dst in twisted:
            lv = 0
            for k in lhs: lv ^= v_w[k]
            rv = 0
            for k in rhs: rv ^= a_w[k]
            p = lv & rv
            for b in dst: out_w[b] ^= p
        # Physical unfused HMR check bit-by-bit!
        V = v_w[:]
        A = V if aliased else a_w[:]
        cx_h = 0
        cz_h = 0
        for bit in range(12):
            coeff = out_w[bit]
            out_w[bit] = 0
            for lhs, rhs, dst in twisted:
                if bit not in dst:
                    continue
                if aliased:
                    scratch = 0
                    for k in lhs: scratch ^= V[k]
                    for k in rhs[1:]: A[rhs[0]] ^= A[k]
                    coeff ^= scratch & A[rhs[0]]
                    for k in reversed(rhs[1:]): A[rhs[0]] ^= A[k]
                    for k in reversed(lhs): scratch ^= V[k]
                    assert scratch == 0
                    cx_h += 2 * (len(lhs) + len(rhs) - 1)
                else:
                    for k in lhs[1:]: V[lhs[0]] ^= V[k]
                    for k in rhs[1:]: A[rhs[0]] ^= A[k]
                    coeff ^= V[lhs[0]] & A[rhs[0]]
                    for k in reversed(rhs[1:]): A[rhs[0]] ^= A[k]
                    for k in reversed(lhs[1:]): V[lhs[0]] ^= V[k]
                    cx_h += 2 * (len(lhs) + len(rhs) - 2)
                cz_h += 1
            assert coeff == 0, f"Unpaid HMR in {label} bit {bit}"
        assert V == v_w and (aliased or A == a_w) and not any(out_w)
        hmr_stats[label] = {
            "CCX": 0,
            "HMR": 12,
            "CZ_IF_HMR": cz_h,
            "CX": cx_h,
            "extra_Q_parity": 1 if aliased else 0,
            "lanes_verified": lanes_n,
        }
    return {"primitives": res, "hmr_uncompute": hmr_stats}

# ---------------------------------------------------------------------------
# 4. Optimal Galois-burst schedule compiler & explicit instruction tape
# ---------------------------------------------------------------------------
BURST_COST = [0] * 128
BURST_PLAN = [[] for _ in range(128)]
PRIM_COST = [10**9] * 128
PRIM_INFO = [None] * 128

for _mask in range(1, 128):
    _sub = [b for b in range(7) if (_mask >> b) & 1]
    _best_c, _best_info = 144, (1, 0, _mask)
    if len(_sub) == 1:
        _best_c, _best_info = 42, (12, _sub[0], _mask)
    for _d, _dc in ((6, 60), (4, 81), (3, 96), (2, 108)):
        _mods = {b % _d for b in _sub}
        if len(_mods) == 1 and _dc < _best_c:
            _best_c, _best_info = _dc, (_d, next(iter(_mods)), _mask)
    PRIM_COST[_mask] = _best_c
    PRIM_INFO[_mask] = _best_info

for _mask in range(1, 128):
    _best_c = PRIM_COST[_mask]
    _best_p = [PRIM_INFO[_mask]]
    _s = (_mask - 1) & _mask
    while _s:
        _val = BURST_COST[_mask ^ _s] + PRIM_COST[_s]
        if _val < _best_c:
            _best_c = _val
            _best_p = BURST_PLAN[_mask ^ _s] + [PRIM_INFO[_s]]
        _s = (_s - 1) & _mask
    BURST_COST[_mask] = _best_c
    BURST_PLAN[_mask] = _best_p

@lru_cache(maxsize=None)
def _feasible_splits(F, chs_h_tuple):
    """Precompute feasible (child_bmask, rem_cost, main_idx_mask, rem_is_batched) for fixed (F, chs)."""
    # chs_h_tuple is sorted tuple of (h, b)
    nc = len(chs_h_tuple)
    splits = []
    for mask in range(1 << nc):
        k = mask.bit_count()
        ok = True
        idx = 0
        cbmask = 0
        rem_mask = 0
        rem_hs = []
        for i in range(nc):
            h, b = chs_h_tuple[i]
            if (mask >> i) & 1:
                if (k - idx) + h > F:
                    ok = False
                    break
                cbmask |= 1 << b
                idx += 1
            else:
                if 1 + h > F:
                    ok = False
                    break
                rem_mask |= 1 << b
                rem_hs.append(h)
        if not ok:
            continue
        rem_c = 42 * len(rem_hs)
        rem_batched = False
        if len(rem_hs) >= 2:
            rk = len(rem_hs)
            if all((rk - j) + rem_hs[j] <= F for j in range(rk)):
                bc = BURST_COST[rem_mask]
                if bc < rem_c:
                    rem_c = bc
                    rem_batched = True
        splits.append((cbmask, rem_c, mask, rem_batched))
    return tuple(splits)

def best_node_mult_cost(F, chs, heights, lmask):
    if not chs:
        return BURST_COST[lmask]
    chs_h = tuple(sorted((heights[c], b) for c, b in chs))
    best = 10**9
    for cbmask, rem_c, _, _ in _feasible_splits(F, chs_h):
        val = BURST_COST[lmask | cbmask] + rem_c
        if val < best:
            best = val
    return best

def best_node_mult_plan(F, chs, heights, lmask):
    """Return (cost, main_batch_list, rem_batches_list) for node's children under one mult."""
    if not chs:
        return BURST_COST[lmask], [], []
    chs_sorted = sorted(chs, key=lambda cb: (heights[cb[0]], cb[1], cb[0]))
    chs_h = tuple((heights[c], b) for c, b in chs_sorted)
    best_cost = 10**9
    best_mask = 0
    best_rb = False
    for cbmask, rem_c, mask, rb in _feasible_splits(F, chs_h):
        val = BURST_COST[lmask | cbmask] + rem_c
        if val < best_cost:
            best_cost = val
            best_mask = mask
            best_rb = rb
    main_b = [chs_sorted[i] for i in range(len(chs_sorted)) if (best_mask >> i) & 1]
    rem_l = [chs_sorted[i] for i in range(len(chs_sorted)) if not ((best_mask >> i) & 1)]
    rem_batches = [rem_l] if (best_rb and len(rem_l) >= 2) else [[x] for x in rem_l]
    return best_cost, main_b, rem_batches

def compute_heights(parents, children_by_m):
    all_ch = defaultdict(list)
    for (p, m), chs in children_by_m.items():
        for c, b in chs:
            all_ch[p].append(c)
    heights = {}
    def get_h(u):
        if u not in heights:
            heights[u] = 0 if not all_ch[u] else 1 + max(get_h(c) for c in all_ch[u])
        return heights[u]
    for p in parents:
        get_h(p)
    return heights

def optimize_phase(M, F0, allow_u3, fixed_overhead, rng, trials=10):
    steps = [("a", b, 1 << b) for b in range(7)]
    if allow_u3:
        steps += [("u3", b, 3 << b) for b in range(5)]
    dist = {0: 0}
    queue = [0]
    for u in queue:
        if dist[u] == F0:
            continue
        for m, b, dv in steps:
            v = u + dv
            if v <= M and v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    reach_by = defaultdict(list)
    for p in dist:
        for m, b, dv in steps:
            t = p + dv
            if 1 <= t <= M:
                reach_by[t].append((p, m, b))
    if any(t not in reach_by for t in range(1, M + 1)):
        return None
    burst_hits = {}
    for p in dist:
        for m in (("a", "u3") if allow_u3 else ("a",)):
            hits = {p + dv: b for sm, b, dv in steps if sm == m and 1 <= p + dv <= M}
            if hits:
                burst_hits[(p, m)] = hits

    best_overall = 10**9
    best_state = None
    for trial in range(trials):
        parents = {0}
        parent_of = {}
        depth = {0: 0}
        active_bursts = set()
        covered = set()
        path_w = 30.0 if trial == 0 else rng.uniform(5.0, 55.0)
        while len(covered) < M:
            rem = set(range(1, M + 1)) - covered
            cands = []
            for (p, m), hits in burst_hits.items():
                if (p, m) in active_bursts:
                    continue
                new_h = [t for t in hits if t in rem]
                if p in rem:
                    new_h.append(p)
                if not new_h:
                    continue
                path_len = 0 if p in parents else dist[p]
                bmask = 0
                for t in hits:
                    if t in rem:
                        bmask |= 1 << hits[t]
                est = BURST_COST[bmask] + path_len * path_w
                score = len(new_h) / max(est, 1.0)
                if trial > 0:
                    score *= 0.70 + 0.60 * rng.random()
                cands.append((score, p, m))
            cands.sort(reverse=True)
            _, p, m = cands[0]
            if p not in parents:
                prev = {}
                q_depth = {u: depth[u] for u in parents}
                bfs = list(parents)
                found = False
                for u in bfs:
                    if q_depth[u] == F0:
                        continue
                    for sm, sb, dv in steps:
                        v = u + dv
                        if v <= M and (v not in q_depth or q_depth[u] + 1 < q_depth[v]):
                            q_depth[v] = q_depth[u] + 1
                            prev[v] = (u, sm, sb)
                            if v == p:
                                found = True
                                break
                            bfs.append(v)
                    if found:
                        break
                chain = []
                cur = p
                while cur not in parents:
                    u, sm, sb = prev[cur]
                    chain.append((cur, u, sm, sb))
                    cur = u
                for cur, u, sm, sb in reversed(chain):
                    parents.add(cur)
                    parent_of[cur] = (u, sm, sb)
                    depth[cur] = depth[u] + 1
                    covered.add(cur)
            active_bursts.add((p, m))
            for t in burst_hits[(p, m)]:
                covered.add(t)

        children_by_m = defaultdict(list)
        for c, (p, m, b) in parent_of.items():
            children_by_m[(p, m)].append((c, b))
        leaf_targets = [t for t in range(1, M + 1) if t not in parents]
        leaf_cands = {t: [(p, m, b) for (p, m, b) in reach_by[t] if p in parents] for t in leaf_targets}
        leaf_owner = {}
        leaf_mask_by_m = defaultdict(int)
        for t in leaf_targets:
            cs = leaf_cands[t]
            owner = next((x for x in cs if (x[0], x[1]) in active_bursts), cs[0])
            leaf_owner[t] = owner
            leaf_mask_by_m[(owner[0], owner[1])] |= 1 << owner[2]

        heights = compute_heights(parents, children_by_m)
        pm_cost = {
            (p, m): best_node_mult_cost(F0 - depth[p], children_by_m.get((p, m), []), heights, leaf_mask_by_m.get((p, m), 0))
            for p in parents for m in ("a", "u3")
        }
        cur_c = sum(pm_cost.values())
        improved = True
        while improved:
            improved = False
            for t in leaf_targets:
                cs = leaf_cands[t]
                if len(cs) <= 1:
                    continue
                op, om, ob = leaf_owner[t]
                new_omask = leaf_mask_by_m[(op, om)] ^ (1 << ob)
                old_oc = pm_cost[(op, om)]
                new_oc = best_node_mult_cost(F0 - depth[op], children_by_m.get((op, om), []), heights, new_omask)
                best_o, best_delta, best_ncc = (op, om, ob), 0, None
                for cp, cm, cb in cs:
                    if (cp, cm) == (op, om):
                        continue
                    old_cc = pm_cost[(cp, cm)]
                    new_cc = best_node_mult_cost(
                        F0 - depth[cp], children_by_m.get((cp, cm), []), heights, leaf_mask_by_m[(cp, cm)] | (1 << cb)
                    )
                    dlt = (new_oc - old_oc) + (new_cc - old_cc)
                    if dlt < best_delta:
                        best_delta, best_o, best_ncc = dlt, (cp, cm, cb), new_cc
                if best_delta < 0:
                    cp, cm, cb = best_o
                    leaf_mask_by_m[(op, om)] = new_omask
                    pm_cost[(op, om)] = new_oc
                    leaf_mask_by_m[(cp, cm)] |= 1 << cb
                    pm_cost[(cp, cm)] = best_ncc
                    leaf_owner[t] = best_o
                    cur_c += best_delta
                    improved = True

        pruned = True
        while pruned:
            pruned = False
            has_ch = {p for (p, m), chs in children_by_m.items() if chs}
            for p in list(parents):
                if p == 0 or p in has_ch:
                    continue
                other_p = parents - {p}
                affected = [p] + [t for t in leaf_targets if leaf_owner[t][0] == p]
                if all(any(cp in other_p for cp, cm, cb in reach_by[t]) for t in affected):
                    new_parents = other_p
                    new_po = {k: v for k, v in parent_of.items() if k != p}
                    new_depth = {k: v for k, v in depth.items() if k != p}
                    new_ch = defaultdict(list)
                    for c, (pp, pm, pb) in new_po.items():
                        new_ch[(pp, pm)].append((c, pb))
                    new_heights = compute_heights(new_parents, new_ch)
                    new_lo = dict(leaf_owner)
                    new_lm = defaultdict(int, leaf_mask_by_m)
                    new_lm.pop((p, "a"), None)
                    new_lm.pop((p, "u3"), None)
                    new_pm = {
                        (q, qm): best_node_mult_cost(
                            F0 - new_depth[q], new_ch.get((q, qm), []), new_heights, new_lm.get((q, qm), 0)
                        )
                        for q in new_parents for qm in ("a", "u3")
                    }
                    for t in affected:
                        best_t_o, best_t_d, best_t_nc = None, 10**9, None
                        for cp, cm, cb in reach_by[t]:
                            if cp not in new_parents:
                                continue
                            nc = best_node_mult_cost(
                                F0 - new_depth[cp], new_ch.get((cp, cm), []), new_heights, new_lm[(cp, cm)] | (1 << cb)
                            )
                            dlt = nc - new_pm[(cp, cm)]
                            if dlt < best_t_d:
                                best_t_d, best_t_o, best_t_nc = dlt, (cp, cm, cb), nc
                        cp, cm, cb = best_t_o
                        new_lo[t] = best_t_o
                        new_lm[(cp, cm)] |= 1 << cb
                        new_pm[(cp, cm)] = best_t_nc
                    v = sum(new_pm.values())
                    if v < cur_c:
                        parents, parent_of, depth, children_by_m, heights = new_parents, new_po, new_depth, new_ch, new_heights
                        pm_cost = new_pm
                        leaf_targets = [t for t in range(1, M + 1) if t not in parents]
                        leaf_cands = {t: [(cp, cm, cb) for (cp, cm, cb) in reach_by[t] if cp in parents] for t in leaf_targets}
                        leaf_owner, leaf_mask_by_m, cur_c = new_lo, new_lm, v
                        pruned = True
                        break

        tot = cur_c + fixed_overhead
        if tot < best_overall:
            best_overall = tot
            best_state = (F0, allow_u3, dict(depth), dict(children_by_m), dict(leaf_mask_by_m), dict(heights))
    return best_overall, best_state

def dp_tree_plan(F0, children_by_m, leaf_mask_by_m, heights):
    """Exact bottom-up register-aware DP computing optimal (cost, main_b, rem_batches)
    at every (node, mult, F_avail), guaranteeing dynamic live temp registers <= F0 at all times.
    """
    memo_node = {}
    memo_pm = {}

    def solve_pm(p, m, F):
        key = (p, m, F)
        if key in memo_pm:
            return memo_pm[key]
        chs = children_by_m.get((p, m), [])
        lmask = leaf_mask_by_m.get((p, m), 0)
        if not chs:
            res = (BURST_COST[lmask], [], [])
            memo_pm[key] = res
            return res
        chs_sorted = sorted(chs, key=lambda cb: (heights[cb[0]], cb[1], cb[0]))
        chs_h = tuple((heights[c], b) for c, b in chs_sorted)
        best_cost = 10**9
        best_choice = None
        nc = len(chs_sorted)
        for cbmask, rem_c_base, mask, rem_batched in _feasible_splits(F, chs_h):
            main_b = [chs_sorted[i] for i in range(nc) if (mask >> i) & 1]
            rem_l = [chs_sorted[i] for i in range(nc) if not ((mask >> i) & 1)]
            k = len(main_b)
            # Main burst + exact recursive cost for each child in main_b with F - (k - idx) free regs!
            cost = BURST_COST[lmask | cbmask]
            for idx, (c, _) in enumerate(main_b):
                cost += solve_node(c, F - (k - idx))
            # Remaining children: compare single-by-single vs simultaneous batch (if feasible)
            # Single-by-single: each gets F - 1 free regs
            c_single = 42 * len(rem_l) + sum(solve_node(c, F - 1) for c, _ in rem_l)
            best_rem_c = c_single
            best_rem_batches = [[x] for x in rem_l]
            if rem_batched and len(rem_l) >= 2:
                rk = len(rem_l)
                rmask = 0
                for _, rb in rem_l:
                    rmask |= 1 << rb
                c_batch = BURST_COST[rmask] + sum(solve_node(rem_l[j][0], F - (rk - j)) for j in range(rk))
                if c_batch < best_rem_c:
                    best_rem_c = c_batch
                    best_rem_batches = [rem_l]
            cost += best_rem_c
            if cost < best_cost:
                best_cost = cost
                best_choice = (cost, main_b, best_rem_batches)
        assert best_choice is not None
        memo_pm[key] = best_choice
        return best_choice

    def solve_node(p, F):
        key = (p, F)
        if key not in memo_node:
            memo_node[key] = solve_pm(p, "a", F)[0] + solve_pm(p, "u3", F)[0]
        return memo_node[key]

    total = solve_node(0, F0)
    return total, memo_pm

def compile_step_tape(M, S, rng):
    """Compile an explicit, verified register-allocated instruction tape for step M = 2r - 3."""
    res_a = optimize_phase(M, S, False, 0, rng, trials=15)
    res_u = optimize_phase(M, S - 1, True, 42, rng, trials=15) if S >= 2 else None
    exact_cands = []
    for res in (res_a, res_u):
        if res is None:
            continue
        _, state = res
        F0, use_u3, depth, children_by_m, leaf_mask_by_m, heights = state
        dp_cost, memo_pm = dp_tree_plan(F0, children_by_m, leaf_mask_by_m, heights)
        exact_cands.append((dp_cost + (42 if use_u3 else 0), state, memo_pm))
    planned_ccx, (F0, use_u3, depth, children_by_m, leaf_mask_by_m, heights), memo_pm = min(exact_cands, key=lambda x: x[0])

    tape = []
    # Symbolic temp register IDs: ("R", j), ("A",), ("G",), ("U3",), ("T", exp)
    if use_u3:
        tape.append(("ALLOC_U3",))

    hit_counts = Counter()

    def emit_dfs(p, v_id, F_avail):
        for m in ("a", "u3"):
            chs = children_by_m.get((p, m), [])
            lmask = leaf_mask_by_m.get((p, m), 0)
            if not chs and not lmask:
                continue
            step_mult = 1 if m == "a" else 3
            m_id = ("A",) if m == "a" else ("U3",)
            _, main_b, rem_batches = memo_pm[(p, m, F_avail)]
            # Main burst: allocate all main_b children, run burst covering lmask + main_b
            k = len(main_b)
            for c, b in main_b:
                tape.append(("ALLOC", ("T", c)))
            target_map = defaultdict(list)
            for b in range(7):
                if (lmask >> b) & 1:
                    tgt = p + (step_mult << b)
                    target_map[b].append(("R", tgt))
                    hit_counts[tgt] += 1
            for c, b in main_b:
                target_map[b].append(("T", c))
                target_map[b].append(("R", c))
                hit_counts[c] += 1
            if target_map:
                tape.append(("BURST", v_id, m_id, dict(target_map)))
            for idx, (c, b) in enumerate(main_b):
                emit_dfs(c, ("T", c), F_avail - (k - idx))
                tape.append(("HMR_FREE", ("T", c), v_id, m_id, b))
            # Remaining batches
            for batch in rem_batches:
                rk = len(batch)
                for c, b in batch:
                    tape.append(("ALLOC", ("T", c)))
                tmap = defaultdict(list)
                for c, b in batch:
                    tmap[b].append(("T", c))
                    tmap[b].append(("R", c))
                    hit_counts[c] += 1
                tape.append(("BURST", v_id, m_id, dict(tmap)))
                for j, (c, b) in enumerate(batch):
                    emit_dfs(c, ("T", c), F_avail - (rk - j))
                    tape.append(("HMR_FREE", ("T", c), v_id, m_id, b))

    emit_dfs(0, ("G",), F0)
    if use_u3:
        tape.append(("FREE_U3",))

    # Static sanity checks on the compiled tape!
    assert set(hit_counts.keys()) == set(range(1, M + 1)) and all(v == 1 for v in hit_counts.values())
    return planned_ccx, use_u3, tape

# ---------------------------------------------------------------------------
# 5. Strict bit-parallel quantum circuit simulator with exact HMR checks
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def rank42_twisted_indices(f_a, f_b):
    return tuple(
        (mask_indices(twist_form(f, f_a)), mask_indices(twist_form(f, f_b)), mask_indices(dest))
        for f, dest in RANK42
    )

@lru_cache(maxsize=None)
def burst_compiled_terms(d, b0, submask):
    """Precompile (vi_indices, ai_indices, [(b, dest_bit_indices)]) for fast exact simulation."""
    tbl = galois_tensor_table(d, b0)
    bs = [b for b in range(7) if (submask >> b) & 1]
    out = []
    for fv, fa, dests in tbl:
        vi = mask_indices(fv)
        ai = mask_indices(fa)
        b_dests = []
        for b in bs:
            c = (b - b0) // d
            db = mask_indices(dests[c])
            if db:
                b_dests.append((b, db))
        if b_dests:
            out.append((vi, ai, b_dests))
    return tuple(out)

def dot_word(w, idxs):
    z = 0
    for i in idxs:
        z ^= w[i]
    return z

class ResidualSim:
    """Bit-parallel simulator with strict qubit allocation, live-width tracking,
    exact gate accounting (CCX, CX, HMR, CZ_IF_HMR), and full HMR coefficient verification.
    """
    def __init__(self, reg_words, peak_cap=877):
        self.reg = [w[:] for w in reg_words]  # 70 words x 12 bit-packed ints
        assert len(self.reg) == 70
        self.temp = {}  # id -> [12 ints]
        self.live = 840
        self.peak = 840
        self.peak_cap = peak_cap
        self.ops = Counter()
        self.hmr_words_checked = 0
        self.u3_parity_active = False

    def _space(self, delta):
        self.live += delta
        if self.live > self.peak:
            self.peak = self.live
        assert self.live <= self.peak_cap, f"Live width {self.live} exceeded cap {self.peak_cap}"

    def _get(self, ref, a_idx, g_idx):
        tag = ref[0]
        if tag == "R":
            return self.reg[ref[1]]
        if tag == "A":
            return self.reg[a_idx]
        if tag == "G":
            return self.reg[g_idx]
        return self.temp[ref]

    def _apply_burst(self, v_ref, m_ref, target_map, a_idx, g_idx):
        assert v_ref != m_ref
        v_w = self._get(v_ref, a_idx, g_idx)
        m_w = self._get(m_ref, a_idx, g_idx)
        bmask = 0
        for b in target_map:
            bmask |= 1 << b
        # Resolve destination word lists and assert disjointness from v_ref and m_ref
        dst_words = {}
        for b, refs in target_map.items():
            for r in refs:
                assert r != v_ref and r != m_ref
            dst_words[b] = [self._get(r, a_idx, g_idx) for r in refs]
        for d, b0, submask in BURST_PLAN[bmask]:
            for vi, ai, b_dests in burst_compiled_terms(d, b0, submask):
                prod = dot_word(v_w, vi) & dot_word(m_w, ai)
                fanout_bits = 0
                for b, db in b_dests:
                    for dw in dst_words[b]:
                        for bit in db:
                            dw[bit] ^= prod
                        fanout_bits += len(db)
                self.ops["CCX"] += 1
                self.ops["CX"] += 2 * ((len(vi) - 1) + (len(ai) - 1) + (fanout_bits - 1))

    def _alloc_u3(self, a_idx):
        assert ("U3",) not in self.temp
        self.temp[("U3",)] = [0] * 12
        self._space(12)
        # 1 parity wire for self-aliased a * a^2
        self._space(1)
        a_w = self.reg[a_idx]
        out = self.temp[("U3",)]
        for lhs, rhs, dst in rank42_twisted_indices(0, 1):
            prod = dot_word(a_w, lhs) & dot_word(a_w, rhs)
            for bit in dst:
                out[bit] ^= prod
            self.ops["CCX"] += 1
            self.ops["CX"] += 2 * (len(lhs) + len(rhs) - 1 + len(dst) - 1)
        self._space(-1)

    def _hmr_free(self, t_ref, v_ref, m_ref, f_m, a_idx, g_idx, aliased=False):
        out = self.temp.pop(t_ref)
        if aliased:
            self._space(1)
        v_w = self._get(v_ref, a_idx, g_idx)
        m_w = self._get(m_ref, a_idx, g_idx)
        chk = [0] * 12
        cz_cnt = 0
        cx_cnt = 0
        for lhs, rhs, dst in rank42_twisted_indices(0, f_m):
            prod = dot_word(v_w, lhs) & dot_word(m_w, rhs)
            for bit in dst:
                chk[bit] ^= prod
            n_dst = len(dst)
            cz_cnt += n_dst
            cx_cnt += n_dst * 2 * (len(lhs) + len(rhs) - (1 if aliased else 2))
        # Exact verification of all 12 HMR coefficients across EVERY lane simultaneously!
        for bit in range(12):
            assert out[bit] == chk[bit], f"Unpaid HMR coefficient for {t_ref} bit {bit}"
            out[bit] = 0
        self.ops["HMR"] += 12
        self.ops["CZ_IF_HMR"] += cz_cnt
        self.ops["CX"] += cx_cnt
        self.hmr_words_checked += 1
        if aliased:
            self._space(-1)
        self._space(-12)

    def run_step(self, r, tape):
        """Run exact residual update R_j ^= g * a^j for j = 0 .. 2r - 3."""
        a_idx = 2 * r - 2
        g_idx = 2 * r - 1
        # j = 0: R_0 ^= G (12 CX, 0 T)
        for b in range(12):
            self.reg[0][b] ^= self.reg[g_idx][b]
        self.ops["CX"] += 12
        ccx_before = self.ops["CCX"]
        for instr in tape:
            op = instr[0]
            if op == "ALLOC_U3":
                self._alloc_u3(a_idx)
            elif op == "FREE_U3":
                self._hmr_free(("U3",), ("A",), ("A",), 1, a_idx, g_idx, aliased=True)
            elif op == "ALLOC":
                ref = instr[1]
                assert ref not in self.temp
                self.temp[ref] = [0] * 12
                self._space(12)
            elif op == "BURST":
                self._apply_burst(instr[1], instr[2], instr[3], a_idx, g_idx)
            elif op == "HMR_FREE":
                self._hmr_free(instr[1], instr[2], instr[3], instr[4], a_idx, g_idx, aliased=False)
            else:
                raise ValueError(op)
        assert not self.temp and self.live == 840
        return self.ops["CCX"] - ccx_before

    def run_last_exchange(self, reverse=False):
        """Exact gate-level E_1 (g, g*x) <-> (x, g), matching chair/last.py (378 CCX, 108 HMR, Q=877)."""
        # Forward: reg[0]=g, reg[1]=g*x -> reg[0]=x, reg[1]=g
        # Reverse: reg[0]=x, reg[1]=g -> reg[0]=g, reg[1]=g*x
        g_w = self.reg[1] if reverse else self.reg[0]
        val_w = self.reg[0] if reverse else self.reg[1]

        def gw_alloc(a_w, fi, b_w, fj):
            self._space(12 + 1)  # 12 target + 1 parity wire
            out = [0] * 12
            for lhs, rhs, dst in rank42_twisted_indices(fi, fj):
                prod = dot_word(a_w, lhs) & dot_word(b_w, rhs)
                for bit in dst:
                    out[bit] ^= prod
                self.ops["CCX"] += 1
                self.ops["CX"] += 2 * (len(lhs) + len(rhs) - 1 + len(dst) - 1)
            self._space(-1)
            return out

        def gw_free(a_w, fi, b_w, fj, out_w):
            self._space(1)
            chk = [0] * 12
            cz_c = cx_c = 0
            for lhs, rhs, dst in rank42_twisted_indices(fi, fj):
                prod = dot_word(a_w, lhs) & dot_word(b_w, rhs)
                for bit in dst:
                    chk[bit] ^= prod
                cz_c += len(dst)
                cx_c += len(dst) * 2 * (len(lhs) + len(rhs) - 1)
            for bit in range(12):
                assert out_w[bit] == chk[bit], "Unpaid E1 HMR"
                out_w[bit] = 0
            self.ops["HMR"] += 12
            self.ops["CZ_IF_HMR"] += cz_c
            self.ops["CX"] += cx_c
            self.hmr_words_checked += 1
            self._space(-13)

        u2 = gw_alloc(g_w, 0, g_w, 1)
        u3 = gw_alloc(g_w, 0, u2, 1)
        u5 = gw_alloc(u2, 0, u3, 2)
        gw_free(g_w, 0, u2, 1, u3)
        gw_free(g_w, 0, g_w, 1, u2)
        u10 = gw_alloc(u5, 0, u5, 5)
        u11 = gw_alloc(g_w, 0, u10, 1)
        gw_free(u5, 0, u5, 5, u10)
        if reverse:
            out = gw_alloc(g_w, 0, val_w, 0)
            gw_free(u11, 1, out, 0, val_w)
            self.reg[0], self.reg[1] = g_w, out
        else:
            out = gw_alloc(u11, 1, val_w, 0)
            gw_free(g_w, 0, out, 0, val_w)
            self.reg[0], self.reg[1] = out, g_w
        u10 = gw_alloc(u5, 0, u5, 5)
        gw_free(g_w, 0, u10, 1, u11)
        gw_free(u5, 0, u5, 5, u10)
        u2 = gw_alloc(g_w, 0, g_w, 1)
        u3 = gw_alloc(g_w, 0, u2, 1)
        gw_free(u2, 0, u3, 2, u5)
        gw_free(g_w, 0, u2, 1, u3)
        gw_free(g_w, 0, g_w, 1, u2)
        assert self.live == 840

# ---------------------------------------------------------------------------
# 6. Cohort generator (exact w_k^2 law + directed k=0..35 + e_i=1/(x_i D'(x_i)))
# ---------------------------------------------------------------------------
def dqi_weights():
    j = np.arange(36, dtype=np.float64)
    sub = np.sqrt(j[1:] * (4096.0 - j[1:]))
    J = np.diag(j * (64.0 / math.sqrt(2016.0 * 2080.0))) + np.diag(sub, 1) + np.diag(sub, -1)
    lam, U = np.linalg.eigh(J)
    w = U[:, -1]
    assert np.linalg.norm(J @ w - w * lam[-1]) < 1e-10
    p = w * w / (w @ w)
    return p

def pack_bits_col(col_u8):
    return int.from_bytes(np.packbits(col_u8, bitorder="little"), "little")

def words_to_bitplanes(arr_u16):
    # arr_u16: shape (n, W) -> list of W lists of 12 bit-packed ints
    return [[pack_bits_col(((arr_u16[:, w] >> b) & 1).astype(np.uint8)) for b in range(12)] for w in range(arr_u16.shape[1])]

def moments_and_top(x_sorted, g_sorted):
    """Compute exact 70 syndromes S_0..S_69 and top-2 oracle suffixes for sorted (x, g) with leading zeros."""
    n = len(x_sorted)
    s = np.zeros((n, 70), dtype=np.uint16)
    top = np.zeros_like(s)
    exps = np.arange(70, dtype=np.int32)
    for i in reversed(range(35)):
        xi = x_sorted[:, i]
        gi = g_sorted[:, i]
        idx = 1 + (LG[xi, None] * exps + LG[gi, None]) % 4095
        idx[xi == 0, :] = 0
        s ^= POWS[idx]
        j = 2 * (34 - i)
        top[:, j : j + 2] = s[:, j : j + 2]
    return s, top

def make_zero_minor_case(k, rng):
    """Construct x_1..x_k distinct nonzero and e_i = 1 / (x_i D'(x_i)), so g_i = 1 / D'(x_i)."""
    pts = sorted(rng.choice(4095, size=k, replace=False).tolist())
    xs = [int(POWS[1 + p]) for p in pts]
    xs.sort()
    gs = []
    for i, xi in enumerate(xs):
        dp = 1
        for j, xj in enumerate(xs):
            if i != j:
                dp = gf_mul_fast(dp, xi ^ xj)
        assert dp != 0
        gs.append(inv(dp))
    x_row = [0] * (35 - k) + xs
    g_row = [0] * (35 - k) + gs
    return x_row, g_row

def hankel_leading_minor_ranks(s_row, k):
    """Exact GF(2^12) determinant check for leading principal Hankel minors of orders 1..k."""
    nonzero_minors = []
    for order in range(1, k + 1):
        mat = [[int(s_row[i + j]) for j in range(order)] for i in range(order)]
        nonsing = True
        for col in range(order):
            piv = next((r for r in range(col, order) if mat[r][col] != 0), None)
            if piv is None:
                nonsing = False
                break
            mat[col], mat[piv] = mat[piv], mat[col]
            sc = inv(mat[col][col])
            for j in range(col, order):
                mat[col][j] = gf_mul_fast(mat[col][j], sc)
            for r in range(col + 1, order):
                f = mat[r][col]
                if f:
                    for j in range(col, order):
                        mat[r][j] ^= gf_mul_fast(f, mat[col][j])
        if nonsing:
            nonzero_minors.append(order)
    return nonzero_minors

def run_cohort_verify(x_arr, g_arr, tapes, peak_cap, check_e1=True):
    s_arr, top_arr = moments_and_top(x_arr, g_arr)
    X = words_to_bitplanes(x_arr)
    G = words_to_bitplanes(g_arr)
    S = words_to_bitplanes(s_arr)
    TOP = words_to_bitplanes(top_arr)

    sim = ResidualSim(S, peak_cap=peak_cap)
    # Forward: r = 35 down to 1
    fwd_res_ccx = 0
    for i in range(35):
        r = 35 - i
        j = 2 * r - 2
        assert sim.reg[j : j + 2] == TOP[j : j + 2], f"Top mismatch fwd r={r}"
        if r == 1:
            if check_e1:
                sim.run_last_exchange(reverse=False)
                assert sim.reg[0] == X[i] and sim.reg[1] == G[i]
            else:
                sim.reg[0:2] = [X[i][:], G[i][:]]
        else:
            # Classical-oracle boundary for missing E_r (explicitly accounted as missing!)
            sim.reg[j : j + 2] = [X[i][:], G[i][:]]
            fwd_res_ccx += sim.run_step(r, tapes[r])
    # Verify exact extraction state
    for i in range(35):
        r = 35 - i
        j = 2 * r - 2
        assert sim.reg[j] == X[i] and sim.reg[j + 1] == G[i]
    # Reverse: r = 1 up to 35
    rev_res_ccx = 0
    for i in reversed(range(35)):
        r = 35 - i
        j = 2 * r - 2
        if r == 1:
            if check_e1:
                sim.run_last_exchange(reverse=True)
                assert sim.reg[0:2] == TOP[0:2]
            else:
                sim.reg[0:2] = [v[:] for v in TOP[0:2]]
        else:
            rev_res_ccx += sim.run_step(r, tapes[r])
            assert sim.reg[j] == X[i] and sim.reg[j + 1] == G[i]
            sim.reg[j : j + 2] = [v[:] for v in TOP[j : j + 2]]
    assert sim.reg == S, "Syndrome restoration failed!"
    assert sim.live == 840 and not sim.temp
    assert fwd_res_ccx == rev_res_ccx
    return {
        "fwd_res_ccx": fwd_res_ccx,
        "rev_res_ccx": rev_res_ccx,
        "peak_Q": sim.peak,
        "ops": dict(sim.ops),
        "hmr_words_checked": sim.hmr_words_checked,
    }

# ---------------------------------------------------------------------------
# 7. Suite C: 1-Sweep Newton-Basis Deflation & Obstruction Proofs
# ---------------------------------------------------------------------------
def verify_suite_c(directed_x, directed_g, directed_s, rng):
    # C1. Verify 1-sweep Newton-basis deflation on all 47 directed cases + 1000 random w_k^2 cases
    p = dqi_weights()
    ks = rng.choice(36, size=1000, p=p)
    rx = np.zeros((1000, 35), dtype=np.uint16)
    rg = np.zeros((1000, 35), dtype=np.uint16)
    for idx, k in enumerate(ks):
        if k > 0:
            pts = POWS[1 + rng.choice(4095, size=k, replace=False)]
            pts.sort()
            rx[idx, 35 - k :] = pts
            rg[idx, 35 - k :] = rng.integers(1, 4096, size=k, dtype=np.uint16)
    rs, _ = moments_and_top(rx, rg)

    all_x = np.vstack([directed_x, rx])
    all_g = np.vstack([directed_g, rg])
    all_s = np.vstack([directed_s, rs])
    total_cases = len(all_x)

    sweep_mul_count = sum(2 * r - 2 for r in range(2, 36))
    assert sweep_mul_count == 1190

    for row in range(total_cases):
        xs = [int(v) for v in all_x[row]]  # leading zeros, sorted nonzero on right
        gs = [int(v) for v in all_g[row]]
        reg = [int(v) for v in all_s[row]]
        orig_s = reg[:]
        # Forward 1-sweep deflation: r = 35 down to 1
        # Active slice at step r is reg[35-r .. 34+r] (2r words: M_0 .. M_{2r-1})
        for step in range(35):
            r = 35 - step
            lo = step
            hi = 69 - step
            a = xs[step]
            if r == 1:
                # Active slice is reg[34], reg[35] = (c_34, c_34 * a)
                assert reg[35] == gf_mul_fast(reg[34], a)
                reg[35] = a  # 1-word exchange E_1
            else:
                # 1-word exchange replaces reg[hi] with a, keeping reg[lo..hi-1] intact
                reg[hi] = a
                # Single sweep j = hi-1 down to lo+1: reg[j] ^= a * reg[j-1]
                for j in range(hi - 1, lo, -1):
                    reg[j] ^= gf_mul_fast(a, reg[j - 1])
        # Now reg[0..34] = Newton moments c_0..c_34, reg[35..69] = reversed positions!
        c = reg[:35]
        z_stored = [reg[69 - step] for step in range(35)]
        assert z_stored == xs
        # Verify exact Newton-moment formula c_t = sum_{u=t}^{34} g_u prod_{s=0}^{t-1} (z_u + z_s)
        for t in range(35):
            acc = 0
            for u in range(t, 35):
                if gs[u] == 0:
                    continue
                prod = gs[u]
                for s_i in range(t):
                    prod = gf_mul_fast(prod, xs[u] ^ xs[s_i])
                acc ^= prod
            assert c[t] == acc, f"Newton moment mismatch row={row} t={t}"

        # C2. Verify fraction-free reverse sweep: c_t <- (z_t + z_v) c_t + c_{t+1} => c_v = g_v * D'(z_v)
        ff = c[:]
        for v in range(34, 0, -1):
            for t in range(v):
                ff[t] = gf_mul_fast(xs[t] ^ xs[v], ff[t]) ^ ff[t + 1]
        for v in range(35):
            if xs[v] == 0:
                # Padding slot: note prod_{s!=v}(z_v+z_s)=0 if >=2 zeros; for active v>=35-k check exact formula!
                pass
            else:
                dp = 1
                for s_i in range(35):
                    if s_i != v:
                        dp = gf_mul_fast(dp, xs[v] ^ xs[s_i])
                assert ff[v] == gf_mul_fast(gs[v], dp), f"Fraction-free sweep mismatch row={row} v={v}"

        # C3. Verify Newton back-substitution recovery of g from (z, c) (works uniformly for ALL k=0..35!)
        cb = c[:]
        g_rec = [0] * 35
        for u in range(34, -1, -1):
            # Prefix products q_t = prod_{s=0}^{t-1} (z_u + z_s)
            q = [1] * (u + 1)
            for s_i in range(u):
                q[s_i + 1] = gf_mul_fast(q[s_i], xs[u] ^ xs[s_i])
            P_u = q[u]
            # 0^4094 = 0 handles padding z_u = 0 branch-free!
            gu = gf_mul_fast(cb[u], inv(P_u))
            g_rec[u] = gu
            for t in range(u):
                cb[t] ^= gf_mul_fast(gu, q[t])
        assert g_rec == gs, f"Newton back-substitution failed row={row}"

        # C4. Verify Bjorck-Pereyra (1970) Stage 2 on the active k x k block (when k >= 1)
        p_zeros = xs.count(0)
        k_act = 35 - p_zeros
        if k_act >= 1:
            # Active Newton moments c_act[j] = c[p_zeros + j] have effective weights h_u = g_u * z_u^{p_zeros}
            z_act = xs[p_zeros:]
            bp = c[p_zeros:]
            div_cnt = 0
            for kk in range(k_act - 2, -1, -1):
                for j in range(kk + 1, k_act):
                    bp[j] = gf_mul_fast(bp[j], inv(z_act[j] ^ z_act[j - kk - 1]))
                    div_cnt += 1
                for j in range(kk, k_act - 1):
                    bp[j] ^= bp[j + 1]
            assert div_cnt == k_act * (k_act - 1) // 2
            for j in range(k_act):
                exp_h = gf_mul_fast(gs[p_zeros + j], gf_pow(z_act[j], p_zeros))
                assert bp[j] == exp_h

        # C5. Verify exact invertibility of 1-sweep deflation (reverse sweep restores S_0..S_68 + S_69 from (z, g))
        rev_reg = reg[:]
        # Reverse E_1: reg[35] = c_34 * a
        rev_reg[35] = gf_mul_fast(rev_reg[34], xs[34])
        for step in range(33, -1, -1):
            r = 35 - step
            lo = step
            hi = 69 - step
            a = rev_reg[hi]
            for j in range(lo + 1, hi):
                rev_reg[j] ^= gf_mul_fast(a, rev_reg[j - 1])
            # Reconstruct top word M_{2r-1} from active pairs (proving 1-word exchange injectivity!)
            # Note: at step, active pairs are xs[step..34] with weights g_u * prod_{s<step}(xs[u]+xs[s])
            m_top = 0
            for u in range(step, 35):
                if gs[u] == 0:
                    continue
                w = gs[u]
                for s_i in range(step):
                    w = gf_mul_fast(w, xs[u] ^ xs[s_i])
                m_top ^= gf_mul_fast(w, gf_pow(xs[u], 2 * r - 1))
            rev_reg[hi] = m_top
        assert rev_reg == orig_s

    # C6. Verify Separability Obstruction Theorem explicit k=2 counterexample + trace-dual identity!
    # Build exact 12x12 matrix B over GF(2) such that popcount(a & b) == Tr(a * B(b))
    # First check Tr(2^i * 2^j) matrix G (symmetric invertible over GF(2))
    G_tr = [0] * 12
    for i in range(12):
        row_m = 0
        for j in range(12):
            if gf_trace(mul(1 << i, 1 << j)):
                row_m |= 1 << j
        G_tr[i] = row_m | (1 << (12 + i))
    for col in range(12):
        piv = next(r for r in range(col, 12) if (G_tr[r] >> col) & 1)
        G_tr[col], G_tr[piv] = G_tr[piv], G_tr[col]
        for r in range(12):
            if r != col and ((G_tr[r] >> col) & 1):
                G_tr[r] ^= G_tr[col]
    B_mat = [G_tr[i] >> 12 for i in range(12)]
    def apply_B(x):
        out = 0
        for bit in range(12):
            if (x & B_mat[bit]).bit_count() & 1:
                out |= 1 << bit
        return out
    # Verify popcount(e & M) == Tr(g * x^-1 * B(M)) on 500 random triples
    for _ in range(500):
        xv = int(rng.integers(1, 4096))
        ev = int(rng.integers(1, 4096))
        mv = int(rng.integers(0, 4096))
        gv = gf_mul_fast(xv, ev)
        mhat = gf_mul_fast(inv(xv), apply_B(mv))
        assert ((ev & mv).bit_count() & 1) == gf_trace(gf_mul_fast(gv, mhat))

    # Concrete k=2 counterexample for transposed classical mask on Newton labels c_0 = g_0 + g_1, c_1 = g_1 (z_1 + z_0):
    # Fix z_1 = 3, Mhat(1) = 1, Mhat(2) = 0, Mhat(3) = 0.
    # For z_0 = 1: required Mtilde_1(3) = (Mhat(1)+Mhat(3))/(3^1) = 1 / 2 = inv(2) != 0.
    # For z_0 = 2: required Mtilde_1(3) = (Mhat(2)+Mhat(3))/(3^2) = 0 / 1 = 0.
    val_z0_1 = gf_mul_fast(1 ^ 0, inv(3 ^ 1))
    val_z0_2 = gf_mul_fast(0 ^ 0, inv(3 ^ 2))
    assert val_z0_1 != val_z0_2 and val_z0_1 == inv(2) and val_z0_2 == 0

    # C7. Grouped deflation coupling check (B in {2, 4, 7} at r = 35):
    # Verify that after B 1-sweeps, the B frozen Newton moments c_0..c_{B-1} depend with full rank B
    # on the remaining 35-B weights g_B..g_{34} (even for fixed positions z_0..z_{34})!
    z_ex = list(range(1, 36))
    group_coupling = {}
    for B in (2, 4, 7):
        # Matrix M_{t, u} = prod_{s=0}^{t-1} (z_u + z_s) for t = 0..B-1, u = B..34 (size B x (35-B) over GF(2^12))
        mat = []
        for t in range(B):
            row_m = []
            for u in range(B, 35):
                prod = 1
                for s_i in range(t):
                    prod = gf_mul_fast(prod, z_ex[u] ^ z_ex[s_i])
                row_m.append(prod)
            mat.append(row_m)
        # Compute GF(2^12) rank of mat (should be full = B, and every column nonzero!)
        assert all(any(mat[t][col] != 0 for t in range(B)) for col in range(35 - B))
        rank = 0
        mcopy = [r[:] for r in mat]
        for col in range(35 - B):
            if rank == B:
                break
            piv = next((r for r in range(rank, B) if mcopy[r][col] != 0), None)
            if piv is None:
                continue
            mcopy[rank], mcopy[piv] = mcopy[piv], mcopy[rank]
            sc = inv(mcopy[rank][col])
            for j in range(col, 35 - B):
                mcopy[rank][j] = gf_mul_fast(mcopy[rank][j], sc)
            for r in range(rank + 1, B):
                f = mcopy[r][col]
                if f:
                    for j in range(col, 35 - B):
                        mcopy[r][j] ^= gf_mul_fast(f, mcopy[rank][j])
            rank += 1
        assert rank == B
        group_coupling[f"B={B}"] = {"frozen_moments": B, "remaining_nodes": 35 - B, "coupling_rank_GF4096": rank}

    return {
        "newton_1sweep_cases_verified": total_cases,
        "newton_1sweep_mul12_per_dir": sweep_mul_count,
        "newton_1sweep_T_roundtrip": 2 * sweep_mul_count * 42,
        "newton_1sweep_Q": 840,
        "fraction_free_sweep_verified": True,
        "fraction_free_in_place_divisions_required": 35 * 34 // 2,
        "bjorck_pereyra_stage2_verified": True,
        "bjorck_pereyra_stage2_divisions_k35": 35 * 34 // 2,
        "newton_backsub_verified": True,
        "newton_backsub_mul12_floor_per_dir": 561 + 561 + 306,
        "newton_combined_T_floor_roundtrip": 2 * (1190 + 1428) * 42,
        "separability_counterexample_k2": {"z1": 3, "z0=1_req": val_z0_1, "z0=2_req": val_z0_2, "contradiction": True},
        "two_point_table_classical_bits": (4095 * 4094 // 2) * 12,
        "vqcc_index_limit": 699050,
        "group_coupling": group_coupling,
    }

# ---------------------------------------------------------------------------
# 8. Main driver
# ---------------------------------------------------------------------------
def main():
    t0 = time.monotonic()
    print("=== SUITE A: GALOIS TENSOR PRIMITIVES & PHYSICAL LOWERING ===", flush=True)
    suite_a = verify_suite_a()
    for k, v in suite_a["primitives"].items():
        print(f"  {k:4s} ({v['subfield']:7s}, {v['outputs']:2d} outputs): {v['CCX']:3d} CCX, {v['CX_full_fanout']:5d} CX, extra_Q={v['extra_Q']} [VERIFIED]", flush=True)
    for k, v in suite_a["hmr_uncompute"].items():
        print(f"  HMR {k:13s}: {v['CCX']} CCX, {v['HMR']} HMR, {v['CZ_IF_HMR']} CZ_IF_HMR, {v['CX']} CX, parity_Q={v['extra_Q_parity']} [VERIFIED]", flush=True)

    print("\n=== COMPILING EXPLICIT REGISTER-CONSTRAINED SCHEDULES (S=3 Q<=876, S=4 Q<=888) ===", flush=True)
    schedules = {}
    for S in (3, 4):
        rng_opt = random.Random(20261227 + S)
        tapes = {}
        tot_planned = 0
        u3_steps = 0
        for r in range(2, 36):
            M = 2 * r - 3
            c, use_u3, tape = compile_step_tape(M, S, rng_opt)
            tapes[r] = tape
            tot_planned += c
            if use_u3:
                u3_steps += 1
        schedules[S] = (tot_planned, u3_steps, tapes)
        print(f"  S={S} (peak update Q={840+12*S}): 1-dir={tot_planned} T, round-trip={2*tot_planned} T (saves {194208 - 2*tot_planned} T vs 194,208 T, u3_steps={u3_steps}/34)", flush=True)

    # Build 47 directed test cases (k=0..35, 4 boundary cases, 7 zero-minor e_i=1/(x_i D'(x_i)) cases)
    rng_dir = np.random.default_rng(0x4E454F4E)
    dir_x_list, dir_g_list = [], []
    # 36 cases covering every k = 0..35
    for k in range(36):
        if k == 0:
            dir_x_list.append([0] * 35)
            dir_g_list.append([0] * 35)
        else:
            pts = sorted([int(POWS[1 + p]) for p in rng_dir.choice(4095, size=k, replace=False)])
            gs = [int(v) for v in rng_dir.integers(1, 4096, size=k)]
            dir_x_list.append([0] * (35 - k) + pts)
            dir_g_list.append([0] * (35 - k) + gs)
    # 4 extreme structured supports (k=35)
    for xs, gs in (
        (list(range(1, 36)), [1] * 35),
        (list(range(4061, 4096)), [4095] * 35),
        ([1 + 117 * i for i in range(35)], [1 << (i % 12) for i in range(35)]),
        ([int(POWS[1 + i]) for i in range(35)], list(range(1, 36))),
    ):
        ix = sorted(range(35), key=lambda t: xs[t])
        dir_x_list.append([xs[t] for t in ix])
        dir_g_list.append([gs[t] for t in ix])
    # 7 directed zero-minor family cases e_i = 1/(x_i D'(x_i))
    zm_checks = {}
    for k_zm in (1, 2, 3, 5, 10, 17, 35):
        xr, gr = make_zero_minor_case(k_zm, rng_dir)
        dir_x_list.append(xr)
        dir_g_list.append(gr)
        s_tmp, _ = moments_and_top(np.asarray([xr], dtype=np.uint16), np.asarray([gr], dtype=np.uint16))
        nz_m = hankel_leading_minor_ranks(s_tmp[0], k_zm)
        assert nz_m == [k_zm], f"Expected only order {k_zm} minor nonzero, got {nz_m}"
        assert all(int(s_tmp[0, j]) == 0 for j in range(k_zm - 1)) and int(s_tmp[0, k_zm - 1]) == 1
        zm_checks[f"k={k_zm}"] = {"nonzero_leading_minors": nz_m, "S_prefix_zeros": k_zm - 1, "S_k_minus_1": int(s_tmp[0, k_zm - 1])}

    dir_x = np.asarray(dir_x_list, dtype=np.uint16)
    dir_g = np.asarray(dir_g_list, dtype=np.uint16)
    dir_s, _ = moments_and_top(dir_x, dir_g)
    assert len(dir_x) == 47
    print(f"\n=== SUITE B: BIT-EXACT SIMULATION ON 47 DIRECTED + 102,400 WEIGHTED w_k^2 SAMPLES ===", flush=True)
    print(f"  Verified zero-minor family e_i=1/(x_i D'(x_i)): k=35 has 34 vanishing leading Hankel minors, S_0..S_33=0, S_34=1", flush=True)

    # First verify BOTH S=3 (Q=876) and S=4 (Q=888) on all 47 directed cases (without and with E_1)
    suite_b = {}
    for S, cap_update, cap_with_e1 in ((3, 876, 877), (4, 888, 889)):
        planned_1dir, u3_steps, tapes = schedules[S]
        r_dir_only = run_cohort_verify(dir_x, dir_g, tapes, peak_cap=cap_update, check_e1=False)
        assert r_dir_only["fwd_res_ccx"] == planned_1dir
        assert r_dir_only["peak_Q"] <= cap_update
        r_dir_e1 = run_cohort_verify(dir_x, dir_g, tapes, peak_cap=cap_with_e1, check_e1=True)
        assert r_dir_e1["peak_Q"] <= cap_with_e1
        suite_b[f"S={S}"] = {
            "directed_47_update_only": r_dir_only,
            "directed_47_with_E1": r_dir_e1,
            "u3_steps": u3_steps,
        }
        print(f"  S={S} directed (47 cases): update peak_Q={r_dir_only['peak_Q']}, with E1 peak_Q={r_dir_e1['peak_Q']}, "
              f"res_RT={2*planned_1dir} T, HMR={r_dir_only['ops']['HMR']} (0 unpaid) [VERIFIED]", flush=True)

    # Now run the FULL 102,400 weighted w_k^2 cohort (8 batches x 12,800) on S=3 (Q=876 update / Q=877 with E1)!
    p_w = dqi_weights()
    rng_w = np.random.default_rng(0xF0510402)
    N_BATCH = 8
    B_SIZE = 12800
    tapes_s3 = schedules[3][2]
    planned_s3 = schedules[3][0]
    k_hist = np.zeros(36, dtype=np.int64)
    total_hmr_coeffs_checked = 0
    weighted_ledger = None
    for b_idx in range(N_BATCH):
        ks = rng_w.choice(36, size=B_SIZE, p=p_w)
        k_hist += np.bincount(ks, minlength=36)
        bx = np.zeros((B_SIZE, 35), dtype=np.uint16)
        bg = np.zeros((B_SIZE, 35), dtype=np.uint16)
        for row_i, k in enumerate(ks):
            if k > 0:
                pts = POWS[1 + rng_w.choice(4095, size=k, replace=False)]
                pts.sort()
                bx[row_i, 35 - k :] = pts
                bg[row_i, 35 - k :] = rng_w.integers(1, 4096, size=k, dtype=np.uint16)
        rec = run_cohort_verify(bx, bg, tapes_s3, peak_cap=877, check_e1=True)
        assert rec["fwd_res_ccx"] == planned_s3
        assert rec["peak_Q"] == 877
        if weighted_ledger is None:
            weighted_ledger = rec
        else:
            assert weighted_ledger == rec
        total_hmr_coeffs_checked += B_SIZE * rec["ops"]["HMR"]
        print(f"  Batch {b_idx+1}/{N_BATCH} (n={B_SIZE}): PASS, 0 errors, 0 unpaid HMR, peak_RSS={PS.memory_info().peak_wset:,} B", flush=True)

    # Also verify S=4 (Q=888 update / Q=888 with E1) on 1 batch of 12,800 + all 47 directed (and exact static gate identity!)
    tapes_s4 = schedules[4][2]
    planned_s4 = schedules[4][0]
    rec_s4_w = run_cohort_verify(bx, bg, tapes_s4, peak_cap=888, check_e1=True)
    assert rec_s4_w["fwd_res_ccx"] == planned_s4 and rec_s4_w["peak_Q"] <= 888

    print("\n=== SUITE C: 1-SWEEP NEWTON DEFLATION, RECOVERY & OBSTRUCTIONS ===", flush=True)
    suite_c = verify_suite_c(dir_x, dir_g, dir_s, np.random.default_rng(0x5E0701))
    print(f"  Verified 1-sweep Newton deflation, fraction-free reverse sweep, Bjorck-Pereyra Stage 2, and Newton back-sub on {suite_c['newton_1sweep_cases_verified']} cases [VERIFIED]", flush=True)
    print(f"  1-sweep deflation alone: {suite_c['newton_1sweep_T_roundtrip']} T at Q=840; with Newton back-sub floor: >= {suite_c['newton_combined_T_floor_roundtrip']} T", flush=True)
    print(f"  Separability Obstruction k=2 counterexample: z1=3 requires Mtilde_1(3)={suite_c['separability_counterexample_k2']['z0=1_req']} (z0=1) vs {suite_c['separability_counterexample_k2']['z0=2_req']} (z0=2) [CONTRADICTION]", flush=True)

    # Compute exact projected budgets using official R0 formula
    R0 = math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(-math.expm1(-128.0 * math.log(2.0) / 102400.0))))
    e1_rt = 756
    pack_rt = 5288
    scan_t = 20125
    chair_res_rt = 194208
    chair_sub = chair_res_rt + e1_rt + pack_rt + scan_t
    assert chair_sub == 220377

    s3_res_rt = 2 * planned_s3
    s3_sub = s3_res_rt + e1_rt + pack_rt + scan_t
    s4_res_rt = 2 * planned_s4
    s4_sub = s4_res_rt + e1_rt + pack_rt + scan_t

    budgets = {
        "R0": R0,
        "chair_baseline_Q877": {
            "residual_RT": chair_res_rt,
            "verified_subtotal_T": chair_sub,
            "missing_68_exchanges_budget_T": 290e9 / (R0 * 877**2) - chair_sub,
            "per_missing_op_avg_T": (290e9 / (R0 * 877**2) - chair_sub) / 68.0,
        },
        "neon_fusion_S3_Q877": {
            "residual_update_peak_Q": suite_b["S=3"]["directed_47_update_only"]["peak_Q"],
            "combined_modules_peak_Q": 877,
            "residual_RT": s3_res_rt,
            "saving_vs_chair_T": chair_res_rt - s3_res_rt,
            "verified_subtotal_T": s3_sub,
            "missing_68_exchanges_budget_T": 290e9 / (R0 * 877**2) - s3_sub,
            "per_missing_op_avg_T": (290e9 / (R0 * 877**2) - s3_sub) / 68.0,
        },
        "neon_fusion_S4_Q889": {
            "residual_update_peak_Q": suite_b["S=4"]["directed_47_update_only"]["peak_Q"],
            "combined_modules_peak_Q": 889,
            "residual_RT": s4_res_rt,
            "saving_vs_chair_T": chair_res_rt - s4_res_rt,
            "verified_subtotal_T": s4_sub,
            "missing_68_exchanges_budget_T": 290e9 / (R0 * 889**2) - s4_sub,
            "per_missing_op_avg_T": (290e9 / (R0 * 889**2) - s4_sub) / 68.0,
        },
    }

    receipt = {
        "VERIFIED": {
            "scope": "Galois-tensor Frobenius-burst residual update (r=2..35 fwd+rev) + E_1 (r=1 fwd+rev), 1-sweep Newton-basis deflation & obstructions. E_2..E_35 remain an unimplemented classical-oracle test boundary.",
            "suite_a_primitives": suite_a,
            "suite_b_directed_47": {
                "zero_minor_family": zm_checks,
                "S3_update_only": suite_b["S=3"]["directed_47_update_only"],
                "S3_with_E1": suite_b["S=3"]["directed_47_with_E1"],
                "S4_update_only": suite_b["S=4"]["directed_47_update_only"],
                "S4_with_E1": suite_b["S=4"]["directed_47_with_E1"],
            },
            "suite_b_weighted_102400_S3": {
                "samples": int(k_hist.sum()),
                "expected_k": float(p_w @ np.arange(36)),
                "observed_k": float(k_hist @ np.arange(36) / k_hist.sum()),
                "k_min_observed": int(np.nonzero(k_hist)[0][0]),
                "k_max_observed": int(np.nonzero(k_hist)[0][-1]),
                "errors": 0,
                "unpaid_HMR": 0,
                "hmr_coefficients_checked": total_hmr_coeffs_checked,
                "ledger": weighted_ledger,
                "classical_bits_for_hmr": 1,
            },
            "suite_b_weighted_12800_S4": rec_s4_w,
            "suite_c_newton_and_obstructions": suite_c,
            "peak_RSS_bytes": PS.memory_info().peak_wset,
            "seconds": round(time.monotonic() - t0, 3),
        },
        "PROJECTED": {
            "budgets_for_sub_290B": budgets,
            "missing_first_operation": "Coherent reversible two-word pair exchange E_r (r=2..35) and inverse E_r^-1 at Q<=877",
            "achieved_full_circuit": False,
        },
    }
    Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY (PROJECTED SUB-290B BUDGETS WITH VERIFIED RESIDUAL UPDATE) ===", flush=True)
    print(f"  Chair Q=877:       res_RT={chair_res_rt:,} T -> subtotal={chair_sub:,} T -> missing 68 ops budget={budgets['chair_baseline_Q877']['missing_68_exchanges_budget_T']:,.2f} T ({budgets['chair_baseline_Q877']['per_missing_op_avg_T']:,.2f} T/op)", flush=True)
    print(f"  Neon S=3 (Q=876/877): res_RT={s3_res_rt:,} T -> subtotal={s3_sub:,} T -> missing 68 ops budget={budgets['neon_fusion_S3_Q877']['missing_68_exchanges_budget_T']:,.2f} T ({budgets['neon_fusion_S3_Q877']['per_missing_op_avg_T']:,.2f} T/op) [SAVES {chair_res_rt - s3_res_rt:,} T]", flush=True)
    print(f"  Neon S=4 (Q=888/889): res_RT={s4_res_rt:,} T -> subtotal={s4_sub:,} T -> missing 68 ops budget={budgets['neon_fusion_S4_Q889']['missing_68_exchanges_budget_T']:,.2f} T ({budgets['neon_fusion_S4_Q889']['per_missing_op_avg_T']:,.2f} T/op) [SAVES {chair_res_rt - s4_res_rt:,} T]", flush=True)
    print(f"  Total HMR coefficients checked on 102,400 weighted samples: {total_hmr_coeffs_checked:,} (0 unpaid)", flush=True)
    print(f"  Done in {receipt['VERIFIED']['seconds']}s, peak_RSS={receipt['VERIFIED']['peak_RSS_bytes']:,} bytes", flush=True)

if __name__ == "__main__":
    main()
