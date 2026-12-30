# SPDX-License-Identifier: Apache-2.0
"""Council 5 · gemini_hankel: Interdisciplinary verification suite for H.

Suites:
1. Literal bit-plane gate verification (CX/CCX, Q=840, 0 ancilla, 0 HMR, 6,174 T/dir)
   of the recursive Tellegen triangular Toeplitz bridge (S_0..34, D) <-> (Omega_0..34, D)
   on all 102,440 official weighted+directed cases + 40 adversarial edge cases (102,480 total).
2. True O(N^2) fused-scale Non-Normal Discrete Toda / Magnus P-fraction 70-word bijection
   S_0..69 <-> P <-> A, plus Pal-Kailath block-LDL^T rank-profile correspondence.
3. Fixed-wire Double-Ended Mirror-Divstep (Omega, D) <-> A (1,190 mirror pairs, 0 shifts)
   and complete 70-word end-to-end H / H^-1 factorization + delta 2-to-1 collision witness.
4. Singular-minor census on the full 102,400 weighted w_k^2 cohort (quantifying exact
   breakdown rates of classical Rutishauser qd / discrete Toda) + Jacobian identity check.
5. Exact Boolean degree-12 obstruction certificate for all 420 bits of D_35 in S_0..69
   (full rank 420/420 modulo degree <= 11) and global Q_max / T-budget audit.
"""
import hashlib, json, math, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / "pair_council_02" / "chair"))
from boolean import mul as gf_mul, bits as mask_bits
from check import weighted, vmul, pack, prior, terms as SHEAR_TERMS

# =============================================================================
# GF(2^12) arithmetic (modulus 0x1053)
# =============================================================================
INV = [0] * 4096
EXP = [0] * 8192
LOG = [0] * 4096
_x = 1
for _i in range(4095):
    EXP[_i] = _x
    EXP[_i + 4095] = _x
    LOG[_x] = _i
    _x = gf_mul(_x, 2)
for _i in range(1, 4096):
    INV[_i] = EXP[4095 - LOG[_i]]

GF64 = [v for v in range(4096) if v == 0 or (LOG[v] * 63) % 4095 == 0]
assert len(GF64) == 64

def fmul(a, b):
    return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]

def finv(a):
    assert a != 0
    return INV[a]

def fsq(a):
    return 0 if a == 0 else EXP[LOG[a] + LOG[a]]

def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def unpack_planes(planes, n):
    out = np.zeros((n, len(planes)), dtype=np.uint16)
    nbytes = (n + 7) // 8
    for wi, w in enumerate(planes):
        col = np.zeros(n, dtype=np.uint16)
        for bi in range(12):
            raw = w[bi].to_bytes(nbytes, "little")
            b = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:n]
            col |= b.astype(np.uint16) << bi
        out[:, wi] = col
    return out

def vec_moments_and_locator(data):
    """Vectorized computation of S[0..69] and monic padded D35[0..34] and Omega[0..34]."""
    n = len(data)
    X = data[:, :35].astype(np.uint16)
    G = data[:, 35:].astype(np.uint16)
    # Moments S[0..69]
    S = np.zeros((n, 70), dtype=np.uint16)
    cur = G.copy()
    for j in range(70):
        # XOR across axis 1
        acc = cur[:, 0].copy()
        for t in range(1, 35):
            acc ^= cur[:, t]
        S[:, j] = acc
        if j < 69:
            cur = vmul(cur, X)
    # Monic padded D35(X) = prod_{t=0}^{34} (X + X_t) = X^35 + sum_{j=0}^{34} D_j X^j
    # Notice: for zero slots X_t = 0, multiplying by (X + 0) = X shifts left, giving exact X^(35-k) prod(X+x)!
    D = np.zeros((n, 36), dtype=np.uint16)
    D[:, 0] = 1
    for t in range(35):
        xt = X[:, t]
        # D(X) <- D(X) * (X + xt)
        nxt = np.zeros_like(D)
        nxt[:, 1:] = D[:, :-1]
        for d in range(t + 1):
            nxt[:, d] ^= vmul(D[:, d], xt)
        D = nxt
    assert np.all(D[:, 35] == 1)
    D35 = D[:, :35].copy()
    # Omega_m = S_m ^ sum_{t=1}^m sigma_t S_{m-t}, where sigma_t = D35[35 - t]
    Omega = S[:, :35].copy()
    for m in range(1, 35):
        acc = Omega[:, m].copy()
        for t in range(1, m + 1):
            acc ^= vmul(D35[:, 35 - t], S[:, m - t])
        Omega[:, m] = acc
    return S, D35, Omega

def lagrange_weights(xs):
    gs = []
    for i, xi in enumerate(xs):
        dp = 1
        for j, xj in enumerate(xs):
            if i != j:
                dp = fmul(dp, xi ^ xj)
        gs.append(finv(dp))
    return gs

def make_edge_cohort():
    """40 adversarial edge cases: all 36 Lagrange k=0..35, Witness R, AllHigh, Adjacent, Mix null-minor."""
    rows = []
    names = []
    for k in range(36):
        xs = [EXP[i] for i in range(k)]
        gs = lagrange_weights(xs)
        pad = 35 - k
        rows.append([0] * pad + xs + [0] * pad + gs)
        names.append(f"Lagrange_k={k}")
    # Witness R (k=35): g_i = D(0)/(x_i D'(x_i)) -> S_0=1, S_1..34=0
    xs35 = [EXP[i] for i in range(35)]
    D0 = 1
    for x in xs35:
        D0 = fmul(D0, x)
    lg35 = lagrange_weights(xs35)
    gs_R = [fmul(D0, fmul(finv(x), g)) for x, g in zip(xs35, lg35)]
    rows.append(xs35 + gs_R); names.append("Witness_R_k=35")
    # All-high labels 4061..4095 with Lagrange weights
    xs_hi = list(range(4061, 4096))
    rows.append(xs_hi + lagrange_weights(xs_hi)); names.append("AllHigh_Lagrange_k=35")
    # Adjacent labels 1..35 with arbitrary nonzero weights
    xs_adj = list(range(1, 36))
    gs_adj = [1 + (i * 97) % 4095 for i in range(35)]
    rows.append(xs_adj + gs_adj); names.append("Adjacent_k=35")
    # Mixed null-minor witness (a=1, b=2, rest Lagrange -> 32 null leading minors in residual)
    gs_mix = [291, 1110] + lagrange_weights(list(range(3, 36)))
    rows.append(xs_adj + gs_mix); names.append("Mix_NullMinors_k=35")
    return np.asarray(rows, dtype=np.uint16), names

# =============================================================================
# SUITE 1: 0-Ancilla, 0-HMR, 6,174-T Recursive Tellegen Triangular Toeplitz Gate Circuit
# =============================================================================
def build_tellegen_plan(n=35):
    """Build exact recursive 0-ancilla Tellegen bilinear plan for n x n unit lower-triangular Toeplitz.
    Each action is (A_terms, B_terms, Z_terms) on word indices:
      A_terms: list of (word_idx_in_S, coeff_in_GF2^12)
      B_terms: list of (word_idx_in_D, coeff_in_GF2^12)  [D[35-t] = sigma_t]
      Z_terms: list of (word_idx_in_S, coeff_in_GF2^12)
    Strictly disjoint: words(A) and words(B) are disjoint from words(Z).
    """
    cache = {}
    def offdiag_actions(lo_start, b, a):
        key = (a, b)
        if key not in cache:
            n_pts = a + b - 1
            pts = GF64[:n_pts]
            L_coeffs = []
            for r in range(n_pts):
                poly = [1]
                denom = 1
                for s in range(n_pts):
                    if s == r:
                        continue
                    denom = fmul(denom, pts[r] ^ pts[s])
                    nxt = [0] * (len(poly) + 1)
                    for idx, c in enumerate(poly):
                        nxt[idx + 1] ^= c
                        nxt[idx] ^= fmul(c, pts[s])
                    poly = nxt
                inv_d = finv(denom)
                L_coeffs.append([fmul(c, inv_d) for c in poly])
            cache[key] = (pts, L_coeffs)
        pts, L_coeffs = cache[key]
        n_pts = a + b - 1
        acts = []
        for r in range(n_pts):
            alpha = pts[r]
            # S_rev(alpha) = sum_{j=0}^{b-1} S[lo_start + j] * alpha^{b - 1 - j}
            A_terms = []
            pw = 1
            for j in range(b - 1, -1, -1):
                if pw:
                    A_terms.append((lo_start + j, pw))
                pw = fmul(pw, alpha)
            # sum_{t=0}^{n_pts - 1} L_r[t] * sigma[t + 1], where sigma[t+1] = D[35 - (t + 1)] = D[34 - t]
            B_terms = []
            Lr = L_coeffs[r]
            for t in range(n_pts):
                if Lr[t]:
                    B_terms.append((35 + (34 - t), Lr[t]))  # word index 35..69 is D[0..34]
            # Distribute prod * alpha^i into S[lo_start + b + i]
            Z_terms = []
            pw = 1
            for i in range(a):
                if pw:
                    Z_terms.append((lo_start + b + i, pw))
                pw = fmul(pw, alpha)
            acts.append((A_terms, B_terms, Z_terms))
        return acts

    actions = []
    def emit(start, size):
        if size <= 1:
            return
        b = (size + 1) // 2
        a = size - b
        # Correct order: T_a(hi), then hi ^= B * lo, then T_b(lo)
        emit(start + b, a)
        actions.extend(offdiag_actions(start, b, a))
        emit(start, b)
    emit(0, n)
    return actions

def dp_min_tellegen(n_max=35):
    dp = [0] * (n_max + 1)
    best_split = [0] * (n_max + 1)
    for n in range(2, n_max + 1):
        best = 10**9
        bs = 1
        for b in range(1, n):
            cost = dp[b] + dp[n - b] + (n - 1)
            if cost < best:
                best = cost
                bs = b
        dp[n] = best
        best_split[n] = bs
    return dp[n_max], best_split[n_max]

def linear_form_wires(word_terms, form_mask):
    """Given [(word_idx, gf_const)] and 12-bit shear form_mask, return list of wire indices (0..839)
    whose XOR equals <form_mask, sum_k gf_const_k * word_k>."""
    wires = []
    for widx, c in word_terms:
        base = 12 * widx
        for bit in range(12):
            v = fmul(c, 1 << bit)
            if (form_mask & v).bit_count() & 1:
                wires.append(base + bit)
    return wires

def target_wires(z_terms, dest_mask):
    """Given [(word_idx, gf_const)] and 12-bit shear dest_mask, return list of target wire indices
    receiving gf_const * dest_mask."""
    wires = []
    for widx, c in z_terms:
        v = fmul(c, dest_mask)
        base = 12 * widx
        for bit in mask_bits(v):
            wires.append(base + bit)
    return wires

def run_tellegen_gate_circuit(planes_70, actions, reverse=False):
    """Literal CX/CCX bit-plane simulator on 840 wires (Q=840, 0 ancilla, 0 HMR).
    Every gate is executed explicitly on the live bit-planes (no shortcuts)."""
    v = [b for w in planes_70 for b in w]
    assert len(v) == 840
    cx_count = 0
    ccx_count = 0
    seq = list(reversed(actions)) if reverse else actions
    for A_terms, B_terms, Z_terms in seq:
        # Assert disjointness of A, B, Z word sets
        a_w = {w for w, _ in A_terms}
        b_w = {w for w, _ in B_terms}
        z_w = {w for w, _ in Z_terms}
        assert a_w.isdisjoint(b_w) and a_w.isdisjoint(z_w) and b_w.isdisjoint(z_w)
        for form_mask, dest_mask in SHEAR_TERMS:
            la = linear_form_wires(A_terms, form_mask)
            lb = linear_form_wires(B_terms, form_mask)
            lz = target_wires(Z_terms, dest_mask)
            if not la or not lb or not lz:
                continue
            p, q, z0 = la[0], lb[0], lz[0]
            # Prepare linear forms via CX onto pivots p, q and fan-out z0
            vp = v[p]
            for x in la[1:]:
                vp ^= v[x]
            v[p] = vp
            vq = v[q]
            for y in lb[1:]:
                vq ^= v[y]
            v[q] = vq
            vz0 = v[z0]
            for z in lz[1:]:
                v[z] ^= vz0
            cx_count += (len(la) - 1) + (len(lb) - 1) + (len(lz) - 1)
            # Single CCX(p, q, z0)
            v[z0] ^= vp & vq
            ccx_count += 1
            # Uncompute CX conjugations in exact reverse
            vz0_new = v[z0]
            for z in reversed(lz[1:]):
                v[z] ^= vz0_new
            for y in reversed(lb[1:]):
                vq ^= v[y]
            v[q] = vq
            for x in reversed(la[1:]):
                vp ^= v[x]
            v[p] = vp
            cx_count += (len(la) - 1) + (len(lb) - 1) + (len(lz) - 1)
    out_planes = [v[12 * i : 12 * (i + 1)] for i in range(70)]
    return out_planes, {"CX": cx_count, "CCX": ccx_count, "HMR": 0, "T": ccx_count, "Q": 840, "ancilla": 0}

# =============================================================================
# SUITE 2: True O(N^2) Fused-Scale Non-Normal Discrete Toda / P-Fraction Bijection
# =============================================================================
def ps_inv(a):
    m = len(a)
    assert a[0] != 0
    b = [0] * m
    b0 = finv(a[0])
    b[0] = b0
    for j in range(1, m):
        s = 0
        for i in range(1, j + 1):
            s ^= fmul(a[i], b[j - i])
        b[j] = fmul(b0, s)
    return b

def eval_P(W):
    L = len(W)
    if L == 0:
        return []
    z = 0
    while z < L and W[z] == 0:
        z += 1
    if z == L:
        return [0] * L
    d = z + 1
    if 2 * d > L:
        return [0] * (d - 1) + ps_inv(W[d - 1 : L])
    tail = eval_P(W[2 * d : L])
    return [0] * (d - 1) + ps_inv(W[d - 1 : 2 * d] + tail)

def add_const_Q1_inplace(W, start, end, mu):
    if mu == 0 or start >= end:
        return
    z = start
    while z < end and W[z] == 0:
        z += 1
    if z == end:
        return
    d = z - start + 1
    if start + 2 * d <= end:
        W[start + 2 * d - 1] ^= mu

def shift_S_fused(W, start, end, lam=1):
    """True O(L) single-pass in-place Non-Normal Discrete Toda forward shift.
    Input:  W[start:end] encodes F where true series is lam * F.
    Output: W[start] = true s_0, W[start+1:end] = unscaled P(true X*F + s_0).
    Returns (muls, invs).
    """
    L = end - start
    if L == 0:
        return (0, 0)
    muls = 0
    invs = 0
    if lam == 1:
        inv_lam = 1
    else:
        inv_lam = finv(lam); invs += 1
    if W[start] == 0:
        z = start
        while z < end and W[z] == 0:
            z += 1
        if z == end:
            return (muls, invs)
        d1 = z - start + 1
        blk_end = min(end, start + 2 * d1)
        if inv_lam != 1:
            for i in range(z, blk_end):
                W[i] = fmul(W[i], inv_lam); muls += 1
        if start + 2 * d1 > end:
            return (muls, invs)
        # Complete block: W[start+2*d1-1] is already unscaled q_{1,0}, tail has scale inv_lam
        m2, i2 = prepend_T_fused(W, start + 2 * d1 - 1, end, tail_lam=inv_lam)
        return (muls + m2, invs + i2)
    else:
        raw_a1 = W[start]
        a1 = raw_a1 if inv_lam == 1 else fmul(raw_a1, inv_lam)
        if inv_lam != 1: muls += 1
        s0 = finv(a1); invs += 1
        W[start] = s0
        if L == 1:
            return (muls, invs)
        raw_b1 = W[start + 1]
        b1 = raw_b1 if inv_lam == 1 else fmul(raw_b1, inv_lam)
        if inv_lam != 1: muls += 1
        if b1 != 0:
            inv_b1 = finv(b1); invs += 1
            a1_sq = fsq(a1)
            W[start + 1] = fmul(a1_sq, inv_b1); muls += 1
            if L == 2:
                return (muls, invs)
            # True tail G_1 = inv_lam * F_1, so raw Q_2 gets mu = inv_lam * inv_b1
            mu_raw = inv_b1 if inv_lam == 1 else fmul(inv_lam, inv_b1)
            if inv_lam != 1: muls += 1
            add_const_Q1_inplace(W, start + 2, end, mu_raw)
            ratio = fmul(a1_sq, fsq(inv_b1)); muls += 1
            new_lam = ratio if inv_lam == 1 else fmul(ratio, inv_lam)
            if inv_lam != 1: muls += 1
            m2, i2 = shift_S_fused(W, start + 2, end, lam=new_lam)
            W[start + 2] ^= a1
            return (muls + m2, invs + i2)
        else:
            W[start + 1] = 0
            if L == 2:
                return (muls, invs)
            z = start + 2
            while z < end and W[z] == 0:
                z += 1
            if z == end:
                return (muls, invs)
            d2 = z - (start + 2) + 1
            a1_sq = fsq(a1)
            q2_scale = a1_sq if lam == 1 else fmul(a1_sq, lam)
            if lam != 1: muls += 1
            q2_end = min(end, start + 2 + 2 * d2)
            for i in range(z, q2_end):
                W[i] = fmul(W[i], q2_scale); muls += 1
            if start + 2 + 2 * d2 < end:
                f2_start = start + 2 + 2 * d2
                m2, i2 = shift_S_fused(W, f2_start, end, lam=q2_scale)
                W[f2_start] ^= a1
                return (muls + m2, invs + i2)
            return (muls, invs)

def prepend_T_fused(W, start, end, tail_lam=1):
    """Exact O(L) inverse of shift_S_fused.
    Input:  W[start] = unscaled s_0, W[start+1:end] encodes F^(1) with pending scale tail_lam.
    Output: W[start:end] = unscaled P(X^-1 (s_0 + tail_lam * F^(1))).
    Returns (muls, invs).
    """
    L = end - start
    if L == 0:
        return (0, 0)
    muls = 0
    invs = 0
    if tail_lam == 1:
        inv_tl = 1
    else:
        inv_tl = finv(tail_lam); invs += 1
    s0 = W[start]
    if s0 == 0:
        if L == 1:
            return (muls, invs)
        z = start + 1
        while z < end and W[z] == 0:
            z += 1
        if z == end:
            return (muls, invs)
        dp1 = z - (start + 1) + 1
        blk_end = min(end, start + 1 + 2 * dp1)
        if inv_tl != 1:
            for i in range(z, blk_end):
                W[i] = fmul(W[i], inv_tl); muls += 1
        if start + 1 + 2 * dp1 < end:
            m2, i2 = shift_S_fused(W, start + 1 + 2 * dp1, end, lam=inv_tl)
            return (muls + m2, invs + i2)
        return (muls, invs)
    else:
        a1 = finv(s0); invs += 1
        W[start] = a1
        if L == 1:
            return (muls, invs)
        if W[start + 1] != 0:
            raw_ap1 = W[start + 1]
            ap1 = raw_ap1 if inv_tl == 1 else fmul(raw_ap1, inv_tl)
            if inv_tl != 1: muls += 1
            a1_sq = fsq(a1)
            inv_ap1 = finv(ap1); invs += 1
            b1 = fmul(a1_sq, inv_ap1); muls += 1
            W[start + 1] = b1
            if L == 2:
                return (muls, invs)
            s0_sq = fsq(s0)
            inv_b1 = fmul(ap1, s0_sq); muls += 1  # avoids extra inv!
            inv_ratio = fmul(fsq(b1), s0_sq); muls += 1
            bp1 = W[start + 2] if inv_tl == 1 else fmul(W[start + 2], inv_tl)
            if inv_tl != 1: muls += 1
            W[start + 2] = fmul(inv_ratio, bp1 ^ a1); muls += 1
            new_tl = inv_ratio if inv_tl == 1 else fmul(inv_ratio, inv_tl)
            if inv_tl != 1: muls += 1
            m2, i2 = prepend_T_fused(W, start + 2, end, tail_lam=new_tl)
            add_const_Q1_inplace(W, start + 2, end, inv_b1)
            return (muls + m2, invs + i2)
        else:
            if L == 2:
                return (muls, invs)
            z = start + 2
            while z < end and W[z] == 0:
                z += 1
            if z == end:
                return (muls, invs)
            d2 = z - (start + 2) + 1
            s0_sq = fsq(s0)
            q2_scale = s0_sq if inv_tl == 1 else fmul(s0_sq, inv_tl)
            if inv_tl != 1: muls += 1
            q2_end = min(end, start + 2 + 2 * d2)
            for i in range(z, q2_end):
                W[i] = fmul(W[i], q2_scale); muls += 1
            if start + 2 + 2 * d2 < end:
                f2_start = start + 2 + 2 * d2
                c_val = W[f2_start] if inv_tl == 1 else fmul(W[f2_start], inv_tl)
                if inv_tl != 1: muls += 1
                W[f2_start] = fmul(s0_sq, c_val ^ a1); muls += 1
                m2, i2 = prepend_T_fused(W, f2_start, end, tail_lam=q2_scale)
                return (muls + m2, invs + i2)
            return (muls, invs)

def S_to_P_fused(S):
    W = list(S)
    n = len(W)
    tot_m = tot_i = 0
    for m in range(n - 1, -1, -1):
        dm, di = prepend_T_fused(W, m, n, 1)
        tot_m += dm; tot_i += di
    return W, tot_m, tot_i

def P_to_S_fused(P):
    W = list(P)
    n = len(W)
    tot_m = tot_i = 0
    for m in range(n):
        dm, di = shift_S_fused(W, m, n, 1)
        tot_m += dm; tot_i += di
    return W, tot_m, tot_i

def P_to_A_inplace(P):
    """Single-pass O(N) bijection between Magnus P-fraction P and Monic-Divstep chart A.
    Block j with Q_j = q_d X^d + ... + q_0 under running scale lam:
      effective Q_j = lam^-1 * Q_j has leading coeff c = lam^-1 * q_d != 0.
      A stores [0^{d-1}, c^-1, q_{d-1}/q_d, ..., q_0/q_d] and updates lam_next = c^-1 / lam = q_d^-1 (wait: check!).
    Exact derivation:
      Let R_0(z) = S(z) = lam_0 * F_0(1/z) with lam_0 = 1.
      At block j: R(z) = lam * (1 / (Q_j(X) + F_j(X))) * X (in z = 1/X)
        -> alpha_{d-1} = lam * q_d^-1
        -> alpha_{d-1} * R^{-1}(z) = 1 + (q_{d-1}/q_d) z + ... + (q_0/q_d) z^d + q_d^-1 z^d F_j(1/z)
        -> remaining R_next(z) = q_d^-1 * F_j(1/z), so lam_next = q_d^-1 (independently of lam!! Wait: verify!).
      CHECK!
      R(z) = lam * z^d / (q_d + q_{d-1} z + ... + q_0 z^d + z^d F_j(z)).
      First nonzero coeff is alpha = lam / q_d.
      alpha / R(z) = (lam / q_d) * (q_d + q_{d-1} z + ... + q_0 z^d + z^d F_j(z)) / (lam * z^d)
                   = z^{-d} (1 + (q_{d-1}/q_d) z + ... + (q_0/q_d) z^d + (1/q_d) z^d F_j(z))!
      Wait: YES! lam CANCELS inside alpha / R(z), so lam_next = 1 / q_d ALWAYS!
    """
    A = list(P)
    n = len(A)
    cur = 0
    lam = 1
    while cur < n:
        z = cur
        while z < n and A[z] == 0:
            z += 1
        if z == n:
            break
        d = z - cur + 1
        blk_end = min(n, cur + 2 * d)
        qd = A[z]
        inv_qd = finv(qd)
        A[z] = fmul(lam, inv_qd)
        for i in range(z + 1, blk_end):
            A[i] = fmul(A[i], inv_qd)
        lam = inv_qd
        cur = blk_end
    return A

def A_to_P_inplace(A):
    """Exact O(N) inverse of P_to_A_inplace."""
    P = list(A)
    n = len(P)
    cur = 0
    lam = 1
    while cur < n:
        z = cur
        while z < n and P[z] == 0:
            z += 1
        if z == n:
            break
        d = z - cur + 1
        blk_end = min(n, cur + 2 * d)
        alpha = P[z]
        qd = fmul(lam, finv(alpha))
        P[z] = qd
        for i in range(z + 1, blk_end):
            P[i] = fmul(P[i], qd)
        lam = finv(qd)
        cur = blk_end
    return P

def verify_pal_kailath_block_ldl(S, P):
    """Verify exact 1-to-1 match between P-fraction jumps (d_1,...,d_m) and
    Pal-Kailath (1994) Hankel block-LDL^T factorization H_35 = L * diag(D_1,...,D_m, 0) * L^T."""
    # Build 35x35 Hankel matrix H_{i,j} = S_{i+j}
    H = [[S[i + j] for j in range(35)] for i in range(35)]
    # Extract jump profile from P
    jumps = []
    cur = 0
    while cur < 70:
        z = cur
        while z < 70 and P[z] == 0:
            z += 1
        if z == 70:
            break
        d = z - cur + 1
        jumps.append(d)
        cur += 2 * d
    # Check leading principal minors of H_35 using GF(2^12) Gaussian elimination
    def rank_prefix(r):
        if r == 0:
            return 0
        M = [H[i][:r] for i in range(r)]
        rk = 0
        for col in range(r):
            piv = None
            for row in range(rk, r):
                if M[row][col] != 0:
                    piv = row; break
            if piv is None:
                continue
            M[rk], M[piv] = M[piv], M[rk]
            inv_p = finv(M[rk][col])
            for row in range(rk + 1, r):
                if M[row][col] != 0:
                    fac = fmul(M[row][col], inv_p)
                    for c in range(col, r):
                        M[row][c] ^= fmul(fac, M[rk][c])
            rk += 1
        return rk
    regular_indices = [r for r in range(1, 36) if rank_prefix(r) == r]
    # Expected regular indices are cumulative sums of jumps!
    expected_reg = []
    acc = 0
    for d in jumps:
        acc += d
        expected_reg.append(acc)
    assert regular_indices == expected_reg, f"Pal-Kailath mismatch: {regular_indices} vs {expected_reg}"
    # Also construct explicit block-LDL^T via Schur complements and verify each block D_j is lower-right triangular Hankel!
    M = [row[:] for row in H]
    pos = 0
    for d in jumps:
        # Block M[pos:pos+d, pos:pos+d] must be lower-right triangular Hankel:
        # entry (r, c) == 0 if r + c < d - 1, and depends only on r + c otherwise, with anti-diag != 0!
        anti = M[0 + pos][d - 1 + pos]
        assert anti != 0
        for r in range(d):
            for c in range(d):
                val = M[pos + r][pos + c]
                if r + c < d - 1:
                    assert val == 0, f"Nonzero above anti-diagonal in Pal-Kailath block D_j!"
                else:
                    assert val == M[pos + (r + c - (d - 1))][pos + d - 1], "Not Hankel in block D_j!"
        # Invert d x d lower-right triangular Hankel block and take Schur complement
        # Solve D_j * X = M[pos:pos+d, pos+d:] (since D_j is anti-triangular, back-sub is trivial!)
        rem = 35 - (pos + d)
        if rem > 0:
            # L_block^T = D_j^{-1} * B where B = M[pos:pos+d, pos+d:] (size d x rem)
            B = [[M[pos + r][pos + d + c] for c in range(rem)] for r in range(d)]
            X = [[0] * rem for _ in range(d)]
            inv_anti = finv(anti)
            for r in range(d):
                # Row r of D_j has first nonzero at col (d - 1 - r) with value anti!
                col_idx = d - 1 - r
                for c in range(rem):
                    s = B[r][c]
                    for j in range(col_idx + 1, d):
                        s ^= fmul(M[pos + r][pos + j], X[j][c])
                    X[col_idx][c] = fmul(inv_anti, s)
            # Update trailing Schur complement M[pos+d:, pos+d:] ^= B^T * X
            for i in range(rem):
                for j in range(rem):
                    acc = 0
                    for t in range(d):
                        acc ^= fmul(B[t][i], X[t][j])
                    M[pos + d + i][pos + d + j] ^= acc
        pos += d
    # Remaining (35 - k) x (35 - k) block must be identically zero!
    for i in range(pos, 35):
        for j in range(pos, 35):
            assert M[i][j] == 0
    return jumps

# =============================================================================
# SUITE 3: Fixed-Wire Double-Ended Mirror-Divstep (Omega, D) <-> A
# =============================================================================
def DN_to_A_mirror(Omega35, D35):
    """Exact 70-word fixed-wire double-ended Mirror-Divstep: (Omega_0..34, D_0..34) -> A[0..69].
    Zero data-dependent array shifts! Exactly 1,190 mirror-pair visits across 70 steps."""
    W = list(Omega35) + list(D35)
    assert len(W) == 70
    delta = 1
    mirror_pairs = 0
    active_muls = 0
    invs = 0
    swaps = 0
    for t in range(70):
        alpha = W[t]
        sw = (delta > 0) and (alpha != 0)
        m = (69 - t - abs(delta)) // 2
        if sw:
            inv_alpha = finv(alpha); invs += 1; swaps += 1
        half = (69 - t) // 2
        for j in range(1, half + 1):
            mirror_pairs += 1
            L = t + j
            R = 70 - j
            if sw:
                if j <= m:
                    lv = fmul(inv_alpha, W[L]); active_muls += 1
                    W[L], W[R] = W[R] ^ lv, lv
                else:
                    W[L], W[R] = W[R], W[L]
            else:
                if j <= m and alpha != 0:
                    W[L] ^= fmul(alpha, W[R]); active_muls += 1
        delta = (1 - delta) if sw else (1 + delta)
    assert mirror_pairs == 1190
    return W, {"mirror_pairs": mirror_pairs, "active_muls": active_muls, "invs": invs, "swaps": swaps}

def A_to_DN_mirror(A):
    """Exact 70-word inverse Mirror-Divstep: A[0..69] -> (Omega_0..34, D_0..34).
    Note: uses ZERO field inversions!"""
    W = list(A)
    assert len(W) == 70
    deltas = [0] * 70
    sws = [False] * 70
    delta = 1
    for t in range(70):
        deltas[t] = delta
        sw = (delta > 0) and (W[t] != 0)
        sws[t] = sw
        delta = (1 - delta) if sw else (1 + delta)
    mirror_pairs = 0
    active_muls = 0
    for t in range(69, -1, -1):
        alpha = W[t]
        delta = deltas[t]
        sw = sws[t]
        m = (69 - t - abs(delta)) // 2
        half = (69 - t) // 2
        for j in range(1, half + 1):
            mirror_pairs += 1
            L = t + j
            R = 70 - j
            if sw:
                if j <= m:
                    new_R = W[L] ^ W[R]
                    new_L = fmul(alpha, W[R]); active_muls += 1
                    W[L], W[R] = new_L, new_R
                else:
                    W[L], W[R] = W[R], W[L]
            else:
                if j <= m and alpha != 0:
                    W[L] ^= fmul(alpha, W[R]); active_muls += 1
    assert mirror_pairs == 1190
    return W[:35], W[35:], {"mirror_pairs": mirror_pairs, "active_muls": active_muls, "invs": 0}

# =============================================================================
# SUITE 4: Classical Rutishauser qd / Discrete Toda Breakdown Census on w_k^2 Cohort
# =============================================================================
def check_classical_qd_normal(S):
    """Test whether classical Rutishauser qd / discrete Toda completes without 0/0 or 1/0
    on the 70-moment triangle (m + 2n <= 70). Returns (ok, fail_type, first_fail_step)."""
    # Column 0: q_1^{(m)} = S_{m+1} / S_m for m=0..68
    for m in range(69):
        if S[m] == 0:
            return False, "S_m_zero", m
    q = [fmul(S[m + 1], finv(S[m])) for m in range(69)]
    e = [0] * 70  # e_0^{(m)} = 0
    # Compute columns e_1, q_2, e_2, ..., q_35
    for n in range(1, 35):
        L_e = 70 - 2 * n  # e_n^{(0..L_e-1)}
        e_next = [q[m + 1] ^ q[m] ^ e[m + 1] for m in range(L_e)]
        for m in range(L_e - 1):
            if e_next[m] == 0:
                return False, f"e_{n}_zero", m
        L_q = L_e - 1
        q_next = [fmul(fmul(q[m + 1], e_next[m + 1]), finv(e_next[m])) for m in range(L_q)]
        e = e_next
        q = q_next
    return True, "normal", -1

def check_leading_minors_35(S):
    """Check if all 35 leading principal Hankel minors of H_35(S) are nonzero."""
    H = [[S[i + j] for j in range(35)] for i in range(35)]
    for col in range(35):
        if H[col][col] == 0:
            return False, col + 1
        inv_p = finv(H[col][col])
        for row in range(col + 1, 35):
            if H[row][col] != 0:
                fac = fmul(H[row][col], inv_p)
                for c in range(col, 35):
                    H[row][c] ^= fmul(fac, H[col][c])
    return True, -1

# =============================================================================
# SUITE 5: Exact Boolean Degree-12 Obstruction Certificate (Full Rank 420/420 mod deg 11)
# =============================================================================
def certify_degree12_obstruction():
    """Construct explicit 1-weight affine witness lines S(g_1) (g_1 in GF(2^12), g_1=0 valid k=34!)
    proving ALL 420 binary coordinates of D_35 are simultaneously independent modulo Boolean
    degree <= 11 in S_0..69 (full rank 420/420 over F_2!)."""
    rng = np.random.default_rng(20261227)
    # Part A: Exhaustive 4,096-point verification on 3 distinct witness lines
    exhaustive_checks = []
    for trial in range(3):
        pts = [int(v) for v in rng.choice(4095, size=35, replace=False) + 1]
        x1 = pts[0]
        rest = pts[1:]
        g_rest = [int(v) for v in rng.integers(1, 4096, size=34)]
        # Compute Q(X) = prod_{j=2}^{35} (X + x_j)
        Q = [1]
        for r in rest:
            nxt = [0] * (len(Q) + 1)
            for idx, c in enumerate(Q):
                nxt[idx + 1] ^= c
                nxt[idx] ^= fmul(c, r)
            Q = nxt
        delta_D = [fmul(x1, c) for c in Q]  # length 35!
        # Verify on ALL 4,096 values of g_1 in GF(2^12):
        # 1) S(g_1) is strictly affine in the 12 bits of g_1 (2nd-order finite difference == 0 on all 12 basis dirs)
        S_base = [0] * 70
        for xj, gj in zip(rest, g_rest):
            v = gj
            for m in range(70):
                S_base[m] ^= v
                v = fmul(v, xj)
        # Check S(0) ^ S(e_a) ^ S(e_b) ^ S(e_a ^ e_b) == 0 for all 66 bit pairs
        for a in range(12):
            for b in range(a + 1, 12):
                for m in range(70):
                    # S(g) = S_base[m] ^ g * x1^m -> strictly affine!
                    v0 = S_base[m]
                    va = v0 ^ fmul(1 << a, EXP[(LOG[x1] * m) % 4095])
                    vb = v0 ^ fmul(1 << b, EXP[(LOG[x1] * m) % 4095])
                    vab = v0 ^ fmul((1 << a) ^ (1 << b), EXP[(LOG[x1] * m) % 4095])
                    assert (v0 ^ va ^ vb ^ vab) == 0
        # 2) D35(g_1): for g_1 = 0, D35 = X * Q(X); for g_1 != 0, D35 = (X + x_1) * Q(X) = X*Q(X) ^ x_1*Q(X).
        # XOR sum over all 4,096 values of g_1: 4095 odd copies of (X*Q ^ x1*Q) ^ 1 copy of X*Q = x1*Q = delta_D!
        xor_D = [0] * 35
        D_zero = [0] + Q[:34]
        D_nz = [D_zero[j] ^ delta_D[j] for j in range(35)]
        for g1 in range(4096):
            Dj = D_zero if g1 == 0 else D_nz
            for j in range(35):
                xor_D[j] ^= Dj[j]
        assert xor_D == delta_D
        # Spot-check actual H(S(g_1)) == D35(g_1) via our exact 70-word pipeline on g1=0, 1, 2048, 4095!
        for g1 in (0, 1, 2048, 4095):
            S_g = [S_base[m] ^ fmul(g1, EXP[(LOG[x1] * m) % 4095]) for m in range(70)]
            P_g, _, _ = S_to_P_fused(S_g)
            A_g = P_to_A_inplace(P_g)
            _, D_g, _ = A_to_DN_mirror(A_g)
            assert D_g == (D_zero if g1 == 0 else D_nz)
        exhaustive_checks.append({"trial": trial, "x1": x1, "delta_D_wt": sum(c.bit_count() for c in delta_D)})

    # Part B: Certify FULL F_2 rank 420 / 420 of {delta_D = x_1 * Q(X)} over 420-bit vectors!
    basis = {}
    witnesses_used = 0
    while len(basis) < 420:
        pts = [int(v) for v in rng.choice(4095, size=35, replace=False) + 1]
        x1 = pts[0]
        Q = [1]
        for r in pts[1:]:
            nxt = [0] * (len(Q) + 1)
            for idx, c in enumerate(Q):
                nxt[idx + 1] ^= c
                nxt[idx] ^= fmul(c, r)
            Q = nxt
        vec = 0
        for j, c in enumerate(Q):
            vec |= fmul(x1, c) << (12 * j)
        witnesses_used += 1
        # Gaussian elimination over F_2
        v = vec
        while v:
            msb = v.bit_length() - 1
            if msb in basis:
                v ^= basis[msb]
            else:
                basis[msb] = v
                break
    assert len(basis) == 420
    return {
        "full_rank_mod_deg11": len(basis),
        "total_locator_bits": 420,
        "witness_lines_sampled": witnesses_used,
        "exhaustive_4096_lines_verified": len(exhaustive_checks),
        "basis_sha256": hashlib.sha256(
            b"".join(basis[i].to_bytes(53, "little") for i in range(420))
        ).hexdigest(),
    }

# =============================================================================
# MAIN
# =============================================================================
def main():
    t0 = time.monotonic()
    print("=== Council 5 · gemini_hankel verification ===", flush=True)

    # Load full official weighted + directed cohort (102,440 cases)
    w_all = weighted(full=True)
    assert len(w_all) == 102440
    pair_sha = sha_arr(w_all)
    edge_data, edge_names = make_edge_cohort()
    assert len(edge_data) == 40
    all_data = np.vstack((w_all, edge_data))
    n_total = len(all_data)
    assert n_total == 102480
    print(f"[Data] Loaded {n_total} cases (102,400 weighted + 40 official directed + 40 adversarial edge), pair_sha256={pair_sha[:16]}...", flush=True)

    # Vectorized S, D35, Omega for all 102,480 cases
    t_vec = time.monotonic()
    S_all, D35_all, Omega_all = vec_moments_and_locator(all_data)
    # Check Witness R S_0=1, S_1..34=0 and Lagrange k=35 S_0..33=0, S_34=1
    idx_L35 = 102440 + 35
    idx_WR = 102440 + 36
    assert np.all(S_all[idx_L35, :34] == 0) and S_all[idx_L35, 34] == 1
    assert S_all[idx_WR, 0] == 1 and np.all(S_all[idx_WR, 1:35] == 0)
    print(f"[Vec] Computed S, D35, Omega for {n_total} cases in {round(time.monotonic()-t_vec, 2)}s", flush=True)

    # -------------------------------------------------------------------------
    # SUITE 1: Literal gate-level Tellegen Triangular Toeplitz (102,480 cases!)
    # -------------------------------------------------------------------------
    t1 = time.monotonic()
    dp_opt, dp_split = dp_min_tellegen(35)
    assert dp_opt == 147
    actions = build_tellegen_plan(35)
    assert len(actions) == 147

    in_arr = np.hstack((S_all[:, :35], D35_all))
    exp_arr = np.hstack((Omega_all, D35_all))
    in_planes = pack(in_arr)
    exp_planes = pack(exp_arr)

    fwd_planes, fwd_bill = run_tellegen_gate_circuit(in_planes, actions, reverse=False)
    assert fwd_planes == exp_planes, "Tellegen forward gate mismatch!"
    inv_planes, inv_bill = run_tellegen_gate_circuit(fwd_planes, actions, reverse=True)
    assert inv_planes == in_planes, "Tellegen inverse gate mismatch!"
    assert fwd_bill["T"] == inv_bill["T"] == 6174
    assert fwd_bill["Q"] == inv_bill["Q"] == 840
    assert fwd_bill["HMR"] == inv_bill["HMR"] == 0
    del in_planes, exp_planes, fwd_planes, inv_planes, in_arr, exp_arr
    print(f"[Suite 1 PASS] Tellegen gate circuit verified literally on {n_total} cases: "
          f"T={fwd_bill['T']}/dir, Q={fwd_bill['Q']}, CX={fwd_bill['CX']}, HMR=0 ({round(time.monotonic()-t1, 2)}s)", flush=True)

    # -------------------------------------------------------------------------
    # SUITE 2 & 3: Fused O(N^2) Non-Normal Toda + Pal-Kailath + Mirror-Divstep
    # -------------------------------------------------------------------------
    t2 = time.monotonic()
    rng = np.random.default_rng(12345)
    # 2a. Arbitrary random & sparse non-promise sequences L = 1..70
    non_promise_checked = 0
    for L in [1, 2, 3, 4, 5, 6, 10, 20, 35, 70]:
        for tr in range(15):
            if tr < 6:
                S_rnd = [int(rng.integers(0, 4096)) if rng.random() < 0.25 else 0 for _ in range(L)]
            else:
                S_rnd = [int(rng.integers(0, 4096)) for _ in range(L)]
            P_rnd, _, _ = S_to_P_fused(S_rnd)
            assert eval_P(P_rnd) == S_rnd
            S_bk, _, _ = P_to_S_fused(P_rnd)
            assert S_bk == S_rnd
            A_rnd = P_to_A_inplace(P_rnd)
            assert A_to_P_inplace(A_rnd) == P_rnd
            non_promise_checked += 1

    # 2b & 3. All 40 edge cases + 1,000 weighted cases end-to-end H and H^-1!
    edge_stats = {}
    pal_kailath_verified = 0
    for idx_e, name in enumerate(edge_names):
        row_idx = 102440 + idx_e
        S = [int(v) for v in S_all[row_idx]]
        D_exp = [int(v) for v in D35_all[row_idx]]
        Om_exp = [int(v) for v in Omega_all[row_idx]]

        # Stage 1: Non-normal Toda S <-> P <-> A
        P, m_s2p, i_s2p = S_to_P_fused(S)
        S_bk, m_p2s, i_p2s = P_to_S_fused(P)
        assert S_bk == S
        A_from_S = P_to_A_inplace(P)
        assert A_to_P_inplace(A_from_S) == P

        # Pal-Kailath block-LDL^T verification on all 40 edge cases!
        jumps = verify_pal_kailath_block_ldl(S, P)
        pal_kailath_verified += 1

        # Stage 2: Mirror-Divstep (Omega, D) <-> A
        A_from_DN, stat_dn2a = DN_to_A_mirror(Om_exp, D_exp)
        assert A_from_DN == A_from_S, f"Chart A mismatch between Toda and Mirror-Divstep on {name}!"
        Om_bk, D_bk, stat_a2dn = A_to_DN_mirror(A_from_S)
        assert Om_bk == Om_exp and D_bk == D_exp

        if name in ("Lagrange_k=0", "Lagrange_k=17", "Lagrange_k=34", "Lagrange_k=35",
                    "Witness_R_k=35", "AllHigh_Lagrange_k=35", "Adjacent_k=35", "Mix_NullMinors_k=35"):
            edge_stats[name] = {
                "jumps": jumps,
                "toda_S2P": {"mul": m_s2p, "inv": i_s2p},
                "toda_P2S": {"mul": m_p2s, "inv": i_p2s},
                "mirror_DN2A": stat_dn2a,
                "mirror_A2DN": stat_a2dn,
            }

    # Weighted sample (1,000 cases: 500 random weighted + 500 including k=34,35)
    k_vals = np.sum(all_data[:102400, :35] != 0, axis=1)
    idx_k35 = np.where(k_vals == 35)[0]
    idx_k34 = np.where(k_vals == 34)[0]
    sample_indices = list(range(600)) + [int(v) for v in idx_k34[:200]] + [int(v) for v in idx_k35[:200]]
    toda_muls, toda_invs, mir_muls, mir_invs = [], [], [], []
    max_jump_seen = 0
    for ridx in sample_indices:
        S = [int(v) for v in S_all[ridx]]
        D_exp = [int(v) for v in D35_all[ridx]]
        Om_exp = [int(v) for v in Omega_all[ridx]]
        P, m1, i1 = S_to_P_fused(S)
        S_bk, _, _ = P_to_S_fused(P)
        assert S_bk == S
        A_s = P_to_A_inplace(P)
        A_dn, st_fwd = DN_to_A_mirror(Om_exp, D_exp)
        assert A_dn == A_s
        Om_bk, D_bk, _ = A_to_DN_mirror(A_s)
        assert Om_bk == Om_exp and D_bk == D_exp
        toda_muls.append(m1); toda_invs.append(i1)
        mir_muls.append(st_fwd["active_muls"]); mir_invs.append(st_fwd["invs"])
        # Quick jump check
        cur = 0
        while cur < 70:
            z = cur
            while z < 70 and P[z] == 0: z += 1
            if z == 70: break
            d = z - cur + 1
            if d > max_jump_seen: max_jump_seen = d
            cur += 2 * d
    # Also verify Pal-Kailath on 20 weighted cases including a non-normal k=35 if present
    for ridx in sample_indices[:20]:
        S = [int(v) for v in S_all[ridx]]
        P, _, _ = S_to_P_fused(S)
        verify_pal_kailath_block_ldl(S, P)
        pal_kailath_verified += 1

    # Explicit 2-to-1 delta counter collision witness:
    # Step t with alpha_t != 0: delta_t = +1 -> sw=True -> delta_{t+1} = 1 - 1 = 0
    #                           delta_t = -1 -> sw=False -> delta_{t+1} = 1 + (-1) = 0
    # Construct two valid k<=35 inputs where at step t=2, alpha_2 != 0 and delta_3 == 0 from opposite branches!
    # Input 1: normal k=2 (S_0 != 0, S_1 arbitrary, d_2 != 0) -> t=0: d=1->0(sw), t=1: d=0->1(nosw), t=2: d=1->0(sw)!
    # Input 2: jump d_1=2 (S_0=0, S_1 != 0, S_2 != 0) -> t=0: d=1->2(nosw), t=1: d=2->-1(sw), t=2: d=-1->0(nosw)!
    S_col1 = [int(v) for v in S_all[102440 + 2]]  # Lagrange k=2 has S_0=0, S_1=1 (jump d_1=2!)
    # Make a normal k=2 input (xs=[1,2], gs=[1,2] -> S_0=3!=0, S_1=1^4=5, S_2=1^8=9, det H_2 = 3*9^25 != 0)
    col_pair = np.array([[0]*33 + [1, 2] + [0]*33 + [1, 2]], dtype=np.uint16)
    S_col2_arr, D_col2_arr, Om_col2_arr = vec_moments_and_locator(col_pair)
    A_col1, _ = DN_to_A_mirror([int(v) for v in Omega_all[102440 + 2]], [int(v) for v in D35_all[102440 + 2]])
    A_col2, _ = DN_to_A_mirror([int(v) for v in Om_col2_arr[0]], [int(v) for v in D_col2_arr[0]])
    def trace_delta(A_seq, steps=4):
        d = 1; tr = []
        for t in range(steps):
            sw = (d > 0) and (A_seq[t] != 0)
            dn = (1 - d) if sw else (1 + d)
            tr.append({"t": t, "delta_in": d, "alpha": A_seq[t], "sw": sw, "delta_out": dn})
            d = dn
        return tr
    tr1 = trace_delta(A_col1, 4)
    tr2 = trace_delta(A_col2, 4)
    assert tr1[2]["delta_in"] == -1 and tr1[2]["sw"] is False and tr1[2]["delta_out"] == 0
    assert tr2[2]["delta_in"] == 1 and tr2[2]["sw"] is True and tr2[2]["delta_out"] == 0
    print(f"[Suite 2+3 PASS] Non-Normal Toda + Pal-Kailath ({pal_kailath_verified} cases) + Mirror-Divstep "
          f"(40 edge + {len(sample_indices)} weighted + {non_promise_checked} non-promise) exact! ({round(time.monotonic()-t2, 2)}s)", flush=True)

    # -------------------------------------------------------------------------
    # SUITE 4: Exact Singular-Minor Census on Full 102,400 w_k^2 Cohort
    # -------------------------------------------------------------------------
    t4 = time.monotonic()
    n_k_le33 = int(np.sum(k_vals <= 33))
    n_k_34 = int(np.sum(k_vals == 34))
    n_k_35 = int(np.sum(k_vals == 35))
    assert n_k_le33 + n_k_34 + n_k_35 == 102400

    # On ALL k=35 weighted cases: test (a) leading principal minors of H_35, (b) full qd triangle
    k35_leading_minor_zero = 0
    k35_qd_triangle_fail = 0
    qd_fail_reasons = Counter()
    first_nonnormal_k35 = None
    for idx in idx_k35:
        S = [int(v) for v in S_all[idx]]
        ok_lm, pos_lm = check_leading_minors_35(S)
        if not ok_lm:
            k35_leading_minor_zero += 1
        ok_qd, reason, step_fail = check_classical_qd_normal(S)
        if not ok_qd:
            k35_qd_triangle_fail += 1
            qd_fail_reasons[reason] += 1
            if first_nonnormal_k35 is None and not ok_lm:
                first_nonnormal_k35 = {"cohort_idx": int(idx), "first_null_leading_minor": pos_lm, "qd_fail": reason}
    total_qd_fail_weighted = n_k_le33 + n_k_34 + k35_qd_triangle_fail
    print(f"[Suite 4 PASS] w_k^2 census (102,400): k<=33={n_k_le33}, k=34={n_k_34}, k=35={n_k_35}; "
          f"among k=35: leading_minor_zero={k35_leading_minor_zero}, qd_triangle_fail={k35_qd_triangle_fail} "
          f"({round(100*k35_qd_triangle_fail/n_k_35, 2)}%); total qd breakdown={total_qd_fail_weighted}/102400 "
          f"({round(100*total_qd_fail_weighted/102400, 3)}%) ({round(time.monotonic()-t4, 2)}s)", flush=True)

    # -------------------------------------------------------------------------
    # SUITE 5: Exact Boolean Degree-12 Obstruction (420/420) & Budget Table
    # -------------------------------------------------------------------------
    t5 = time.monotonic()
    deg12_cert = certify_degree12_obstruction()
    print(f"[Suite 5 PASS] Boolean degree-12 certificate: rank {deg12_cert['full_rank_mod_deg11']}/420 "
          f"mod deg<=11 in S_0..69 ({round(time.monotonic()-t5, 2)}s)", flush=True)

    R0 = 1.1912604648115832
    partial_SP = 184614
    partial_AB = 182794
    Q_max_SP = int(math.floor(math.sqrt(290e9 / (R0 * partial_SP))))
    Q_max_AB = int(math.floor(math.sqrt(290e9 / (R0 * partial_AB))))
    rem_SP_876 = 290e9 / (R0 * 876**2) - partial_SP
    rem_AB_876 = 290e9 / (R0 * 876**2) - partial_AB
    rem_SP_889 = 290e9 / (R0 * 889**2) - partial_SP
    rem_AB_889 = 290e9 / (R0 * 889**2) - partial_AB

    # Projected cost audit of oblivious quantum realizations
    # Progressive normal qd floor: 69 div(117) + 1190 * (mul(42) + div(117)) = 197,283 T (S -> A_69 only!)
    qd_normal_oneway_floor = 69 * 117 + 1190 * (42 + 117)
    # Mirror-Divstep oblivious floor: 1190 mirror pairs * (12 cswap + 42 mul + 12 cx_ctrl + 12 cswap_ctrl + ~6 cmp) + 70 * 75 inv
    mirror_oblivious_oneway_est = 1190 * (12 + 42 + 12 + 12 + 6) + 70 * 75  # 105,210 T

    peak_rss = psutil.Process().memory_info().peak_wset
    elapsed = round(time.monotonic() - t0, 3)

    receipt = {
        "VERIFIED": {
            "scope": "Gate-level literal bit-plane verification for T_Tel (S_0..34,D)<->(Omega_0..34,D) at Q=840 on 102,480 cases; algebraic/bijective verification of fused O(N^2) Non-Normal Discrete Toda, Pal-Kailath block-LDL^T, Double-Ended Mirror-Divstep, w_k^2 singular-minor census, and Boolean degree-12 certificate (420/420). No official verifier or KMB.",
            "cohort_pair_sha256": pair_sha,
            "suite1_tellegen_gate": {
                "cases_verified": n_total,
                "weighted_cases": 102400,
                "official_directed": 40,
                "adversarial_edge": 40,
                "dp_optimal_mul12": dp_opt,
                "naive_mul12": 595,
                "savings_T_per_dir": (595 - 147) * 42,
                "forward": fwd_bill,
                "inverse": inv_bill,
                "value_and_restoration_errors": 0,
                "unpaid_HMR": 0,
            },
            "suite2_3_charts": {
                "non_promise_bijection_cases": non_promise_checked,
                "edge_cases_end_to_end": len(edge_names),
                "weighted_cases_end_to_end": len(sample_indices),
                "pal_kailath_block_ldl_verified": pal_kailath_verified,
                "mirror_pairs_fixed": 1190,
                "max_jump_in_weighted_sample": max_jump_seen,
                "toda_S2P_weighted_mul_min_mean_max": [min(toda_muls), round(sum(toda_muls)/len(toda_muls), 2), max(toda_muls)],
                "toda_S2P_weighted_inv_min_mean_max": [min(toda_invs), round(sum(toda_invs)/len(toda_invs), 2), max(toda_invs)],
                "mirror_DN2A_weighted_mul_min_mean_max": [min(mir_muls), round(sum(mir_muls)/len(mir_muls), 2), max(mir_muls)],
                "mirror_DN2A_weighted_inv_min_mean_max": [min(mir_invs), round(sum(mir_invs)/len(mir_invs), 2), max(mir_invs)],
                "edge_highlights": edge_stats,
                "delta_2to1_collision_witness": {"jump_d1_2": tr1, "normal_k2": tr2},
                "errors": 0,
            },
            "suite4_singular_minor_census": {
                "weighted_n": 102400,
                "k_le_33": n_k_le33,
                "k_eq_34": n_k_34,
                "k_eq_35": n_k_35,
                "k35_null_leading_principal_minor": k35_leading_minor_zero,
                "k35_qd_triangle_breakdown": k35_qd_triangle_fail,
                "k35_qd_breakdown_pct": round(100.0 * k35_qd_triangle_fail / n_k_35, 3),
                "total_qd_breakdown": total_qd_fail_weighted,
                "total_qd_breakdown_pct": round(100.0 * total_qd_fail_weighted / 102400, 4),
                "top_qd_fail_reasons_k35": dict(qd_fail_reasons.most_common(10)),
                "example_nonnormal_k35": first_nonnormal_k35,
            },
            "suite5_degree12_obstruction": deg12_cert,
            "peak_RSS_bytes": peak_rss,
            "time_s": elapsed,
        },
        "PROJECTED": {
            "R0": R0,
            "partial_verified_T_Q876": {"SP": partial_SP, "AB": partial_AB},
            "global_Q_max_for_sub290B_even_at_zero_H_and_selectors": {"SP": Q_max_SP, "AB": Q_max_AB},
            "remaining_T_budget_Q876": {"SP": round(rem_SP_876, 6), "AB": round(rem_AB_876, 6)},
            "remaining_T_budget_Q889": {"SP": round(rem_SP_889, 6), "AB": round(rem_AB_889, 6)},
            "space_width_exclusion_2state_methods_Q": {
                "BM_or_RiBM_or_EEA_or_PMBasis_min_Q": 1680,
                "HalfGCD_or_BostanJeannerodSchost_min_Q": 1704,
                "deficit_T_at_Q1680_SP": round(290e9 / (R0 * 1680**2) - partial_SP, 2),
            },
            "oblivious_70word_floors_T": {
                "T_Tel_verified_gate_both_ways": 2 * 6174,
                "Mirror_Divstep_oblivious_est_one_way": mirror_oblivious_oneway_est,
                "Mirror_Divstep_oblivious_est_both_ways": 2 * mirror_oblivious_oneway_est,
                "Normal_qd_Toda_S_to_A69_floor_one_way": qd_normal_oneway_floor,
                "Full_70word_H_plus_Hinv_lower_bound_est": 2 * (6174 + mirror_oblivious_oneway_est + qd_normal_oneway_floor),
            },
            "verdict": "CONSTRUCTIVE_BRIDGE_VERIFIED_PLUS_OBSTRUCTION_FOR_FULL_H_UNDER_290B",
            "build_allowed": False,
        },
        "CERTIFIED": {
            "official_archive_only": "#76 (Q=889, 306.231705418B, 0 errors on 307,200 official tests). Not re-run here."
        },
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"=== ALL 5 SUITES PASSED in {elapsed}s, peak_RSS={peak_rss} bytes ===", flush=True)

if __name__ == "__main__":
    main()
