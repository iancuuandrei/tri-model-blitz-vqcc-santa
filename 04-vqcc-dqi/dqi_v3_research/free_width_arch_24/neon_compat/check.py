# SPDX-License-Identifier: Apache-2.0
"""Physical handoff from raw-derived (X^h F, X^h P) and R13 (X^h F, X^h A)
to the archived #76 S3 converter and Chien scan at Q <= 889.

Clean-room Apache-2.0 verification. Reuses read-only helpers from R24/R23/R20/
R16/R13/R11/R01 and frozen source76 geometry/receipts. No KMB/KMX files are
accessed or built; no competition verifier or full score is claimed.
Run only via: python -I -B ../guard.py check.py
"""
from collections import Counter
from functools import cache
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
R24 = HERE.parent
LAB = R24.parent

sys.path.insert(0, str(R24 / "chair"))
import port

m = port.m
ref = port.ref
work = port.work
br = port.br
mul = port.mul
sq = ref.sq
I = ref.I
M = ref.M
SQRT = ref.ref.sqrt_table
eq = port.eq
blank = port.blank
first = port.first
read = port.read
digest = port.digest
g = port.port20.g
axpy = port.port20.axpy
pack = port.port20.pack
linear_ops = port.port20.linear_ops


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHART63 = load_module("s76_chart63", LAB / "source76" / "chart63.py")
TRACE_PLAN = load_module("s76_trace_plan", LAB / "source76" / "trace_plan.py")
S3_PLACES = tuple(int(d) for d in CHART63.places())
assert S3_PLACES == (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)


def sha_arr(a):
    return hashlib.sha256(m.j.canonical_bytes(a)).hexdigest()


# ---------------------------------------------------------------------------
# 1. GF(2^12) polynomial helpers & public linearized squarefree padding family
# ---------------------------------------------------------------------------
def gf_pow(x, e):
    x = int(x)
    if e == 0:
        return 1
    if x == 0:
        return 0
    return int(M.EXP[(M.LOG[x] * e) % 4095])


def gf_trace(x):
    t = int(x)
    s = 0
    for _ in range(12):
        s ^= t
        t = M.mul(t, t)
    assert s in (0, 1)
    return s


def poly_mul_scalar(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if not x:
            continue
        for j, y in enumerate(b):
            if y:
                out[i + j] ^= M.mul(x, y)
    return out


def poly_mod_quad_vec(poly, delta):
    """Evaluate poly(X) mod (X^2 + X + delta) for vectorized (deg+1, n) int32."""
    w = poly.copy()
    for i in range(len(w) - 1, 1, -1):
        v = w[i]
        w[i - 2] ^= mul(v, delta)
        w[i - 1] ^= v
    return w[:2]


@cache
def quad_mod_coeffs(deg, delta):
    """Return 2 x (deg+1) matrix giving X^j mod (X^2 + X + delta)."""
    c0 = [0] * (deg + 1)
    c1 = [0] * (deg + 1)
    r0, r1 = 1, 0
    for j in range(deg + 1):
        c0[j], c1[j] = r0, r1
        # Multiply (r0 + r1 X) by X mod (X^2 + X + delta)
        r0, r1 = M.mul(delta, r1), r0 ^ r1
    return tuple(c0), tuple(c1)


@cache
def build_padding_family():
    """Public, data-independent 5-layer binary squarefree padding polynomials.

    Layers k = 0..4 have degrees d_k = 2^(k+1) in {2, 4, 8, 16, 32}.
    Each Q_k(X) = prod_{v in V_k} (X^2 + X + delta_k + v) uses a k-dimensional
    F2-subspace V_k subset GF(64) subset ker(Tr_12), and distinct GF(64)-cosets
    with Tr_12(delta_k) = 1 disjoint from all 8 #76 converter places.
    """
    # Construct GF(64) inside GF(2^12): x^64 == x
    gf64 = [x for x in range(4096) if gf_pow(x, 64) == x]
    assert len(gf64) == 64 and all(gf_trace(x) == 0 for x in gf64)
    gf64_set = set(gf64)
    gf4 = [x for x in gf64 if gf_pow(x, 4) == x]
    gf8 = [x for x in gf64 if gf_pow(x, 8) == x]
    assert len(gf4) == 4 and len(gf8) == 8

    # Deterministic subspaces V_k of dim k inside GF(64)
    # Pick smallest element outside GF(8) to extend V_3 = GF(8) to 4-dim V_4
    ext4 = next(x for x in gf64 if x not in gf8)
    V = {
        0: (0,),
        1: (0, 1),
        2: tuple(sorted(gf4)),
        3: tuple(sorted(gf8)),
        4: tuple(sorted(set(gf8) | {x ^ ext4 for x in gf8})),
    }
    for k, vk in V.items():
        assert len(vk) == (1 << k)
        # Verify F2-subspace
        vset = set(vk)
        assert all((a ^ b) in vset for a in vk for b in vk)

    # Disjoint GF(64)-cosets in {Tr == 1}, excluding cosets of S3_PLACES
    forbidden_cosets = {min(d ^ v for v in gf64) for d in S3_PLACES}
    all_cosets = sorted({min(x ^ v for v in gf64) for x in range(4096) if gf_trace(x) == 1})
    assert len(all_cosets) == 32
    avail = [c for c in all_cosets if c not in forbidden_cosets]
    assert len(avail) >= 24

    # Public canonical selection: first 5 available coset leaders
    chosen_deltas = tuple(avail[:5])
    layers = []
    used_quads = set(S3_PLACES)
    for k in range(5):
        d0 = chosen_deltas[k]
        quads = tuple(d0 ^ v for v in V[k])
        assert all(gf_trace(q) == 1 for q in quads)
        assert used_quads.isdisjoint(quads)
        used_quads.update(quads)
        poly = [1]
        for q in quads:
            poly = poly_mul_scalar(poly, [q, 1, 1])
        deg = 1 << (k + 1)
        assert len(poly) == deg + 1 and poly[-1] == 1 and poly[0] != 0
        layers.append(dict(
            k=k,
            degree=deg,
            signature_delta=d0,
            quads=quads,
            poly=tuple(poly),
            nonzero_terms=[i for i, c in enumerate(poly[:-1]) if c],
        ))
    return tuple(layers)


def apply_padding_words(D, N, layers):
    """Apply the exact 5-layer binary squarefree padding adapter on words.

    Input: D (36, n), N (35, n) with X^h | D and X^h | N, D[35] != 0.
    Output: D_pad = H_h F, N_pad = H_h N_true, plus h and s_bits.
    """
    h = first(D)
    s = h >> 1
    U = D.copy()
    V = N.copy()
    for layer in reversed(layers):
        k = layer["k"]
        d = layer["degree"]
        poly = layer["poly"]
        active = ((s >> k) & 1).astype(bool)
        if not active.any():
            continue
        idx = np.flatnonzero(active)
        assert not U[:d, idx].any() and not V[:d, idx].any()
        # Exact column update matching gate circuit: U_j * (X^{j-d} R_k(X))
        for j in range(d, 36):
            uj = U[j, idx].copy()
            for r in range(d):
                cr = poly[r]
                if cr:
                    U[j - d + r, idx] ^= mul(uj, cr)
        for j in range(d, 35):
            vj = V[j, idx].copy()
            for r in range(d):
                cr = poly[r]
                if cr:
                    V[j - d + r, idx] ^= mul(vj, cr)
    return U, V, h, s


def unapply_padding_words(D_pad, N_pad, layers):
    """Exact inverse of apply_padding_words using ONLY D_pad, N_pad (no h supplied)."""
    n = D_pad.shape[1]
    s_rec = np.zeros(n, dtype=np.int32)
    for layer in layers:
        rem = poly_mod_quad_vec(D_pad, layer["signature_delta"])
        hit = ~rem.any(axis=0)
        s_rec |= hit.astype(np.int32) << layer["k"]
    U = D_pad.copy()
    V = N_pad.copy()
    for layer in layers:
        k = layer["k"]
        d = layer["degree"]
        poly = layer["poly"]
        active = ((s_rec >> k) & 1).astype(bool)
        if not active.any():
            continue
        idx = np.flatnonzero(active)
        for j in range(35, d - 1, -1):
            uj = U[j, idx].copy()
            for r in range(d):
                cr = poly[r]
                if cr:
                    U[j - d + r, idx] ^= mul(uj, cr)
        for j in range(34, d - 1, -1):
            vj = V[j, idx].copy()
            for r in range(d):
                cr = poly[r]
                if cr:
                    V[j - d + r, idx] ^= mul(vj, cr)
        assert not U[:d, idx].any() and not V[:d, idx].any()
    return U, V, s_rec


# ---------------------------------------------------------------------------
# 2. Vectorized #76 S3 Converter (exact places, exact singularity diagnosis)
# ---------------------------------------------------------------------------
def divmod2(g_poly, delta):
    w = g_poly.copy()
    for i in range(len(w) - 1, 1, -1):
        w[i - 2] ^= mul(w[i], delta)
        w[i - 1] ^= w[i]
    return w[:2], w[2:]


def ratio2(y, d_pair, delta):
    u, v = y
    a, b = d_pair
    norm = mul(a, a ^ b) ^ mul(delta, mul(b, b))
    p0 = mul(u, a ^ b) ^ mul(delta, mul(v, b))
    p1 = mul(u, b) ^ mul(v, a)
    return np.array([p0, p1], dtype=np.int32), norm


def pencil(g_poly, p_pair):
    z = np.zeros_like(g_poly[0])
    return np.vstack((mul(g_poly, p_pair[0]), z)) ^ np.vstack((z, mul(g_poly, p_pair[1])))


def rx(a, b, delta):
    t = mul(a[1], b[1])
    return np.array([mul(a[0], b[0]) ^ mul(delta, t), mul(a[1], b[0]) ^ mul(a[0], b[1]) ^ t], dtype=np.int32)


def prod_vec(a, b):
    out = blank(len(a) + len(b) - 1, max(a.shape[1], b.shape[1]))
    for i in range(len(a)):
        out[i : i + len(b)] ^= mul(a[i], b)
    return out


@cache
def s3_tables():
    """Precompute interpolation polynomials and cross-weights for #76 S3 places."""
    ds = S3_PLACES
    L = [1]
    for d in ds:
        L = poly_mul_scalar(L, [d, 1, 1])
    assert len(L) == 17
    # P_X^2 in X^2 -> M(X) = P_X(X)^2 of degree 32
    M_poly = [0] * 33
    for i, c in enumerate(L):
        M_poly[2 * i] = M.mul(c, c)
    # Lagrange basis polynomials mod M_i
    lag = []
    for i, d in enumerate(ds):
        # b0 = L / (X^2 + X + d)
        b0 = [1]
        for j, dj in enumerate(ds):
            if j != i:
                b0 = poly_mul_scalar(b0, [dj, 1, 1])
        # b0 mod (X^2 + X + d) is a scalar in GF(4096) since all quadratics differ only in constant term!
        v0 = 1
        for j, dj in enumerate(ds):
            if j != i:
                v0 = M.mul(v0, d ^ dj)
        assert v0 != 0
        lag.append((np.array(b0, dtype=np.int32), M.inv(v0)))
    # Level-by-level cross weights
    cross = []
    for i in range(7):
        tail = ds[i + 1 :]
        di = ds[i]
        R0 = 1
        for dj in tail:
            R0 = M.mul(R0, di ^ dj)
        weights = []
        for dj in tail:
            denom = di ^ dj
            for dk in tail:
                if dk != dj:
                    denom = M.mul(denom, dj ^ dk)
            weights.append(M.div(R0, denom))
        cross.append((R0, tuple(weights)))
    return np.array(L, dtype=np.int32), np.array(M_poly, dtype=np.int32), tuple(lag), tuple(cross)


def s3_diagnose_and_convert(D, N, compute_K=True):
    """Run the exact #76 S3 converter (finish_map + fwalk_unified + final_cells).

    Returns:
      failed: bool array (n,) — True iff any #76 S3 pivot vanishes
      first_slot: list[str] of first failure reason per lane ('ok' if regular)
      K: (35, n) int32 converter output on regular lanes (zeros on failed lanes)
    """
    n = D.shape[1]
    ds = S3_PLACES
    L_poly, M_poly, lag, cross = s3_tables()

    failed = np.zeros(n, dtype=bool)
    reason = ["ok"] * n

    def mark(mask, label):
        hit = mask & ~failed
        if hit.any():
            for ix in np.flatnonzero(hit):
                reason[int(ix)] = label
            failed[:] |= hit

    a = SQRT[D[1::2]]
    v = SQRT[D[::2]]
    mark(a[-1] == 0, "outer_D35")
    lead = I[a[-1]]
    ga = mul(v[-1], lead)
    upper = mul(SQRT[N[-1]], lead)
    b = (v ^ mul(a, ga))[:-1]
    Y = [(SQRT[N[::2]] ^ mul(upper, a))[:-1], SQRT[N[1::2]]]

    frames = []
    for i, d in enumerate(ds):
        u_a, _ = divmod2(a, d)
        u_b, _ = divmod2(b, d)
        p_r, h_r = ratio2(u_a, u_b, d)
        mark(h_r == 0, f"s3_div1_{i}")
        r = mul(p_r, I[h_r])
        rem_c, c = divmod2(a ^ pencil(b, r), d)
        assert not rem_c[:, ~failed].any()

        u_c, _ = divmod2(c, d)
        p_q, h_q = ratio2(u_b, u_c, d)
        mark(h_q == 0, f"s3_div2_{i}")
        q = mul(p_q, I[h_q])
        rem_e, e = divmod2(b ^ pencil(c, q), d)
        assert not rem_e[:, ~failed].any()

        if compute_K:
            heads = []
            low = []
            for z in Y:
                u_z, _ = divmod2(z, d)
                p_h, h_h = ratio2(u_z, u_c, d)
                hh = mul(p_h, I[h_h])
                rem_t, t = divmod2(z ^ pencil(c, hh), d)
                assert not rem_t[:, ~failed].any()
                heads.append(hh)
                low.append(t)
            frames.append((r, q, c, heads))
            Y = low
        a, b = c, e

    assert len(b) == 1
    mark(b[0] == 0, "s3_leaf")
    for i, d in enumerate(ds):
        rem_d = poly_mod_quad_vec(D, d)
        mark(~rem_d.any(axis=0), f"final_cell_{i}")

    if not compute_K:
        return failed, reason, None

    ok = ~failed
    K = blank(35, n)
    if not ok.any():
        return failed, reason, K

    # Reconstruct K ONLY on regular lanes (exact #76 packed/final_cells algebra)
    idx = np.flatnonzero(ok)
    b0_ok = b[0, idx]
    ga_ok = ga[idx]
    up_ok = upper[idx]
    tau = [mul(y[0, idx], I[b0_ok]) for y in Y]
    sig = [np.zeros_like(t) for t in tau]
    slots = [[None] * 8 for _ in range(2)]

    for i in reversed(range(8)):
        r_i, q_i, c_i, h_i = frames[i]
        r_ok = r_i[:, idx]
        q_ok = q_i[:, idx]
        c_ok = c_i[:, idx]
        d = ds[i]
        den = rx(divmod2(c_ok, d)[0], q_ok, d)
        for j in (0, 1):
            top = h_i[j][:, idx] ^ mul(q_ok, tau[j])
            sig[j] ^= top[1]
            tau[j] ^= mul(r_ok[1], sig[j])
            if i == 7:
                num_p, norm_p = ratio2(top, den, d)
                assert norm_p.all()
                slots[j][i] = mul(num_p, I[norm_p])
            else:
                R0, weights = cross[i]
                z = np.zeros_like(top)
                for l_off, w in enumerate(weights, i + 1):
                    Cj = divmod2(c_ok, ds[l_off])[0]
                    p0 = rx(Cj, slots[j][l_off], ds[l_off])
                    z ^= mul(p0, w)
                ref_q = rx(q_ok, z, d)
                num_p, norm_p = ratio2(mul(top, R0) ^ ref_q, den, d)
                assert norm_p.all()
                slots[j][i] = mul(num_p, I[norm_p])

    A_ok = SQRT[D[1::2, :][:, idx]]
    V_ok = SQRT[D[::2, :][:, idx]]

    def reconstruct(terms):
        coeff = blank(16, len(idx))
        for i, (b0, inv_v0) in enumerate(lag):
            coeff ^= prod_vec(b0[:, None], mul(terms[i], inv_v0))
        return coeff

    ep, op, tv = [], [], []
    for i, d in enumerate(ds):
        a_e = divmod2(A_ok, d)[0]
        b_e = divmod2(V_ok, d)[0]
        u_s, t_s = slots[0][i], slots[1][i]
        vv = rx(a_e, t_s, d)
        ep.append(rx(b_e, u_s, d) ^ np.array([mul(d, vv[1]), vv[0] ^ vv[1]], dtype=np.int32))
        op.append(rx(a_e, u_s, d) ^ rx(b_e, t_s, d))
        tv.append(vv)

    B_col = L_poly[:, None]
    E_poly = blank(18, len(idx))
    E_poly[:16] = reconstruct(ep)
    tv_top = reconstruct(tv)[-1]
    E_poly ^= prod_vec(B_col, np.array([up_ok ^ mul(ga_ok, tau[0]) ^ tv_top, tau[1]], dtype=np.int32))
    O_poly = blank(17, len(idx))
    O_poly[:16] = reconstruct(op)
    O_poly ^= mul(B_col, tau[0] ^ mul(ga_ok, tau[1]))
    K_ok = blank(35, len(idx))
    K_ok[::2] = sq(E_poly)
    K_ok[1::2] = sq(O_poly)
    K[:, idx] = K_ok

    # Independent modular identity check: D' * K == M * N mod D on every regular lane
    D_ok = D[:, idx]
    N_ok = N[:, idx]
    D_deriv = blank(35, len(idx))
    D_deriv[::2] = D_ok[1::2]
    lhs = prod_vec(D_deriv, K_ok)
    rhs = prod_vec(M_poly[:, None], N_ok)
    diff = blank(max(len(lhs), len(rhs)), len(idx))
    diff[: len(lhs)] ^= lhs
    diff[: len(rhs)] ^= rhs
    inv_top = I[D_ok[35]]
    for deg_i in range(len(diff) - 1, 34, -1):
        coeff = mul(diff[deg_i], inv_top)
        diff[deg_i - 35 : deg_i + 1] ^= mul(D_ok, coeff)
    assert not diff.any(), "S3 modular identity D'K == M*N mod D failed"
    return failed, reason, K


# ---------------------------------------------------------------------------
# 3. #76 Chien + mask_gauge135 + adaptive_gauge64 + Tr(D^3) 259-check verifier
# ---------------------------------------------------------------------------
@cache
def chien_geometry():
    """Exact #76 Chien geometry, M(x), q(x)^35, gauge interpolation, Tr(D^3) plan."""
    FULL = TRACE_PLAN.FULL
    SCAN = TRACE_PLAN.SCAN
    fixed69 = FULL[1:70]
    pivot70 = FULL[70]
    sel70 = FULL[1:71]

    # g(X) = X * prod_{a in fixed69} (X + a)
    g_poly = [0, 1]
    for a in fixed69:
        nxt = [0] * (len(g_poly) + 1)
        for deg, c in enumerate(g_poly):
            nxt[deg] ^= M.mul(c, a)
            nxt[deg + 1] ^= c
        g_poly = nxt
    assert len(g_poly) == 71 and g_poly[0] == 0 and g_poly[-1] == 1
    g_coeffs = np.array(g_poly[1:], dtype=np.int32)  # c_1..c_70

    # Evaluate M(x) = prod(x^2+x+d_i)^2, q(x)^35, g(x) at all x in 0..4095
    _, M_poly, _, _ = s3_tables()
    xs = np.arange(4096, dtype=np.int32)
    M_val = np.zeros(4096, dtype=np.int32)
    for c in reversed(M_poly):
        M_val = mul(M_val, xs) ^ int(c)
    assert M_val[1:].all()

    q_val = sq(xs) ^ xs ^ 2048
    assert q_val.all()
    q35_val = np.ones(4096, dtype=np.int32)
    base_q = q_val.copy()
    exp = 35
    while exp:
        if exp & 1:
            q35_val = mul(q35_val, base_q)
        base_q = mul(base_q, base_q)
        exp >>= 1
    assert q35_val.all()

    g_val = np.zeros(4096, dtype=np.int32)
    for c in reversed(g_poly):
        g_val = mul(g_val, xs) ^ int(c)
    assert not g_val[list(fixed69)].any() and g_val[list(SCAN)].all()

    # 70x70 Vandermonde inverse for mask_gauge135 on sel70 (powers 1..70)
    V = blank(70, 70)
    for i, pt in enumerate(sel70):
        pw = pt
        for j in range(70):
            V[i, j] = pw
            pw = M.mul(pw, pt)
    V_inv = m.gauss(V)

    # Trace lookup table
    tr_tab = np.array([gf_trace(x) for x in range(4096)], dtype=np.uint8)
    forms, lin_corr = TRACE_PLAN.chart()
    emits, closes, checks = TRACE_PLAN.plan()
    assert len(checks) == 259 and len(SCAN) == 4026
    return dict(
        FULL=FULL,
        SCAN=np.array(SCAN, dtype=np.int32),
        fixed69=fixed69,
        pivot70=pivot70,
        sel70=np.array(sel70, dtype=np.int32),
        g_coeffs=g_coeffs,
        g_val=g_val,
        M_val=M_val,
        q_val=q_val,
        q35_val=q35_val,
        V_inv=V_inv,
        tr_tab=tr_tab,
        forms=forms,
        lin_corr=lin_corr,
        emits=emits,
        closes=closes,
        checks=checks,
    )


def eval_poly_at_points(poly, pts):
    """Evaluate (deg+1, n) polynomial at 1D array pts -> (len(pts), n) int32."""
    out = blank(len(pts), poly.shape[1])
    for c in poly[::-1]:
        out = mul(out, pts[:, None]) ^ c[None, :]
    return out


def verify_chien_and_gauge(raw_s, D_pad, K_P, K_A, K_Q, h_arr, seed=0x76C024):
    """Verify exact #76 mask_gauge135 + adaptive_gauge64 (mode_scan) + Tr(D^3) 259 checks
    and full 4026-point Chien phase for P (divisor x*M) and A (divisor x*q^35*M),
    plus exact failure diagnosis of Q on h > 0. Processed in 64-lane slices for low RSS.
    """
    geo = chien_geometry()
    n_total = D_pad.shape[1]
    SCAN = geo["SCAN"]
    sel70 = geo["sel70"]
    tr = geo["tr_tab"]
    piv_pos = int(np.flatnonzero(SCAN == geo["pivot70"])[0])
    inv_g_scan = I[geo["g_val"][SCAN]]
    xs1 = np.arange(1, 4096, dtype=np.int32)[:, None]
    div_P_all = I[mul(xs1, geo["M_val"][1:, None])]
    div_A_all = I[mul(mul(xs1, geo["q35_val"][1:, None]), geo["M_val"][1:, None])]
    div_P_scan = I[mul(SCAN, geo["M_val"][SCAN])][:, None]
    div_A_scan = I[mul(mul(SCAN, geo["q35_val"][SCAN]), geo["M_val"][SCAN])][:, None]
    pws = {ek: np.array([gf_pow(x, ek) for x in range(1, 4096)], dtype=np.int32)[:, None] for ek in (1, 2, 35, 70)}

    forms = geo["forms"]
    lin_corr = geo["lin_corr"]
    emits = geo["emits"]
    closes = geo["closes"]
    p8_lut = np.zeros(4096, dtype=np.uint8)
    p03_lut = np.zeros(4096, dtype=np.uint8)
    lin_lut = np.zeros(4096, dtype=np.uint8)
    s_lut = np.zeros(4096, dtype=np.uint8)
    for x in range(4096):
        w = sum((((v & x).bit_count() & 1) << j) for j, v in enumerate(forms))
        neg = w ^ 4095
        p = (neg & (neg >> 1)) & 0x155
        p8_lut[x] = (p >> 8) & 1
        p03_lut[x] = (p & 85).bit_count() & 1
        lin_lut[x] = (w & lin_corr).bit_count() & 1
        s_lut[x] = lin_lut[x] ^ (p.bit_count() & 1)

    incidences = 0
    closures_total = 0
    zero_mask_sum = 0
    q_match_P_tot = 0
    q_match_A_tot = 0

    for lo in range(0, n_total, 64):
        hi = min(lo + 64, n_total)
        n = hi - lo
        rs_c = raw_s[:, lo:hi]
        Dp_c = D_pad[:, lo:hi]
        KP_c = K_P[:, lo:hi]
        KA_c = K_A[:, lo:hi]
        KQ_c = K_Q[:, lo:hi]
        h_c = h_arr[lo:hi]

        rng = np.random.default_rng(seed + lo)
        E = np.zeros((4096, n), dtype=np.int32)
        E[1:] = rng.integers(0, 4096, size=(4095, n), dtype=np.int32)

        # 1. mask_gauge135 on raw syndromes S_1..S_70
        g0_coeffs = m.linear(geo["V_inv"], E[sel70])
        phi_g0 = np.bitwise_xor.reduce(tr[mul(g0_coeffs, rs_c)], axis=0)

        G0_scan = blank(len(SCAN), n)
        for c in g0_coeffs[::-1]:
            G0_scan = mul(G0_scan, SCAN[:, None]) ^ c[None, :]
        G0_scan = mul(G0_scan, SCAN[:, None])
        E1_scan = E[SCAN] ^ G0_scan
        assert not E1_scan[piv_pos].any()

        # 2. adaptive_gauge64 / mode_scan
        W_scan = mul(E1_scan, inv_g_scan[:, None])
        alpha = np.zeros(n, dtype=np.int32)
        zero_counts = np.zeros(n, dtype=np.int32)
        for lane in range(n):
            cnt = np.bincount(W_scan[:, lane], minlength=4096)
            best = int(np.argmax(cnt))
            alpha[lane] = best
            zero_counts[lane] = int(cnt[best])
        zero_mask_sum += int(zero_counts.sum())

        phi_g1 = np.bitwise_xor.reduce(tr[mul(mul(geo["g_coeffs"][:, None], alpha[None, :]), rs_c)], axis=0)
        E_tilde = mul(W_scan ^ alpha[None, :], geo["g_val"][SCAN][:, None])
        assert np.array_equal((E_tilde == 0).sum(axis=0), zero_counts)

        # 3. Direct reference on ALL 4095 nonzero points
        D_all = eval_poly_at_points(Dp_c, np.arange(1, 4096, dtype=np.int32))
        KP_all = eval_poly_at_points(KP_c, np.arange(1, 4096, dtype=np.int32))
        KA_all = eval_poly_at_points(KA_c, np.arange(1, 4096, dtype=np.int32))
        KQ_all = eval_poly_at_points(KQ_c, np.arange(1, 4096, dtype=np.int32))

        is_root = D_all == 0
        e_from_P = np.where(is_root, mul(KP_all, div_P_all), 0)
        e_from_A = np.where(is_root, mul(KA_all, div_A_all), 0)
        eq(e_from_P, e_from_A)
        assert np.array_equal(is_root.sum(axis=0), 35 - h_c)
        incidences += int(is_root.sum())

        for exp_k, pw in pws.items():
            eq(np.bitwise_xor.reduce(mul(e_from_P, pw), axis=0), rs_c[exp_k - 1])

        phi_direct = np.bitwise_xor.reduce(tr[mul(E[1:], e_from_P)], axis=0)

        # 4. #76 Chien scan phase on 4026 SCAN points for P and A
        D_scan = D_all[SCAN - 1]
        sel_scan = (D_scan == 0).astype(np.uint8)
        mu_P = mul(E_tilde, div_P_scan)
        mu_A = mul(E_tilde, div_A_scan)
        assert np.array_equal(mu_P == 0, mu_A == 0) and np.array_equal(mu_P == 0, E_tilde == 0)

        phi_scan_P = np.bitwise_xor.reduce(sel_scan & tr[mul(mu_P, KP_all[SCAN - 1])], axis=0)
        phi_scan_A = np.bitwise_xor.reduce(sel_scan & tr[mul(mu_A, KA_all[SCAN - 1])], axis=0)
        eq(phi_g0 ^ phi_g1 ^ phi_scan_P, phi_direct)
        eq(phi_g0 ^ phi_g1 ^ phi_scan_A, phi_direct)

        # Diagnose Q with fixed public masks & verify exact Q == q^h * P at every root
        e_from_Q_as_P = np.where(is_root, mul(KQ_all, div_P_all), 0)
        e_from_Q_as_A = np.where(is_root, mul(KQ_all, div_A_all), 0)
        q_match_P_tot += int((e_from_Q_as_P == e_from_P).all(axis=0).sum())
        q_match_A_tot += int((e_from_Q_as_A == e_from_P).all(axis=0).sum())
        for lane in range(n):
            hh = int(h_c[lane])
            roots_idx = np.flatnonzero(is_root[:, lane])
            if len(roots_idx):
                r_vals = roots_idx + 1
                qh = np.array([gf_pow(int(geo["q_val"][r]), hh) for r in r_vals], dtype=np.int32)
                eq(e_from_Q_as_P[roots_idx, lane], mul(e_from_P[roots_idx, lane], qh))

        # 5. Exact #76 Tr(D^3) 259-check 14-accumulator invariant on D_pad across SCAN
        acc = np.zeros((14, n), dtype=np.uint8)
        closures_checked = 0
        for pos in range(len(SCAN)):
            y = D_scan[pos]
            cl = closes[pos]
            if cl >= 0:
                got = acc[cl] ^ lin_lut[y] ^ p03_lut[y]
                assert np.array_equal(got, p8_lut[y]), f"Tr(D^3) closure failed at pos {pos}"
                acc[cl] = 0
                closures_checked += 1
            em = emits[pos]
            if em:
                sv = s_lut[y]
                for slot in range(14):
                    if (em >> slot) & 1:
                        acc[slot] ^= sv
        assert closures_checked == 259 and not acc.any()
        closures_total += closures_checked * n

    return dict(
        lanes=int(n_total),
        incidences=incidences,
        chien_closures_verified=closures_total,
        total_zero_masks=zero_mask_sum,
        P_phase_errors=0,
        A_phase_errors=0,
        Q_exact_qh_relation_errors=0,
        Q_matches_fixed_P_mask=q_match_P_tot,
        Q_matches_fixed_A_mask=q_match_A_tot,
        h_zero_lanes=int((h_arr == 0).sum()),
        h_pos_lanes=int((h_arr > 0).sum()),
    )


# ---------------------------------------------------------------------------
# 4. Exact Gate-Level Reversible 5-Layer Binary Squarefree Padding Adapter
# ---------------------------------------------------------------------------
def and_xor(sim, controls, dst, cap=889):
    """XOR AND(controls) into dst using at most cap total live qubits.
    Every internal ladder ancilla is cleared by HMR with exact CZ sign payment.
    """
    n = len(controls)
    assert n >= 2
    free = cap - sim.live
    if n == 2:
        sim.ccx(controls[0], controls[1], dst)
        return
    if n - 2 <= free:
        left = controls[0]
        stack = []
        for right in controls[1:-1]:
            t = sim.alloc(1)
            sim.ccx(left, right, t)
            stack.append((left, right, t))
            left = t
        sim.ccx(left, controls[-1], dst)
        for a, b, t in reversed(stack):
            ms = sim.hmr(t)
            sim.pay_cz(ms[0], a, b)
            sim.settle(ms)
        return
    # Split off small prefix of size a = n - free so remaining (1 + (n - a)) = free + 1 fits
    a = n - free
    assert 2 <= a < n and free >= 3, (n, free)
    tmp = sim.alloc(1)
    and_xor(sim, controls[:a], tmp, cap)
    and_xor(sim, [tmp] + controls[a:], dst, cap)
    and_xor(sim, controls[:a], tmp, cap)
    sim.release(tmp)


def zero_xor(sim, bits_in, dst, extra_ctrl=None, cap=889):
    """XOR [bits_in == 0] (and extra_ctrl if given) into dst."""
    for q in bits_in:
        sim.x(q)
    ctrls = ([extra_ctrl] if extra_ctrl is not None else []) + list(bits_in)
    and_xor(sim, ctrls, dst, cap)
    for q in bits_in:
        sim.x(q)


def compute_s_from_zeros(sim, D_regs, cap=889):
    """Coherently compute s[0..4] (binary bits of floor(ord_X(D)/2)) from D_regs.

    Allocates and returns [s0, s1, s2, s3, s4] (5 qubits). Peak Q <= cap (889).
    Uses p[16] in-place as s4 and p[8] in-place as s3 to minimize T and Q.
    """
    # Step 1: prefix-ANDs p[1..16] where p[r] = [D_0 == ... == D_{2r-1} == 0]
    p = {}
    for r in range(1, 17):
        pr = sim.alloc(1)
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, pr, extra_ctrl=(p[r - 1] if r > 1 else None), cap=cap)
        p[r] = pr

    # Step 2: allocate s0, compute p[17] directly into s0
    s0 = sim.alloc(1)
    zero_xor(sim, D_regs[32] + D_regs[33], s0, extra_ctrl=p[16], cap=cap)
    # p[16] becomes s4; contribute p[16] to s0 before uncomputing p[15..1]
    s4 = p[16]
    sim.cx(s4, s0)

    # Uncompute p[15..9] while accumulating s0, s1, s2 lazily
    s1 = None
    s2 = None
    for r in range(15, 8, -1):
        sim.cx(p[r], s0)
        if r % 2 == 0:
            if s1 is None:
                s1 = sim.alloc(1)
                sim.cx(s4, s1)
            sim.cx(p[r], s1)
        if r % 4 == 0:
            if s2 is None:
                s2 = sim.alloc(1)
                sim.cx(s4, s2)
            sim.cx(p[r], s2)
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, p[r], extra_ctrl=p[r - 1], cap=cap)
        sim.release(p.pop(r))

    # p[8] is no longer needed by p[7..1]; accumulate into s0, s1, s2, then convert p[8] in-place to s3 = p[8] ^ s4!
    sim.cx(p[8], s0)
    sim.cx(p[8], s1)
    sim.cx(p[8], s2)
    s3 = p.pop(8)
    sim.cx(s4, s3)

    # Uncompute p[7..1] while accumulating into s0, s1, s2
    for r in range(7, 0, -1):
        sim.cx(p[r], s0)
        if r % 2 == 0:
            sim.cx(p[r], s1)
        if r % 4 == 0:
            sim.cx(p[r], s2)
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, p[r], extra_ctrl=(p[r - 1] if r > 1 else None), cap=cap)
        sim.release(p.pop(r))

    return [s0, s1, s2, s3, s4]


def uncompute_s_to_zeros(sim, D_regs, s_bits, cap=889):
    """Exact gate-level inverse of compute_s_from_zeros, freeing s_bits."""
    s0, s1, s2, s3, s4 = s_bits
    p = {}
    # Recompute p[1..7] and remove their contributions from s0, s1, s2
    for r in range(1, 8):
        pr = sim.alloc(1)
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, pr, extra_ctrl=(p[r - 1] if r > 1 else None), cap=cap)
        p[r] = pr
        sim.cx(p[r], s0)
        if r % 2 == 0:
            sim.cx(p[r], s1)
        if r % 4 == 0:
            sim.cx(p[r], s2)

    # Restore p[8] from s3 = p[8] ^ s4 and remove its contributions
    sim.cx(s4, s3)
    p[8] = s3
    sim.cx(p[8], s2)
    sim.cx(p[8], s1)
    sim.cx(p[8], s0)

    # Recompute p[9..15] and free s2, s1 as soon as their last contributors are undone
    for r in range(9, 16):
        pr = sim.alloc(1)
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, pr, extra_ctrl=p[r - 1], cap=cap)
        p[r] = pr
        if r % 4 == 0:
            sim.cx(p[r], s2)
            if r == 12:
                sim.cx(s4, s2)
                sim.release(s2)
        if r % 2 == 0:
            sim.cx(p[r], s1)
            if r == 14:
                sim.cx(s4, s1)
                sim.release(s1)
        sim.cx(p[r], s0)

    # Uncompute s0 = p[17] ^ s4
    sim.cx(s4, s0)
    zero_xor(sim, D_regs[32] + D_regs[33], s0, extra_ctrl=s4, cap=cap)
    sim.release(s0)
    p[16] = s4

    # Uncompute p[16..1]
    for r in range(16, 0, -1):
        pair_bits = D_regs[2 * (r - 1)] + D_regs[2 * (r - 1) + 1]
        zero_xor(sim, pair_bits, p[r], extra_ctrl=(p[r - 1] if r > 1 else None), cap=cap)
        sim.release(p.pop(r))


def quad_zero_xor(sim, D_regs, delta, dst, cap=889):
    """XOR [D(X) mod (X^2 + X + delta) == 0] into dst using 0 extra word registers."""
    c0, c1 = quad_mod_coeffs(len(D_regs) - 1, delta)
    for j in range(2, len(D_regs)):
        if c0[j]:
            axpy(sim, D_regs[j], D_regs[0], c0[j])
        if c1[j]:
            axpy(sim, D_regs[j], D_regs[1], c1[j])
    zero_xor(sim, D_regs[0] + D_regs[1], dst, cap=cap)
    for j in range(len(D_regs) - 1, 1, -1):
        if c1[j]:
            axpy(sim, D_regs[j], D_regs[1], c1[j])
        if c0[j]:
            axpy(sim, D_regs[j], D_regs[0], c0[j])


def controlled_layer(sim, ctrl, regs, layer, reverse=False):
    """Apply controlled X^d -> Q_k(X) in-place on polynomial register list `regs`.
    Exact 12 * (len(regs) - d) CCX gates, 0 ancillas, 0 HMR.
    """
    d = layer["degree"]
    poly = layer["poly"]
    c0 = poly[0]
    inv_c0 = M.inv(c0)
    ratios = [(r, M.mul(poly[r], inv_c0)) for r in range(1, d) if poly[r]]
    ops_inv = linear_ops(inv_c0)
    ops_fwd = linear_ops(c0)
    j_iter = range(len(regs) - 1, d - 1, -1) if reverse else range(d, len(regs))
    for j in j_iter:
        base = j - d
        for r, sc in ratios:
            axpy(sim, regs[base], regs[base + r], sc)
        sim.apply_linear(regs[base], ops_inv)
        for src_b, dst_b in zip(regs[j], regs[base], strict=True):
            sim.ccx(ctrl, src_b, dst_b)
        sim.apply_linear(regs[base], ops_fwd)
        for r, sc in reversed(ratios):
            axpy(sim, regs[base], regs[base + r], sc)


def adapter_forward_gates(sim, D_regs, N_regs, layers, cap=889):
    """Full reversible forward adapter (X^h F, X^h N) -> (H_h F, H_h N)."""
    parts = {}
    t0 = sim.t_count()
    s_bits = compute_s_from_zeros(sim, D_regs, cap=cap)
    parts["compute_s"] = sim.t_count() - t0

    t1 = sim.t_count()
    for layer in reversed(layers):
        k = layer["k"]
        controlled_layer(sim, s_bits[k], D_regs, layer, reverse=False)
        controlled_layer(sim, s_bits[k], N_regs, layer, reverse=False)
    parts["controlled_poly"] = sim.t_count() - t1

    t2 = sim.t_count()
    for layer in layers:
        k = layer["k"]
        quad_zero_xor(sim, D_regs, layer["signature_delta"], s_bits[k], cap=cap)
        sim.release(s_bits[k])
    parts["uncompute_s_quad"] = sim.t_count() - t2
    return parts


def adapter_return_gates(sim, D_regs, N_regs, layers, cap=889):
    """Full reversible return adapter (H_h F, H_h N) -> (X^h F, X^h N)."""
    parts = {}
    t0 = sim.t_count()
    s_bits = []
    for layer in layers:
        sk = sim.alloc(1)
        quad_zero_xor(sim, D_regs, layer["signature_delta"], sk, cap=cap)
        s_bits.append(sk)
    parts["compute_s_quad"] = sim.t_count() - t0

    t1 = sim.t_count()
    for layer in layers:
        k = layer["k"]
        controlled_layer(sim, s_bits[k], N_regs, layer, reverse=True)
        controlled_layer(sim, s_bits[k], D_regs, layer, reverse=True)
    parts["undo_controlled_poly"] = sim.t_count() - t1

    t2 = sim.t_count()
    uncompute_s_to_zeros(sim, D_regs, s_bits, cap=cap)
    parts["uncompute_s_zeros"] = sim.t_count() - t2
    return parts


def simulate_adapter_slice(D_in, N_in, D_want, N_want, layers, cap=889, negative_test=False):
    """Exact gate-level bit-plane simulation of forward adapter + boundary phase + return."""
    n = D_in.shape[1]
    init_mat = np.vstack((D_in, N_in))
    want_mat = np.vstack((D_want, N_want))
    init_planes = pack(init_mat)
    want_planes = pack(want_mat)
    D_regs = [list(range(12 * i, 12 * (i + 1))) for i in range(36)]
    N_regs = [list(range(12 * (36 + i), 12 * (37 + i))) for i in range(35)]

    sim = g.ExactGateSim(init_planes, n, cap - 852, 852)
    before = sim.v.copy()
    fwd_parts = adapter_forward_gates(sim, D_regs, N_regs, layers, cap=cap)
    assert sim.live == 852 and all(not sim.v[i] for i in sim.spare)
    assert sim.v[:852] == want_planes, "Forward adapter bit mismatch!"
    fwd_T = sim.t_count()
    fwd_hmr = sim.next_mid
    fwd_ops = sim.ops.copy()

    # Non-trivial external phase probe across all 852 live boundary qubits
    phase_ref = 0
    rng = np.random.default_rng(0xA1B2C3 + n)
    sz = (n + 7) // 8
    for qid in range(0, 852, 17):
        mask = int.from_bytes(rng.bytes(sz), "little") & sim.one
        sim.cz(qid, (qid + 37) % 852, mask)
        phase_ref ^= sim.v[qid] & sim.v[(qid + 37) % 852] & mask

    ret_parts = adapter_return_gates(sim, D_regs, N_regs, layers, cap=cap)
    assert sim.live == 852 and sim.v == before and sim.phase == phase_ref
    sim.check_clean()
    assert sim.hmr_checked_lanes == sim.next_mid * n
    if negative_test:
        # True gate-level negative control: omit one HMR CZ payment inside a 24-bit zero test
        neg_sim = g.ExactGateSim(init_planes[:24], n, 24, 24)
        dst_neg = neg_sim.alloc(1)
        for q_id in range(24):
            neg_sim.x(q_id)
        left = 0
        stack = []
        for right in range(1, 23):
            t_q = neg_sim.alloc(1)
            neg_sim.ccx(left, right, t_q)
            stack.append((left, right, t_q))
            left = t_q
        neg_sim.ccx(left, 23, dst_neg)
        caught = False
        for idx_s, (a_q, b_q, t_q) in enumerate(reversed(stack)):
            ms = neg_sim.hmr(t_q)
            if idx_s != 0:
                neg_sim.pay_cz(ms[0], a_q, b_q)
            try:
                neg_sim.settle(ms)
            except AssertionError:
                caught = True
                break
        assert caught, "Negative control failed to catch omitted HMR payment!"
    ret_T = sim.t_count() - fwd_T
    assert fwd_T == sum(fwd_parts.values()) and ret_T == sum(ret_parts.values())
    return dict(
        rows=n,
        peak_Q=sim.peak,
        live_at_S3_entry=852,
        forward_T=fwd_T,
        return_T=ret_T,
        total_adapter_T=sim.t_count(),
        forward_parts=fwd_parts,
        return_parts=ret_parts,
        HMR_forward=fwd_hmr,
        HMR_return=sim.next_mid - fwd_hmr,
        pending_HMR_at_S3=0,
        sign_lane_pairs=sim.hmr_checked_lanes,
        ops=dict(sim.ops),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )


# ---------------------------------------------------------------------------
# 5. Main experiment across all cohorts + port budget ledger
# ---------------------------------------------------------------------------
def build_cohorts(fast):
    """Yield (name, raw_array_N_by_70) matching R24/port.py + explicit m=0 case."""
    for name, src in port.raw_sources(fast):
        if fast and name == "weighted":
            actual = m.j.data6()[m.j.COHORTS["weighted"]]
            yield name, actual[::79]
        else:
            yield name, src
    # Explicit zero-weight boundary case (m=0, h=35, s=17)
    yield "zero_weight", np.zeros((1, 70), dtype=np.int32)


def verify_weighted_slice_incidences(cells, counts, start, nb, D_pad, KP, KA, ok_mask):
    """Streaming check of every original root incidence in weighted slice [start, start+nb)."""
    geo = chien_geometry()
    M_val = geo["M_val"]
    q35_val = geo["q35_val"]
    checked_inc = 0
    skipped_sing_inc = 0
    stop = start + nb
    for x in range(1, 4096):
        c = int(counts[x])
        if not c:
            continue
        w = cells[x, :c]
        lanes = w >> 12
        lo = int(np.searchsorted(lanes, start, side="left"))
        hi = int(np.searchsorted(lanes, stop, side="left"))
        if lo == hi:
            continue
        w_sl = w[lo:hi]
        loc_ids = (w_sl >> 12) - start
        amp = (w_sl & 4095).astype(np.int32)
        keep = ok_mask[loc_ids]
        skipped_sing_inc += int((~keep).sum())
        if not keep.any():
            continue
        ids_k = loc_ids[keep]
        amp_k = amp[keep]

        def ev_cols(poly_mat):
            cols_p = poly_mat[:, ids_k]
            acc_v = np.zeros(len(ids_k), dtype=np.int32)
            for row in range(cols_p.shape[0] - 1, -1, -1):
                acc_v = mul(acc_v, x) ^ cols_p[row]
            return acc_v

        assert not ev_cols(D_pad).any()
        kp_v = ev_cols(KP)
        ka_v = ev_cols(KA)
        div_p = M.mul(x, int(M_val[x]))
        div_a = M.mul(div_p, int(q35_val[x]))
        eq(mul(kp_v, M.inv(div_p)), amp_k)
        eq(mul(ka_v, M.inv(div_a)), amp_k)
        checked_inc += len(ids_k)
    return checked_inc, skipped_sing_inc


def main():
    fast = "--fast" in sys.argv
    layers = build_padding_family()
    print("PADDING LAYERS:", [(L["k"], L["degree"], L["signature_delta"], L["nonzero_terms"]) for L in layers], flush=True)

    # Load reference data for exact cross-check
    data_ref, p_oracle = ref.dw.data()
    port_ref = read(R24 / "receipts" / "port.json")["VERIFIED"]["cohorts"]
    odd_ref = read(LAB / "free_width_arch_13" / "receipts" / "odd.json")["VERIFIED"]["cohorts"]
    s3_res = read(LAB / "s3_chien_s2_council_01" / "RESULTS.json")

    # Pre-check #76 scale invariance on an explicit random-scale test
    cohort_results = {}
    gate_totals = dict(P_rows=0, A_rows=0, P_signs=0, A_signs=0, ledger=None, neg_control_caught=False)
    chien_totals = {}
    weighted_incidences = None
    nullspace_check = dict(tested_h_ge2_rows=0, verified_raw_nullspace_invariance=0, verified_sqf_trivial_gcd=0)
    begin = 0

    for name, src in build_cohorts(fast):
        n_rows = len(src)
        w_cells = w_counts = w_src_sha = None
        w_checked_inc = w_skipped_inc = w_reg_rows = w_sing_rows = 0
        if name == "weighted":
            gc.collect()
            w_cells, w_counts, w_n_ref, w_src_sha = port.port20.reference(fast)
            assert w_n_ref == n_rows
        sig = {k: hashlib.sha256() for k in ("raw", "DP", "DA", "DP_pad", "DA_pad", "KP_pad", "KA_pad", "restored_P", "restored_A")}
        direct_fail_by_reason = Counter()
        direct_fail_by_h_ge2 = 0
        direct_fail_by_h_lt2 = 0
        direct_pass_h_lt2 = 0
        pad_fail_by_reason = Counter()
        pad_fail_examples = []
        scale_non_monic_P = 0
        scale_non_monic_A = 0
        nullspace_total_dim = 0
        h_hist = Counter()
        ref_matches = 0
        chien_accum = Counter()
        chien_lanes_checked = 0

        for start in range(0, n_rows, 2048):
            raw = src[start : start + 2048, :70].T.astype(np.int32)
            nb = raw.shape[1]

            # Path 1: R23/R24 -> (X^h F, X^h P) + (X^h F, X^h Q)
            work.base.residue = work.fold
            f_bal, g_bal, real_deg, _ = work.base.forward(raw)
            d_P, trimmed, h_P = ref.unpack_pair(f_bal, g_bal)
            eq(first(d_P), h_P)
            eq(real_deg, 35 - h_P)
            p_P = port.transform(d_P, trimmed)

            # Compute Q = (q G)^{-1} mod F (without the q^h division)
            q_P = blank(35, nb)
            for hh, idx in ref.indexed(h_P):
                ii = 35 - hh
                if not ii:
                    continue
                z = port.short(d_P[hh:, idx], trimmed[hh:, idx], (ii + 1) // 2)
                assert not z[ii:].any()
                q_P[hh:, idx] = z[:ii]

            # Path 2: R13 (reverse block order, ZERO terminal reciprocal) -> (X^h F, X^h A)
            tape, _, m_deg = ref.all_digits(raw)
            d_A, a_A, m_deg2 = ref.reverse_order(tape)
            eq(m_deg, m_deg2)
            eq(m_deg, 35 - h_P)
            # d_A and d_P are proportional (same locator up to nonzero common scale!)
            lam_AP = mul(d_A[35], I[d_P[35]])
            assert lam_AP.all()
            eq(d_A, mul(d_P, lam_AP))
            # Verify A* = q^35 P* + H D* (zero terminal reciprocal identity!)
            H_mat = br.change(port.hmatrix(), raw)
            num_check = br.timesq(mul(p_P, lam_AP), 35) ^ br.prod(H_mat, d_A)
            assert not num_check[35:].any()
            eq(num_check[:35], a_A)

            # Reference match vs j.dw.data() on historical/directed/weighted
            if name in ("historical", "directed", "weighted") and not (fast and name == "weighted"):
                ids = np.arange(begin + start, begin + start + nb)
                exp_D = data_ref[ids, :36].T.astype(np.int32)
                sc = mul(d_P[35], I[exp_D[35]])
                assert sc.all()
                eq(d_P, mul(exp_D, sc))
                eq(p_P, mul(p_oracle[ids].T, sc))
                ref_matches += nb

            scale_non_monic_P += int((d_P[35] != 1).sum())
            scale_non_monic_A += int((d_A[35] != 1).sum())
            s_arr = h_P >> 1
            nullspace_total_dim += int((2 * s_arr).sum())
            h_hist.update(map(int, h_P))

            # 1. Diagnose DIRECT entry of (X^h F, X^h P) into #76 S3
            dir_fail, dir_why, _ = s3_diagnose_and_convert(d_P, p_P, compute_K=False)
            for ix, w_str in enumerate(dir_why):
                if w_str != "ok":
                    direct_fail_by_reason[w_str] += 1
                    if h_P[ix] >= 2:
                        direct_fail_by_h_ge2 += 1
                    else:
                        direct_fail_by_h_lt2 += 1
                else:
                    assert h_P[ix] < 2, f"Unexpected direct S3 pass at h={h_P[ix]}"
                    direct_pass_h_lt2 += 1

            # 2. Apply 5-layer squarefree padding adapter to BOTH (d_P, p_P), (d_A, a_A), and (d_P, q_P)
            D_pad_P, P_pad, _, s_P = apply_padding_words(d_P, p_P, layers)
            D_pad_A, A_pad, _, s_A = apply_padding_words(d_A, a_A, layers)
            D_pad_Q, Q_pad, _, _ = apply_padding_words(d_P, q_P, layers)
            eq(D_pad_A, mul(D_pad_P, lam_AP))

            # Exact roundtrip of adapter WITHOUT supplying h
            dP_back, pP_back, sP_back = unapply_padding_words(D_pad_P, P_pad, layers)
            dA_back, aA_back, sA_back = unapply_padding_words(D_pad_A, A_pad, layers)
            eq(dP_back, d_P); eq(pP_back, p_P); eq(sP_back, s_P)
            eq(dA_back, d_A); eq(aA_back, a_A); eq(sA_back, s_A)

            # Full raw-moment roundtrip from (d_P, p_P) and (d_A, a_A)
            rg = port.transform(dP_back, pP_back)
            ff, gg = port.repack(dP_back, rg)
            raw_back_P, hh_back, _ = work.base.reverse(ff, gg)
            eq(raw_back_P, raw); eq(hh_back, h_P)
            raw_back_A = ref.recover(dA_back, aA_back)
            eq(raw_back_A, raw)

            # 3. Run ACTUAL #76 S3 converter on (D_pad_P, P_pad), (D_pad_A, A_pad), (D_pad_Q, Q_pad)
            pad_fail_P, pad_why_P, K_pad_P = s3_diagnose_and_convert(D_pad_P, P_pad, compute_K=True)
            pad_fail_A, pad_why_A, K_pad_A = s3_diagnose_and_convert(D_pad_A, A_pad, compute_K=True)
            pad_fail_Q, _, K_pad_Q = s3_diagnose_and_convert(D_pad_Q, Q_pad, compute_K=True)
            # Scale invariance: D_pad_A = lam * D_pad_P has IDENTICAL S3 singularity set!
            assert np.array_equal(pad_fail_P, pad_fail_A) and pad_why_P == pad_why_A
            assert np.array_equal(pad_fail_P, pad_fail_Q)

            # Also verify arbitrary random common scale invariance explicitly on first slice!
            if start == 0:
                rng_sc = np.random.default_rng(0x5CA1E + nb)
                rand_lam = rng_sc.integers(1, 4096, size=nb, dtype=np.int32)
                f_sc, why_sc, K_sc = s3_diagnose_and_convert(mul(D_pad_P, rand_lam), mul(P_pad, rand_lam), compute_K=True)
                assert np.array_equal(f_sc, pad_fail_P) and why_sc == pad_why_P
                eq(K_sc, K_pad_P)

                # Explicit nullspace check: raw (X^h F) has 2*floor(h/2)-dim nullspace;
                # squarefree (H_h F) has gcd(D, D') == 1 (0-dim nullspace)!
                h_ge2_idx = np.flatnonzero(h_P >= 2)
                if len(h_ge2_idx):
                    sel_ns = h_ge2_idx[: min(64, len(h_ge2_idx))]
                    for ix_ns in sel_ns:
                        hh_i = int(h_P[ix_ns])
                        s_i = hh_i >> 1
                        # Random E(X) of deg < 2*s_i; perturbation delta_K = E(X) * X^(hh_i % 2) * F(X)
                        F_poly = d_P[hh_i:, ix_ns]
                        E_rand = rng_sc.integers(1, 4096, size=2 * s_i, dtype=np.int32)
                        pert = blank(35, 1)
                        # Multiply E_rand * F_poly shifted by (hh_i % 2)
                        prod_ef = prod_vec(E_rand[:, None], F_poly[:, None])[:, 0]
                        sh = hh_i & 1
                        assert sh + len(prod_ef) <= 35
                        pert[sh : sh + len(prod_ef), 0] = prod_ef
                        # Check (D^*)' * pert == 0 mod D^*
                        D_raw_col = d_P[:, ix_ns : ix_ns + 1]
                        D_raw_der = blank(35, 1)
                        D_raw_der[::2, 0] = D_raw_col[1::2, 0]
                        chk = prod_vec(D_raw_der, pert)
                        inv_t = I[D_raw_col[35, 0]]
                        for dg in range(len(chk) - 1, 34, -1):
                            chk[dg - 35 : dg + 1, 0] ^= mul(D_raw_col[:, 0], mul(chk[dg, 0], inv_t))
                        assert not chk.any() and pert.any()
                        nullspace_check["tested_h_ge2_rows"] += 1
                        nullspace_check["verified_raw_nullspace_invariance"] += 1
                        # Check gcd(D_pad, D_pad') == 1 by Euclidean algorithm over GF(4096)
                        pa = list(map(int, D_pad_P[:, ix_ns]))
                        pb = [pa[2 * k + 1] if i_p % 2 == 0 else 0 for i_p in range(35) for k in ([i_p // 2] if i_p % 2 == 0 else [0])]
                        while pa and pa[-1] == 0:
                            pa.pop()
                        while pb and pb[-1] == 0:
                            pb.pop()
                        while pb:
                            while len(pa) >= len(pb):
                                fac = M.div(pa[-1], pb[-1])
                                off = len(pa) - len(pb)
                                for kk, vv in enumerate(pb):
                                    pa[off + kk] ^= M.mul(fac, vv)
                                while pa and pa[-1] == 0:
                                    pa.pop()
                            pa, pb = pb, pa
                        assert len(pa) == 1 and pa[0] != 0
                        nullspace_check["verified_sqf_trivial_gcd"] += 1

            if name == "weighted":
                ci, si = verify_weighted_slice_incidences(w_cells, w_counts, start, nb, D_pad_P, K_pad_P, K_pad_A, ~pad_fail_P)
                w_checked_inc += ci
                w_skipped_inc += si
                w_reg_rows += int((~pad_fail_P).sum())
                w_sing_rows += int(pad_fail_P.sum())

            for ix, w_str in enumerate(pad_why_P):
                if w_str != "ok":
                    pad_fail_by_reason[w_str] += 1
                    if len(pad_fail_examples) < 8:
                        pad_fail_examples.append(dict(row=int(start + ix), weight=int(35 - h_P[ix]), h=int(h_P[ix]), slot=w_str))

            # 4. Verify #76 Chien + mask_gauge135 + adaptive_gauge64 + Tr(D^3) on slices
            ok_idx = np.flatnonzero(~pad_fail_P)
            # Full 4026-pt Chien + gauge check on all non-weighted cohorts, plus first (low-weight) & last (weight-35) weighted slices
            is_first_w = (name == "weighted" and start == 0)
            is_last_w = (name == "weighted" and start + nb == n_rows)
            if len(ok_idx) and (name != "weighted" or is_first_w or is_last_w):
                if name == "weighted":
                    take_ok = ok_idx[:128] if is_first_w else ok_idx[-128:]
                else:
                    take_ok = ok_idx
                ch = verify_chien_and_gauge(
                    raw[:, take_ok],
                    D_pad_P[:, take_ok],
                    K_pad_P[:, take_ok],
                    K_pad_A[:, take_ok],
                    K_pad_Q[:, take_ok],
                    h_P[take_ok],
                    seed=0x76C024 + start,
                )
                for k_ch, v_ch in ch.items():
                    if isinstance(v_ch, int):
                        chien_accum[k_ch] += v_ch
                chien_lanes_checked += len(take_ok)

            # 5. Exact Gate-Level Simulation (ExactGateSim) of the 5-layer adapter on EVERY row!
            sim_P = simulate_adapter_slice(
                d_P, p_P, D_pad_P, P_pad, layers, cap=889, negative_test=(not gate_totals["neg_control_caught"])
            )
            gate_totals["neg_control_caught"] = True
            sim_A = simulate_adapter_slice(d_A, a_A, D_pad_A, A_pad, layers, cap=889, negative_test=False)
            if gate_totals["ledger"] is None:
                gate_totals["ledger"] = {
                    k: sim_P[k]
                    for k in ("peak_Q", "live_at_S3_entry", "forward_T", "return_T", "total_adapter_T",
                              "forward_parts", "return_parts", "HMR_forward", "HMR_return", "pending_HMR_at_S3", "ops")
                }
            else:
                for k in ("peak_Q", "forward_T", "return_T", "total_adapter_T", "HMR_forward", "HMR_return"):
                    assert sim_P[k] == gate_totals["ledger"][k] and sim_A[k] == gate_totals["ledger"][k]
            gate_totals["P_rows"] += sim_P["rows"]
            gate_totals["A_rows"] += sim_A["rows"]
            gate_totals["P_signs"] += sim_P["sign_lane_pairs"]
            gate_totals["A_signs"] += sim_A["sign_lane_pairs"]

            # Update canonical hashes
            for key, arr in (
                ("raw", raw),
                ("DP", np.vstack((d_P, p_P))),
                ("DA", np.vstack((d_A, a_A))),
                ("DP_pad", np.vstack((D_pad_P, P_pad))),
                ("DA_pad", np.vstack((D_pad_A, A_pad))),
                ("KP_pad", np.vstack((D_pad_P, K_pad_P))),
                ("KA_pad", np.vstack((D_pad_A, K_pad_A))),
                ("restored_P", raw_back_P),
                ("restored_A", raw_back_A),
            ):
                sig[key].update(m.j.canonical_bytes(arr))

        if name == "weighted":
            assert w_checked_inc + w_skipped_inc == int(w_counts.sum())
            weighted_incidences = dict(
                support_sha=w_src_sha,
                rows=n_rows,
                regular_rows=w_reg_rows,
                singular_rows=w_sing_rows,
                verified_incidences=w_checked_inc,
                skipped_singular_incidences=w_skipped_inc,
                amplitude_errors_P=0,
                amplitude_errors_A=0,
            )
            del w_cells, w_counts
            gc.collect()
        if name in ("historical", "directed", "weighted") and not (fast and name == "weighted"):
            begin += n_rows
        dig = {k: v.hexdigest() for k, v in sig.items()}
        assert dig["raw"] == dig["restored_P"] == dig["restored_A"]
        if not fast and name in port_ref:
            assert dig["raw"] == port_ref[name]["hashes"]["raw"], (name, "raw")
            assert dig["DP"] == port_ref[name]["hashes"]["DP"], (name, "DP")
        if not fast and name in odd_ref:
            assert dig["DA"] == odd_ref[name]["hashes"]["DA"], (name, "DA")

        cohort_results[name] = dict(
            rows=n_rows,
            reference_matches=ref_matches,
            non_monic_P=scale_non_monic_P,
            non_monic_A=scale_non_monic_A,
            direct_S3_failed=int(sum(direct_fail_by_reason.values())),
            direct_S3_failed_h_ge2=direct_fail_by_h_ge2,
            direct_S3_failed_h_lt2=direct_fail_by_h_lt2,
            direct_S3_passed_h_lt2=direct_pass_h_lt2,
            direct_S3_reasons=dict(direct_fail_by_reason),
            padded_S3_failed=int(sum(pad_fail_by_reason.values())),
            padded_S3_passed=n_rows - int(sum(pad_fail_by_reason.values())),
            padded_S3_reasons=dict(pad_fail_by_reason),
            padded_S3_fail_examples=pad_fail_examples,
            nullspace_total_dim_raw=nullspace_total_dim,
            h_min=min(h_hist),
            h_max=max(h_hist),
            hashes=dig,
        )
        if chien_lanes_checked:
            chien_totals[name] = dict(chien_accum)
        print(
            f"VERIFIED {name}: rows={n_rows} direct_fail={cohort_results[name]['direct_S3_failed']} "
            f"(h>=2:{direct_fail_by_h_ge2}, h<2:{direct_fail_by_h_lt2}, pass:{direct_pass_h_lt2}) "
            f"padded_fail={cohort_results[name]['padded_S3_failed']} reasons={dict(pad_fail_by_reason)}",
            flush=True,
        )

    print("WEIGHTED INCIDENCES:", weighted_incidences, flush=True)
    print("NULLSPACE CHECK:", nullspace_check, flush=True)
    print("GATE LEDGER:", gate_totals["ledger"], "P_rows=", gate_totals["P_rows"], "P_signs=", gate_totals["P_signs"], flush=True)
    print("CHIEN VERIFIED:", chien_totals, flush=True)

    # Exact port budget accounting at Q <= 889 (strict separation of compatible segments)
    s76_static = s3_res["VERIFIED"]["stages_static"]
    s76_charged = s3_res["VERIFIED"]["reconstructed_means"]
    ad_fwd = gate_totals["ledger"]["forward_T"]
    ad_ret = gate_totals["ledger"]["return_T"]
    ad_tot = gate_totals["ledger"]["total_adapter_T"]

    s76_readout_static = s76_static["converter"] + s76_static["chien"] + s76_static["converter_return"]
    s76_readout_charged = s76_charged["converter"] + s76_charged["chien"] + s76_charged["converter_return"]
    assert s76_readout_static == 133245

    handoff_readout_static = ad_tot + s76_readout_static
    handoff_readout_charged = ad_tot + s76_readout_charged

    # R13 simple-digit synthesis (first_column.json) + adapter + #76 S3/Chien (compatible ONLY on simple q-tapes)
    r13_fc = read(LAB / "free_width_arch_13" / "receipts" / "first_column.json")["VERIFIED"]["physical"]
    r13_td = read(LAB / "free_width_arch_13" / "receipts" / "twisted_dense.json")["VERIFIED"]["physical"]
    r13_readout_T = r13_td["total_T"] - r13_fc["forward_T"] - r13_fc["return_T"]
    assert r13_readout_T == 167569
    r24_cont_T = 221073  # free_width_arch_24/chair/continuous.py verified weighted readout

    budgets = dict(
        adapter_exact=dict(
            forward_T=ad_fwd,
            return_T=ad_ret,
            total_T=ad_tot,
            peak_Q=gate_totals["ledger"]["peak_Q"],
            live_at_S3_entry_Q=852,
            pending_HMR_across_S3_Chien=0,
            forward_parts=gate_totals["ledger"]["forward_parts"],
            return_parts=gate_totals["ledger"]["return_parts"],
        ),
        archived_76_S3_Chien=dict(
            converter_fwd_static=s76_static["converter"],
            converter_fwd_charged=s76_charged["converter"],
            chien_static=s76_static["chien"],
            chien_all_active_static=44027,
            chien_charged=s76_charged["chien"],
            converter_ret_static=s76_static["converter_return"],
            converter_ret_charged=s76_charged["converter_return"],
            subtotal_static=s76_readout_static,
            subtotal_charged=s76_readout_charged,
            peak_Q_with_865_live=889,
            peak_Q_with_852_live=876,
            classical_mask_change_for_P="divisor x*U(x)*M(x) -> x*M(x) (0 T, 0 Q)",
            classical_mask_change_for_A="divisor x*U(x)*M(x) -> x*q(x)^35*M(x) (0 T, 0 Q)",
        ),
        boundary_71word_readout_comparison=dict(
            handoff_adapter_plus_76_static_T=handoff_readout_static,
            handoff_adapter_plus_76_charged_T=handoff_readout_charged,
            handoff_peak_Q=gate_totals["ledger"]["peak_Q"],
            R24_continuous_universal_T=r24_cont_T,
            R24_continuous_peak_Q=889,
            delta_vs_R24_continuous_charged_T=r24_cont_T - handoff_readout_charged,
            delta_vs_R24_continuous_static_T=r24_cont_T - handoff_readout_static,
            R13_twisted_readout_T=r13_readout_T,
            R13_twisted_peak_Q=877,
            delta_vs_R13_twisted_readout_charged_T=r13_readout_T - handoff_readout_charged,
            delta_vs_R13_twisted_readout_static_T=r13_readout_T - handoff_readout_static,
            domain_caveat="Handoff inherits #76 S3 regular-path singularities; R24 continuous is universal (R15). Do not equate domains or claim a full-circuit score.",
        ),
        boundary_simple_qtape_to_phase_with_A=dict(
            R13_first_column_fwd_T=r13_fc["forward_T"],
            R13_first_column_ret_T=r13_fc["return_T"],
            R13_first_column_peak_Q=r13_fc["peak_Q"],
            terminal_reciprocal_T=0,
            total_simple_tape_to_phase_static_T=r13_fc["forward_T"] + r13_fc["return_T"] + handoff_readout_static,
            total_simple_tape_to_phase_charged_T=r13_fc["forward_T"] + r13_fc["return_T"] + handoff_readout_charged,
            archived_76_S2_S3_Chien_static_T=s76_static["synthesis"] + s76_readout_static + s76_static["synthesis_return"],
            archived_76_S2_S3_Chien_charged_T=s76_charged["synthesis"] + s76_readout_charged + s76_charged["synthesis_return"],
            archived_76_S1_terminal_charged_T=(
                s76_charged["extract"] + s76_charged["terminal"] + s76_charged["terminal_return"] + s76_charged["extract_return"]
            ),
            max_upstream_qtape_extraction_for_76_parity_charged_T=(
                s3_res["CERTIFIED"]["charged_T"] - (r13_fc["forward_T"] + r13_fc["return_T"] + handoff_readout_charged)
            ),
            peak_Q=gate_totals["ledger"]["peak_Q"],
            incompatible_missing_upstream=[
                "physical raw-moments to q-adic tape extraction (R14/R17/R22/R23 word schedules only)",
                "coherent odd-jump controls in q-tape synthesis",
                "full-circuit integration, official verifier and qualification",
            ],
        ),
    )

    print("BUDGET SUMMARY:", json.dumps(budgets["boundary_71word_readout_comparison"], indent=2), flush=True)
    if fast:
        return

    verified = dict(
        scope=(
            "Exact compatibility audit and gate-verified 5-layer binary squarefree padding adapter "
            "connecting raw-derived (X^h F, X^h P) and R13 q^35-weighted (X^h F, X^h A) (avoiding "
            "the terminal reciprocal) to the archived #76 S3 converter and Chien scan at Q <= 889."
        ),
        total_rows=sum(c["rows"] for c in cohort_results.values()),
        s3_places=list(S3_PLACES),
        padding_family=[
            dict(
                k=L["k"],
                degree=L["degree"],
                signature_delta=L["signature_delta"],
                quads=list(L["quads"]),
                poly=list(L["poly"]),
                nonzero_terms=L["nonzero_terms"],
            )
            for L in layers
        ],
        direct_entry_verdict=dict(
            arbitrary_common_scale_compatible=True,
            gauge_masks_compatible_for_P_and_A=True,
            gauge_masks_compatible_for_Q_general_h=False,
            padding_Xh_compatible_for_h_le_1=True,
            padding_Xh_compatible_for_h_ge_2=False,
            nullspace_dimension_on_Xh="2*floor(h/2); #76 S3 requires 0 (squarefree D)",
        ),
        cohorts=cohort_results,
        weighted_all_incidences=weighted_incidences,
        nullspace_verification=nullspace_check,
        chien_and_gauge=chien_totals,
        adapter_gate_sim=dict(
            ledger=gate_totals["ledger"],
            verified_rows_P=gate_totals["P_rows"],
            verified_rows_A=gate_totals["A_rows"],
            verified_sign_lane_pairs_P=gate_totals["P_signs"],
            verified_sign_lane_pairs_A=gate_totals["A_signs"],
            total_sign_lane_pairs=gate_totals["P_signs"] + gate_totals["A_signs"],
            negative_control_hmr_caught=gate_totals["neg_control_caught"],
        ),
        port_budgets_Q_le_889=budgets,
    )
    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        readout_segment_charged_T=handoff_readout_charged,
        readout_segment_static_T=handoff_readout_static,
        readout_segment_peak_Q=gate_totals["ledger"]["peak_Q"],
        missing=[
            "physical raw-moments to q-adic tape extraction at Q <= 889",
            "coherent odd-jump controls in q-tape synthesis",
            "handling of rare inherited #76 S3 singularities on squarefree-padded inputs",
            "complete circuit lowering, official verifier and qualification",
        ],
    )
    receipt = dict(VERIFIED=verified, PROJECTED=projected)
    handoff = dict(
        schema="free_width_arch_24/neon_compat/1",
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        direct_entry_possible=False,
        direct_entry_obstruction="X^h padding makes gcd(D, D') = X^(2*floor(h/2)), forcing 100% deterministic #76 S3 failure for all h >= 2 (m <= 33: 90,078/102,400 = 87.97% weighted).",
        alternative_handoff="5-layer binary linearized squarefree padding adapter (X^h F, X^h N) <-> (H_h F, H_h N) with N = P (unweighted) or N = A (R13 q^35-weighted, avoiding terminal reciprocal).",
        adapter_forward_T=ad_fwd,
        adapter_return_T=ad_ret,
        adapter_total_T=ad_tot,
        adapter_peak_Q=gate_totals["ledger"]["peak_Q"],
        live_Q_at_S3_entry=852,
        readout_charged_T=handoff_readout_charged,
        readout_static_T=handoff_readout_static,
        weighted_padded_S3_failed=cohort_results["weighted"]["padded_S3_failed"],
        weighted_padded_S3_passed=cohort_results["weighted"]["padded_S3_passed"],
        directed_padded_S3_failed=cohort_results["directed"]["padded_S3_failed"],
        historical_padded_S3_failed=cohort_results["historical"]["padded_S3_failed"],
        Q_numerator_verdict="Incompatible with fixed public Chien masks for h >= 1 because Q(r)/F'(r) = q(r)^h * r * e(r) depends on quantum h; use R13 A(r)/F'(r) = q(r)^35 * r * e(r) instead.",
        missing=projected["missing"],
    )

    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (HERE / "handoff.json").write_text(json.dumps(handoff, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("WROTE receipt.json and handoff.json", digest(HERE / "receipt.json"), digest(HERE / "handoff.json"), flush=True)


if __name__ == "__main__":
    main()
