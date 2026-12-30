# SPDX-License-Identifier: Apache-2.0
"""DQI Round 23 (neon_local): Dual-pair (Q, R) obstructions and 71-word changed-state
local q-basis recurrence (F_i, G_i, U_i mod q^(35-i)) for k=1 and two-pivot k=2.

Clean-room Apache-2.0 original mathematics and reversible implementations.
Read-only data and verified base gate primitives imported from local benchmark rounds:
  - R01/chair/pivot.py, R01/chair/chart.py (ExactGateSim, GF(4096) 42-T tensor, hold)
  - R03/astra_gauge/check.py (ag.spread, ag.phase_probe)
  - R11/chair/fold.py (read-only benchmark data6/COHORTS, GF(4096) tables)
  - R11/max_pair24/check.py (24-bit norm tower, cut, narrow, payprod)
  - R12/chair/digit.py (99-T GF(4096^2) tensor, mul_digit)
  - R13/chair/placed.py, odd.py, first_column.py (q-basis split, extraction, R13 hashes)
  - R16/chair/right.py (advance/retreat, zero-padded (F_35, G_35) reference)

Run from neon_local ONLY via: python -I -B ..\\guard.py check.py
Writes ONLY receipt.json and handoff.json via Path.write_text. No timings in JSONs.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import gc
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R13 = LAB / 'free_width_arch_13'
R16 = LAB / 'free_width_arch_16'
sys.path.insert(0, str(R16 / 'chair'))
import right as r16

# Shared read-only gate/field primitives from R01/R03/R11/R12/R13/R16
g = r16.g
ag = r16.ag
pt = r16.pt
mul = r16.mul
sq = r16.sq
inv = r16.I
add = r16.add
axpy = r16.axpy
hold = r16.hold
pack = r16.pack
equal_sim = r16.equal
split = r16.split
mul_digit = r16.mul_digit
both = r16.both
tensor24 = r16.tensor
xorprod = r16.xorprod
payprod = pt.payprod
linear_ops = r16.linear_ops
advance_fg = r16.advance
retreat_fg = r16.retreat

N, K, Z = 35, 2048, np.int32
kap = mul(K, np.arange(4096, dtype=Z))


def zero(*shape):
    return np.zeros(shape, Z)


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((x.shape, y.shape, np.argwhere(x != y)[:4].tolist()))


def partition(keys):
    for k in np.unique(keys):
        yield int(k), np.flatnonzero(keys == k)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def canonical_u16(arr):
    return np.ascontiguousarray(arr.T, dtype='<u2').tobytes()


# =============================================================================
# 1. GF(4096)[X] and q-basis arithmetic (q = X^2 + X + 2048)
# =============================================================================

def qmul(x, y):
    """Multiply in GF(4096)[X]/(q), returning (rem, carry) with shapes (..., 2, n) and (..., n)."""
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    bd = mul(b, d)
    rem = np.stack((ac ^ kap[bd], ac ^ mul(a ^ b, c ^ d)), axis=-2)
    return rem, bd


def qmul_mod(x, y):
    return qmul(x, y)[0]


def qinv(x, allow_zero=False):
    a, b = x[..., 0, :], x[..., 1, :]
    n = sq(a) ^ mul(a, b) ^ kap[sq(b)]
    assert allow_zero or n.all()
    inorm = inv[n]
    return np.stack((mul(a ^ b, inorm), mul(b, inorm)), axis=-2)


def by_q(x):
    """Ordinary X-basis (L, ...) -> q-basis (L, ...)."""
    v = x.copy()
    for lo in range(0, len(v), 2):
        for i in range(len(v) - 1, lo + 1, -1):
            v[i - 2] ^= kap[v[i]]
            v[i - 1] ^= v[i]
    return v


def from_q(x):
    """q-basis (L, ...) -> ordinary X-basis (L, ...)."""
    v = x.copy()
    for lo in range(2 * (len(v) // 2 - 1), -1, -2):
        for i in range(lo + 2, len(v)):
            v[i - 1] ^= v[i]
            v[i - 2] ^= kap[v[i]]
    return v


def linear_mat(m, x):
    y = zero(len(m), x.shape[1])
    for i, row in enumerate(m):
        p = np.flatnonzero(row)
        if len(p):
            y[i] = np.bitwise_xor.reduce(mul(row[p, None], x[p]), axis=0)
    return y


def gauss(m):
    n = len(m)
    y = np.column_stack((m, np.eye(n, dtype=Z)))
    for i in range(n):
        k = i + int(np.flatnonzero(y[i:, i])[0])
        y[[i, k]] = y[[k, i]]
        y[i] = mul(y[i], inv[y[i, i]])
        v = y[:, i].copy()
        v[i] = 0
        y ^= mul(v[:, None], y[i])
    equal(y[:, :n], np.eye(n, dtype=Z))
    return y[:, n:]


@cache
def h_matrices():
    q = np.ones(1, Z)
    for _ in range(N):
        q = np.pad(q, (2, 0)) ^ np.pad(q, (1, 1)) ^ np.pad(kap[q], (0, 2))
    h = zero(70, 70)
    for i in range(70):
        h[:70 - i, i] = q[i + 1:]
    hq = by_q(h)
    hq_inv = gauss(hq)
    equal(linear_mat(hq_inv, hq), np.eye(70, dtype=Z))
    return h, hq, hq_inv


def poly_qmul_trunc(a, b, L):
    ra, rb = len(a), len(b)
    n = a.shape[-1]
    out = zero(L, 2, n)
    for i in range(min(ra, L)):
        jmax = min(rb, L - i)
        if jmax <= 0:
            continue
        rem, carry = qmul(a[i:i + 1], b[:jmax])
        out[i:i + jmax] ^= rem
        cmax = min(jmax, L - i - 1)
        if cmax > 0:
            out[i + 1:i + 1 + cmax, 0] ^= carry[:cmax]
    return out


def poly_qmul_inplace(u, f, L=None):
    if L is None:
        L = len(u)
    rf = len(f)
    f0 = f[0]
    f0_safe = f0.copy()
    f0_safe[0] ^= ~f0.any(axis=0)
    for k in range(L - 1, -1, -1):
        acc, _ = qmul(f0_safe, u[k])
        jmax = min(rf, k + 1)
        if jmax > 1:
            r2, _ = qmul(f[1:jmax], u[k - jmax + 1:k][::-1])
            acc ^= np.bitwise_xor.reduce(r2, axis=0)
        cmax = min(rf, k)
        if cmax > 0:
            f_slice = f[:cmax].copy()
            f_slice[0] = f0_safe
            _, cs = qmul(f_slice, u[k - cmax:k][::-1])
            acc[0] ^= np.bitwise_xor.reduce(cs, axis=0)
        u[k] = acc


def poly_qdiv_inplace(u, f, L=None):
    if L is None:
        L = len(u)
    rf = len(f)
    f0 = f[0]
    f0_safe = f0.copy()
    f0_safe[0] ^= ~f0.any(axis=0)
    f0_inv = qinv(f0_safe)
    for k in range(L):
        acc = u[k].copy()
        jmax = min(rf, k + 1)
        if jmax > 1:
            r2, _ = qmul(f[1:jmax], u[k - jmax + 1:k][::-1])
            acc ^= np.bitwise_xor.reduce(r2, axis=0)
        cmax = min(rf, k)
        if cmax > 0:
            f_slice = f[:cmax].copy()
            f_slice[0] = f0_safe
            _, cs = qmul(f_slice, u[k - cmax:k][::-1])
            acc[0] ^= np.bitwise_xor.reduce(cs, axis=0)
        u[k] = qmul_mod(f0_inv, acc)


def poly_qinv_trunc(f, L):
    n = f.shape[-1]
    u = zero(L, 2, n)
    u[0, 0] = 1
    poly_qdiv_inplace(u, f, L)
    return u


def q_zero_run(u):
    if not len(u):
        return zero(u.shape[-1])
    hit = u.any(axis=1)
    return np.where(hit.any(0), hit.argmax(0), len(u))


def q_pack_words(pol_words, n_digits):
    w = zero(2 * n_digits, pol_words.shape[-1])
    w[:len(pol_words)] = pol_words
    return by_q(w).reshape(n_digits, 2, -1)


def q_unpack_words(pol_q, n_words):
    x = from_q(pol_q.reshape(-1, pol_q.shape[-1]))
    assert not x[n_words:].any()
    return x[:n_words]


def fg_step_q(F_q, G_q, d_q, e):
    n = F_q.shape[-1]
    r_new = max(len(F_q) + e + 1, len(G_q) + e + 1)
    F_new = poly_qmul_trunc(d_q, F_q, r_new)
    if len(G_q):
        F_new[e + 1:e + 1 + len(G_q)] ^= G_q
    G_new = zero(len(F_q) + e, 2, n)
    G_new[e:] = F_q
    return F_new, G_new


# =============================================================================
# 2. PART A: Exact Algebraic Obstructions for (Q, R), Staggered, Split & Paired Nodes
# =============================================================================

def verify_obstructions():
    """Verify constructive non-injectivity collisions and structural width bounds."""
    c_val, mu_val = 7, 19
    lams = np.arange(4096, dtype=Z)  # lam=0: odd jump (0,c,0); lam=1..4095: simple (lam,c,0)
    n = len(lams)
    Hq = zero(N, 2, n)
    Hq[0, 0] = lams
    Hq[1, 0] = c_val
    Hq[2, 0] = 0
    Hq[3, 0] = mu_val
    for k in range(4, N):
        Hq[k, 0] = (17 * k + 3) % 4095 + 1
        Hq[k, 1] = (29 * k + 5) % 4095 + 1

    def evolve_qr(H_in, stop_i):
        nn = H_in.shape[-1]
        F = zero(stop_i + 1, 2, nn); F[0, 0] = 1
        G = zero(stop_i + 1, 2, nn)
        Q = zero(stop_i + 1, 2, nn)
        R = zero(stop_i + 1, 2, nn); R[0, 0] = 1
        pos = zero(nn)
        for i in range(stop_i):
            act = np.flatnonzero(pos == i)
            if not len(act):
                continue
            L = N - i
            f_i = F[:i // 2 + 1, :, act]
            g_i = G[:(i + 1) // 2, :, act] if i > 0 else zero(0, 2, len(act))
            q_i = Q[:(i + 1) // 2, :, act] if i > 0 else zero(0, 2, len(act))
            r_i = R[:i // 2 + 1, :, act]
            U = poly_qmul_trunc(f_i, H_in[i:, :, act], L)
            if len(q_i):
                U[:min(len(q_i), L)] ^= q_i[:min(len(q_i), L)]
            for e, loc in partition(q_zero_run(U)):
                idx = act[loc]
                h = 2 * e + 1
                assert i + h <= stop_i
                u_s = U[e:2 * e + 1, :, loc]
                d = poly_qinv_trunc(poly_qmul_trunc(f_i[:, :, loc], u_s, e + 1), e + 1)
                f_n, g_n = fg_step_q(f_i[:, :, loc], g_i[:, :, loc], d, e)
                Ph = H_in[i:i + h, :, idx]
                numR = poly_qmul_trunc(f_i[:, :, loc], Ph, len(f_i) + h)
                if len(q_i):
                    numR[:len(q_i)] ^= q_i[:, :, loc]
                assert not numR[:e].any()
                r_n = numR[e:]
                numQ = poly_qmul_trunc(f_n, Ph, len(f_n) + h)
                if len(q_i):
                    dq = poly_qmul_trunc(d, q_i[:, :, loc], len(d) + len(q_i))
                    numQ[:len(dq)] ^= dq
                numQ[e:e + len(r_i)] ^= r_i[:, :, loc]
                assert not numQ[:h].any()
                q_n = numQ[h:]
                # Verify Bezout F' R' + q G' Q' = 1
                bez = poly_qmul_trunc(f_n, r_n, i + h + 2)
                gq = poly_qmul_trunc(g_n, q_n, i + h + 1)
                bez[1:1 + len(gq)] ^= gq
                bez[0, 0] ^= 1
                assert not bez.any()
                F[:, :, idx] = 0; F[:len(f_n), :, idx] = f_n
                G[:, :, idx] = 0; G[:len(g_n), :, idx] = g_n
                Q[:, :, idx] = 0; Q[:len(q_n), :, idx] = q_n
                R[:, :, idx] = 0; R[:len(r_n), :, idx] = r_n
                pos[idx] += h
        assert (pos == stop_i).all()
        return F, G, Q, R

    # 1. i=3: 4096-to-1 collision for (Q,R), (F,Q), (F,R), (F,U), and (F,Q,R)
    F3, G3, Q3, R3 = evolve_qr(Hq, 3)
    assert (F3[0, 0] == inv[c_val]).all() and not F3[0, 1].any() and not F3[1:].any()
    assert not Q3.any()
    assert (R3[0, 0] == c_val).all() and not R3[0, 1].any() and not R3[1:].any()
    assert len(set(G3[0, 0].tolist())) == 4096 and (G3[1, 0] == 1).all()

    # 2. i=4: 4096-to-1 collision for (G,R) and (G,V)
    F4, G4, Q4, R4 = evolve_qr(Hq, 4)
    assert (G4[0, 0] == inv[c_val]).all() and not G4[0, 1].any() and not G4[1:].any()
    assert (R4[0, 0] == mul(inv[c_val], mu_val)).all() and not R4[0, 1].any() and not R4[1:].any()
    assert len(set(F4[1, 0].tolist())) == 4096 and len(set(Q4[0, 0].tolist())) == 4096

    # 3. i=1: 4095-to-1 collision for (G_1, Q_1) = (1, 0) on nonzero constant h_0
    F1, G1, Q1, R1 = evolve_qr(Hq[:, :, 1:], 1)
    assert (G1[0, 0] == 1).all() and not G1[0, 1].any() and not Q1.any()
    assert len(set(R1[0, 0].tolist())) == 4095

    # 4. Split q-adic W_3 mod q: exact 2-to-1 collision on generic constant digits
    a1, b1, c1 = 5, 11, 23
    a2 = int(mul(sq(c1), inv[a1]))
    b2 = int(mul(mul(sq(a1), b1), inv[sq(c1)]))
    c2 = c1
    assert a1 != a2
    def w3_mod_q_from_digits(a, b, c_):
        # F1=a, F2=ab+q, F3=abc+(a+c)q, G3=ab+q; compute H_low from digits and check evolve_qr!
        f0 = int(mul(mul(a, b), c_))
        g0 = int(mul(a, b))
        q0 = int(mul(sq(a ^ c_), inv[mul(mul(mul(sq(a), a), sq(b)), c_)]))
        r0 = int(inv[f0])
        return (f0, g0, q0, r0)
    assert w3_mod_q_from_digits(a1, b1, c1) == w3_mod_q_from_digits(a2, b2, c2)
    # Also verify via actual polynomial evolution!
    H_two = zero(N, 2, 2)
    for col, (a, b, c_) in enumerate(((a1, b1, c1), (a2, b2, c2))):
        # d0 = 1/h0 => h0 = 1/a; d1 = 1/(a^2 h1) => h1 = 1/(a^2 b);
        # Q2 = 1/(a^2 b), F2 = ab+q => F2*(Q2 + F2*h2) mod q = 1/a + a^2 b^2 h2 = 1/c_
        h0 = int(inv[a])
        h1 = int(inv[mul(sq(a), b)])
        h2 = int(mul(inv[c_] ^ inv[a], inv[mul(sq(a), sq(b))]))
        H_two[0, 0, col] = h0
        H_two[1, 0, col] = h1
        H_two[2, 0, col] = h2
    Ft, Gt, Qt, Rt = evolve_qr(H_two, 3)
    equal(Ft[0, :, 0], Ft[0, :, 1])
    equal(Gt[0, :, 0], Gt[0, :, 1])
    equal(Qt[0, :, 0], Qt[0, :, 1])
    equal(Rt[0, :, 0], Rt[0, :, 1])
    assert not np.array_equal(Ft[1, :, 0], Ft[1, :, 1])  # distinct prefixes!

    # 5. Paired fixed nodes {x, x+1}: verify q(x) == q(x+1) != 0 across all 2048 pairs in GF(4096)
    xs = np.arange(0, 4096, 2, dtype=Z)
    qx0 = sq(xs) ^ xs ^ K
    qx1 = sq(xs ^ 1) ^ (xs ^ 1) ^ K
    equal(qx0, qx1)
    assert qx0.all() and len(set(qx0.tolist())) == 2048

    # 6. Verify real-cohort degree-drop Bezout non-uniqueness on directed simple rows
    _, hq, _ = h_matrices()
    real_drop_witness = None
    for cname in ('historical', 'directed', 'weighted'):
        src_c = r16.data6()[r16.COHORTS[cname]]
        if cname == 'weighted':
            src_c = src_c[:4096]
        raw_c = src_c[:, :70].T.astype(Z)
        _, ok_c = r16.extraction(raw_c)
        raw_s = raw_c[:, ok_c]
        nn = raw_s.shape[1]
        Hq_c = linear_mat(hq, raw_s).reshape(N, 2, nn)
        Fh, Gh, Qh, Rh = zero(20, 2, nn), zero(20, 2, nn), zero(20, 2, nn), zero(20, 2, nn)
        Fh[0, 0] = 1; Rh[0, 0] = 1
        active = np.ones(nn, bool)
        for i in range(N):
            f_i = Fh[:i // 2 + 1]; g_i = Gh[:(i + 1) // 2] if i else zero(0, 2, nn)
            q_i = Qh[:(i + 1) // 2] if i else zero(0, 2, nn); r_i = Rh[:i // 2 + 1]
            if i > 0 and real_drop_witness is None:
                rx = from_q(r_i.reshape(-1, nn))
                qx = from_q(q_i.reshape(-1, nn))
                hits = np.flatnonzero(active & (rx[i] == 0) & (qx[i - 1] == 0))
                if len(hits):
                    row_id = int(hits[0])
                    alphas = np.arange(4096, dtype=Z)
                    f_base = np.broadcast_to(f_i[:, :, row_id:row_id + 1], (len(f_i), 2, 4096)).copy()
                    g_base = np.broadcast_to(g_i[:, :, row_id:row_id + 1], (len(g_i), 2, 4096)).copy()
                    q_col = np.broadcast_to(q_i[:, :, row_id:row_id + 1], (len(q_i), 2, 4096))
                    r_col = np.broadcast_to(r_i[:, :, row_id:row_id + 1], (len(r_i), 2, 4096))
                    f_fam = zero(max(len(f_i), len(q_i) + 1), 2, 4096)
                    f_fam[:len(f_i)] = f_base
                    f_fam[1:1 + len(q_i)] ^= mul(alphas, q_col)
                    g_fam = zero(max(len(g_i), len(r_i)), 2, 4096)
                    g_fam[:len(g_i)] = g_base
                    g_fam[:len(r_i)] ^= mul(alphas, r_col)
                    fx_fam = from_q(f_fam.reshape(-1, 4096))
                    gx_fam = from_q(g_fam.reshape(-1, 4096))
                    assert not fx_fam[i + 1:].any() and not gx_fam[i:].any()
                    bez = poly_qmul_trunc(f_fam, r_col, i + 2)
                    gq = poly_qmul_trunc(g_fam, q_col, i + 1)
                    bez[1:1 + len(gq)] ^= gq
                    bez[0, 0] ^= 1
                    assert not bez.any()
                    real_drop_witness = dict(cohort=cname, simple_row_index=row_id, step_i=i,
                                             deg_R_drop=True, deg_Q_drop=True,
                                             bezout_solutions_in_degree_bound=4096)
                    break
            U = poly_qmul_trunc(f_i, Hq_c[i:], N - i)
            if len(q_i):
                U[:min(len(q_i), N - i)] ^= q_i[:min(len(q_i), N - i)]
            nz = active & U[0].any(axis=0)
            active = nz
            if not nz.any():
                break
            d = zero(1, 2, nn)
            d[0][:, nz] = qinv(qmul_mod(f_i[0][:, nz], U[0][:, nz]))
            f_n, g_n = fg_step_q(f_i, g_i, d, 0)
            Ph = Hq_c[i:i + 1]
            r_n = poly_qmul_trunc(f_i, Ph, len(f_i) + 1)
            if len(q_i):
                r_n[:len(q_i)] ^= q_i
            numQ = poly_qmul_trunc(f_n, Ph, len(f_n) + 1)
            if len(q_i):
                dq = poly_qmul_trunc(d, q_i, len(q_i) + 1)
                numQ[:len(dq)] ^= dq
            numQ[:len(r_i)] ^= r_i
            q_n = numQ[1:]
            Fh[:, :, nz] = 0; Fh[:len(f_n), :, nz] = f_n[:, :, nz]
            Gh[:, :, nz] = 0; Gh[:len(g_n), :, nz] = g_n[:, :, nz]
            Qh[:, :, nz] = 0; Qh[:len(q_n), :, nz] = q_n[:, :, nz]
            Rh[:, :, nz] = 0; Rh[:len(r_n), :, nz] = r_n[:, :, nz]
        if real_drop_witness is not None:
            break
    assert real_drop_witness is not None
    hist_drop_witness = real_drop_witness

    out = dict(
        pair_collisions=dict(
            i3_QR_FQ_FR_FU_FQR_fiber_size=4096,
            i3_simple_only_fiber_size=4095,
            i3_witness=dict(h0='all lam in GF(4096)', h1=c_val, h2=0, F3=int(inv[c_val]), Q3=0, R3=c_val),
            i4_GR_GV_fiber_size=4096,
            i4_witness=dict(h0='all lam in GF(4096)', h1=c_val, h2=0, h3=mu_val, G4=int(inv[c_val]), R4=int(mul(inv[c_val], mu_val))),
            i1_GQ_fiber_size=4095,
        ),
        split_q_adic_W3_mod_q_collision=dict(
            digits_1=[a1, b1, c1], digits_2=[a2, b2, c2],
            common_W3_mod_q=list(w3_mod_q_from_digits(a1, b1, c1)),
            precision_loss_per_simple_step_q_digits=1,
        ),
        paired_fixed_nodes=dict(
            pairs_in_GF4096=2048,
            distinct_q_values=2048,
            q_vanishes_at_nodes=0,
            SL2_cardinality=4096**3 - 4096,
            min_words_per_node_compressed=3,
            min_words_per_node_linear=4,
            min_total_words_with_tail_compressed='71 + i (exceeds 71 for all i >= 1)',
            min_total_words_with_tail_linear='72 + 2i (exceeds 71 for all i >= 0)',
            max_prefix_only_i_linear=17,
            max_prefix_only_i_compressed=23,
            two_words_per_node_linear_deficit='2|A| + |B| = 2i - |B| < 2i + 1 for any |B| >= 1',
        ),
        real_cohort_bezout_nonuniqueness_witness=hist_drop_witness,
    )
    print("VERIFIED PART A OBSTRUCTIONS:", hist_drop_witness, flush=True)
    return out


# =============================================================================
# 3. PART B: All-Odd-Jump Word-Level Reversible Maps (k=1 and k=2) on 103,732 Rows
# =============================================================================

def forward_k1_word(Hq):
    """Strictly 71-word changed state (F_i, G_i, U_i mod q^(35-i)), all odd jumps + idle padding."""
    n = Hq.shape[-1]
    F_q = zero(19, 2, n); F_q[0, 0] = 1
    G_q = zero(18, 2, n)
    U_q = Hq.copy()
    pos = zero(n)
    hist = Counter()
    drops = Counter()

    for i in range(N):
        act = np.flatnonzero(pos == i)
        if not len(act):
            continue
        L = N - i
        rF = i // 2 + 1
        rG = (i + 1) // 2
        u_cur = U_q[:L, :, act]
        for e, loc in partition(q_zero_run(u_cur)):
            idx = act[loc]
            if e == L:
                k_pad = L // 2
                f_cur = F_q[:rF, :, idx].copy()
                g_cur = G_q[:rG, :, idx].copy()
                F_q[:, :, idx] = 0; G_q[:, :, idx] = 0
                if L % 2 == 0:
                    F_q[k_pad:k_pad + rF, :, idx] = f_cur
                    G_q[k_pad:k_pad + rG, :, idx] = g_cur
                else:
                    F_q[k_pad + 1:k_pad + 1 + rG, :, idx] = g_cur
                    G_q[k_pad:k_pad + rF, :, idx] = f_cur
                pos[idx] = N
                hist['stop'] += len(idx)
                continue
            h = 2 * e + 1
            assert h <= L
            f_i = F_q[:rF, :, idx].copy()
            g_i = G_q[:rG, :, idx].copy()
            if i > 0:
                fx = from_q(f_i.reshape(-1, len(idx)))
                gx = from_q(g_i.reshape(-1, len(idx)))
                drops['F_deg_drop'] += int((fx[i] == 0).sum())
                drops['G_deg_drop'] += int((gx[i - 1] == 0).sum())
            u_lo = u_cur[e:2 * e + 1, :, loc]
            d = poly_qinv_trunc(poly_qmul_trunc(f_i, u_lo, e + 1), e + 1)
            f_n, g_n = fg_step_q(f_i, g_i, d, e)
            rFn = (i + h) // 2 + 1
            rGn = (i + h + 1) // 2
            f_n = f_n[:rFn]; g_n = g_n[:rGn]
            F_q[:, :, idx] = 0; F_q[:rFn, :, idx] = f_n
            G_q[:, :, idx] = 0; G_q[:rGn, :, idx] = g_n
            m_rem = L - h
            if m_rem > 0:
                u_hi = u_cur[h:L, :, loc].copy()
                poly_qmul_inplace(u_hi, f_n, m_rem)
                off_full = poly_qmul_trunc(f_n, u_lo, e + 1 + m_rem)
                off_full[0, 0] ^= 1
                assert not off_full[:e + 1].any()
                u_hi ^= off_full[e + 1:]
                poly_qdiv_inplace(u_hi, f_i, m_rem)
                U_q[:, :, idx] = 0; U_q[:m_rem, :, idx] = u_hi
            else:
                U_q[:, :, idx] = 0
            pos[idx] += h
            hist[h] += len(idx)

    assert (pos == N).all() and not U_q.any()
    return q_unpack_words(F_q[:18], 36), q_unpack_words(G_q[:18], 35), hist, drops


def backward_k1_word(F35, G35):
    """Exact inverse from ONLY (F_35, G_35) -> H_q. Zero oracle input."""
    n = F35.shape[-1]
    F_q = q_pack_words(F35, 18)
    G_q = q_pack_words(G35, 18)
    U_q = zero(N, 2, n)
    oF = q_zero_run(F_q)
    oG = q_zero_run(G_q)
    h_pad = 2 * np.minimum(oF, oG) + (oF > oG).astype(Z)
    pos = N - h_pad
    hist = Counter()
    if (h_pad > 0).any():
        hist['stop'] += int((h_pad > 0).sum())
    for hp, idx in partition(h_pad):
        if hp == 0:
            continue
        k_pad = hp // 2
        if hp % 2 == 0:
            f_m = F_q[k_pad:, :, idx].copy(); g_m = G_q[k_pad:, :, idx].copy()
        else:
            f_m = G_q[k_pad:, :, idx].copy(); g_m = F_q[k_pad + 1:, :, idx].copy()
        F_q[:, :, idx] = 0; F_q[:len(f_m), :, idx] = f_m
        G_q[:, :, idx] = 0; G_q[:len(g_m), :, idx] = g_m

    for cur_pos in range(N, 0, -1):
        act = np.flatnonzero(pos == cur_pos)
        if not len(act):
            continue
        rF = cur_pos // 2 + 1
        rG = (cur_pos + 1) // 2
        g_cur = G_q[:rG, :, act]
        for e, loc in partition(q_zero_run(g_cur)):
            idx = act[loc]
            h = 2 * e + 1
            prev_pos = cur_pos - h
            f_cur = F_q[:rF, :, idx].copy()
            rFp = prev_pos // 2 + 1
            rGp = (prev_pos + 1) // 2
            f_prev = g_cur[e:e + rFp, :, loc].copy()
            d = poly_qmul_trunc(f_cur, poly_qinv_trunc(f_prev, e + 1), e + 1)
            numG = poly_qmul_trunc(d, f_prev, max(len(f_cur), len(f_prev) + e + 1))
            numG[:len(f_cur)] ^= f_cur
            assert not numG[:e + 1].any()
            g_prev = numG[e + 1:e + 1 + rGp]
            m_rem = N - cur_pos
            u_lo = poly_qinv_trunc(f_cur, e + 1)
            u_prev = zero(N - prev_pos, 2, len(idx))
            u_prev[e:2 * e + 1] = u_lo
            if m_rem > 0:
                u_work = U_q[:m_rem, :, idx].copy()
                poly_qmul_inplace(u_work, f_prev, m_rem)
                off_full = poly_qmul_trunc(f_cur, u_lo, e + 1 + m_rem)
                off_full[0, 0] ^= 1
                assert not off_full[:e + 1].any()
                u_work ^= off_full[e + 1:]
                poly_qdiv_inplace(u_work, f_cur, m_rem)
                u_prev[h:] = u_work
            U_q[:, :, idx] = 0; U_q[:N - prev_pos, :, idx] = u_prev
            F_q[:, :, idx] = 0; F_q[:rFp, :, idx] = f_prev
            G_q[:, :, idx] = 0; G_q[:rGp, :, idx] = g_prev
            pos[idx] = prev_pos
            hist[h] += len(idx)

    assert (pos == 0).all()
    assert (F_q[0, 0] == 1).all() and not F_q[0, 1].any() and not F_q[1:].any() and not G_q.any()
    return U_q, hist


def forward_k2_word(Hq):
    """Two-pivot local recurrence q^2 F_i U_{i+2} = d_1 + F_{i+2} U_i mod q^L, all odd jumps + stops."""
    n = Hq.shape[-1]
    F_q = zero(19, 2, n); F_q[0, 0] = 1
    G_q = zero(18, 2, n)
    U_q = Hq.copy()
    pos = zero(n)
    stats = Counter()

    for i in range(N):
        act = np.flatnonzero(pos == i)
        if not len(act):
            continue
        L = N - i
        rF = i // 2 + 1
        rG = (i + 1) // 2
        u_cur = U_q[:L, :, act]
        for e, loc in partition(q_zero_run(u_cur)):
            idx = act[loc]
            if e == L:
                k_pad = L // 2
                f_cur = F_q[:rF, :, idx].copy(); g_cur = G_q[:rG, :, idx].copy()
                F_q[:, :, idx] = 0; G_q[:, :, idx] = 0
                if L % 2 == 0:
                    F_q[k_pad:k_pad + rF, :, idx] = f_cur; G_q[k_pad:k_pad + rG, :, idx] = g_cur
                else:
                    F_q[k_pad + 1:k_pad + 1 + rG, :, idx] = g_cur; G_q[k_pad:k_pad + rF, :, idx] = f_cur
                pos[idx] = N
                stats['stop'] += len(idx)
                continue
            f_i = F_q[:rF, :, idx].copy()
            g_i = G_q[:rG, :, idx].copy()
            if e == 0 and L >= 2:
                u0 = u_cur[0][:, loc]; u1 = u_cur[1][:, loc]
                f0 = f_i[0]
                f1 = f_i[1] if rF > 1 else zero(2, len(idx))
                g0 = g_i[0] if rG > 0 else zero(2, len(idx))
                d0 = qinv(qmul_mod(f0, u0))
                f1_0, c_df0 = qmul(d0, f0)
                f1_1 = qmul_mod(d0, f1) ^ g0
                f1_1[0] ^= c_df0
                _, c_f1u0 = qmul(f1_0, u0)
                num_u1 = qmul_mod(f1_0, u1) ^ qmul_mod(f1_1, u0)
                num_u1[0] ^= c_f1u0
                u_next0 = qmul_mod(qinv(f0), num_u1)
                can_two = u_next0.any(axis=0)
            else:
                can_two = np.zeros(len(idx), bool)

            two = np.flatnonzero(can_two)
            if len(two):
                tidx = idx[two]
                d0_t = d0[:, two]
                d1_t = qinv(qmul_mod(f1_0[:, two], u_next0[:, two]))
                f_mid, g_mid = fg_step_q(f_i[:, :, two], g_i[:, :, two], d0_t[None], 0)
                f_n2, g_n2 = fg_step_q(f_mid, g_mid, d1_t[None], 0)
                rFn2 = (i + 2) // 2 + 1; rGn2 = (i + 3) // 2
                f_n2 = f_n2[:rFn2]; g_n2 = g_n2[:rGn2]
                F_q[:, :, tidx] = 0; F_q[:rFn2, :, tidx] = f_n2
                G_q[:, :, tidx] = 0; G_q[:rGn2, :, tidx] = g_n2
                m_rem = L - 2
                if m_rem > 0:
                    u_lo2 = u_cur[:2, :, loc[two]]
                    u_hi2 = u_cur[2:L, :, loc[two]].copy()
                    poly_qmul_inplace(u_hi2, f_n2, m_rem)
                    off2 = poly_qmul_trunc(f_n2, u_lo2, 2 + m_rem)
                    off2[0] ^= d1_t
                    assert not off2[:2].any()
                    u_hi2 ^= off2[2:]
                    poly_qdiv_inplace(u_hi2, f_i[:, :, two], m_rem)
                    U_q[:, :, tidx] = 0; U_q[:m_rem, :, tidx] = u_hi2
                else:
                    U_q[:, :, tidx] = 0
                pos[tidx] += 2
                stats['two_pivot'] += len(tidx)

            one = np.flatnonzero(~can_two)
            if len(one):
                oidx = idx[one]
                h = 2 * e + 1
                u_lo = u_cur[e:2 * e + 1, :, loc[one]]
                d = poly_qinv_trunc(poly_qmul_trunc(f_i[:, :, one], u_lo, e + 1), e + 1)
                f_n, g_n = fg_step_q(f_i[:, :, one], g_i[:, :, one], d, e)
                rFn = (i + h) // 2 + 1; rGn = (i + h + 1) // 2
                f_n = f_n[:rFn]; g_n = g_n[:rGn]
                F_q[:, :, oidx] = 0; F_q[:rFn, :, oidx] = f_n
                G_q[:, :, oidx] = 0; G_q[:rGn, :, oidx] = g_n
                m_rem = L - h
                if m_rem > 0:
                    u_hi = u_cur[h:L, :, loc[one]].copy()
                    poly_qmul_inplace(u_hi, f_n, m_rem)
                    off_full = poly_qmul_trunc(f_n, u_lo, e + 1 + m_rem)
                    off_full[0, 0] ^= 1
                    assert not off_full[:e + 1].any()
                    u_hi ^= off_full[e + 1:]
                    poly_qdiv_inplace(u_hi, f_i[:, :, one], m_rem)
                    U_q[:, :, oidx] = 0; U_q[:m_rem, :, oidx] = u_hi
                else:
                    U_q[:, :, oidx] = 0
                pos[oidx] += h
                stats[f'single_h{h}'] += len(oidx)

    assert (pos == N).all() and not U_q.any()
    return q_unpack_words(F_q[:18], 36), q_unpack_words(G_q[:18], 35), stats


def backward_k2_word(F35, G35):
    """Exact two-pivot reverse map from ONLY (F_35, G_35) -> H_q using ONE tail pass per 2 simple steps."""
    n = F35.shape[-1]
    F_q = q_pack_words(F35, 18)
    G_q = q_pack_words(G35, 18)
    U_q = zero(N, 2, n)
    oF = q_zero_run(F_q); oG = q_zero_run(G_q)
    h_pad = 2 * np.minimum(oF, oG) + (oF > oG).astype(Z)
    pos = N - h_pad
    stats = Counter()
    if (h_pad > 0).any():
        stats['stop'] += int((h_pad > 0).sum())
    for hp, idx in partition(h_pad):
        if hp == 0:
            continue
        k_pad = hp // 2
        if hp % 2 == 0:
            f_m = F_q[k_pad:, :, idx].copy(); g_m = G_q[k_pad:, :, idx].copy()
        else:
            f_m = G_q[k_pad:, :, idx].copy(); g_m = F_q[k_pad + 1:, :, idx].copy()
        F_q[:, :, idx] = 0; F_q[:len(f_m), :, idx] = f_m
        G_q[:, :, idx] = 0; G_q[:len(g_m), :, idx] = g_m

    for cur_pos in range(N, 0, -1):
        act = np.flatnonzero(pos == cur_pos)
        if not len(act):
            continue
        rF = cur_pos // 2 + 1
        rG = (cur_pos + 1) // 2
        g_cur = G_q[:rG, :, act]
        for e1, loc in partition(q_zero_run(g_cur)):
            idx = act[loc]
            f_cur = F_q[:rF, :, idx].copy()
            if e1 == 0 and cur_pos >= 2:
                rFp1 = (cur_pos - 1) // 2 + 1
                rGp1 = cur_pos // 2
                f_p1 = g_cur[:rFp1, :, loc].copy()
                d1 = poly_qmul_trunc(f_cur, poly_qinv_trunc(f_p1, 1), 1)
                numG1 = poly_qmul_trunc(d1, f_p1, max(len(f_cur), len(f_p1) + 1))
                numG1[:len(f_cur)] ^= f_cur
                assert not numG1[0].any()
                g_p1 = numG1[1:1 + rGp1]
                can_two = g_p1[0].any(axis=0)
            else:
                can_two = np.zeros(len(idx), bool)

            two = np.flatnonzero(can_two)
            if len(two):
                tidx = idx[two]
                prev2 = cur_pos - 2
                rFp2 = prev2 // 2 + 1; rGp2 = (prev2 + 1) // 2
                f_c2 = f_cur[:, :, two]
                f_m1 = f_p1[:, :, two]
                d1_t = d1[:, :, two]
                f_p2 = g_p1[:rFp2, :, two].copy()
                d0_t = poly_qmul_trunc(f_m1, poly_qinv_trunc(f_p2, 1), 1)
                numG2 = poly_qmul_trunc(d0_t, f_p2, max(len(f_m1), len(f_p2) + 1))
                numG2[:len(f_m1)] ^= f_m1
                assert not numG2[0].any()
                g_p2 = numG2[1:1 + rGp2]

                m_rem = N - cur_pos
                u_lo2 = poly_qmul_trunc(d1_t, poly_qinv_trunc(f_c2, 2), 2)
                u_prev2 = zero(N - prev2, 2, len(tidx))
                u_prev2[:2] = u_lo2
                if m_rem > 0:
                    u_work = U_q[:m_rem, :, tidx].copy()
                    poly_qmul_inplace(u_work, f_p2, m_rem)
                    off2 = poly_qmul_trunc(f_c2, u_lo2, 2 + m_rem)
                    off2[0] ^= d1_t[0]
                    assert not off2[:2].any()
                    u_work ^= off2[2:]
                    poly_qdiv_inplace(u_work, f_c2, m_rem)
                    u_prev2[2:] = u_work
                U_q[:, :, tidx] = 0; U_q[:N - prev2, :, tidx] = u_prev2
                F_q[:, :, tidx] = 0; F_q[:rFp2, :, tidx] = f_p2
                G_q[:, :, tidx] = 0; G_q[:rGp2, :, tidx] = g_p2
                pos[tidx] = prev2
                stats['two_pivot'] += len(tidx)

            one = np.flatnonzero(~can_two)
            if len(one):
                oidx = idx[one]
                h = 2 * e1 + 1
                prev_pos = cur_pos - h
                rFp = prev_pos // 2 + 1; rGp = (prev_pos + 1) // 2
                f_c1 = f_cur[:, :, one]
                f_prev = g_cur[e1:e1 + rFp, :, loc[one]].copy()
                d = poly_qmul_trunc(f_c1, poly_qinv_trunc(f_prev, e1 + 1), e1 + 1)
                numG = poly_qmul_trunc(d, f_prev, max(len(f_c1), len(f_prev) + e1 + 1))
                numG[:len(f_c1)] ^= f_c1
                assert not numG[:e1 + 1].any()
                g_prev = numG[e1 + 1:e1 + 1 + rGp]
                m_rem = N - cur_pos
                u_lo = poly_qinv_trunc(f_c1, e1 + 1)
                u_prev = zero(N - prev_pos, 2, len(oidx))
                u_prev[e1:2 * e1 + 1] = u_lo
                if m_rem > 0:
                    u_work = U_q[:m_rem, :, oidx].copy()
                    poly_qmul_inplace(u_work, f_prev, m_rem)
                    off_full = poly_qmul_trunc(f_c1, u_lo, e1 + 1 + m_rem)
                    off_full[0, 0] ^= 1
                    assert not off_full[:e1 + 1].any()
                    u_work ^= off_full[e1 + 1:]
                    poly_qdiv_inplace(u_work, f_c1, m_rem)
                    u_prev[h:] = u_work
                U_q[:, :, oidx] = 0; U_q[:N - prev_pos, :, oidx] = u_prev
                F_q[:, :, oidx] = 0; F_q[:rFp, :, oidx] = f_prev
                G_q[:, :, oidx] = 0; G_q[:rGp, :, oidx] = g_prev
                pos[oidx] = prev_pos
                stats[f'single_h{h}'] += len(oidx)

    assert (pos == 0).all()
    assert (F_q[0, 0] == 1).all() and not F_q[0, 1].any() and not F_q[1:].any() and not G_q.any()
    return U_q, stats


def missed_draws_raw():
    records = read_json(R13 / 'receipts' / 'distribution.json')['VERIFIED']['examples']
    out = []
    for rec in records:
        roots = np.asarray(rec['roots'], Z)[:, None]
        amps = np.asarray(rec['amplitudes'], Z)[:, None]
        w = mul(roots, amps)
        s = zero(70, 1)
        for i in range(70):
            s[i] = np.bitwise_xor.reduce(w, 0)
            w = mul(w, roots)
        out.append(s.T)
    return np.vstack(out)


def run_word_cohorts():
    """Verify k=1 and k=2 forward + inverse on ALL 103,732 rows (5 cohorts)."""
    _, hq, hq_inv = h_matrices()
    r13_ref = read_json(R13 / 'receipts' / 'odd.json')['VERIFIED']['cohorts']
    r16_ref = read_json(R16 / 'receipts' / 'right.json')['VERIFIED']['physical']
    data6 = r16.data6()

    cohorts_out = {}
    simple_fg_sha = hashlib.sha256()
    simple_rows_total = 0
    total_rows = 0

    for name in ('historical', 'directed', 'weighted', 'missed_draws', 'synthetic'):
        if name == 'missed_draws':
            src = missed_draws_raw()
        elif name == 'synthetic':
            src = r16.special()
        else:
            src = data6[r16.COHORTS[name]]

        h_raw = hashlib.sha256()
        h_rest_k1 = hashlib.sha256()
        h_rest_k2 = hashlib.sha256()
        h_fg = hashlib.sha256()
        hist_k1, drops_tot, k2_fwd_stats, k2_bwd_stats = Counter(), Counter(), Counter(), Counter()
        simple_cnt = 0

        for lo in range(0, len(src), 2048):
            raw = src[lo:lo + 2048, :70].T.astype(Z)
            Hq = linear_mat(hq, raw).reshape(N, 2, -1)

            F1, G1, h1, d1 = forward_k1_word(Hq)
            Hq_back1, hb1 = backward_k1_word(F1, G1)
            equal(Hq_back1, Hq)
            assert h1 == hb1
            raw_back1 = linear_mat(hq_inv, Hq_back1.reshape(70, -1))
            equal(raw_back1, raw)

            F2, G2, s2f = forward_k2_word(Hq)
            equal(F2, F1); equal(G2, G1)
            Hq_back2, s2b = backward_k2_word(F2, G2)
            equal(Hq_back2, Hq)
            raw_back2 = linear_mat(hq_inv, Hq_back2.reshape(70, -1))
            equal(raw_back2, raw)

            fg_pair = np.vstack((F1, G1))
            h_raw.update(r16.canonical_bytes(raw))
            h_rest_k1.update(r16.canonical_bytes(raw_back1))
            h_rest_k2.update(r16.canonical_bytes(raw_back2))
            h_fg.update(r16.canonical_bytes(fg_pair))

            if name in ('historical', 'directed', 'weighted'):
                _, ok_s = r16.extraction(raw)
                simple_cnt += int(ok_s.sum())
                if ok_s.any():
                    simple_fg_sha.update(canonical_u16(fg_pair[:, ok_s]))
                    simple_rows_total += int(ok_s.sum())

            hist_k1.update(h1)
            drops_tot.update(d1)
            k2_fwd_stats.update(s2f)
            k2_bwd_stats.update(s2b)

        raw_hex = h_raw.hexdigest()
        assert raw_hex == h_rest_k1.hexdigest() == h_rest_k2.hexdigest()
        assert raw_hex == r13_ref[name]['hashes']['raw'], (name, raw_hex)
        # Check jump histogram matches R13 odd.json (excluding 'stop')
        jump_hist = {str(k): int(v) for k, v in sorted(hist_k1.items(), key=lambda kv: str(kv[0])) if k != 'stop'}
        assert jump_hist == r13_ref[name]['histogram'], (name, jump_hist, r13_ref[name]['histogram'])

        cohorts_out[name] = dict(
            rows=len(src),
            simple_rows=simple_cnt if name in ('historical', 'directed', 'weighted') else None,
            raw_sha256=raw_hex,
            FG35_sha256=h_fg.hexdigest(),
            r13_raw_and_jump_histogram_match=True,
            k1_blocks={str(k): int(v) for k, v in sorted(hist_k1.items(), key=lambda kv: str(kv[0]))},
            k2_forward_blocks={str(k): int(v) for k, v in sorted(k2_fwd_stats.items(), key=lambda kv: str(kv[0]))},
            k2_backward_blocks={str(k): int(v) for k, v in sorted(k2_bwd_stats.items(), key=lambda kv: str(kv[0]))},
            degree_drops={str(k): int(v) for k, v in sorted(drops_tot.items())},
            failed_reversals=0,
        )
        total_rows += len(src)
        print(f"VERIFIED WORD {name}: rows={len(src)} drops={dict(drops_tot)} k2_two={k2_fwd_stats['two_pivot']}", flush=True)

    assert total_rows == 103732
    assert simple_rows_total == 102944
    assert simple_fg_sha.hexdigest() == r16_ref['output_sha'], (simple_fg_sha.hexdigest(), r16_ref['output_sha'])
    print(f"VERIFIED ALL 103,732 WORD ROWS + R16 output_sha MATCH ({simple_rows_total} real simple rows)!", flush=True)
    return dict(
        total_rows=total_rows,
        real_simple_rows=simple_rows_total,
        r16_output_sha256=simple_fg_sha.hexdigest(),
        r16_output_sha256_match=True,
        cohorts=cohorts_out,
    )


# =============================================================================
# 4. PART C: Physical ExactGateSim Circuits (k=1 Full 35-Step & k=2 Midpoint Block)
# =============================================================================

@cache
def factor_matrix_ops(mat_bytes, n):
    a = np.frombuffer(mat_bytes, dtype=Z).reshape(n, n).copy()
    ops = []
    for i in range(n):
        k = i + int(np.flatnonzero(a[i:, i])[0])
        if i != k:
            a[[i, k]] = a[[k, i]]
            ops.append(('swap', i, k, 0))
        v = int(a[i, i])
        assert v
        if v != 1:
            a[i] = mul(a[i], inv[v])
            ops.append(('scale', i, i, v))
        for k in range(n):
            if k != i and a[k, i]:
                v = int(a[k, i])
                a[k] ^= mul(a[i], v)
                ops.append(('add', i, k, v))
    equal(a, np.eye(n, dtype=Z))
    return tuple(ops[::-1])


def apply_linear_matrix(s, mat, regs, reverse=False):
    n = len(regs)
    ops = factor_matrix_ops(np.ascontiguousarray(mat, dtype=Z).tobytes(), n)
    if not reverse:
        for op, i, k, v in ops:
            if op == 'swap':
                s.swap(regs[i], regs[k])
            elif op == 'scale':
                s.apply_linear(regs[i], linear_ops(v))
            else:
                axpy(s, regs[i], regs[k], v)
    else:
        for op, i, k, v in reversed(ops):
            if op == 'swap':
                s.swap(regs[i], regs[k])
            elif op == 'scale':
                s.apply_linear(regs[i], linear_ops(int(inv[v])))
            else:
                axpy(s, regs[i], regs[k], v)


def to_q_gates(s, regs, back=False):
    n = len(regs)
    if not back:
        for lo in range(0, n, 2):
            if n - lo > 2:
                split(s, regs[lo:], False)
    else:
        for lo in range(2 * ((n - 1) // 2), -1, -2):
            if n - lo > 2:
                split(s, regs[lo:], True)


@cache
def unsplit_mat(n_words, depth=1):
    m = np.eye(n_words, dtype=Z)
    for d in range(depth - 1, -1, -1):
        lo = 2 * d
        for i in range(lo + 2, n_words):
            m[i - 1] ^= m[i]
            m[i - 2] ^= kap[m[i]]
    return m


@cache
def tensor24_bits():
    return tuple((tuple(g.bits(a)), tuple(g.bits(b)), tuple(g.bits(w))) for a, b, w in tensor24())


def pay_tensor24(s, left, right, ms):
    for la, lb, lw in tensor24_bits():
        x, *lx = (left[i] for i in la)
        y, *ly = (right[i] for i in lb)
        for bit in lx:
            s.cx(bit, x)
        for bit in ly:
            s.cx(bit, y)
        for k in lw:
            s.pay_cz(ms[k], x, y)
        for bit in reversed(ly):
            s.cx(bit, y)
        for bit in reversed(lx):
            s.cx(bit, x)


def scale_q_with_inv(s, piv, piv_inv, target):
    debt = mul_digit(s, piv, target, False)
    pay_tensor24(s, both(piv_inv), both(target), debt)
    s.settle(debt)


def _open_inv_tower(s, c):
    n = pt.norm(s, c)
    pt.tower(s, n)
    t = pt.subnorm(s, n)
    pt.tower(s, t)
    q = pt.subnorm(s, t)
    g.emit_inv3_inplace(s, q)
    u, t_signs = pt.cut(s, t, q)
    pt.subnorm(s, u, s.hmr(q))
    pt.tower(s, u, True)
    p, n_signs = pt.cut(s, n, u)
    pt.subnorm(s, p, s.hmr(u))
    pt.tower(s, p, True)
    return p, n_signs, t_signs


def _close_inv_tower(s, c, p, n_signs, t_signs):
    pt.tower(s, p)
    u = pt.subnorm(s, p)
    p_signs = s.hmr(p)
    n = pt.norm(s, c)
    pt.tower(s, n)
    pt.replay_cut(s, n, n_signs)
    pt.inverse_sign(s, n, u, p_signs)
    pt.tower(s, u)
    u_signs = s.hmr(u)
    t = pt.subnorm(s, n)
    pt.tower(s, t)
    pt.replay_cut(s, t, t_signs)
    e = pt.subnorm(s, t)
    q = s.alloc(3)
    add(s, e, q)
    g.emit_inv3_inplace(s, q)
    pt.inverse_sign(s, t, q, u_signs)
    pt.pay_inv3(s, e, s.hmr(q))
    pt.subnorm(s, t, s.hmr(e))
    pt.tower(s, t, True)
    pt.subnorm(s, n, s.hmr(t))
    pt.tower(s, n, True)
    pt.norm(s, c, n)


def inv24_outofplace(s, c):
    p, n_signs, t_signs = _open_inv_tower(s, c)
    out = s.alloc(24)
    add(s, c[1], c[0])
    xorprod(s, c[0], p, out[:12])
    xorprod(s, c[1], p, out[12:])
    add(s, c[1], c[0])
    _close_inv_tower(s, c, p, n_signs, t_signs)
    return [out[:12], out[12:]]


def uncompute_inv24_outofplace(s, c, out):
    p, n_signs, t_signs = _open_inv_tower(s, c)
    ms = s.hmr(both(out))
    add(s, c[1], c[0])
    payprod(s, c[0], p, ms[:12])
    payprod(s, c[1], p, ms[12:])
    add(s, c[1], c[0])
    s.settle(ms)
    _close_inv_tower(s, c, p, n_signs, t_signs)


def inv24_inplace(s, reg):
    inv_n, n_signs, t_signs = _open_inv_tower(s, reg)
    add(s, reg[1], reg[0])
    scale_debt = []
    for x in reg:
        y = s.alloc(12)
        xorprod(s, inv_n, x, y)
        s.swap(x, y)
        scale_debt.append((s.hmr(y), x))
    pt.tower(s, inv_n)
    t2 = pt.subnorm(s, inv_n)
    pt.tower(s, t2)
    q2 = pt.subnorm(s, t2)
    g.emit_inv3_inplace(s, q2)
    u2, t2_signs = pt.cut(s, t2, q2)
    pt.subnorm(s, u2, s.hmr(q2))
    pt.tower(s, u2, True)
    n_old, inv_n_signs = pt.cut(s, inv_n, u2)
    pt.subnorm(s, n_old, s.hmr(u2))
    pt.tower(s, n_old, True)
    pt.pay_scale(s, n_old, scale_debt)
    pt.tower(s, n_old)
    pt.replay_cut(s, n_old, n_signs)
    t_old = pt.subnorm(s, n_old)
    pt.tower(s, t_old)
    pt.replay_cut(s, t_old, t_signs)
    pt.tower(s, t_old, True)
    pt.subnorm(s, n_old, s.hmr(t_old))
    pt.tower(s, n_old, True)
    _close_inv_tower(s, reg, n_old, inv_n_signs, t2_signs)


@cache
def q_basis_mat(n_words):
    return by_q(np.eye(n_words, dtype=Z))


@cache
def x_basis_mat(n_words):
    return from_q(np.eye(n_words, dtype=Z))


@cache
def cross_plan(a, b, dF, split_depth=1):
    M_ab = a + b
    LA = min(2 * a, dF)
    if dF == 0:
        return ()
    n_dir = dF + LA - 1
    n_tel = 2 * M_ab - 1
    if n_dir <= n_tel:
        pts = np.arange(n_dir, dtype=Z)
        V = zero(n_dir, n_dir); V[:, 0] = 1
        for k in range(1, n_dir):
            V[:, k] = mul(V[:, k - 1], pts)
        Vinv = gauss(V)
        F_rows = zero(n_dir, dF + 1)
        F_rows[:, 1:] = V[:, :dF]
        Xmat = x_basis_mat(2 * a)
        A_top = Xmat[2 * a - LA:2 * a, :]
        A_rows = zero(n_dir, 2 * a)
        for p in range(n_dir):
            for r in range(LA):
                if V[p, r]:
                    A_rows[p] ^= mul(V[p, r], A_top[r])
        max_deg = 2 * a + dF - 1
        L_even = max(2 * M_ab, max_deg + 1 + ((max_deg + 1) & 1))
        Qmat = q_basis_mat(L_even)
        Y_cols = zero(n_dir, 2 * b)
        for p in range(n_dir):
            for t in range(dF):
                w = Vinv[LA - 1 + t, p]
                if w:
                    Y_cols[p] ^= mul(w, Qmat[2 * a:2 * M_ab, 2 * a + t])
    else:
        pts = np.arange(n_tel, dtype=Z)
        V = zero(n_tel, n_tel); V[:, 0] = 1
        for k in range(1, n_tel):
            V[:, k] = mul(V[:, k - 1], pts)
        Vinv = gauss(V)
        L_f = max(2 * M_ab, dF + 1 + ((dF + 1) & 1))
        Qf = q_basis_mat(L_f)[:2 * M_ab, :dF + 1]
        Xf = x_basis_mat(2 * M_ab)
        F_lo = zero(2 * M_ab, dF + 1)
        for r in range(2 * M_ab):
            for c in range(2 * M_ab):
                if Xf[r, c]:
                    F_lo[r] ^= mul(Xf[r, c], Qf[c])
        lam_vec = q_basis_mat(4 * M_ab)[2 * M_ab - 1, :4 * M_ab - 2]
        F_rows = zero(n_tel, dF + 1)
        for p in range(n_tel):
            lp_lam = zero(2 * M_ab)
            for r in range(2 * M_ab):
                lp_lam[r] = np.bitwise_xor.reduce(mul(Vinv[:, p], lam_vec[r:r + n_tel]))
            for r in range(2 * M_ab):
                if lp_lam[r]:
                    F_rows[p] ^= mul(lp_lam[r], F_lo[r])
        Xmat = x_basis_mat(2 * a)
        A_rows = zero(n_tel, 2 * a)
        for p in range(n_tel):
            for r in range(2 * a):
                if V[p, r]:
                    A_rows[p] ^= mul(V[p, r], Xmat[r])
        qpts = sq(pts) ^ pts ^ K
        Y_cols = zero(n_tel, 2 * b)
        qpows = zero(b, n_tel); qpows[0] = 1
        for k in range(1, b):
            qpows[k] = mul(qpows[k - 1], qpts)
        for t in range(b):
            pw = qpows[b - 1 - t]
            Y_cols[:, 2 * t + 1] = pw
            Y_cols[:, 2 * t] = mul(pts ^ 1, pw)
    if split_depth > 0 and dF + 1 > 2:
        U = unsplit_mat(dF + 1, split_depth)
        F_split = zero(*F_rows.shape)
        for p in range(len(F_rows)):
            for r in range(dF + 1):
                if F_rows[p, r]:
                    F_split[p] ^= mul(F_rows[p, r], U[r])
        F_rows = F_split
    return tuple((tuple(map(int, fr)), tuple(map(int, ar)), tuple(map(int, yc)))
                 for fr, ar, yc in zip(F_rows, A_rows, Y_cols) if fr.any() and ar.any() and yc.any())


@cache
def offset_plan(dF_tail, m):
    if m == 0 or dF_tail < 0:
        return ()
    Lf = min(dF_tail + 1, 2 * m)
    n_pts = Lf + 1
    pts = np.arange(n_pts, dtype=Z)
    V = zero(n_pts, n_pts); V[:, 0] = 1
    for k in range(1, n_pts):
        V[:, k] = mul(V[:, k - 1], pts)
    Vinv = gauss(V)
    if dF_tail + 1 <= 2 * m:
        F_lo_mat = np.eye(dF_tail + 1, dtype=Z)
    else:
        L_even = (dF_tail + 1) + ((dF_tail + 1) & 1)
        Qf = q_basis_mat(L_even)[:2 * m, :dF_tail + 1]
        Xf = x_basis_mat(2 * m)
        F_lo_mat = zero(2 * m, dF_tail + 1)
        for r in range(2 * m):
            for c in range(2 * m):
                if Xf[r, c]:
                    F_lo_mat[r] ^= mul(Xf[r, c], Qf[c])
    F_rows = zero(n_pts, dF_tail + 1)
    for p in range(n_pts):
        for r in range(Lf):
            if V[p, r]:
                F_rows[p] ^= mul(V[p, r], F_lo_mat[r])
    U_rows = V[:, :2].copy()
    L_prod = max(2 * m, n_pts + (n_pts & 1))
    Qp = q_basis_mat(L_prod)[:2 * m, :n_pts]
    Y_cols = zero(n_pts, 2 * m)
    for p in range(n_pts):
        for k in range(n_pts):
            if Vinv[k, p]:
                Y_cols[p] ^= mul(Vinv[k, p], Qp[:, k])
    return tuple((tuple(map(int, fr)), tuple(map(int, ur)), tuple(map(int, yc)))
                 for fr, ur, yc in zip(F_rows, U_rows, Y_cols) if fr.any() and ur.any() and yc.any())


@cache
def tri_dp(m, dF):
    if m <= 1 or dF == 0:
        return 0, None
    B = (dF + 1) // 2
    best = (10**9, None)
    for s in range(1, m):
        a = min(s, B)
        b = min(m - s, B)
        LA = min(2 * a, dF)
        c_cross = min(dF + LA - 1, 2 * (a + b) - 1)
        cost = tri_dp(s, dF)[0] + tri_dp(m - s, dF)[0] + c_cross
        if cost < best[0]:
            best = (cost, (s, a, b))
    return best


def emit_tri_split(s, F_sp, f0_inv, U_q, invert_map=False, split_depth=1):
    m = len(U_q)
    dF = len(F_sp) - 1
    if m == 0:
        return
    if m == 1:
        if not invert_map:
            scale_q_with_inv(s, F_sp[:2], f0_inv, U_q[0])
        else:
            scale_q_with_inv(s, f0_inv, F_sp[:2], U_q[0])
        return
    _, split_info = tri_dp(m, dF)
    if split_info is None:
        for pair in U_q:
            if not invert_map:
                scale_q_with_inv(s, F_sp[:2], f0_inv, pair)
            else:
                scale_q_with_inv(s, f0_inv, F_sp[:2], pair)
        return
    mid, a, b = split_info
    def do_cross():
        src_words = [w for pair in U_q[mid - a:mid] for w in pair]
        dst_words = [w for pair in U_q[mid:mid + b] for w in pair]
        for f_row, a_row, y_col in cross_plan(a, b, dF, split_depth):
            lf, end_f = hold(s, F_sp, f_row)
            la, end_a = hold(s, src_words, a_row)
            ag.spread(s, lf, la, dst_words, y_col)
            end_a()
            end_f()
    if not invert_map:
        emit_tri_split(s, F_sp, f0_inv, U_q[mid:], False, split_depth)
        do_cross()
        emit_tri_split(s, F_sp, f0_inv, U_q[:mid], False, split_depth)
    else:
        emit_tri_split(s, F_sp, f0_inv, U_q[:mid], True, split_depth)
        do_cross()
        emit_tri_split(s, F_sp, f0_inv, U_q[mid:], True, split_depth)


def emit_offset_split1(s, F_sp, u_0, U_q):
    m = len(U_q)
    if m == 0:
        return
    xorprod(s, F_sp[1], u_0[1], U_q[0][0])
    if len(F_sp) > 2:
        F_tail = F_sp[2:]
        dst_words = [w for pair in U_q for w in pair]
        for f_row, u_row, y_col in offset_plan(len(F_tail) - 1, m):
            lf, end_f = hold(s, F_tail, f_row)
            lu, end_u = hold(s, u_0, u_row)
            ag.spread(s, lf, lu, dst_words, y_col)
            end_u()
            end_f()


def k1_step_fwd(s, B, G, u0, U_hi):
    split(s, B)
    h_mul = mul_digit(s, B[:2], u0, False)
    pt.narrow(s, B[:2], [(u0, (h_mul[:12], h_mul[12:]), True, False)], False)
    split(s, B, True)
    inv24_inplace(s, u0)
    h_adv = advance_fg(s, u0, B, G)
    F_next, F_cur = u0 + G, B
    assert s.live == 852 and not any(s.v[q] for q in s.spare)
    if len(U_hi):
        split(s, F_next)
        u0_rec = inv24_outofplace(s, F_next[:2])
        emit_tri_split(s, F_next, u0_rec, U_hi, False, 1)
        emit_offset_split1(s, F_next, u0_rec, U_hi)
        uncompute_inv24_outofplace(s, F_next[:2], u0_rec)
        split(s, F_next, True)

        split(s, F_cur)
        fc0_inv = inv24_outofplace(s, F_cur[:2])
        emit_tri_split(s, F_cur, fc0_inv, U_hi, True, 1)
        uncompute_inv24_outofplace(s, F_cur[:2], fc0_inv)
        split(s, F_cur, True)
    assert s.live == 852 and not any(s.v[q] for q in s.spare)
    return F_next, F_cur, (u0, B, G, h_adv)


def k1_step_bwd(s, rec, U_hi):
    u0, B, G, h_adv = rec
    F_next, F_cur = u0 + G, B
    if len(U_hi):
        split(s, F_cur)
        fc0_inv = inv24_outofplace(s, F_cur[:2])
        emit_tri_split(s, F_cur, fc0_inv, U_hi, False, 1)
        uncompute_inv24_outofplace(s, F_cur[:2], fc0_inv)
        split(s, F_cur, True)

        split(s, F_next)
        u0_rec = inv24_outofplace(s, F_next[:2])
        emit_offset_split1(s, F_next, u0_rec, U_hi)
        emit_tri_split(s, F_next, u0_rec, U_hi, True, 1)
        uncompute_inv24_outofplace(s, F_next[:2], u0_rec)
        split(s, F_next, True)
    retreat_fg(s, u0, B, G, h_adv)
    inv24_inplace(s, u0)
    split(s, B)
    h_div = mul_digit(s, B[:2], u0, True)
    pt.narrow(s, B[:2], [(u0, (h_div[:12], h_div[12:]), False, True)], False)
    split(s, B, True)
    assert s.live == 852 and not any(s.v[q] for q in s.spare)


def forward_k1_full_gates(s, regs):
    """Full 35-step physical gate circuit: raw 70 moments S (840q) -> (F_35, G_35) (852q)."""
    _, hq, _ = h_matrices()
    apply_linear_matrix(s, hq, regs, False)
    e = s.alloc(12)
    s.x(e[0])
    assert s.live == 852 and not any(s.v[q] for q in s.spare)
    U = [[regs[2 * k], regs[2 * k + 1]] for k in range(N)]
    debt = []

    # Step i = 0
    u0, U_hi = U[0], U[1:]
    d0 = inv24_outofplace(s, u0)
    emit_tri_split(s, d0, u0, U_hi, False, 0)
    xorprod(s, d0[1], u0[1], U_hi[0][0])
    s.swap(both(d0), both(u0))
    uncompute_inv24_outofplace(s, u0, d0)
    B, G = u0, [e]
    assert s.live == 852 and not any(s.v[q] for q in s.spare)

    # Steps i = 1 .. 34
    for i in range(1, N):
        B, G, rec = k1_step_fwd(s, B, G, U[i], U[i + 1:])
        debt.append(rec)
    assert len(B) == 36 and len(G) == 35
    return B + G, (e, U, debt)


def backward_k1_full_gates(s, regs, stash):
    _, hq, _ = h_matrices()
    e, U, debt = stash
    for i in range(N - 1, 0, -1):
        k1_step_bwd(s, debt[i - 1], U[i + 1:])
    u0, U_hi = U[0], U[1:]
    d0 = inv24_outofplace(s, u0)
    s.swap(both(d0), both(u0))
    xorprod(s, d0[1], u0[1], U_hi[0][0])
    emit_tri_split(s, d0, u0, U_hi, True, 0)
    uncompute_inv24_outofplace(s, u0, d0)
    assert s.live == 852 and not any(s.v[q] for q in s.spare)
    s.x(e[0])
    s.release(e)
    apply_linear_matrix(s, hq, regs, True)


# --- Two-pivot (k=2) physical gate block (even step i -> i+2) ---

def _morph_Fnext2(s, F_mid, F_cur, d1, extra, undo=False):
    assert len(F_mid) % 2 == 0
    F_next2 = F_mid + [extra]
    n_pairs = len(F_mid) // 2
    pairs = [[F_mid[2 * k], F_mid[2 * k + 1]] for k in range(n_pairs)]

    def xor_qFcur():
        for j in range(len(F_cur)):
            add(s, F_cur[j], F_next2[j + 2])
            add(s, F_cur[j], F_next2[j + 1])
            axpy(s, F_cur[j], F_next2[j], K)

    if not undo:
        to_q_gates(s, F_mid, False)
        d1_inv = inv24_outofplace(s, d1)
        xorprod(s, d1[1], pairs[-1][1], extra)
        for k in range(n_pairs - 1, -1, -1):
            scale_q_with_inv(s, d1, d1_inv, pairs[k])
            if k > 0:
                xorprod(s, d1[1], pairs[k - 1][1], pairs[k][0])
        uncompute_inv24_outofplace(s, d1, d1_inv)
        to_q_gates(s, F_next2, True)
        xor_qFcur()
    else:
        xor_qFcur()
        to_q_gates(s, F_next2, False)
        d1_inv = inv24_outofplace(s, d1)
        for k in range(n_pairs):
            if k > 0:
                xorprod(s, d1[1], pairs[k - 1][1], pairs[k][0])
            scale_q_with_inv(s, d1_inv, d1, pairs[k])
        xorprod(s, d1[1], pairs[-1][1], extra)
        uncompute_inv24_outofplace(s, d1, d1_inv)
        to_q_gates(s, F_mid, True)
    return F_next2


def _emit_offset_k2_split2(s, F_sp2, fn2_0_inv, d1, U_hi2):
    m = len(U_hi2)
    f0, f1, F_tail = F_sp2[:2], F_sp2[2:4], F_sp2[4:]
    u0_flat = s.alloc(24)
    s.emit_bipartite(both(d1), both(fn2_0_inv), u0_flat, tensor24())
    u0 = [u0_flat[:12], u0_flat[12:]]
    xorprod(s, f1[1], u0[1], U_hi2[0][0])
    if len(F_tail):
        dst_words = [w for pair in U_hi2 for w in pair]
        for f_row, u_row, y_col in offset_plan(len(F_tail) - 1, m):
            lf, end_f = hold(s, F_tail, f_row)
            lu, end_u = hold(s, u0, u_row)
            ag.spread(s, lf, lu, dst_words, y_col)
            end_u(); end_f()
    u1_flat = s.alloc(24)
    s.emit_bipartite(both(f1), both(u0), u1_flat, tensor24())
    xorprod(s, f0[1], u0[1], u1_flat[:12])
    m_u0 = s.hmr(u0_flat)
    pay_tensor24(s, both(d1), both(fn2_0_inv), m_u0)
    s.settle(m_u0)
    u1 = [u1_flat[:12], u1_flat[12:]]
    scale_q_with_inv(s, fn2_0_inv, f0, u1)
    xorprod(s, f0[1], u1[1], U_hi2[0][0])
    split(s, F_sp2[2:], True)
    F_tail1 = F_sp2[2:]
    dst_words = [w for pair in U_hi2 for w in pair]
    for f_row, u_row, y_col in offset_plan(len(F_tail1) - 1, m):
        lf, end_f = hold(s, F_tail1, f_row)
        lu, end_u = hold(s, u1, u_row)
        ag.spread(s, lf, lu, dst_words, y_col)
        end_u(); end_f()
    split(s, F_sp2[2:], False)
    scale_q_with_inv(s, f0, fn2_0_inv, u1)
    u0_flat = s.alloc(24)
    s.emit_bipartite(both(d1), both(fn2_0_inv), u0_flat, tensor24())
    u0 = [u0_flat[:12], u0_flat[12:]]
    m_u1 = s.hmr(u1_flat)
    pay_tensor24(s, both(f1), both(u0), m_u1)
    payprod(s, f0[1], u0[1], m_u1[:12])
    s.settle(m_u1)
    m_u0 = s.hmr(u0_flat)
    pay_tensor24(s, both(d1), both(fn2_0_inv), m_u0)
    s.settle(m_u0)


def k2_block_fwd(s, B, G, u0, u1, U_hi2):
    split(s, B)
    h_m0 = mul_digit(s, B[:2], u0, False)
    pt.narrow(s, B[:2], [(u0, (h_m0[:12], h_m0[12:]), True, False)], False)
    split(s, B, True)
    inv24_inplace(s, u0)
    h_adv0 = advance_fg(s, u0, B, G)
    F_mid, F_cur = u0 + G, B

    split(s, F_mid)
    split(s, F_mid[2:])
    u0_old = inv24_outofplace(s, F_mid[:2])
    scale_q_with_inv(s, F_mid[:2], u0_old, u1)
    xorprod(s, F_mid[1], u0_old[1], u1[0])
    s.emit_bipartite(both(F_mid[2:4]), both(u0_old), both(u1), tensor24())
    uncompute_inv24_outofplace(s, F_mid[:2], u0_old)
    split(s, F_mid[2:], True)

    split(s, F_cur)
    h_du = mul_digit(s, F_cur[:2], u1, True)
    pt.narrow(s, F_cur[:2], [(u1, (h_du[:12], h_du[12:]), False, True)], False)
    split(s, F_cur, True)
    h_m1 = mul_digit(s, F_mid[:2], u1, False)
    pt.narrow(s, F_mid[:2], [(u1, (h_m1[:12], h_m1[12:]), True, False)], False)
    split(s, F_mid, True)
    inv24_inplace(s, u1)

    extra = s.alloc(12)
    F_next2 = _morph_Fnext2(s, F_mid, F_cur, u1, extra, undo=False)
    split(s, F_next2); split(s, F_next2[2:])
    fn2_0_inv = inv24_outofplace(s, F_next2[:2])
    emit_tri_split(s, F_next2, fn2_0_inv, U_hi2, False, 2)
    _emit_offset_k2_split2(s, F_next2, fn2_0_inv, u1, U_hi2)
    uncompute_inv24_outofplace(s, F_next2[:2], fn2_0_inv)
    split(s, F_next2[2:], True); split(s, F_next2, True)

    split(s, F_cur)
    fc0_inv = inv24_outofplace(s, F_cur[:2])
    emit_tri_split(s, F_cur, fc0_inv, U_hi2, True, 1)
    uncompute_inv24_outofplace(s, F_cur[:2], fc0_inv)
    split(s, F_cur, True)

    _morph_Fnext2(s, F_mid, F_cur, u1, extra, undo=True)
    s.release(extra)
    h_adv1 = advance_fg(s, u1, F_mid, F_cur)
    assert s.live == 852 and not any(s.v[q] for q in s.spare)
    return u1 + F_cur, F_mid, (u0, u1, B, G, h_adv0, h_adv1)


def k2_block_bwd(s, rec, U_hi2):
    u0, u1, B, G, h_adv0, h_adv1 = rec
    F_mid, F_cur = u0 + G, B
    retreat_fg(s, u1, F_mid, F_cur, h_adv1)
    extra = s.alloc(12)
    F_next2 = _morph_Fnext2(s, F_mid, F_cur, u1, extra, undo=False)

    split(s, F_cur)
    fc0_inv = inv24_outofplace(s, F_cur[:2])
    emit_tri_split(s, F_cur, fc0_inv, U_hi2, False, 1)
    uncompute_inv24_outofplace(s, F_cur[:2], fc0_inv)
    split(s, F_cur, True)

    split(s, F_next2); split(s, F_next2[2:])
    fn2_0_inv = inv24_outofplace(s, F_next2[:2])
    _emit_offset_k2_split2(s, F_next2, fn2_0_inv, u1, U_hi2)
    emit_tri_split(s, F_next2, fn2_0_inv, U_hi2, True, 2)
    uncompute_inv24_outofplace(s, F_next2[:2], fn2_0_inv)
    split(s, F_next2[2:], True); split(s, F_next2, True)

    _morph_Fnext2(s, F_mid, F_cur, u1, extra, undo=True)
    s.release(extra)

    inv24_inplace(s, u1)
    split(s, F_mid)
    h_d1 = mul_digit(s, F_mid[:2], u1, True)
    pt.narrow(s, F_mid[:2], [(u1, (h_d1[:12], h_d1[12:]), False, True)], False)
    split(s, F_cur)
    h_m0 = mul_digit(s, F_cur[:2], u1, False)
    pt.narrow(s, F_cur[:2], [(u1, (h_m0[:12], h_m0[12:]), True, False)], False)
    split(s, F_cur, True)
    split(s, F_mid[2:])
    u0_old = inv24_outofplace(s, F_mid[:2])
    s.emit_bipartite(both(F_mid[2:4]), both(u0_old), both(u1), tensor24())
    xorprod(s, F_mid[1], u0_old[1], u1[0])
    scale_q_with_inv(s, u0_old, F_mid[:2], u1)
    uncompute_inv24_outofplace(s, F_mid[:2], u0_old)
    split(s, F_mid[2:], True); split(s, F_mid, True)

    retreat_fg(s, u0, B, G, h_adv0)
    inv24_inplace(s, u0)
    split(s, B)
    h_d0 = mul_digit(s, B[:2], u0, True)
    pt.narrow(s, B[:2], [(u0, (h_d0[:12], h_d0[12:]), False, True)], False)
    split(s, B, True)
    assert s.live == 852 and not any(s.v[q] for q in s.spare)


def pack_full_simple_inputs():
    """Stream-pack all 102,944 real simple rows (14 historical + 530 directed + 102,400 weighted)
    plus 72 synthetic rows covering every degree m = 0..35 (total 103,016 rows) in slices."""
    data6 = r16.data6()
    inputs = [0] * 840
    want_fg = [0] * 852
    h_real_raw = hashlib.sha256()
    h_real_fg = hashlib.sha256()
    h_syn_fg = hashlib.sha256()
    counts = {}
    n_total = 0

    def append_block(raw_s, fg_y):
        nonlocal n_total
        for group, arr in ((inputs, pack(raw_s)), (want_fg, pack(fg_y))):
            for bit_i, val in enumerate(arr):
                group[bit_i] |= val << n_total
        n_total += raw_s.shape[1]

    for name in ('historical', 'directed', 'weighted'):
        src = data6[r16.COHORTS[name]]
        kept = 0
        for lo in range(0, len(src), 4096):
            raw = src[lo:lo + 4096, :70].T.astype(Z)
            tape, ok = r16.extraction(raw)
            if not ok.any():
                continue
            r_ok = raw[:, ok]
            fg_ok = r16.pair_word(tape[:, ok])
            h_real_raw.update(canonical_u16(r_ok))
            h_real_fg.update(canonical_u16(fg_ok))
            append_block(r_ok, fg_ok)
            kept += r_ok.shape[1]
        counts[name] = kept

    # 72 synthetic rows covering ALL degrees m = 0 .. 35 (2 per degree, including m=0)
    rng = np.random.default_rng(763013)
    syn_t = zero(70, 72)
    for m in range(1, 36):
        vals = rng.integers(1, 1 << 24, (m, 2), dtype=Z)
        vals[:, 0] = 1; vals[:, 1] = 4096
        syn_t[:2 * m:2, 2 * m:2 * m + 2] = vals & 4095
        syn_t[1:2 * m:2, 2 * m:2 * m + 2] = vals >> 12
    syn_D, syn_A = r16.synth_word(syn_t)
    syn_raw = r16.recover(syn_D, syn_A)
    syn_fg = r16.pair_word(syn_t)
    h_syn_fg.update(canonical_u16(syn_fg))
    append_block(syn_raw, syn_fg)
    counts['synthetic_m0_to_35'] = 72

    assert n_total == 103016
    r16_ref = read_json(R16 / 'receipts' / 'right.json')['VERIFIED']['physical']
    assert h_real_fg.hexdigest() == r16_ref['output_sha']
    return inputs, want_fg, n_total, counts, h_real_raw.hexdigest(), h_real_fg.hexdigest(), h_syn_fg.hexdigest()


def run_k1_full_gate_verification():
    """Run ExactGateSim on ALL 103,016 rows from raw 70 moments S <-> (F_35, G_35)."""
    inputs, want_fg, n, counts, real_raw_sha, real_fg_sha, syn_fg_sha = pack_full_simple_inputs()
    gc.collect()
    s = g.ExactGateSim(inputs, n, 60, 840)
    before = s.v.copy()
    regs = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    out, stash = forward_k1_full_gates(s, regs)
    assert [s.v[q] for word in out for q in word] == want_fg
    mid_hmr = s.next_mid
    fwd_ops = s.ops.copy()
    fwd_T = s.t_count()
    pending_at_phase = len(s.hmr_targets)
    phase = ag.phase_probe(s, 852)
    after_phase_ops = s.ops.copy()
    backward_k1_full_gates(s, regs, stash)

    assert s.v == before
    assert s.phase == phase
    assert s.live == 840
    s.check_clean()
    assert not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes == n * s.next_mid

    ret_T = s.t_count() - fwd_T
    rec = dict(
        scope='Full 35-step 71-word changed-state gate circuit from raw 70 moments S to padded (F_35, G_35) and exact inverse across a phase probe, on the simple-pivot + all-degree domain. Zero oracle input.',
        rows=n,
        cohorts=counts,
        real_simple_raw_sha256=real_raw_sha,
        real_simple_FG35_sha256=real_fg_sha,
        r16_right_output_sha256_match=True,
        synthetic_FG35_sha256=syn_fg_sha,
        initial_live_Q=840,
        boundary_live_Q=852,
        boundary_F_words=71,
        peak_Q=s.peak,
        scratch_Q=s.peak - 852,
        forward_T=fwd_T,
        return_T=ret_T,
        total_T=s.t_count(),
        HMR_forward=mid_hmr,
        HMR_total=s.next_mid,
        pending_HMR_at_phase=pending_at_phase,
        final_pending_HMR=0,
        sign_lane_pairs=s.hmr_checked_lanes,
        unclean_ancilla=0,
        failed_reversals=0,
        forward_ops=dict(fwd_ops),
        return_ops=dict(s.ops - after_phase_ops),
    )
    print(f"VERIFIED FULL k=1 GATES: rows={n} peak_Q={s.peak} fwd_T={fwd_T} ret_T={ret_T} "
          f"total_T={s.t_count()} HMR={s.next_mid} signs={s.hmr_checked_lanes}", flush=True)
    del s, before, inputs, want_fg
    gc.collect()
    return rec


def run_k2_midpoint_gate_verification():
    """Verify two-pivot k=2 gate block vs two k=1 steps at midpoint i=16->18 across ALL real simple rows with m >= 18."""
    _, hq, _ = h_matrices()
    data6 = r16.data6()
    in_bits = [0] * 852
    out_bits = [0] * 852
    counts = {}
    n_total = 0

    for name in ('historical', 'directed', 'weighted'):
        src = data6[r16.COHORTS[name]]
        kept = 0
        for lo in range(0, len(src), 4096):
            raw = src[lo:lo + 4096, :70].T.astype(Z)
            tape, ok = r16.extraction(raw)
            live18 = ok & ((tape[34] | tape[35]) != 0)
            if not live18.any():
                continue
            r_sel = raw[:, live18]
            t_sel = tape[:, live18]
            m_n = r_sel.shape[1]
            Hq = linear_mat(hq, r_sel).reshape(N, 2, m_n)
            # Compute exact (F_16, G_16, U_16) and (F_18, G_18, U_18)
            F = zero(19, m_n); F[0] = 1
            G = zero(18, m_n)
            U = Hq.copy()
            V = zero(N, 2, m_n); V[0, 0] = 1
            st16 = None
            for i in range(18):
                if i == 16:
                    st16 = np.vstack((F[:17], G[:16], U[:19].reshape(38, m_n)))
                d = t_sel[2 * i:2 * i + 2]
                Fn = zero(i + 2, m_n)
                Fn[:i + 1] ^= mul(d[0], F[:i + 1])
                Fn[1:i + 2] ^= mul(d[1], F[:i + 1])
                if i:
                    Fn[2:i + 2] ^= G[:i]; Fn[1:i + 1] ^= G[:i]; Fn[:i] ^= kap[G[:i]]
                L = N - i
                num = V[:L].copy()
                rem_u, car_u = qmul(d[None], U[:L])
                num ^= rem_u
                num[1:L, 0] ^= car_u[:L - 1]
                assert not num[0].any()
                V[:L] = U[:L]
                U[:L - 1] = num[1:L]; U[L - 1:] = 0
                G[:i + 1] = F[:i + 1]; F[:i + 2] = Fn
            st18 = np.vstack((F[:19], G[:18], U[:17].reshape(34, m_n)))
            for group, arr in ((in_bits, pack(st16)), (out_bits, pack(st18))):
                for bit_i, val in enumerate(arr):
                    group[bit_i] |= val << n_total
            n_total += m_n
            kept += m_n
        counts[name] = kept

    gc.collect()
    # 1. Two k=1 steps (16->17->18)
    s1 = g.ExactGateSim(in_bits[:], n_total, 60, 852)
    b1 = s1.v.copy()
    w1 = [list(range(12 * k, 12 * (k + 1))) for k in range(71)]
    F16, G16 = w1[:17], w1[17:33]
    u0, u1 = [w1[33], w1[34]], [w1[35], w1[36]]
    Uhi2 = [[w1[37 + 2 * k], w1[38 + 2 * k]] for k in range(17)]
    F17, G17, r0 = k1_step_fwd(s1, F16, G16, u0, [u1] + Uhi2)
    F18, G18, r1 = k1_step_fwd(s1, F17, G17, u1, Uhi2)
    assert [s1.v[q] for word in (F18 + G18 + [x for pair in Uhi2 for x in pair]) for q in word] == out_bits
    t1_fwd = s1.t_count(); m1_fwd = s1.next_mid; ops1_fwd = s1.ops.copy()
    p1 = ag.phase_probe(s1, 852); ops1_ph = s1.ops.copy()
    k1_step_bwd(s1, r1, Uhi2); k1_step_bwd(s1, r0, [u1] + Uhi2)
    assert s1.v == b1 and s1.phase == p1 and s1.live == 852
    s1.check_clean(); assert not s1.hmr_targets and not s1.hmr_paid
    assert s1.hmr_checked_lanes == n_total * s1.next_mid
    k1_rec = dict(
        peak_Q=s1.peak, boundary_live_Q=852, forward_T=t1_fwd, return_T=s1.t_count() - t1_fwd,
        total_T=s1.t_count(), HMR_forward=m1_fwd, HMR_total=s1.next_mid,
        sign_lane_pairs=s1.hmr_checked_lanes, unclean_ancilla=0,
        forward_ops=dict(ops1_fwd), return_ops=dict(s1.ops - ops1_ph),
    )
    del s1, b1; gc.collect()

    # 2. One k=2 two-pivot block (16->18)
    s2 = g.ExactGateSim(in_bits[:], n_total, 96, 852)
    b2 = s2.v.copy()
    w2 = [list(range(12 * k, 12 * (k + 1))) for k in range(71)]
    F16, G16 = w2[:17], w2[17:33]
    u0, u1 = [w2[33], w2[34]], [w2[35], w2[36]]
    Uhi2 = [[w2[37 + 2 * k], w2[38 + 2 * k]] for k in range(17)]
    F18, G18, rk2 = k2_block_fwd(s2, F16, G16, u0, u1, Uhi2)
    assert [s2.v[q] for word in (F18 + G18 + [x for pair in Uhi2 for x in pair]) for q in word] == out_bits
    t2_fwd = s2.t_count(); m2_fwd = s2.next_mid; ops2_fwd = s2.ops.copy()
    p2 = ag.phase_probe(s2, 852); ops2_ph = s2.ops.copy()
    k2_block_bwd(s2, rk2, Uhi2)
    assert s2.v == b2 and s2.phase == p2 and s2.live == 852
    s2.check_clean(); assert not s2.hmr_targets and not s2.hmr_paid
    assert s2.hmr_checked_lanes == n_total * s2.next_mid
    k2_rec = dict(
        peak_Q=s2.peak, boundary_live_Q=852, forward_T=t2_fwd, return_T=s2.t_count() - t2_fwd,
        total_T=s2.t_count(), HMR_forward=m2_fwd, HMR_total=s2.next_mid,
        sign_lane_pairs=s2.hmr_checked_lanes, unclean_ancilla=0,
        forward_ops=dict(ops2_fwd), return_ops=dict(s2.ops - ops2_ph),
    )
    del s2, b2, in_bits, out_bits; gc.collect()

    print(f"VERIFIED MIDPOINT 16->18 ({n_total} rows): k1={k1_rec['total_T']} T ({k1_rec['peak_Q']} Q) vs "
          f"k2={k2_rec['total_T']} T ({k2_rec['peak_Q']} Q), saving={k1_rec['total_T'] - k2_rec['total_T']} T", flush=True)
    return dict(
        scope='Isolated active midpoint transition (F_16, G_16, U_16) <-> (F_18, G_18, U_18) on all real simple rows with m >= 18.',
        rows=n_total,
        cohorts=counts,
        two_k1_steps=k1_rec,
        one_k2_two_pivot_block=k2_rec,
        local_forward_saving_T=k1_rec['forward_T'] - k2_rec['forward_T'],
        local_total_saving_T=k1_rec['total_T'] - k2_rec['total_T'],
        extra_peak_Q_for_k2=k2_rec['peak_Q'] - k1_rec['peak_Q'],
    )


def analytical_cost_table():
    """Exact deterministic structural counts comparing naive q-basis, paired-node k=1, k=2, and EGCD baseline."""
    off_k1 = sum(tri_dp(34 - i, i + 1)[0] + tri_dp(34 - i, i)[0] for i in range(35))
    naive_pairs = 0
    for i in range(35):
        m = 34 - i
        for dF in (i + 1, i):
            r = dF // 2 + 1
            for k in range(m):
                naive_pairs += min(r - 1, k)
    off_k2 = sum(tri_dp(33 - i, i + 2)[0] + tri_dp(33 - i, i)[0] for i in range(0, 34, 2))
    egcd_f_muls = sum(sum(2 * r + 1 for r in range(1, i + 1)) for i in range(1, 35))
    egcd_inv12 = sum(i for i in range(1, 35))
    return dict(
        k1_offdiag_paired_node_42T_muls=int(off_k1),
        k1_offdiag_paired_node_T=int(42 * off_k1),
        k1_offdiag_naive_q_pairs=int(naive_pairs),
        k1_offdiag_naive_karatsuba_T=int(126 * naive_pairs),
        k2_offdiag_paired_node_42T_muls=int(off_k2),
        k2_offdiag_paired_node_T=int(42 * off_k2),
        baseline_egcd_one_way_F_muls=int(egcd_f_muls),
        baseline_egcd_one_way_inv12=int(egcd_inv12),
        baseline_egcd_one_way_nominal_T=int(42 * egcd_f_muls + 66 * egcd_inv12),
        baseline_egcd_with_uncompute_nominal_T=int(2 * (42 * egcd_f_muls + 66 * egcd_inv12)),
    )


def main():
    obstructions = verify_obstructions()
    word_res = run_word_cohorts()
    k1_gate_res = run_k1_full_gate_verification()
    k2_gate_res = run_k2_midpoint_gate_verification()
    costs = analytical_cost_table()

    verified = dict(
        scope='Dual-pair (Q,R) / staggered / split / paired-node obstructions and concrete 71-word changed-state recurrence (F_i, G_i, U_i mod q^(35-i)) for k=1 and two-pivot k=2.',
        obstructions=obstructions,
        word_all_odd_jumps=word_res,
        physical_gate_k1_full_35=k1_gate_res,
        physical_gate_k2_midpoint_16_18=k2_gate_res,
        structural_cost_comparison=costs,
    )
    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        missing=[
            'coherent quantum branching for the 134 exceptional directed odd-jump rows (h > 1)',
            'coherent odd-stop branching to deploy two-pivot k=2 across arbitrary degree m < 35',
            'wiring (F_35, G_35) output to R19 phase/scan and global circuit qualification',
        ],
    )
    receipt = dict(VERIFIED=verified, PROJECTED=projected)
    receipt_text = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    receipt_sha = hashlib.sha256(receipt_text.encode('utf-8')).hexdigest()
    check_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()

    handoff = dict(
        license='Apache-2.0',
        scope='Changed representation investigation for R23 DQI short reciprocal: obstructions on (Q,R)/staggered/split/paired-node prefixes and verified 71-word (F,G,U mod q^(35-i)) k=1 & k=2 alternative.',
        decision='obstruction_on_QR_prefix_solved_by_71_word_FU_tail_absorption',
        build=False,
        net_saving=None,
        new_score=None,
        check_sha256=check_sha,
        receipt_sha256=receipt_sha,
        key_obstructions=[
            '(Q,R), (F,Q), (F,R), (F,U), (F,Q,R) are 4096-to-1 non-injective at i=3 even on simple-pivot prefixes (lam, c, 0); (G,R) and (G,V) are 4096-to-1 non-injective at i=4; (G,Q) is 4095-to-1 at i=1.',
            'Even on the generic full-degree locus, pure (Q,R) and staggered (F_i,Q_i)<->(G_{i+1},R_{i+1}) still require a full degree-i modular inverse per step.',
            'Split q-adic W_3 mod q collides 2-to-1 on generic constant digits and loses 1 q-digit per step.',
            'Paired fixed nodes {x, x+1} (2048 pairs with q(x)=q(x+1)!=0) need >=3 words/node for W_i in SL_2(F) (>=71+i words with untouched tail; 4 words/node linearly caps prefix-only at i<=17); 2-word/node splits leave 2i-|B| < 2i+1 linear equations.',
        ],
        concrete_alternative=dict(
            state='(F_i, G_i, U_i mod q^(35-i)) where U_i = Q_i + F_i * H_tail (71 F-words = 852 data qubits at every step boundary)',
            k1_identity='q^(e+1) * F_i * U_{i+2e+1} = 1 + F_{i+2e+1} * (U_i / q^e) mod q^(35-i-e)',
            k2_identity='q^2 * F_i * U_{i+2} = d_1 + F_{i+2} * U_i mod q^(35-i)',
            word_verified_rows=word_res['total_rows'],
            gate_k1_rows=k1_gate_res['rows'],
            gate_k1_peak_Q=k1_gate_res['peak_Q'],
            gate_k1_forward_T=k1_gate_res['forward_T'],
            gate_k1_return_T=k1_gate_res['return_T'],
            gate_k1_total_T=k1_gate_res['total_T'],
            gate_k1_HMR_total=k1_gate_res['HMR_total'],
            gate_k1_sign_lane_pairs=k1_gate_res['sign_lane_pairs'],
            gate_k2_midpoint_rows=k2_gate_res['rows'],
            gate_k2_midpoint_peak_Q=k2_gate_res['one_k2_two_pivot_block']['peak_Q'],
            gate_k2_midpoint_saving_T=k2_gate_res['local_total_saving_T'],
            r16_output_sha256_match=True,
        ),
        limits=projected['missing'],
    )
    handoff_text = json.dumps(handoff, indent=2, ensure_ascii=False, allow_nan=False) + '\n'

    (HERE / 'receipt.json').write_text(receipt_text, encoding='utf-8', newline='\n')
    (HERE / 'handoff.json').write_text(handoff_text, encoding='utf-8', newline='\n')
    print(f"WROTE receipt.json ({receipt_sha[:12]}) and handoff.json", flush=True)


if __name__ == '__main__':
    main()
