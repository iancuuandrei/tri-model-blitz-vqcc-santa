# SPDX-License-Identifier: Apache-2.0
r"""Clean-room in-place central-coefficient-to-polynomial splice at Q <= 889.

Public fixed Google VQCC DQI bounded-distance Reed-Solomon benchmark only.
Run from neon_splice with:
    python -I -B ..\guard.py check.py

Provenance of read-only helpers (Apache-2.0):
- GF(4096) arithmetic, data6/COHORTS memmaps: free_width_arch_11/chair/fold.py
- ExactGateSim, phase_probe, measurement: free_width_arch_01/chair/pivot.py via R13/head.py
- GF(4096) tower inversion (rcpt/unrcpt) & 6-bit norm helpers:
  free_width_arch_03/chair/pivot_scale.py, free_width_arch_04/astra_pivot/check.py
- 24-bit tensor product, flip, norm, narrow/wide helpers:
  free_width_arch_11/max_pair24/check.py, free_width_arch_12/chair/digit.py,
  free_width_arch_13/chair/head.py
- Natural-order polynomial synthesis (advance, evalmul, split, adjustment) and odd blocks:
  free_width_arch_13/chair/first_column.py, odd.py, blocks.py;
  free_width_arch_16/chair/right.py, reciprocal.py

Original clean-room contributions in this module:
1. Full word-level verification of the R22 numerator-free central-discrepancy identity
   C_{i,k} = sum_{j=0}^i F_j^2 Z_{i+k-2j} and F'(t) = C_block(t)^(-1) F(t) mod t^(e+1)
   with exact reversal on all 103,732 benchmark inputs (including all odd jumps e >= 1).
2. Rigorous verification of the Projective Scaling Rigidity identities and the
   telescoping norm recurrence pi_{m+1} = pi_m * N(C_m) (including zero extension).
3. Zero-clear partial-tower division `scale_inv12_clean` stopping at GF(64)
   (36 + 72*k T, saving 6 T/clock at k=2 and 36 T at k=1 with 0-T tower uncompute).
4. Complete 35-clock physical gate splice C_{0..34,0} <-> (F^(35), G^(35)) at peak 888 Q
   combining `scale_inv12_clean` (321 T) on clocks 2..34 and adjacent-clock shared
   norm at Clock 1 -> 0 (-144 T), totaling 78,312 T (-1,872 T vs 80,184 T baseline).
5. Isolated h=3 (e=1) odd-jump central-block gate splice (0, C_{i,1}, C_{i,2}) <-> (F', G')
   at peak <= 888 Q with shared F_0 inverse norm and shared d_0^2 return (-255 T/jump).
"""
from pathlib import Path
from collections import Counter
from functools import cache
import gc
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R13 = LAB / 'free_width_arch_13'
R16 = LAB / 'free_width_arch_16'

sys.path.insert(0, str(R13 / 'chair'))
sys.path.insert(0, str(R16 / 'chair'))
import head as hd
import right as rt
import odd as od
import reciprocal as rc
from pivot import inv_into
from pivot_scale import norm_on, norm_off


def _load_r13_blocks():
    path = R13 / 'chair' / 'blocks.py'
    spec = importlib.util.spec_from_file_location('r13_blocks_readonly', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bk = _load_r13_blocks()

mul, sq, inv = hd.mul, hd.sq, hd.I
K = 2048
kap = mul(K, np.arange(4096, dtype=np.int32))


def rev(x):
    return np.stack((x[..., 0, :] ^ x[..., 1, :], x[..., 1, :]), axis=-2)


def times(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ kap[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), axis=-2)


def square(x):
    r = sq(x[..., 1, :])
    return np.stack((sq(x[..., 0, :]) ^ kap[r], r), axis=-2)


def norm_k(x):
    a, b = x[..., 0, :], x[..., 1, :]
    return sq(a) ^ mul(a, b) ^ kap[sq(b)]


def reciprocal(x):
    return mul(rev(x), inv[norm_k(x)][..., None, :])


def prod_t(x, y):
    z = np.zeros((len(x) + len(y) - 1, 2, x.shape[-1]), dtype=np.int32)
    for i, v in enumerate(x):
        z[i:i + len(y)] ^= times(v, y)
    return z


@cache
def t_basis(deg):
    one_p_t = np.array([[1, 0], [1, 0]], dtype=np.int32)
    th_p_t = np.array([[0, 1], [1, 1]], dtype=np.int32)

    def pmul1(a, b):
        res = np.zeros((len(a) + len(b) - 1, 2), dtype=np.int32)
        for i in range(len(a)):
            for j in range(len(b)):
                ac = int(mul(a[i, 0], b[j, 0]))
                bd = int(mul(a[i, 1], b[j, 1]))
                res[i + j, 0] ^= ac ^ int(kap[bd])
                res[i + j, 1] ^= ac ^ int(mul(a[i, 0] ^ a[i, 1], b[j, 0] ^ b[j, 1]))
        return res

    p_one = [np.array([[1, 0]], dtype=np.int32)]
    p_th = [np.array([[1, 0]], dtype=np.int32)]
    for _ in range(deg):
        p_one.append(pmul1(p_one[-1], one_p_t))
        p_th.append(pmul1(p_th[-1], th_p_t))
    B = np.zeros((deg + 1, deg + 1, 2), dtype=np.int32)
    for r in range(deg + 1):
        B[r] = pmul1(p_one[deg - r], p_th[r])
    return B


def t_coords_of_X_poly(poly_x, deg):
    B = t_basis(deg)
    lanes = poly_x.shape[1]
    out = np.zeros((deg + 1, 2, lanes), dtype=np.int32)
    for r in range(deg + 1):
        for j in range(deg + 1):
            c0 = int(B[r, j, 0])
            c1 = int(B[r, j, 1])
            if c0:
                out[j, 0] ^= mul(c0, poly_x[r])
            if c1:
                out[j, 1] ^= mul(c1, poly_x[r])
    return out


def inv_series_t(c, order):
    out = np.zeros_like(c[:order])
    u = reciprocal(c[0])
    out[0] = u
    for k in range(1, order):
        acc = np.zeros((2, c.shape[-1]), dtype=np.int32)
        for j in range(1, k + 1):
            acc ^= times(c[j], out[k - j])
        out[k] = times(u, acc)
    return out


def run_brief_batch(raw):
    """Execute R22 central-discrepancy recurrence directly from raw 70 moments.
    Verifies:
    - C_{i,k} = sum_{j=0}^i F_j^2 Z_{i+k-2j}
    - Exact truncation absorption C_block(t) * F'(t) = F(t) mod t^(e+1)
    - Exact agreement with R16 balanced (F, G) and exact complete reversal to moments
    - Exact telescoping norm relations pi_{m+1} = pi_m * N(C_m) and N(C_m) = N(F_0) * pi_{m+1}
    """
    lanes = raw.shape[1]
    S = hd.br.change(hd.br.basis('input', 70), raw).reshape(35, 2, lanes)

    def get_Z(idx):
        return S[idx] if idx >= 0 else rev(S[-idx - 1])

    F = np.zeros((36, 2, lanes), dtype=np.int32)
    G = np.zeros((35, 2, lanes), dtype=np.int32)
    F[0, 0] = 1
    pos = np.zeros(lanes, dtype=np.int32)
    C0_tape = np.zeros((35, 2, lanes), dtype=np.int32)
    d_tape = np.zeros((35, 2, lanes), dtype=np.int32)
    spans = Counter()
    absorption_checks = 0
    telescoping_checks = 0

    for i in range(35):
        act = np.flatnonzero(pos == i)
        if not len(act):
            continue
        L = 35 - i
        F_cur = F[:i + 1, :, act]
        F2 = square(F_cur)

        def compute_Ck(k_val, sub_idx):
            acc = np.zeros((2, len(sub_idx)), dtype=np.int32)
            act_sub = act[sub_idx]
            for j in range(i + 1):
                idx = i + k_val - 2 * j
                if -35 <= idx < 35:
                    acc ^= times(F2[j, :, sub_idx].T, get_Z(idx)[:, act_sub])
            return acc

        # Lazily find first nonzero k = e (evaluates k>0 only for zero-C0 lanes!)
        e_arr = np.full(len(act), L, dtype=np.int32)
        c0_all = np.zeros((2, len(act)), dtype=np.int32)
        rem_idx = np.arange(len(act))
        first_nz_vals = {}
        for k_val in range(L):
            if not len(rem_idx):
                break
            ck = compute_Ck(k_val, rem_idx)
            if k_val == 0:
                c0_all = ck
            hit = ck.any(axis=0)
            if hit.any():
                hit_pos = rem_idx[hit]
                e_arr[hit_pos] = k_val
                if k_val > 0:
                    first_nz_vals[k_val] = (hit_pos, ck[:, hit])
            rem_idx = rem_idx[~hit]
        for e in np.unique(e_arr):
            e_int = int(e)
            sel = np.flatnonzero(e_arr == e_int)
            cols = act[sel]
            if e_int == L:
                # Trailing zeros: apply (F, G) -> (t G, F) for all remaining 35 - i clocks
                f_cur = F[:i + 1, :, cols].copy()
                g_cur = G[:i, :, cols].copy() if i > 0 else np.zeros((0, 2, len(cols)), dtype=np.int32)
                for step in range(i, 35):
                    nu_m = norm_k(f_cur[0])
                    pi_m = inv[nu_m]
                    f_next = np.zeros((step + 2, 2, len(cols)), dtype=np.int32)
                    if step > 0:
                        f_next[1:step + 1] = g_cur
                    nu_next = norm_k(f_next[0])
                    pi_next = inv[nu_next]
                    assert not pi_next.any() and not mul(nu_m, pi_next).any()
                    telescoping_checks += len(cols)
                    g_cur = f_cur
                    f_cur = f_next
                F[:, :, cols] = f_cur
                G[:, :, cols] = g_cur
                pos[cols] = 35
                continue
            h = 2 * e_int + 1
            assert i + h <= 35
            spans[h] += len(cols)
            if e_int == 0:
                c_block = c0_all[:, sel][None, :, :]
            else:
                c_block = np.zeros((e_int + 1, 2, len(sel)), dtype=np.int32)
                hit_pos, first_ck = first_nz_vals[e_int]
                assert np.array_equal(hit_pos, sel)
                c_block[0] = first_ck
                for off in range(1, e_int + 1):
                    c_block[off] = compute_Ck(e_int + off, sel)
            d_low = inv_series_t(c_block, e_int + 1)
            d_poly = np.concatenate((d_low, rev(d_low[::-1])), axis=0)
            f_old = F[:i + 1, :, cols].copy()
            g_old = G[:i, :, cols].copy() if i > 0 else np.zeros((0, 2, len(cols)), dtype=np.int32)
            f_new = prod_t(d_poly, f_old)
            if i > 0:
                f_new[e_int + 1:e_int + 1 + i] ^= g_old
            lhs = prod_t(c_block, f_new[:e_int + 1])[:e_int + 1]
            rhs = np.zeros((e_int + 1, 2, len(cols)), dtype=np.int32)
            w_copy = min(e_int + 1, len(f_old))
            rhs[:w_copy] = f_old[:w_copy]
            assert np.array_equal(lhs, rhs)
            absorption_checks += len(cols)
            if e_int == 0:
                C0_tape[i][:, cols] = c_block[0]
                d_tape[i][:, cols] = d_low[0]
                nu_m = norm_k(f_old[0])
                nu_next = norm_k(f_new[0])
                nc = norm_k(c_block[0])
                pi_m, pi_next = inv[nu_m], inv[nu_next]
                assert np.array_equal(pi_next, mul(pi_m, nc))
                assert np.array_equal(nc, mul(nu_m, pi_next))
                telescoping_checks += len(cols)
            g_new = np.zeros((i + h, 2, len(cols)), dtype=np.int32)
            g_new[e_int:e_int + i + 1] = f_old
            F[:i + h + 1, :, cols] = f_new
            G[:i + h, :, cols] = g_new
            pos[cols] = i + h

    # Verify against R16 balanced (F, G) and complete word reversal (only F, G enter restore!)
    tape_ref, spans_ref, deg_ref = od.all_digits(raw)
    assert spans == spans_ref
    F_bal, G_bal = rc.balanced(tape_ref)
    assert np.array_equal(F, t_coords_of_X_poly(F_bal, 35))
    assert np.array_equal(G, t_coords_of_X_poly(G_bal, 34))
    tape_rec, raw_rec, D_rec, A_rec, h_rec = rc.restore(F_bal, G_bal)
    assert np.array_equal(tape_rec, tape_ref)
    assert np.array_equal(raw_rec, raw)
    assert np.array_equal(h_rec, 35 - deg_ref)

    t_simple, ok = hd.extraction(raw)
    ok_idx = np.flatnonzero(ok)
    if len(ok_idx):
        d_ref = t_simple[:, ok_idx].reshape(35, 2, len(ok_idx))
        assert np.array_equal(d_tape[:, :, ok_idx], d_ref)
        assert np.array_equal(reciprocal(C0_tape[:, :, ok_idx]), d_ref)
        # Also verify exact agreement with R16 right.py pair_word on simple subset
        fg_pair = rt.pair_word(t_simple[:, ok_idx])
        assert np.array_equal(fg_pair[:36], F_bal[:, ok_idx])
        assert np.array_equal(fg_pair[36:], G_bal[:, ok_idx])

    return {
        'C0_simple': C0_tape[:, :, ok_idx].reshape(70, len(ok_idx)),
        'FG_simple': np.vstack((F_bal[:, ok_idx], G_bal[:, ok_idx])),
        'ok_mask': ok,
        'deg_ref': deg_ref,
        'spans': spans,
        'deg_sum': int(deg_ref.sum()),
        'absorption_checks': absorption_checks,
        'telescoping_checks': telescoping_checks,
    }


def verify_projective_rigidity(raw):
    """Numerically verify the three projective scaling regimes on real simple rows
    and confirm the exact algebraic obstruction equations."""
    lanes = raw.shape[1]
    S = hd.br.change(hd.br.basis('input', 70), raw).reshape(35, 2, lanes)
    t_simple, ok = hd.extraction(raw)
    assert ok.all()
    C0_true = reciprocal(t_simple.reshape(35, 2, lanes))
    # Build unscaled F^(i), G^(i) for i=0..35 on rows with deg == 35
    full = np.flatnonzero(C0_true.any(axis=1).all(axis=0))
    assert len(full) > 0
    S = S[:, :, full]
    C0_true = C0_true[:, :, full]
    m_lanes = len(full)

    def get_Z(idx):
        return S[idx] if idx >= 0 else rev(S[-idx - 1])

    def central_C0(F_poly, i):
        F2 = square(F_poly)
        acc = np.zeros((2, m_lanes), dtype=np.int32)
        for j in range(i + 1):
            acc ^= times(F2[j], get_Z(i - 2 * j))
        return acc

    # Unscaled reference sequence
    F_u = np.ones((1, 2, m_lanes), dtype=np.int32)
    F_u[0, 1] = 0
    G_u = np.zeros((0, 2, m_lanes), dtype=np.int32)

    # Regime A: Division-free forward A_i = 1, Gamma_i = 1, B_i = N(C_hat_i) / N(C_hat_{i-1})
    F_a, G_a = F_u.copy(), G_u.copy()
    sig_a = np.ones(m_lanes, dtype=np.int32)
    tau_a = np.ones(m_lanes, dtype=np.int32)
    delta_a = np.ones(m_lanes, dtype=np.int32)

    # Regime B: Norm-1 normalization N(F_hat_0^(i)) = 1, sigma_i = N(F_0^(i))^(-1/2), Gamma_i = 1
    F_b, G_b = F_u.copy(), G_u.copy()
    sig_b = np.ones(m_lanes, dtype=np.int32)
    tau_b = np.ones(m_lanes, dtype=np.int32)

    # Regime C: Constant scale lambda = N(C_0) for i >= 1 (A_i = lambda^2 / N(C_hat_i) for i >= 1)
    F_c, G_c = F_u.copy(), G_u.copy()
    lam_c = norm_k(C0_true[0])
    lam_c2 = sq(lam_c)

    b_nonunit_a = 0
    b_nonunit_b = 0
    lam2_nonunit_c = 0

    for i in range(35):
        # Unscaled step
        Ci = central_C0(F_u, i)
        assert np.array_equal(Ci, C0_true[i])
        di = reciprocal(Ci)
        Di = np.stack((di, rev(di)), axis=0)
        F_u_next = prod_t(Di, F_u)
        if i > 0:
            F_u_next[1:1 + i] ^= G_u
        G_u_next = F_u.copy()

        # Regime A: A_i = 1, Gamma_i = 1, B_i = N(C_hat_i) / delta_i
        Ci_a = central_C0(F_a, i)
        assert np.array_equal(Ci_a, mul(sq(sig_a)[None, :], Ci))
        nCi_a = norm_k(Ci_a)
        B_a = mul(nCi_a, inv[delta_a])
        if i >= 1:
            b_nonunit_a += int(np.any(B_a != 1))
        D_tilde_a = np.stack((rev(Ci_a), Ci_a), axis=0)
        F_a_next = prod_t(D_tilde_a, F_a)
        if i > 0:
            F_a_next[1:1 + i] ^= mul(B_a[None, None, :], G_a)
        G_a_next = F_a.copy()
        sig_a_next = mul(nCi_a, inv[sig_a])
        tau_a_next = sig_a.copy()
        delta_a_next = nCi_a.copy()
        assert np.array_equal(mul(sig_a_next, tau_a_next), delta_a_next)
        assert np.array_equal(F_a_next, mul(sig_a_next[None, None, :], F_u_next))
        assert np.array_equal(G_a_next, mul(tau_a_next[None, None, :], G_u_next))

        # Regime B: Norm-1 normalization N(F_hat_0) = 1 (using GF(4096) linear sqrt)
        Ci_b = central_C0(F_b, i)
        nCi_b = norm_k(Ci_b)
        sqrt_nCi_b = hd.ref.sqrt_table[nCi_b]
        A_b = inv[sqrt_nCi_b]
        sig_b_next = mul(sqrt_nCi_b, inv[sig_b])
        tau_b_next = sig_b.copy()
        B_b = mul(sig_b_next, inv[tau_b])
        if i >= 1:
            b_nonunit_b += int(np.any(B_b != 1))
        d_b = mul(A_b[None, :], rev(Ci_b))
        D_b = np.stack((d_b, rev(d_b)), axis=0)
        F_b_next = prod_t(D_b, F_b)
        if i > 0:
            F_b_next[1:1 + i] ^= mul(B_b[None, None, :], G_b)
        G_b_next = F_b.copy()
        assert np.all(norm_k(F_b_next[0]) == 1)
        assert np.array_equal(F_b_next, mul(sig_b_next[None, None, :], F_u_next))

        # Regime C: sigma_0=1, sigma_i = lam_c (i>=1), tau_1=1, tau_i = lam_c (i>=2)
        Ci_c = central_C0(F_c, i)
        if i == 0:
            # Zero-division clock 0: F_c^(1) = bar(C_0) + C_0 t = N(C_0) F^(1)
            F_c_next = np.stack((rev(Ci_c), Ci_c), axis=0)
            G_c_next = F_c.copy()
        else:
            # Clock i >= 1: A_i = lam_c^2 / N(Ci_c) requires lam_c^2 factor!
            assert np.array_equal(Ci_c, mul(lam_c2[None, :], Ci))
            if i >= 2:
                lam2_nonunit_c += int(np.any(lam_c2 != 1))
            A_c = mul(lam_c2, inv[norm_k(Ci_c)])
            d_c = mul(A_c[None, :], rev(Ci_c))
            D_c = np.stack((d_c, rev(d_c)), axis=0)
            F_c_next = prod_t(D_c, F_c)
            B_c = lam_c if i == 1 else np.ones(m_lanes, dtype=np.int32)
            F_c_next[1:1 + i] ^= mul(B_c[None, None, :], G_c)
            G_c_next = F_c.copy()
        assert np.array_equal(F_c_next, mul(lam_c[None, None, :], F_u_next))

        F_u, G_u = F_u_next, G_u_next
        F_a, G_a, sig_a, tau_a, delta_a = F_a_next, G_a_next, sig_a_next, tau_a_next, delta_a_next
        F_b, G_b, sig_b, tau_b = F_b_next, G_b_next, sig_b_next, tau_b_next
        F_c, G_c = F_c_next, G_c_next

    assert b_nonunit_a == 34 and b_nonunit_b == 34 and lam2_nonunit_c == 33
    return {
        'full_degree_rows_tested': int(m_lanes),
        'regime_A_division_free_clocks_with_nonunit_B': b_nonunit_a,
        'regime_B_norm1_clocks_with_nonunit_B': b_nonunit_b,
        'regime_C_constant_scale_clocks_with_quadratic_factor': lam2_nonunit_c,
        'extra_T_for_B_ne_1_on_G_both_dirs': 84 * sum(range(1, 35)),
        'extra_T_for_constant_scale_quadratic_factor': 33 * 42,
        'unique_scale_free_fixed_point': 'sigma_i = tau_i = 1 (Delta_i = 1)',
    }


def scale_inv12_clean(s, x, targets):
    """In-place targets[j] <- x^(-1) * targets[j] (with 0^(-1)=0) keeping x intact.
    Factors x^(-1) = bar(x) / N_{12/6}(x) over GF(64)[w], keeps the 6-bit norm tower
    live at +24 qubits over live(including x) (peak 888 Q <= 889 Q), and uncomputes
    the entire tower with 0 T gates. Cost: 36 + 72*len(targets) T.
    """
    t0 = s.t_count()
    basis = hd.g.quad_basis(12)
    s.apply_linear(x, basis['to_ops'])
    hd.add(s, x[6:], x[:6])
    s.apply_linear(x, basis['from_ops'])
    debts = []
    for reg in targets:
        y = s.alloc(12)
        hd.xorprod(s, x, reg, y)
        s.swap(reg, y)
        debts.append((reg, s.hmr(y)))
    s.apply_linear(x, basis['to_ops'])
    hd.add(s, x[6:], x[:6])
    s.apply_linear(x, basis['from_ops'])
    n6 = norm_on(s, x, 12)
    inv6, drop = inv_into(s, n6)
    for reg in targets:
        s.apply_linear(reg, basis['to_ops'])
        for half in (reg[:6], reg[6:]):
            y6 = s.alloc(6)
            hd.xorprod(s, inv6, half, y6)
            s.swap(half, y6)
            ms6 = s.hmr(y6)
            hd.payprod(s, n6, half, ms6)
            s.settle(ms6)
        s.apply_linear(reg, basis['from_ops'])
    drop()
    norm_off(s, x, n6)
    for reg, ms in debts:
        hd.payprod(s, x, reg, ms)
        s.settle(ms)
    assert s.t_count() - t0 == 36 + 72 * len(targets)


def splice_forward(s, regs):
    """35-clock in-place C_{0..34,0} -> (F^(35), G^(35)) at peak 888 Q <= 889 Q."""
    start = len(s.hmr_targets)
    e = s.alloc(12)
    s.x(e[0])
    d0 = regs[:2]
    debt_c0 = hd.flip(s, d0)
    B, G = d0, [e]
    book = [(d0, debt_c0)]
    for m in range(1, 35):
        c = regs[2 * m:2 * m + 2]
        dc = hd.flip(s, c)
        dd = rt.advance(s, c, B, G)
        book.append((c, B, G, dc, dd))
        B, G = c + G, B
        rt.no_scratch(s)
    assert len(B) == 36 and len(G) == 35
    assert len(s.hmr_targets) == start + 24 + 34 * 48
    return B + G, (e, book)


def splice_return(s, stash, mode='optimized'):
    """Return (F^(35), G^(35)) -> C_{0..34,0} at peak 888 Q <= 889 Q.
    - 'baseline':  pt.narrow (372 T) + unflip (228 T) -> 45,618 T return (80,184 T total)
    - 'wide':      make/clear (327 T) + unflip (228 T) -> 44,088 T return (78,654 T total)
    - 'optimized': scale_inv12_clean (321 T) on m=2..34 + shared Clock 1/0 norm (-144 T)
                   -> 43,746 T return (78,312 T total, saving 1,872 T vs baseline)
    """
    e, book = stash
    d0, debt_c0 = book[0]
    for m in range(34, 0, -1):
        c, B, G, dc, dd = book[m]
        A = c + G
        rt.split(s, B)
        unit = B[:2]
        rt.split(s, A)
        for row, t in zip(rt.adjustment(m), G, strict=True):
            for v, x in zip(row, c, strict=True):
                if v:
                    rt.axpy(s, x, t, v)
        if mode == 'baseline':
            h = hd.mul_digit(s, unit, c, True)
            hd.pt.narrow(s, unit, [(c, (h[:12], h[12:]), False, True)], False)
            hd.pt.pay(s, dd, hd.both(c))
            rt.split(s, B, True)
            rt.evalmul(s, c, B, G, True)
            hd.flip(s, c, dc)
            rt.no_scratch(s)
        elif mode == 'wide':
            h = hd.mul_digit(s, unit, c, True)
            n0 = hd.pt.norm(s, unit)
            p0 = hd.make(s, n0, False)
            for reg in c:
                hd.scale(s, n0, p0, reg, True)
            s.pay_bipartite_hmr(hd.both(unit), hd.both(c), h, hd.tensor())
            s.settle(h)
            hd.pt.pay(s, dd, hd.both(c))
            hd.clear(s, n0, p0, False)
            hd.pt.norm(s, unit, n0)
            rt.split(s, B, True)
            rt.evalmul(s, c, B, G, True)
            hd.flip(s, c, dc)
            rt.no_scratch(s)
        elif mode == 'optimized':
            h = hd.mul_digit(s, unit, c, True)
            n0 = hd.pt.norm(s, unit)
            if m == 1:
                p0 = hd.make(s, n0, False)
                for reg in c:
                    hd.scale(s, n0, p0, reg, True)
                s.pay_bipartite_hmr(hd.both(unit), hd.both(c), h, hd.tensor())
                s.settle(h)
                hd.pt.pay(s, dd, hd.both(c))
                rt.split(s, B, True)
                rt.evalmul(s, c, B, G, True)
                s.x(e[0])
                s.release(e)
                for reg in d0:
                    hd.scale(s, n0, p0, reg, True)
                hd.add(s, d0[1], d0[0])
                hd.clear(s, p0, n0, False)
                hd.pt.norm(s, d0, p0)
                hd.pt.pay(s, debt_c0, hd.both(d0))
                hd.flip(s, c, dc)
                assert s.live == 840 and all(not s.v[i] for i in s.spare)
            else:
                scale_inv12_clean(s, n0, c)
                s.pay_bipartite_hmr(hd.both(unit), hd.both(c), h, hd.tensor())
                s.settle(h)
                hd.pt.pay(s, dd, hd.both(c))
                hd.pt.norm(s, unit, n0)
                rt.split(s, B, True)
                rt.evalmul(s, c, B, G, True)
                hd.flip(s, c, dc)
                rt.no_scratch(s)
        else:
            raise ValueError(mode)
    if mode != 'optimized':
        s.x(e[0])
        s.release(e)
        hd.flip(s, d0, debt_c0)
        assert s.live == 840 and all(not s.v[i] for i in s.spare)


def run_gate_splice_sliced(C_rows, FG_rows, mode='optimized', chunk=51472):
    """Run ExactGateSim in deterministic slices to keep commit < 295 MB / RSS < 400 MB."""
    total_rows = len(C_rows)
    h_in = hashlib.sha256()
    h_out = hashlib.sha256()
    agg = None
    total_signs = 0
    for lo in range(0, total_rows, chunk):
        hi = min(lo + chunk, total_rows)
        c_sl = C_rows[lo:hi]
        fg_sl = FG_rows[lo:hi]
        n = len(c_sl)
        h_in.update(np.ascontiguousarray(c_sl, dtype='<u2').tobytes())
        h_out.update(np.ascontiguousarray(fg_sl, dtype='<u2').tobytes())
        s = hd.g.ExactGateSim(hd.pack(c_sl.T.astype(np.int32)), n, 49, 840)
        before = s.v.copy()
        regs = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
        out, stash = splice_forward(s, regs)
        hd.equal(s, out, fg_sl.T.astype(np.int32))
        mid = s.next_mid
        ops = s.ops.copy()
        fwd_T = s.t_count()
        pending = len(s.hmr_targets)
        phase = hd.ag.phase_probe(s, 852)
        after = s.ops.copy()
        splice_return(s, stash, mode=mode)
        rec = hd.ag.measurement(s, before, phase, ops, mid, n, fwd_T, s.t_count() - fwd_T, after)
        assert rec['failed_values'] == 0 and rec['failed_phases'] == 0 and rec['unclean_scratch'] == 0
        assert rec['peak_Q'] == 888
        total_signs += rec['sign_lane_pairs']
        summary_rec = {
            'peak_Q': rec['peak_Q'],
            'forward_T': rec['forward_T'],
            'return_T': rec['return_T'],
            'total_T': rec['forward_T'] + rec['return_T'],
            'HMR_forward': rec['HMR_forward'],
            'HMR_return': rec['HMR_return'],
            'pending_at_phase': pending,
            'forward_ops': rec['forward_ops'],
            'return_ops': rec['return_ops'],
        }
        if agg is None:
            agg = summary_rec
        else:
            assert agg == summary_rec
        del s, before, out, stash, phase, rec
        gc.collect()
    agg.update({
        'mode': mode,
        'rows': total_rows,
        'slices': (total_rows + chunk - 1) // chunk,
        'sign_lane_pairs': total_signs,
        'failed_values': 0,
        'failed_phases': 0,
        'unclean_scratch': 0,
        'input_sha': h_in.hexdigest(),
        'output_sha': h_out.hexdigest(),
    })
    return agg


def h3_forward(s, F, G, Z, c0, c1):
    """Isolated h=3 (e=1) odd-jump splice from central block (0, C_{i,1}, C_{i,2})."""
    dc0 = hd.flip(s, c0)
    hd.lift24(s, c0, False)
    hc1 = hd.mul_digit(s, c0, c1, False)
    hd.lift24(s, c0, True)
    hd.conjugated(s, c0, c1)
    old = bk.open_step(s, F, G, Z, c0 + c1)
    return dc0, hc1, old


def h3_return(s, F, G, Z, c0, c1, stash):
    """Return of h=3 odd jump with shared p0 = 1/N(F_0) and shared flip(c0, second=c1)."""
    dc0, hc1, old = stash
    r = len(G)
    d = c0 + c1
    bk.grid(s, Z + F, 1, False)
    if r:
        bk.grid(s, d + G, 2, False)
        for row, t in zip(bk.adjustment_many(r, 2), G, strict=True):
            for v, x in zip(row, d, strict=True):
                if v:
                    rt.axpy(s, x, t, v)
        extra = max(0, 4 - len(F))
        pad = F + Z[:extra]
        bk.grid(s, pad, 2, False)
        h0 = hd.mul_digit(s, pad[:2], c0, True)
        n0 = hd.pt.norm(s, pad[:2])
        p0 = hd.make(s, n0, False)
        for reg in c0:
            hd.scale(s, n0, p0, reg, True)
        s.pay_bipartite_hmr(hd.both(pad[:2]), hd.both(c0), h0, hd.tensor())
        s.settle(h0)
        hd.pt.norm(s, pad[:2], n0)
        s.emit_bipartite(hd.both(pad[2:4]), hd.both(c0), hd.both(c1), hd.tensor())
        hd.xorprod(s, pad[1], c0[1], c1[0])
        h1 = hd.mul_digit(s, pad[:2], c1, True)
        n0 = hd.pt.norm(s, pad[:2])
        for reg in c1:
            hd.scale(s, n0, p0, reg, True)
        s.pay_bipartite_hmr(hd.both(pad[:2]), hd.both(c1), h1, hd.tensor())
        s.settle(h1)
        hd.clear(s, n0, p0, False)
        hd.pt.norm(s, pad[:2], n0)
        bk.grid(s, pad, 2, True)
        bk.grid(s, d, 2, True)
        hd.pt.pay(s, old, sum(d, []))
        bk.multiply(s, F, d, G, 2)
        bk.grid(s, d, 2, False)
    else:
        bk.grid(s, d, 2, False)
    hd.conjugated(s, c0, c1)
    hd.flip(s, c0, dc0, c1)
    hd.pt.pay(s, hc1, hd.both(c1))


def run_h3_central_blocks(raw_directed, raw_holdout):
    """Gate-verify isolated h=3 central-block splice on all 57 directed + 6 holdout h=3 jumps."""
    blocks_h3 = {}
    counts_by_source = {}
    for label, raw in (('directed', raw_directed), ('missed_draws', raw_holdout)):
        t_all, _, m_all = od.all_digits(raw)
        ends, _ = od.marks(t_all)
        n_tot = len(m_all)
        F_arr = hd.blank(36, n_tot)
        G_arr = hd.blank(35, n_tot)
        F_arr[0] = 1
        found = 0
        for j in range(35):
            for v, loc in rc.indexed(ends[j]):
                if not v:
                    loc = loc[m_all[loc] <= j]
                    if not len(loc):
                        continue
                    a = F_arr[:j + 1, loc].copy()
                    F_arr[:j + 2, loc] = hd.br.timesq(G_arr[:j, loc])
                    G_arr[:j + 1, loc] = a
                else:
                    e = v - 1
                    k = j - 2 * e
                    digit_q = t_all[2 * (j - e):2 * (j + 1), loc]
                    d_poly = od.decode(digit_q)
                    a, b = F_arr[:k + 1, loc].copy(), G_arr[:k, loc].copy()
                    if e == 1:
                        u0, u1 = digit_q[:2], digit_q[2:4]
                        d0 = u0
                        d1 = u1 ^ rev(d0)
                        c0 = reciprocal(d0)
                        c1 = times(square(c0), d1)
                        blocks_h3.setdefault(k, []).append(
                            np.vstack((a, b, hd.blank(2, len(loc)), c0, c1)).T.astype(np.uint16)
                        )
                        found += len(loc)
                    F_arr[:j + 2, loc] = hd.br.prod(d_poly, a) ^ hd.br.timesq(b, e + 1)
                    G_arr[:j + 1, loc] = hd.br.timesq(a, e)
        counts_by_source[label] = found

    assert counts_by_source['directed'] == 57 and counts_by_source['missed_draws'] == 6
    max_Q = 0
    total_rows = 0
    total_signs = 0
    per_r = {}
    for r, parts in sorted(blocks_h3.items()):
        arr = np.vstack(parts)
        v = arr.T.astype(np.int32)
        n = len(arr)
        F_in, G_in = v[:r + 1], v[r + 1:2 * r + 1]
        c0_in, c1_in = v[-4:-2], v[-2:]
        d0_in = reciprocal(c0_in)
        d1_in = times(square(d0_in), c1_in)
        u_q = np.vstack((d0_in, d1_in ^ rev(d0_in)))
        goal = np.vstack((hd.br.prod(F_in, od.decode(u_q)) ^ hd.br.timesq(G_in, 2), hd.br.timesq(F_in, 1)))
        spectator = [((1 << n) - 1) // 3] * ((71 - len(v)) * 12)
        start = hd.pack(v) + spectator
        s = hd.g.ExactGateSim(start, n, 37, 852)
        before = s.v.copy()
        w = [list(range(12 * i, 12 * (i + 1))) for i in range(len(v))]
        F_w, G_w, Z_w = w[:r + 1], w[r + 1:2 * r + 1], w[2 * r + 1:-4]
        c0_w, c1_w = w[-4:-2], w[-2:]
        stash = h3_forward(s, F_w, G_w, Z_w, c0_w, c1_w)
        hd.equal(s, c0_w + c1_w + G_w + Z_w + F_w, goal)
        rt.no_scratch(s)
        assert s.v[12 * len(v):852] == before[12 * len(v):852]
        mid = s.next_mid
        ops = s.ops.copy()
        fwd_T = s.t_count()
        pending = len(s.hmr_targets)
        phase = hd.ag.phase_probe(s, 852)
        after = s.ops.copy()
        h3_return(s, F_w, G_w, Z_w, c0_w, c1_w, stash)
        rec = hd.ag.measurement(s, before, phase, ops, mid, n, fwd_T, s.t_count() - fwd_T, after)
        assert rec['failed_values'] == 0 and rec['failed_phases'] == 0 and rec['unclean_scratch'] == 0
        assert rec['peak_Q'] <= 888
        exp_fwd = 291 + (42 * (r + 4) if r else 0)
        exp_ret = 411 + (42 * r + 552 + 141 if r else 0)
        assert rec['forward_T'] == exp_fwd and rec['return_T'] == exp_ret
        max_Q = max(max_Q, rec['peak_Q'])
        total_rows += n
        total_signs += rec['sign_lane_pairs']
        per_r[str(r)] = {
            'rows': n,
            'peak_Q': rec['peak_Q'],
            'forward_T': rec['forward_T'],
            'return_T': rec['return_T'],
            'pending_at_phase': pending,
            'sign_lane_pairs': rec['sign_lane_pairs'],
        }
    return {
        'sources': counts_by_source,
        'distinct_r': len(per_r),
        'total_h3_jumps': total_rows,
        'max_peak_Q': max_Q,
        'total_sign_lane_pairs': total_signs,
        'forward_T_formula': '291 + 42*(r+4) for r>0, 291 for r=0',
        'return_T_formula': '411 + 42*r + 693 for r>0, 411 for r=0',
        'saving_vs_blocks_plus_separate_div_wide_T': 255,
        'saving_vs_blocks_plus_separate_narrow_T': 300,
        'by_r': per_r,
    }


def make_synthetic_simple(per_deg=128):
    rng = np.random.default_rng(763013)
    t = hd.blank(70, per_deg * 36)
    for m in range(1, 36):
        values = rng.integers(1, 1 << 24, (m, per_deg), dtype=np.int32)
        values[:, 0] = 1
        values[:, 1] = 4096
        t[:2 * m:2, m * per_deg:(m + 1) * per_deg] = values & 4095
        t[1:2 * m:2, m * per_deg:(m + 1) * per_deg] = values >> 12
    C_tape = reciprocal(t.reshape(35, 2, -1)).reshape(70, -1).T.astype(np.uint16)
    FG = rt.pair_word(t).T.astype(np.uint16)
    return C_tape, FG


def main():
    hd.check7()
    data6 = hd.data6()
    dist_doc = hd.read(R13 / 'receipts' / 'distribution.json')['VERIFIED']
    raw_holdout = np.hstack([
        od.moments(np.array(r['roots'], np.int32)[:, None], np.array(r['amplitudes'], np.int32)[:, None])
        for r in dist_doc['examples']
    ])
    raw_syn_odd = od.special().T

    # 1. Word-level verification of BRIEF.md central-discrepancy identity on all 103,732 inputs
    word_cohorts = {}
    C_phys_parts = []
    FG_phys_parts = []
    raw_directed_full = None
    raw_deg35_parts = []
    raw_deg35_count = 0

    for name in ('historical', 'directed', 'weighted', 'synthetic_odd', 'missed_draws'):
        if name == 'synthetic_odd':
            src = raw_syn_odd.T
        elif name == 'missed_draws':
            src = raw_holdout.T
        else:
            src = data6[hd.COHORTS[name]]
        n_rows = len(src)
        h_raw = hashlib.sha256()
        spans_tot = Counter()
        simple_tot = 0
        jumps_tot = 0
        deg_sum = 0
        abs_tot = 0
        tel_tot = 0
        for lo in range(0, n_rows, 2048):
            hi = min(lo + 2048, n_rows)
            raw = src[lo:hi, :70].T.astype(np.int32)
            if name == 'directed' and raw_directed_full is None:
                raw_directed_full = raw.copy()
            elif name == 'directed':
                raw_directed_full = np.hstack((raw_directed_full, raw))
            h_raw.update(hd.canonical_bytes(raw))
            res = run_brief_batch(raw)
            spans_tot.update(res['spans'])
            n_ok = int(res['ok_mask'].sum())
            simple_tot += n_ok
            jumps_tot += (hi - lo) - n_ok
            deg_sum += res['deg_sum']
            abs_tot += res['absorption_checks']
            tel_tot += res['telescoping_checks']
            if name in ('historical', 'directed', 'weighted') and n_ok:
                C_phys_parts.append(res['C0_simple'].T.astype(np.uint16))
                FG_phys_parts.append(res['FG_simple'].T.astype(np.uint16))
            if name == 'weighted' and raw_deg35_count < 256:
                d35 = np.flatnonzero(res['deg_ref'] == 35)
                if len(d35):
                    take = d35[:256 - raw_deg35_count]
                    raw_deg35_parts.append(raw[:, take])
                    raw_deg35_count += len(take)
        word_cohorts[name] = {
            'rows': n_rows,
            'simple_rows': simple_tot,
            'odd_jump_rows': jumps_tot,
            'total_degree': deg_sum,
            'absorption_checks': abs_tot,
            'telescoping_norm_checks': tel_tot,
            'spans': {str(k): int(v) for k, v in sorted(spans_tot.items())},
            'raw_sha256': h_raw.hexdigest(),
            'failed_identity': 0,
            'failed_reversal': 0,
        }
        print('VERIFIED WORD', name, n_rows, 'simple', simple_tot, 'jumps', jumps_tot, flush=True)

    assert sum(v['rows'] for v in word_cohorts.values()) == 103732
    assert word_cohorts['weighted']['rows'] == 102400 and word_cohorts['weighted']['odd_jump_rows'] == 0
    assert word_cohorts['directed']['rows'] == 664 and word_cohorts['directed']['odd_jump_rows'] == 134

    # Cross-check raw hashes against R13 odd.json
    r13_odd = hd.read(R13 / 'receipts' / 'odd.json')['VERIFIED']['cohorts']
    for k_local, k_r13 in (
        ('historical', 'historical'),
        ('directed', 'directed'),
        ('weighted', 'weighted'),
        ('synthetic_odd', 'synthetic'),
        ('missed_draws', 'missed_draws'),
    ):
        assert word_cohorts[k_local]['raw_sha256'] == r13_odd[k_r13]['hashes']['raw']
        assert word_cohorts[k_local]['spans'] == r13_odd[k_r13]['histogram']

    # 2. Projective scaling rigidity check on 256 real degree-35 weighted rows
    assert raw_deg35_count == 256
    proj_check = verify_projective_rigidity(np.hstack(raw_deg35_parts))
    del raw_deg35_parts
    print('VERIFIED PROJECTIVE RIGIDITY', proj_check['full_degree_rows_tested'], flush=True)

    # 3. Head-to-head gate mode comparison on synthetic covering all 36 degrees (0..35)
    C_syn_small, FG_syn_small = make_synthetic_simple(per_deg=2)
    mode_comparison = {}
    for mode in ('baseline', 'wide', 'optimized'):
        mode_comparison[mode] = run_gate_splice_sliced(C_syn_small, FG_syn_small, mode=mode, chunk=72)
        print('VERIFIED MODE', mode, mode_comparison[mode]['peak_Q'], mode_comparison[mode]['total_T'], flush=True)
    assert mode_comparison['baseline']['total_T'] == 80184
    assert mode_comparison['wide']['total_T'] == 78654
    assert mode_comparison['optimized']['total_T'] == 78312
    assert mode_comparison['baseline']['output_sha'] == mode_comparison['optimized']['output_sha']

    # 4. Full 4,608-row synthetic gate verification (all degrees 0..35, 128 per degree)
    C_syn_full, FG_syn_full = make_synthetic_simple(per_deg=128)
    syn_gate = run_gate_splice_sliced(C_syn_full, FG_syn_full, mode='optimized', chunk=4608)
    r16_right = hd.read(R16 / 'receipts' / 'right.json')['VERIFIED']
    assert syn_gate['output_sha'] == r16_right['synthetic']['output_sha']
    print('VERIFIED GATE SYNTHETIC', syn_gate['rows'], syn_gate['peak_Q'], syn_gate['total_T'], syn_gate['sign_lane_pairs'], flush=True)
    del C_syn_small, FG_syn_small, C_syn_full, FG_syn_full
    gc.collect()

    # 5. Full 102,944-row physical gate verification (14 historical + 530 simple directed + 102,400 weighted)
    C_phys = np.vstack(C_phys_parts)
    FG_phys = np.vstack(FG_phys_parts)
    del C_phys_parts, FG_phys_parts
    assert len(C_phys) == 102944
    phys_gate = run_gate_splice_sliced(C_phys, FG_phys, mode='optimized', chunk=51472)
    assert phys_gate['output_sha'] == r16_right['physical']['output_sha']
    print('VERIFIED GATE PHYSICAL', phys_gate['rows'], phys_gate['peak_Q'], phys_gate['total_T'], phys_gate['sign_lane_pairs'], flush=True)
    del C_phys, FG_phys
    gc.collect()

    # 6. Isolated h=3 (e=1) odd-jump central-block gate verification (all 57 directed + 6 holdout)
    h3_gate = run_h3_central_blocks(raw_directed_full, raw_holdout)
    print('VERIFIED GATE H3', h3_gate['total_h3_jumps'], h3_gate['max_peak_Q'], h3_gate['total_sign_lane_pairs'], flush=True)

    # 7. Deterministic receipt.json and handoff.json (ONLY via Path.write_text, zero timings)
    verified = {
        'scope': (
            'Isolated reversible central-coefficient-to-polynomial splice at Q <= 889. '
            'Word verification covers all 103,732 inputs from raw 70 moments through '
            'C_{i,k} = sum F_j^2 Z_{i+k-2j} to (F^(35), G^(35)) and complete reversal. '
            'Physical gate simulation verifies the 35-clock splice C_{0..34,0} <-> (F^(35), G^(35)) '
            'at exact peak 888 Q on all 102,944 simple physical inputs (14 historical + 530 simple '
            'directed + 102,400 weighted) plus 4,608 synthetic (all degrees 0..35), and verifies '
            'all 63 natural h=3 odd-jump central blocks (57 directed + 6 holdout) at peak <= 888 Q. '
            'Raw S-prefix accumulation to C_{i,k} is NOT claimed as free gates.'
        ),
        'word_brief_identity': {
            'total_rows': 103732,
            'cohorts': word_cohorts,
            'r13_odd_hash_and_histogram_match': True,
        },
        'projective_scaling_rigidity': proj_check,
        'gate_mode_comparison_72_all_degrees': mode_comparison,
        'gate_splice_35_clocks': {
            'physical': phys_gate,
            'synthetic': syn_gate,
            'r16_right_output_sha_match': True,
            'baseline_total_T': 80184,
            'wide_total_T': 78654,
            'optimized_total_T': 78312,
            'saving_vs_baseline_T': 1872,
            'saving_breakdown_T': {
                'wide_24bit_div_vs_narrow_34_clocks': 1530,
                'zero_clear_gf64_partial_tower_33_clocks': 198,
                'shared_clock_1_to_0_norm': 144,
            },
            'exact_formula': {
                'forward_T': '192 + sum_{m=1..34}(192 + 42*(m+2)) = 34566',
                'return_T': 'sum_{m=2..34}(42*m + 321 + 228) + (42 + 411 + 228) = 43746',
                'scale_inv12_clean_T': '36 + 72*k (108 at k=1, 180 at k=2 vs 186 make+2*scale+clear)',
            },
        },
        'gate_h3_odd_jump_central_blocks': h3_gate,
    }

    projected = {
        'build': False,
        'net_saving': None,
        'new_score': None,
        'full_T': None,
        'full_Q': None,
        'space_time_tradeoff_note': {
            'telescoping_pi_return_at_900Q': {
                'peak_Q': 900,
                'return_non_evalmul_per_clock_T': 495,
                'saving_vs_549_per_clock_T': 54,
                'rejected_reason': 'Exceeds Q <= 889 (+12 Q) and increases Q^2*T by +2.72% (~8160 T eq > 1782 T saved)',
            },
            'direct_F0_absorption_on_forward': {
                'evalmul_quo_plus_mul_digit_T': '42*m + 291',
                'flip_plus_advance_T': '42*m + 276',
                'delta_T_per_clock': '+15 (worse because 99 T 24-bit multiply > 84 T for 2 extra F-evaluations)',
            },
            'absorbed_interface_Em_equals_C_over_F0': {
                'delta_T_per_clock_on_splice': '+243 on forward (moves F_0 division to forward) and adds F_0 division on raw-S side',
            },
        },
        'missing': [
            'reversible computation of C_{i,k} from raw S prefix and stored F (owned by sibling Astra)',
            'coherent selection and control across e=0 and e>=1 odd jumps on gates',
            'higher odd-jump blocks e >= 2 (h >= 5) from central blocks on gates',
            '4095-point reciprocal amplitude readout / Chien scan, classical budget and global qualification',
        ],
    }

    receipt = {'VERIFIED': verified, 'PROJECTED': projected}
    handoff = {
        'owner': 'neon_splice',
        'spdx': 'Apache-2.0',
        'status': 'VERIFIED_ISOLATED_GATES_AND_WORDS',
        'program': 'check.py',
        'receipt': 'receipt.json',
        'report': 'REPORT.md',
        'build': False,
        'net_saving': None,
        'new_score': None,
        'full_T': None,
        'full_Q': None,
        'entry_gate_simple': 'C_{0..34,0} (70 words = 840 Q) <-> (F^(35), G^(35)) (71 words = 852 Q)',
        'peak_Q': phys_gate['peak_Q'],
        'forward_T': phys_gate['forward_T'],
        'return_T': phys_gate['return_T'],
        'total_T': phys_gate['total_T'],
        'baseline_total_T': 80184,
        'local_saving_vs_baseline_T': 1872,
        'pending_hmr_at_phase': phys_gate['pending_at_phase'],
        'physical_rows_gate': phys_gate['rows'],
        'physical_sign_lane_pairs': phys_gate['sign_lane_pairs'],
        'synthetic_rows_gate': syn_gate['rows'],
        'h3_natural_jumps_gate': h3_gate['total_h3_jumps'],
        'h3_max_peak_Q': h3_gate['max_peak_Q'],
        'word_rows_brief_identity': 103732,
        'weighted_rows': 102400,
        'directed_rows': 664,
        'historical_rows': 14,
        'physical_input_sha': phys_gate['input_sha'],
        'physical_output_sha': phys_gate['output_sha'],
        'r16_right_output_sha_match': True,
        'missing': projected['missing'],
    }

    (HERE / 'receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print('DONE receipt.json and handoff.json written.', flush=True)


if __name__ == '__main__':
    main()
