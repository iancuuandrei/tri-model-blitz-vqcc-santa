# SPDX-License-Identifier: Apache-2.0
r"""Space-efficient representation for strictly monic (D*, P*) in the 17-step
quadratic solver (GF(4096), Q = X^2 + X + 2048).

Parameterized family of strictly 70-word (840 Q data) representations eliminating
the 12 redundant wires of B_17 = 1 through ALL 17 steps, indexed by crossover
depth k_cross in {2, ..., 17}:
  - Steps m = 17 .. k_cross + 1: SL_2-Infinity tracking
      (u_m, v_m)^T = M_m (1, C_16)^T,   M_m in SL_2(GF(4096)),
    using the exact identity u_{m-1} == v_m to fuse common(m) and marker(m-1)
    with zero tail rescaling and 841 Q persistent live width (840 data + 1 flag).
  - Crossover at m = k_cross (for k_cross < 17): symmetric M_k^{-1} release
      M_k^{-1}(u_k, v_k)^T = (1, C_16)^T,  M_k(lam_k, lam_k C_16)^T = (u_hat_k, v_hat_k)^T.
  - Steps m = k_cross .. 1: Projective Q-Gauge keeping C^(m) mod Q in P^1(GF(4096))
    via one chart bit f (0-T norm N = 1 ^ c1 ^ D*c1^2, 842 Q live, C^(1) == 1 at m=1).

Key operating points verified on both words and exact Clifford+T gates:
  - k_cross = 2:  strict minimum width  866 Q (840 + 26), 152,950 T both dirs
  - k_cross = 6:  minimum T-count       867 Q (840 + 27), ~146,100 T both dirs
  - k_cross = 17: pure Projective Gauge 867 Q (840 + 27), zero SL_2 recomputation

Run from neon_monic with the agreed CPU prefix:
    python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
from functools import cache
import gc
import importlib.util
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT12 = HERE.parent
LAB = ROOT12.parent
R9 = LAB / 'free_width_arch_09'
R10 = LAB / 'free_width_arch_10'
R11 = LAB / 'free_width_arch_11'

sys.path.insert(0, str(R11 / 'chair'))
sys.path.insert(0, str(ROOT12 / 'chair'))

from fold import (
    ag, blank, canonical_bytes, check7, digest, dw, eq, first, g, groups,
    hexes, Hs, I, M as GF, mul, pop, read, ref, rem, reverse_raw, sha, sq,
)
from chart import axpy, equal, hold, ops as linear_ops, pack
from pair import cadd, cswap
from pivot import add, xorprod, zero


def load_verified_r11(tag):
    meta = read(R11 / 'COUNCIL.json')[tag]
    path = R11 / tag / 'check.py'
    assert meta['replayed'] and digest(path) == meta['script_sha256']
    assert digest(path.with_name('receipt.json')) == meta['receipt_sha256']
    spec = importlib.util.spec_from_file_location('dqi_r11_' + tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mp = load_verified_r11('max_place')
p24 = load_verified_r11('max_pair24')

from marker import param as stop_param

D = 2048
I32 = np.int32


def monic_scale(d, p):
    """Scale (D*, P*) by 1/D*[35] so D_monic[35] == 1."""
    s_inv = I[d[35]]
    dm = mul(d, s_inv)
    pm = mul(p, s_inv)
    assert np.all(dm[35] == 1)
    return dm, pm


@cache
def grid18_const():
    """Column 17 of matrix('grid', 18) restricted to rows 0..16."""
    col = mp.matrix('grid', 18)[:17, 17]
    assert int(mp.matrix('grid', 18)[17, 17]) == 1
    eq(mp.matrix('grid', 18)[:17, :17], mp.matrix('grid', 17))
    return tuple(int(v) for v in col)


@cache
def factor_map(tag, n, up, rev):
    """Invertible row-op synthesis of mp.change(tag, n, up, rev)."""
    mat = mp.change(tag, n, up, rev)
    a = mat.copy()
    ops = []
    for i in range(n):
        k = i + int(np.flatnonzero(a[i:, i])[0])
        if i != k:
            a[[i, k]] = a[[k, i]]
            ops.append(('swap', i, k, 0))
        v = int(a[i, i])
        assert v
        if v != 1:
            a[i] = mul(a[i], I[v])
            ops.append(('scale', i, i, v))
        for k in range(n):
            if k != i and a[k, i]:
                v = int(a[k, i])
                a[k] ^= mul(a[i], v)
                ops.append(('add', i, k, v))
    eq(a, mp.eye(n))
    return ops[::-1]


@cache
def plans(tag, n):
    a, b, p = mp.rank_plan(tag, n)
    return [(tuple(map(int, u)), tuple(map(int, v)), tuple(map(int, t)))
            for u, v, t in zip(a, b, p.T, strict=True)]


@cache
def central_layout():
    r, v, ops, taps = [], [0], [], []
    for m in range(2, 18):
        z, x = r, v
        if m <= 9:
            z = z + [2*m-3, 2*m-2]
            ops.append(('join', z, None, m))
            if x:
                ops.append(('full', z[:len(x)+1], x, m))
        else:
            if z:
                ops.append(('trim', z, None, m))
            ops.append(('high', z[:len(x)-1], x[1:], m))
            ops.append((('tap', m-9), x, None, m))
            taps.extend(x[:2])
            x = x[2:]
        r, v = x, z
    taps.extend(v)
    assert not r and len(v) == 1 and sorted(taps) == list(range(17))
    return ops, taps


def linear(s, tag, w, up, rev):
    for op, i, k, v in factor_map(tag, len(w), up, rev):
        if op == 'swap':
            s.swap(w[i], w[k])
        elif op == 'scale':
            s.apply_linear(w[i], linear_ops(v))
        else:
            axpy(s, w[i], w[k], v)


def xor_const_word(s, reg, val):
    for bit in range(12):
        if (val >> bit) & 1:
            s.x(reg[bit])


def xor_const_vec(s, regs, vals):
    for reg, val in zip(regs, vals, strict=True):
        if val:
            xor_const_word(s, reg, val)


def fanproduct(s, x, y, t, dest, trans):
    if trans:
        a, end = hold(s, dest, t)
        xorprod(s, x, a, y)
        end()
    else:
        ag.spread(s, x, y, dest, t)


def top_monic(s, A, B, W, up, rev):
    """Monic endpoint: B[17] == 1 is implicit; len(B) == 17, len(A) == 18."""
    assert len(A) == 18 and len(B) == 17 and len(W) == 34
    if not up:
        linear(s, 'pack', W, False, rev)
        linear(s, 'top', W, False, rev)
    for i, b in enumerate(B):
        xorprod(s, A[-1], b, A[i])
        fanproduct(s, b, W[-1], tuple(map(int, mp.TOP[:, i])), W[:-1], up != rev)
    if up:
        linear(s, 'top', W, True, rev)
        linear(s, 'pack', W, True, rev)


# ---------------------------------------------------------------------------
# Word-level parameterized family k_cross in {2, ..., 17}
# ---------------------------------------------------------------------------

def sl2_forward(tape_a1, c16):
    u = np.ones_like(c16)
    v = c16.copy()
    for a1 in tape_a1:
        u = u ^ mul(a1, v)
        u, v = v, u
    return u, v


def sl2_inverse(tape_a1, u, v):
    u, v = u.copy(), v.copy()
    for a1 in reversed(tape_a1):
        u, v = v, u
        u = u ^ mul(a1, v)
    return u, v


def word_monic_core(a, b17, payload, ret=False, k_cross=2, collect_obs=False):
    """Unified word-level 70-word monic solver for any crossover k_cross in 2..17.

    k_cross = 2..16: SL_2-Infinity on m = 17..k_cross+1, Projective Q-Gauge on m = k_cross..1.
    k_cross = 17:    Full Projective Q-Gauge on all m = 17..1 (zero SL_2 tracking).
    """
    assert 2 <= k_cross <= 17
    n = a.shape[1]
    price = Counter()
    obs = Counter()
    tau = a[17].copy()
    c = a[:17] ^ mul(tau, b17)
    price['top_den'] += 17

    f = mp.const('pack', payload, False, ret)
    f = mp.const('top', f, False, ret)
    G = blank(34, n)
    if not ret:
        G[-1] = f[-1].copy()
        f = f[:-1] ^ mp.lin(mp.TOP, mul(G[-1], b17))
    else:
        G[-1] = f[-1] ^ np.bitwise_xor.reduce(mul(b17, mp.lin(mp.TOP_TRANS, f[:-1])), axis=0)
        f = f[:-1]
    price['top_rhs'] += 17

    cgrid = np.array(grid18_const(), dtype=I32)[:, None]
    b_body = mp.const('grid', b17, False, False) ^ cgrid
    c_full = mp.const('grid', c, False, False)
    f = mp.const('grid', f, False, ret)

    flag = np.zeros(n, bool)
    tape = {}
    tape_a1 = []

    # Step m = 17 stop (u_17 = 1 implicit)
    fire17 = ~np.any(c_full[:2], axis=0)
    assert not (fire17 & c_full.any(axis=0)).any()
    c_full[0, fire17] ^= 1
    flag ^= fire17
    if collect_obs:
        obs['stop_17'] += int(fire17.sum())

    if k_cross < 17:
        c16 = c_full[16].copy()
        c_body = c_full[:16].copy()

        # SL_2-Infinity descent: m = 17 down to k_cross + 1
        for m in range(17, k_cross, -1):
            assert len(b_body) == m and len(c_body) == m - 1 and len(f) == 2*m - 1
            cc = c_body[:2]
            ic = mp.reciprocal(cc)
            price['inverse'] += 1
            price['norm_reciprocal'] += 3
            alpha = mp.ext(ic, b_body[:2])
            gamma = mp.ext(cc if ret else ic, f[:2], ret)
            price['den_digit'] += 3
            price['rhs_digit'] += 3

            u_m, v_m = sl2_forward(tape_a1, c16)
            price['sl2_track'] += len(tape_a1)
            if collect_obs:
                if m < 17:
                    obs['u_zero'] += int((u_m == 0).sum())
                obs['v_zero_nonstop'] += int(((v_m == 0) & (~flag)).sum())
                obs['c0_zero'] += int((c_body[0] == 0).sum())

            c_with_v = np.vstack((c_body, v_m[None, :]))
            low_b_full = np.vstack((b_body[2:].copy(), u_m[None, :].copy()))
            f_next = f[2:].copy()
            mp.tails(alpha, gamma, c_with_v, low_b_full, f_next, False, ret, price)
            eq(low_b_full[-1], u_m ^ mul(alpha[1], v_m))
            low_b = low_b_full[:-1]

            G[2*m-3:2*m-1] = gamma
            tape[m] = alpha, False, True
            b_body, c_body, f = c_body, low_b, f_next

            if m - 1 > k_cross:
                # Fuse marker(m-1) using u_{m-1} == v_m!
                fire = ~np.any(c_body[:2], axis=0)
                assert not (fire & c_body.any(axis=0)).any() and not (fire & (low_b_full[-1] != 0)).any()
                assert not (fire & flag).any()
                c_body[0, fire] ^= v_m[fire]
                flag ^= fire
                if collect_obs:
                    obs[f'stop_{m-1}'] += int(fire.sum())
                price['sl2_track'] += len(tape_a1)
                tape_a1.append(alpha[1].copy())
            else:
                # Step (u_{k+1}, v_{k+1}) -> (u_k, v_k) and stay for crossover at k_cross!
                uk = v_m
                vk = u_m ^ mul(alpha[1], v_m)
                price['sl2_track'] += 1
                tape_a1.append(alpha[1].copy())

        # Crossover at m = k_cross: stop check + enter Projective Q-Gauge
        if collect_obs:
            _, dk_1 = sl2_forward(tape_a1, np.ones(n, dtype=I32))
            _, dk_0 = sl2_forward(tape_a1, np.zeros(n, dtype=I32))
            obs[f'd{k_cross}_zero'] += int(((dk_1 ^ dk_0) == 0).sum())
            obs[f'u{k_cross}_zero'] += int((uk == 0).sum())
            obs['u_zero'] += int((uk == 0).sum())
            obs['v_zero_nonstop'] += int(((vk == 0) & (~flag)).sum())

        c_k_full = np.vstack((c_body, vk[None, :]))
        fire_k = ~np.any(c_k_full[:2], axis=0)
        assert not (fire_k & c_k_full.any(axis=0)).any() and not (fire_k & flag).any()
        c_k_full[0, fire_k] ^= uk[fire_k]
        flag ^= fire_k
        if collect_obs:
            obs[f'stop_{k_cross}'] += int(fire_k.sum())

        f_bit = (c_k_full[0] == 0)
        if collect_obs:
            obs[f'f{k_cross}_one'] += int(f_bit.sum())
        sig_k = np.where(f_bit, c_k_full[1], c_k_full[0])
        assert np.all(sig_k)
        lam_k = I[sig_k]
        price['gauge_inv'] += 1
        # Symmetric M_k^-1(uk, vk) = (1, c16), scale (b_body, c_body[1:], c16, f), then M_k(lam_k, lam_k*c16)
        b_hat = np.vstack((mul(lam_k, b_body), mul(lam_k, uk)[None, :]))
        c_rest = mul(lam_k, c_k_full[1:])
        c_rest[0] = np.where(f_bit, np.ones(n, dtype=I32), c_rest[0])
        f_hat = mul(sig_k if ret else lam_k, f)
        price['gauge_mul'] += k_cross + (k_cross - 2) + 1 + (2*k_cross - 1)  # 4*k_cross - 2
        price['sl2_track'] += 2 * len(tape_a1)
        # Verify exact inverse recovery M_k^{-1}(u_hat_k, v_hat_k) = (lam_k, lam_k * c16)
        rlam, rlc16 = sl2_inverse(tape_a1, b_hat[-1], c_rest[-1])
        eq(rlam, lam_k)
        eq(rlc16, mul(lam_k, c16))
    else:
        # k_cross == 17: enter Projective Q-Gauge directly at m = 17
        f_bit = (c_full[0] == 0)
        if collect_obs:
            obs['f17_one'] += int(f_bit.sum())
        sig17 = np.where(f_bit, c_full[1], c_full[0])
        lam17 = I[sig17]
        price['gauge_inv'] += 1
        b_hat = np.vstack((mul(lam17, b_body), lam17[None, :]))
        c_rest = mul(lam17, c_full[1:])
        c_rest[0] = np.where(f_bit, np.ones(n, dtype=I32), c_rest[0])
        f_hat = mul(sig17 if ret else lam17, f)
        price['gauge_mul'] += 17 + 16 + 33

    # Projective Q-Gauge descent: m = k_cross down to 2
    for m in range(k_cross, 1, -1):
        assert len(b_hat) == m + 1 and len(c_rest) == m - 1 and len(f_hat) == 2*m - 1
        c0 = (~f_bit).astype(I32)
        c1 = c_rest[0]
        cc = np.vstack((c0, c1))
        norm = 1 ^ c1 ^ mul(D, sq(c1))
        inorm = I[norm]
        price['inverse'] += 1
        ic = np.vstack((mul(c0 ^ c1, inorm), mul(c1, inorm)))
        price['norm_reciprocal'] += 2
        alpha = mp.ext(ic, b_hat[:2])
        gamma = mp.ext(cc if ret else ic, f_hat[:2], ret)
        price['den_digit'] += 3
        price['rhs_digit'] += 3

        c_m_full = np.vstack((c0[None, :], c_rest))
        low_b = b_hat[2:].copy()
        f_next = f_hat[2:].copy()
        mp.tails(alpha, gamma, c_m_full, low_b, f_next, False, ret, price)
        G[2*m-3:2*m-1] = gamma
        tape[m] = alpha, False, True

        # Stop check for m - 1
        lead = c_rest[-1]
        if m - 1 >= 2:
            fire = ~np.any(low_b[:2], axis=0)
        else:
            fire = (low_b[0] == 0)
        assert not (fire & flag).any()
        low_b[0, fire] ^= lead[fire]
        flag ^= fire
        if collect_obs:
            obs[f'stop_{m-1}'] += int(fire.sum())

        # Gauge transition m -> m - 1
        if m - 1 >= 2:
            f_next_bit = (low_b[0] == 0)
            if collect_obs and m - 1 == 2:
                obs['f2_one'] += int(f_next_bit.sum())
            sig = np.where(f_next_bit, low_b[1], low_b[0])
        else:
            f_next_bit = np.zeros(n, dtype=bool)
            sig = low_b[0]
        assert np.all(sig)
        rho = I[sig]
        price['gauge_inv'] += 1
        b_next = np.vstack((np.where(f_bit, np.zeros(n, dtype=I32), rho)[None, :], mul(rho, c_rest)))
        if m - 1 >= 2:
            c_next_rest = mul(rho, low_b[1:])
            c_next_rest[0] = np.where(f_next_bit, np.ones(n, dtype=I32), c_next_rest[0])
            price['gauge_mul'] += (m - 1) + (m - 2) + (2*m - 3)
        else:
            c_next_rest = blank(0, n)
            price['gauge_mul'] += (m - 1) + (2*m - 3)
        f_hat = mul(sig if ret else rho, f_next)
        b_hat, c_rest, f_bit = b_next, c_next_rest, f_next_bit

    # At m = 1: C^(1) == 1 identically, so G[0] == f_hat[0] with 0 ops!
    G[0] = f_hat[0].copy()
    G, unfolded = mp.turn(G, tape, ret, price)
    assert unfolded == 304
    f_hat = G[:1].copy()

    # Projective Q-Gauge ascent: m = 2 up to k_cross
    for m in range(2, k_cross + 1):
        f_prev = (b_hat[0] == 0)
        rho = np.where(f_prev, b_hat[1], b_hat[0])
        sig = I[rho]
        price['gauge_inv'] += 1
        c_prev_rest = mul(sig, b_hat[1:])
        if m == 2:
            low_b = sig[None, :]
            price['gauge_mul'] += 2
        else:
            c_hi = mul(sig, c_rest)
            low_b = np.vstack((np.where(f_bit, np.zeros(n, dtype=I32), sig)[None, :],
                               np.where(f_bit, sig, c_hi[0])[None, :], c_hi[1:]))
            price['gauge_mul'] += (m - 1) + (m - 2) + (2*m - 3)
        f_up = mul(sig if ret else rho, f_hat)

        # Undo stop at m - 1
        lead = c_prev_rest[-1]
        b0_prev = (~f_prev).astype(I32)
        event = flag & ((low_b[0] ^ lead ^ mul(2, b0_prev ^ mul(stop_param(m - 1), lead))) == 0)
        low_b[0, event] ^= lead[event]
        flag ^= event

        # Tails + digit at m
        alpha = tape[m][0]
        gamma_m = G[2*m-3:2*m-1].copy()
        c_m_full = np.vstack((b0_prev[None, :], c_prev_rest))
        mp.tails(alpha, gamma_m, c_m_full, low_b, f_up, False, not ret, price)
        cc = c_m_full[:2]
        d_pair = mp.ext(cc, alpha)
        if not ret:
            norm = 1 ^ cc[1] ^ mul(D, sq(cc[1]))
            inorm = I[norm]
            price['inverse'] += 1
            ic = np.vstack((mul(cc[0] ^ cc[1], inorm), mul(cc[1], inorm)))
            price['norm_reciprocal'] += 2
            t_pair = mp.ext(ic, gamma_m, True)
        else:
            t_pair = mp.ext(cc, gamma_m, False)
        price['den_digit'] += 3
        price['rhs_digit'] += 3
        b_hat = np.vstack((d_pair, low_b))
        c_rest = c_prev_rest
        f_hat = np.vstack((t_pair, f_up))
        f_bit = f_prev

    if k_cross < 17:
        # Exit Projective Q-Gauge at m = k_cross via M_k^{-1}
        lam_up, lam_c16_up = sl2_inverse(tape_a1, b_hat[-1], c_rest[-1])
        price['sl2_track'] += len(tape_a1)
        sig_up = I[lam_up]
        price['gauge_inv'] += 1
        b_body = mul(sig_up, b_hat[:-1])
        c16_up = mul(sig_up, lam_c16_up)
        eq(c16_up, c16)
        f = mul(sig_up if ret else lam_up, f_hat)
        if k_cross == 2:
            c_body = np.where(f_bit, np.zeros(n, dtype=I32), sig_up)[None, :]
        else:
            c_mid = mul(sig_up, c_rest[:-1])
            c_body = np.vstack((np.where(f_bit, np.zeros(n, dtype=I32), sig_up)[None, :],
                                np.where(f_bit, sig_up, c_mid[0])[None, :], c_mid[1:]))
        price['gauge_mul'] += k_cross + (k_cross - 2) + 1 + (2*k_cross - 1)
        uk_up, vk_up = sl2_forward(tape_a1, c16_up)
        price['sl2_track'] += len(tape_a1)

        # Undo stop at m = k_cross
        event_k = flag & ((c_body[0] ^ uk_up ^ mul(2, b_body[0] ^ mul(stop_param(k_cross), uk_up))) == 0)
        c_body[0, event_k] ^= uk_up[event_k]
        flag ^= event_k

        # SL_2-Infinity ascent: m = k_cross + 1 up to 17
        u_cur, v_cur = uk_up, vk_up
        for m in range(k_cross + 1, 18):
            alpha = tape[m][0]
            if m == k_cross + 1:
                a1 = tape_a1.pop()
                eq(a1, alpha[1])
                u_m = v_cur ^ mul(a1, u_cur)
                v_m = u_cur
                price['sl2_track'] += 1
            else:
                u_m, v_m = u_cur, v_cur

            c_prev, r = b_body, c_body
            gamma_m = G[2*m-3:2*m-1].copy()
            c_with_v = np.vstack((c_prev, v_m[None, :]))
            r_full = np.vstack((r, u_m[None, :]))
            mp.tails(alpha, gamma_m, c_with_v, r_full, f, False, not ret, price)
            r = r_full[:-1]
            price['sl2_track'] += len(tape_a1)

            cc = c_prev[:2]
            d_pair = mp.ext(cc, alpha)
            if not ret:
                ic = mp.reciprocal(cc)
                price['inverse'] += 1
                price['norm_reciprocal'] += 3
                t_pair = mp.ext(ic, gamma_m, True)
            else:
                t_pair = mp.ext(cc, gamma_m, False)
            price['den_digit'] += 3
            price['rhs_digit'] += 3

            b_body = np.vstack((d_pair, r))
            c_body = c_prev
            f = np.vstack((t_pair, f))

            if m < 17:
                a1_next = tape_a1.pop()
                eq(a1_next, tape[m + 1][0][1])
                u_cur, v_cur = sl2_forward(tape_a1, c16_up)
                price['sl2_track'] += len(tape_a1)
                event_m = flag & ((c_body[0] ^ v_cur ^ mul(2, b_body[0] ^ mul(stop_param(m), v_cur))) == 0)
                c_body[0, event_m] ^= v_cur[event_m]
                flag ^= event_m
            else:
                event17 = flag & ((c_body[0] ^ 1 ^ mul(2, b_body[0] ^ stop_param(17))) == 0)
                eq(event17, fire17)
                c_body[0, event17] ^= 1
                flag ^= event17

        assert not tape_a1
        c_un = np.vstack((c_body, c16_up[None, :]))
        b_out_grid = b_body
        f_out = f
    else:
        # k_cross == 17: exit Projective Q-Gauge directly at m = 17
        lam17 = b_hat[17]
        sig17 = I[lam17]
        price['gauge_inv'] += 1
        b_out_grid = mul(sig17, b_hat[:17])
        c_mid = mul(sig17, c_rest)
        c_un = np.vstack((np.where(f_bit, np.zeros(n, dtype=I32), sig17)[None, :],
                          np.where(f_bit, sig17, c_mid[0])[None, :], c_mid[1:]))
        f_out = mul(sig17 if ret else lam17, f_hat)
        price['gauge_mul'] += 17 + 16 + 33
        event17 = flag & ((c_un[0] ^ 1 ^ mul(2, b_out_grid[0] ^ stop_param(17))) == 0)
        eq(event17, fire17)
        c_un[0, event17] ^= 1
        flag ^= event17

    assert not flag.any()
    b_out = mp.const('grid', b_out_grid ^ cgrid, True, True)
    c_out = mp.const('grid', c_un, True, True)
    eq(b_out, b17)
    a_out = np.vstack((c_out ^ mul(tau, b_out), tau[None, :]))
    eq(a_out, a)
    price['top_den'] += 17

    f_out = mp.const('grid', f_out, True, ret)
    if ret:
        f_out ^= mp.lin(mp.TOP, mul(G[-1], b_out))
        h = G[-1].copy()
    else:
        h = G[-1] ^ np.bitwise_xor.reduce(mul(b_out, mp.lin(mp.TOP_TRANS, f_out)), axis=0)
    price['top_rhs'] += 17
    f_out = mp.const('top', np.vstack((f_out, h)), True, ret)
    out = mp.const('pack', f_out, True, ret)
    return a_out, b_out, out, price, obs


# ---------------------------------------------------------------------------
# Gate-level primitives for the parameterized monic family (peak 866-867 Q)
# ---------------------------------------------------------------------------

def zero_pair_split(s, c0, c1, dst):
    """Flip dst iff c0 == 0 and c1 == 0, using at most +12 scratch qubits."""
    z0 = s.alloc(1)
    zero(s, c0, z0)
    z1 = s.alloc(1)
    zero(s, c1, z1)
    s.ccx(z0, z1, dst)
    zero(s, c1, z1)
    s.release(z1)
    zero(s, c0, z0)
    s.release(z0)


def mark_general(s, m, lead, B0, C0, C1, F, up, *, lead_is_one=False, B0_bit=None, split_zero=True):
    """Stop marker matching marker.py, with optional implicit lead=1, 1-bit B0, and split zero."""
    z = s.alloc(1)

    def event():
        if not C1:
            zero(s, C0, z)
        elif split_zero:
            zero_pair_split(s, C0, C1, z)
        else:
            zero(s, C0 + C1, z)

    def change():
        s.cx(z, F)
        if lead_is_one:
            s.cx(z, C0[0])
        else:
            cadd(s, z, lead, C0)

    def hit():
        coeff = 1 ^ GF.mul(2, stop_param(m))

        def tilt():
            if lead_is_one:
                xor_const_word(s, C0, coeff)
            else:
                axpy(s, lead, C0, coeff)
            if B0_bit is not None:
                s.x(C0[1])
                s.cx(B0_bit, C0[1])
            else:
                axpy(s, B0, C0, 2)

        tilt()
        zero(s, C0, z, F)
        tilt()

    if not up:
        event()
        change()
        hit()
    else:
        hit()
        change()
        event()
    s.release(z)


def sl2_step_fwd(s, a1, u, v):
    xorprod(s, a1, v, u)
    s.swap(u, v)


def sl2_step_inv(s, a1, u, v):
    s.swap(u, v)
    xorprod(s, a1, v, u)


def sl2_apply(s, tape_a1, u, v, inv=False):
    if not inv:
        for a1 in tape_a1:
            sl2_step_fwd(s, a1, u, v)
    else:
        for a1 in reversed(tape_a1):
            sl2_step_inv(s, a1, u, v)


def common_monic(s, b_body, c_body, v_wire, f, trans):
    """Tails in SL_2 phase: c_full = c_body + [v_wire], skip implicit top B word u_m."""
    c_full = c_body + [v_wire]
    n = len(c_full) - 1
    assert n >= 2 and len(b_body) == n + 1
    for u, v, t in plans('tail', n):
        b, end = hold(s, c_full[1:], v)
        if any(t[:-1]):
            a, restore = hold(s, b_body[:2], u)
            ag.spread(s, b, a, b_body[2:], t[:-1])
            restore()
        if trans:
            q, finish = hold(s, f[2:2+n], t)
            ag.spread(s, b, q, f[:2], u)
        else:
            q, finish = hold(s, f[:2], u)
            ag.spread(s, b, q, f[2:2+n], t)
        finish()
        end()


def common_proj(s, b_hat, c_rest, f_hat, trans):
    """Tails in Projective Q-Gauge phase: C[1:] == c_rest are all live, 0 scratch."""
    n = len(c_rest)
    assert n >= 1 and len(b_hat) == n + 2
    for u, v, t in plans('tail', n):
        b, end = hold(s, c_rest, v)
        a, restore = hold(s, b_hat[:2], u)
        ag.spread(s, b, a, b_hat[2:], t)
        restore()
        if trans:
            q, finish = hold(s, f_hat[2:2+n], t)
            ag.spread(s, b, q, f_hat[:2], u)
        else:
            q, finish = hold(s, f_hat[:2], u)
            ag.spread(s, b, q, f_hat[2:2+n], t)
        finish()
        end()


def update_center(s, tag, q, src, dst, trans):
    for u, v, t in plans(tag, len(src)):
        x, close = hold(s, q, u)
        if trans:
            y, end = hold(s, dst, t)
            ag.spread(s, x, y, src, v)
        else:
            y, end = hold(s, src, v)
            ag.spread(s, x, y, dst, t)
        end()
        close()


def middle(s, G, tape, rev):
    ops, taps = central_layout()
    for up in (False, True):
        if up:
            for i, k in enumerate(taps):
                s.swap(G[k], G[i + 17])
        for tag, dst, src, m in (reversed(ops) if up else ops):
            z = [G[i] for i in dst]
            if src is None:
                linear(s, tag, z, up, rev)
            else:
                update_center(s, tag, tape[m], [G[i] for i in src], z, up != rev)


# --- 12-bit tower inversion helpers (peak +18Q for live x) ---

def tower_inv_make(s, x):
    """Given live x != 0, return clean p = 1/x (12Q), zero pending HMR, peak +18Q."""
    p24.tower(s, x)
    t = p24.subnorm(s, x)
    p24.tower(s, t)
    q = p24.subnorm(s, t)
    g.emit_inv3_inplace(s, q)
    u, t_signs = p24.cut(s, t, q)
    p24.subnorm(s, u, s.hmr(q))
    p24.tower(s, u, True)
    p = s.alloc(12)
    add(s, x[6:], x[:6])
    xorprod(s, x[:6], u, p[:6])
    add(s, x[6:], x[:6])
    xorprod(s, x[6:], u, p[6:])
    p24.subnorm(s, p, s.hmr(u))
    p24.tower(s, p, True)
    t = p24.subnorm(s, x)
    p24.tower(s, t)
    p24.replay_cut(s, t, t_signs)
    p24.tower(s, t, True)
    p24.subnorm(s, x, s.hmr(t))
    p24.tower(s, x, True)
    return p


def tower_inv_clear(s, x, p):
    """Given live x != 0 and p = 1/x, uncompute & free p, zero pending HMR, peak +6Q above live."""
    p24.tower(s, x)
    p24.tower(s, p)
    u = p24.subnorm(s, p)
    p_signs = s.hmr(p)
    p24.inverse_sign(s, x, u, p_signs)
    p24.tower(s, u)
    u_signs = s.hmr(u)
    t = p24.subnorm(s, x)
    p24.tower(s, t)
    e = p24.subnorm(s, t)
    q = s.alloc(3)
    add(s, e, q)
    g.emit_inv3_inplace(s, q)
    p24.inverse_sign(s, t, q, u_signs)
    p24.pay_inv3(s, e, s.hmr(q))
    p24.subnorm(s, t, s.hmr(e))
    p24.tower(s, t, True)
    p24.subnorm(s, x, s.hmr(t))
    p24.tower(s, x, True)


def scale_with_inv(s, factor, inv_factor, target):
    """Multiply target in-place by factor and pay HMR immediately using inv_factor (peak +12Q)."""
    y = s.alloc(12)
    xorprod(s, factor, target, y)
    s.swap(target, y)
    marks = s.hmr(y)
    p24.payprod(s, inv_factor, target, marks)
    s.settle(marks)


# --- Normalized-pivot digit service: C = (1 - f_bit) + c1 * X ---

@cache
def norm_proj_cols():
    _, dsq = p24.norm_columns()
    return tuple((1 << i) ^ dsq[i] for i in range(12))


def norm_proj(s, c1, erase=None):
    """Compute N = 1 ^ c1 ^ D*c1^2 (0 T-gates!) or erase it (0 T-gates!)."""
    cols = norm_proj_cols()
    if erase is None:
        w = s.alloc(12)
        s.x(w[0])
        p24.linear(s, c1, w, cols, False)
        return w
    s.x(erase[0])
    m = s.hmr(erase)
    p24.linear(s, c1, m, cols, True)
    s.settle(m)


def raw_proj(s, f_bit, c1, row, op):
    """Multiply row=(x,y) by normalized C=(1-f_bit)+c1*X or conj(C) (108 T, 24Q scratch)."""
    div, tr = op in ('D', 'IT'), op in ('T', 'IT')
    z = row[::-1] if tr else row
    x, y = z
    u, v = s.alloc(12), s.alloc(12)
    conjugated = tr ^ div
    add(s, x, u)
    cadd(s, f_bit, x, u)
    add(s, y, v)
    cadd(s, f_bit, y, v)
    if not conjugated:
        dy, r = hold(s, [y], [D])
        xorprod(s, c1, dy, u)
        r()
        add(s, y, x)
        xorprod(s, c1, x, v)
        add(s, y, x)
    else:
        dy, r = hold(s, [y], [D])
        add(s, x, dy)
        xorprod(s, c1, dy, u)
        add(s, x, dy)
        r()
        xorprod(s, c1, x, v)
    s.swap(x, u)
    s.swap(y, v)
    return z, (s.hmr(u), s.hmr(v)), not conjugated, div


def pay_c0_bit(s, f_bit, x, marks):
    for xi, mi in zip(x, marks, strict=True):
        s.pay_z(mi, xi)
        s.pay_cz(mi, f_bit, xi)


def pay_component_proj(s, f_bit, c1, item, k, factor=None):
    (x, y), (mx, my), conj, div = item
    if k == 0:
        if div:
            pay_c0_bit(s, f_bit, x, mx)
            pay_c0_bit(s, f_bit, y, my)
        else:
            p24.payprod(s, factor, x, mx)
            p24.payprod(s, factor, y, my)
    else:
        fac = c1 if div else factor
        dy, r = hold(s, [y], [D])
        if conj:
            add(s, x, dy)
        p24.payprod(s, fac, dy, mx)
        if conj:
            add(s, x, dy)
        r()
        if not conj:
            add(s, y, x)
        p24.payprod(s, fac, x, my)
        if not conj:
            add(s, y, x)


def service_proj(s, f_bit, c1, b_pair, f_pair, up, rev):
    """Normalized-pivot digit service: 24Q scratch (peak 842+24 = 866Q)."""
    op_b = 'M' if up else 'D'
    op_f = ('M' if rev else 'IT') if up else ('T' if rev else 'D')
    items = [raw_proj(s, f_bit, c1, b_pair, op_b), raw_proj(s, f_bit, c1, f_pair, op_f)]
    n = norm_proj(s, c1)
    p24.tower(s, n)
    t = p24.subnorm(s, n)
    p24.tower(s, t)
    q = p24.subnorm(s, t)
    g.emit_inv3_inplace(s, q)
    u, t_signs = p24.cut(s, t, q)
    p24.subnorm(s, u, s.hmr(q))
    p24.tower(s, u, True)
    p, n_signs = p24.cut(s, n, u)
    p24.subnorm(s, p, s.hmr(u))
    p24.tower(s, p, True)

    scale_debt = []
    for z, _, _, div in items:
        if div:
            for x in z:
                y = s.alloc(12)
                xorprod(s, p, x, y)
                s.swap(x, y)
                scale_debt.append((s.hmr(y), x))
    for item in items:
        if item[-1]:
            pay_component_proj(s, f_bit, c1, item, 0)
    if any(not item[-1] for item in items):
        coeff0 = s.alloc(12)
        add(s, p, coeff0)
        cadd(s, f_bit, p, coeff0)
        for item in items:
            if not item[-1]:
                pay_component_proj(s, f_bit, c1, item, 0, coeff0)
        cadd(s, f_bit, p, coeff0)
        add(s, p, coeff0)
        s.release(coeff0)
    for item in items:
        if item[-1]:
            pay_component_proj(s, f_bit, c1, item, 1)
    if any(not item[-1] for item in items):
        coeff1 = s.alloc(12)
        xorprod(s, p, c1, coeff1)
        for item in items:
            if not item[-1]:
                pay_component_proj(s, f_bit, c1, item, 1, coeff1)
        mask = s.hmr(coeff1)
        p24.payprod(s, p, c1, mask)
        s.settle(mask)
    for _, pair, _, _ in items:
        for m in pair:
            s.settle(m)

    p24.tower(s, p)
    u = p24.subnorm(s, p)
    p_signs = s.hmr(p)
    n = norm_proj(s, c1)
    p24.pay_scale(s, n, scale_debt)
    p24.tower(s, n)
    p24.replay_cut(s, n, n_signs)
    p24.inverse_sign(s, n, u, p_signs)
    p24.tower(s, u)
    u_signs = s.hmr(u)
    t = p24.subnorm(s, n)
    p24.tower(s, t)
    p24.replay_cut(s, t, t_signs)
    e = p24.subnorm(s, t)
    q = s.alloc(3)
    add(s, e, q)
    g.emit_inv3_inplace(s, q)
    p24.inverse_sign(s, t, q, u_signs)
    p24.pay_inv3(s, e, s.hmr(q))
    p24.subnorm(s, t, s.hmr(e))
    p24.tower(s, t, True)
    p24.subnorm(s, n, s.hmr(t))
    p24.tower(s, n, True)
    norm_proj(s, c1, n)


# --- Complete 17-step monic gate solver for any k_cross in 2..17 ---

def solve_gates_monic(s, w, reverse, *, k_cross=2):
    """Complete 70-word (840 Q data) monic 17-step quadratic solver.

    Peak width: 866 Q for k_cross == 2; 867 Q for k_cross in 3..17.
    """
    assert len(w) == 70 and 2 <= k_cross <= 17
    old = s.hmr_targets.copy(), s.hmr_paid.copy()
    start = s.t_count()
    price = Counter()

    def task(name, fn, *args, **kwargs):
        t0 = s.t_count()
        res = fn(s, *args, **kwargs)
        price[name] += s.t_count() - t0
        return res

    A = w[0:35:2]
    B = w[1:35:2]
    U = w[35:69:2]
    V = w[36:69:2]
    W = U + V
    cgrid = grid18_const()

    def swap_uv():
        for u_w, v_w in zip(U, V, strict=True):
            s.swap(u_w, v_w)

    if reverse:
        swap_uv()
    task('endpoint', top_monic, A, B, W, False, reverse)
    linear(s, 'grid', B, False, False)
    xor_const_vec(s, B, cgrid)
    linear(s, 'grid', A[:-1], False, False)
    linear(s, 'grid', W[:-1], False, reverse)

    # Static register schedule for both SL_2 and Projective phases
    G = [None] * 33 + [W[-1]]
    tape = {}
    sl2_steps = {}
    proj_steps = {}

    if k_cross < 17:
        W3 = A[16]  # C_16 register
        b_body, c_body, f = B, A[:16], W[:-1]
        for m in range(17, k_cross, -1):
            sl2_steps[m] = (b_body, c_body, f)
            G[2*m-3:2*m-1] = f[:2]
            tape[m] = b_body[:2]
            b_body, c_body, f = c_body, b_body[2:], f[2:]
        cross_b, cross_c, cross_f = b_body, c_body, f
        b_hat = cross_b + [cross_c[0]]
        c_rest = cross_c[1:] + [W3]
        f_hat = cross_f
    else:
        W3 = None
        b_hat = B + [A[0]]
        c_rest = A[1:17]
        f_hat = W[:-1]

    for m in range(k_cross, 1, -1):
        proj_steps[m] = (b_hat, c_rest, f_hat)
        G[2*m-3:2*m-1] = f_hat[:2]
        tape[m] = b_hat[:2]
        low_b = b_hat[2:]
        b_hat = [low_b[0]] + c_rest
        c_rest = low_b[1:]
        f_hat = f_hat[2:]
    # At m = 1: b_hat has 2 words [B^(1)_0, B^(1)_1], c_rest is empty, f_hat has 1 word G[0]
    m1_b0, m1_b1 = b_hat
    G[0] = f_hat[0]
    assert not c_rest and set(sum(G, [])) == set(sum(W, []))

    flag = s.alloc(1)  # live = 841
    tape_a1 = []

    # ================== DESCENT ==================
    # m = 17 stop (u_17 = 1 constant; live = 841)
    task('stop', mark_general, 17, None, B[0], A[0], A[1], flag, False,
         lead_is_one=True, split_zero=False)

    if k_cross < 17:
        for m in range(17, k_cross, -1):
            bm, cm, fm = sl2_steps[m]
            op_b = 'D'
            op_f = 'T' if reverse else 'D'
            task('digits', p24.pair24, cm[:2], bm[:2], fm[:2], op_b, op_f, spare=24)

            if m == 17:
                task('tails', common_monic, bm, cm, W3, fm, reverse)
                if m - 1 > k_cross:
                    b_nxt, c_nxt, _ = sl2_steps[16]
                    task('stop', mark_general, 16, W3, b_nxt[0], c_nxt[0], c_nxt[1], flag, False,
                         split_zero=False)
                    tape_a1.append(bm[1])
                else:
                    # k_cross == 16: allocate u and step (1, C16) -> (u_16, v_16)
                    uk_reg = s.alloc(12)
                    s.x(uk_reg[0])
                    task('sl2_track', sl2_step_fwd, bm[1], uk_reg, W3)
                    tape_a1.append(bm[1])
            else:
                u = s.alloc(12)
                s.x(u[0])
                task('sl2_track', sl2_apply, tape_a1, u, W3, False)
                task('tails', common_monic, bm, cm, W3, fm, reverse)
                if m - 1 > k_cross:
                    b_nxt, c_nxt, _ = sl2_steps[m - 1]
                    task('stop', mark_general, m - 1, W3, b_nxt[0], c_nxt[0], c_nxt[1], flag, False,
                         split_zero=True)
                    task('sl2_track', sl2_apply, tape_a1, u, W3, True)
                    s.x(u[0])
                    s.release(u)
                    tape_a1.append(bm[1])
                    assert s.live == 841
                else:
                    task('sl2_track', sl2_step_fwd, bm[1], u, W3)
                    tape_a1.append(bm[1])
                    uk_reg = u

        # Stop check at m = k_cross (live = 853)
        c1_cross = cross_c[1] if k_cross >= 3 else W3
        task('stop', mark_general, k_cross, uk_reg, cross_b[0], cross_c[0], c1_cross, flag, False,
             split_zero=True)

        # Enter Projective Q-Gauge at m = k_cross (symmetric M_k^-1 release, peak 866 Q)
        t_g = s.t_count()
        f_bit = s.alloc(1)  # live = 854
        zero(s, cross_c[0], f_bit)
        if k_cross == 2:
            cadd(s, f_bit, W3, cross_c[0])
        else:
            cswap(s, f_bit, cross_c[0], cross_c[1])
            cadd(s, f_bit, cross_c[0], cross_c[1])
        s.swap(cross_c[0], uk_reg)
        sl2_apply(s, tape_a1, cross_c[0], W3, True)
        s.x(cross_c[0][0])
        s.swap(cross_c[0], uk_reg)
        s.release(uk_reg)  # live = 842
        assert s.live == 842

        lam_w = tower_inv_make(s, cross_c[0])
        for reg in cross_b + cross_c[1:] + [W3]:
            scale_with_inv(s, lam_w, cross_c[0], reg)
        for fw in cross_f:
            if reverse:
                scale_with_inv(s, cross_c[0], lam_w, fw)
            else:
                scale_with_inv(s, lam_w, cross_c[0], fw)
        s.swap(cross_c[0], lam_w)
        tower_inv_clear(s, cross_c[0], lam_w)
        sl2_apply(s, tape_a1, cross_c[0], W3, False)
        assert s.live == 842
        price['gauge_entry_exit'] += s.t_count() - t_g
    else:
        # k_cross == 17: enter Projective Q-Gauge directly at m = 17
        t_g = s.t_count()
        f_bit = s.alloc(1)  # live = 842
        zero(s, A[0], f_bit)
        cswap(s, f_bit, A[0], A[1])
        cadd(s, f_bit, A[0], A[1])
        lam_w = tower_inv_make(s, A[0])
        for reg in B + A[1:17]:
            scale_with_inv(s, lam_w, A[0], reg)
        for fw in W[:-1]:
            if reverse:
                scale_with_inv(s, A[0], lam_w, fw)
            else:
                scale_with_inv(s, lam_w, A[0], fw)
        s.swap(A[0], lam_w)
        tower_inv_clear(s, A[0], lam_w)
        assert s.live == 842
        price['gauge_entry_exit'] += s.t_count() - t_g

    # Projective Q-Gauge descent: m = k_cross down to 2
    for m in range(k_cross, 1, -1):
        bh, cr, fh = proj_steps[m]
        task('digits', service_proj, f_bit, cr[0], bh[:2], fh[:2], False, reverse)
        task('tails', common_proj, bh, cr, fh, reverse)
        low_b = bh[2:]
        f_next = fh[2:]
        task('stop', mark_general, m - 1, cr[-1], None, low_b[0],
             low_b[1] if m - 1 >= 2 else [], flag, False, B0_bit=f_bit, split_zero=False)

        t_tr = s.t_count()
        if m - 1 >= 2:
            f_next_bit = s.alloc(1)  # live = 843 -> peak 867 during scale_with_inv
            zero(s, low_b[0], f_next_bit)
            cswap(s, f_next_bit, low_b[0], low_b[1])
            cadd(s, f_next_bit, low_b[0], low_b[1])
            rho_w = tower_inv_make(s, low_b[0])
            for reg in cr + low_b[1:]:
                scale_with_inv(s, rho_w, low_b[0], reg)
            for fw in f_next:
                if reverse:
                    scale_with_inv(s, low_b[0], rho_w, fw)
                else:
                    scale_with_inv(s, rho_w, low_b[0], fw)
            s.swap(low_b[0], rho_w)
            tower_inv_clear(s, low_b[0], rho_w)
            cadd(s, f_bit, cr[0], low_b[0])
            zero(s, low_b[0], f_bit)
            s.release(f_bit)
            f_bit = f_next_bit
            assert s.live == 842
            price['gauge_step'] += s.t_count() - t_tr
        else:
            # m == 2 -> m == 1: no f_next_bit needed, live stays <= 842 -> peak 866!
            rho1_w = tower_inv_make(s, low_b[0])
            scale_with_inv(s, rho1_w, low_b[0], cr[0])
            if reverse:
                scale_with_inv(s, low_b[0], rho1_w, f_next[0])
            else:
                scale_with_inv(s, rho1_w, low_b[0], f_next[0])
            s.swap(low_b[0], rho1_w)
            tower_inv_clear(s, low_b[0], rho1_w)
            cadd(s, f_bit, cr[0], low_b[0])
            zero(s, low_b[0], f_bit)
            s.release(f_bit)
            f_bit = None
            assert s.live == 841
            price['m1_gauge'] += s.t_count() - t_tr

    # ================== CENTER FOLD ==================
    task('fold', middle, G, tape, reverse)
    assert s.live == 841

    # ================== ASCENT ==================
    # Projective Q-Gauge ascent: m = 2 up to k_cross
    for m in range(2, k_cross + 1):
        bh, cr, fh = proj_steps[m]
        low_b = bh[2:]
        f_next = fh[2:]

        t_tr = s.t_count()
        if m == 2:
            f_bit = s.alloc(1)  # live = 842
            zero(s, low_b[0], f_bit)
            cadd(s, f_bit, cr[0], low_b[0])
            sig1_w = tower_inv_make(s, low_b[0])
            scale_with_inv(s, sig1_w, low_b[0], cr[0])
            if reverse:
                scale_with_inv(s, sig1_w, low_b[0], f_next[0])
            else:
                scale_with_inv(s, low_b[0], sig1_w, f_next[0])
            s.swap(low_b[0], sig1_w)
            tower_inv_clear(s, low_b[0], sig1_w)
            assert s.live == 842
            price['m1_gauge'] += s.t_count() - t_tr
        else:
            f_prev = s.alloc(1)  # live = 843 -> peak 867
            zero(s, low_b[0], f_prev)
            cadd(s, f_prev, cr[0], low_b[0])
            sig_w = tower_inv_make(s, low_b[0])
            for reg in cr + low_b[1:]:
                scale_with_inv(s, sig_w, low_b[0], reg)
            for fw in f_next:
                if reverse:
                    scale_with_inv(s, sig_w, low_b[0], fw)
                else:
                    scale_with_inv(s, low_b[0], sig_w, fw)
            s.swap(low_b[0], sig_w)
            tower_inv_clear(s, low_b[0], sig_w)
            cadd(s, f_bit, low_b[0], low_b[1])
            cswap(s, f_bit, low_b[0], low_b[1])
            zero(s, low_b[0], f_bit)
            s.release(f_bit)
            f_bit = f_prev
            assert s.live == 842
            price['gauge_step'] += s.t_count() - t_tr

        task('stop', mark_general, m - 1, cr[-1], None, low_b[0],
             low_b[1] if m - 1 >= 2 else [], flag, True, B0_bit=f_bit, split_zero=False)
        task('tails', common_proj, bh, cr, fh, not reverse)
        task('digits', service_proj, f_bit, cr[0], bh[:2], fh[:2], True, reverse)

    if k_cross < 17:
        # Exit Projective Q-Gauge at m = k_cross
        t_g = s.t_count()
        sl2_apply(s, tape_a1, cross_c[0], W3, True)
        sig_w = tower_inv_make(s, cross_c[0])
        for reg in cross_b + cross_c[1:] + [W3]:
            scale_with_inv(s, sig_w, cross_c[0], reg)
        for fw in cross_f:
            if reverse:
                scale_with_inv(s, sig_w, cross_c[0], fw)
            else:
                scale_with_inv(s, cross_c[0], sig_w, fw)
        s.swap(cross_c[0], sig_w)
        tower_inv_clear(s, cross_c[0], sig_w)
        u = s.alloc(12)  # live = 854
        s.x(u[0])
        sl2_apply(s, tape_a1, u, W3, False)
        if k_cross == 2:
            cadd(s, f_bit, W3, cross_c[0])
        else:
            cadd(s, f_bit, cross_c[0], cross_c[1])
            cswap(s, f_bit, cross_c[0], cross_c[1])
        zero(s, cross_c[0], f_bit)
        s.release(f_bit)  # live = 853
        price['gauge_entry_exit'] += s.t_count() - t_g

        c1_cross = cross_c[1] if k_cross >= 3 else W3
        task('stop', mark_general, k_cross, u, cross_b[0], cross_c[0], c1_cross, flag, True,
             split_zero=True)

        # SL_2-Infinity ascent: m = k_cross + 1 up to 17
        for m in range(k_cross + 1, 18):
            bm, cm, fm = sl2_steps[m]
            if m == k_cross + 1:
                a1 = tape_a1.pop()
                assert a1 == bm[1]
                task('sl2_track', sl2_step_inv, a1, u, W3)
            task('tails', common_monic, bm, cm, W3, fm, not reverse)
            if m < 17 or k_cross == 16:
                task('sl2_track', sl2_apply, tape_a1, u, W3, True)
                s.x(u[0])
                s.release(u)
            assert s.live == 841

            op_b = 'M'
            op_f = 'M' if reverse else 'IT'
            task('digits', p24.pair24, cm[:2], bm[:2], fm[:2], op_b, op_f, spare=24)

            if m < 16:
                a1_next = tape_a1.pop()
                assert a1_next == sl2_steps[m + 1][0][1]
                u = s.alloc(12)
                s.x(u[0])
                task('sl2_track', sl2_apply, tape_a1, u, W3, False)
                task('stop', mark_general, m, W3, bm[0], cm[0], cm[1], flag, True, split_zero=True)
            elif m == 16:
                a1_next = tape_a1.pop()
                assert a1_next == sl2_steps[17][0][1]
                task('stop', mark_general, 16, W3, bm[0], cm[0], cm[1], flag, True, split_zero=False)
            else:
                task('stop', mark_general, 17, None, bm[0], cm[0], cm[1], flag, True,
                     lead_is_one=True, split_zero=False)
    else:
        # k_cross == 17: exit Projective Q-Gauge directly at m = 17
        t_g = s.t_count()
        sig_w = tower_inv_make(s, A[0])
        for reg in B + A[1:17]:
            scale_with_inv(s, sig_w, A[0], reg)
        for fw in W[:-1]:
            if reverse:
                scale_with_inv(s, sig_w, A[0], fw)
            else:
                scale_with_inv(s, A[0], sig_w, fw)
        s.swap(A[0], sig_w)
        tower_inv_clear(s, A[0], sig_w)
        cadd(s, f_bit, A[0], A[1])
        cswap(s, f_bit, A[0], A[1])
        zero(s, A[0], f_bit)
        s.release(f_bit)
        assert s.live == 841
        price['gauge_entry_exit'] += s.t_count() - t_g
        task('stop', mark_general, 17, None, B[0], A[0], A[1], flag, True,
             lead_is_one=True, split_zero=False)

    assert not tape_a1
    s.release(flag)
    assert s.live == 840

    xor_const_vec(s, B, cgrid)
    linear(s, 'grid', B, True, True)
    linear(s, 'grid', A[:-1], True, True)
    linear(s, 'grid', W[:-1], True, reverse)
    task('endpoint', top_monic, A, B, W, True, reverse)
    if not reverse:
        swap_uv()
    assert s.live == 840
    assert old == (s.hmr_targets, s.hmr_paid)
    assert sum(price.values()) == s.t_count() - start
    return dict(price)


def pack_monic_ports(d_monic, p_monic, L_monic):
    x = ref.sqrt_table[d_monic]
    a = x[::2]
    b17 = x[1:35:2]
    assert np.all(x[35] == 1)
    u = ref.sqrt_table[p_monic]
    T = u[34]
    U = u[:34:2] ^ mul(b17, T)
    V = u[1:34:2]
    n = d_monic.shape[1]
    src = blank(70, n)
    tgt = blank(70, n)
    src[0:35:2] = a
    src[1:35:2] = b17
    src[35:69:2] = U
    src[36:69:2] = V
    src[69] = T
    tgt[:35] = src[:35]
    tgt[35:69:2] = L_monic[1:34:2]
    tgt[36:69:2] = L_monic[0:34:2]
    tgt[69] = L_monic[34]
    return src.T.astype(np.uint16), tgt.T.astype(np.uint16)


def gate_verify(src, tgt, k_cross):
    spare = 26 if k_cross == 2 else 27
    n = len(src)
    w = [list(range(12*i, 12*(i+1))) for i in range(70)]
    s = g.ExactGateSim(pack(src.T), n, spare, 840)
    before = s.v.copy()
    f_ledger = solve_gates_monic(s, w, False, k_cross=k_cross)
    s.check_clean()
    equal(s, w, tgt.T)
    mid = s.next_mid
    ops = s.ops.copy()
    fwd_t = s.t_count()
    phase = ag.phase_probe(s, 840)
    after = s.ops.copy()
    r_ledger = solve_gates_monic(s, w, True, k_cross=k_cross)
    rec = ag.measurement(s, before, phase, ops, mid, n, fwd_t, s.t_count() - fwd_t, after)
    rec.update(
        k_cross=k_cross,
        forward_ledger=f_ledger,
        return_ledger=r_ledger,
        input_sha=sha(src),
        output_sha=sha(tgt),
    )
    return rec


def make_synthetic_stress():
    """Construct monic (D*, P*) pairs explicitly exercising all 18 stop orders,
    f_k == 1 (C^(k)[0] == 0), u_m == 0, and d_2 == 0 in M_2."""
    rng = np.random.default_rng(20261229)
    ds, ps = [], []

    for s_ord in range(18):
        for _ in range(3):
            d = np.zeros(36, dtype=I32)
            d[35] = 1
            if s_ord < 17:
                d[2*s_ord:35] = rng.integers(0, 4096, size=35 - 2*s_ord, dtype=I32)
                d[2*s_ord] = int(rng.integers(1, 4096))
            x = ref.sqrt_table[d[:, None]]
            a, b = x[::2], x[1::2]
            c = rem(a, b)
            bg = mp.const('grid', b, False, False)
            cg = mp.const('grid', c, False, False)
            ok = True
            for m in range(17, 0, -1):
                cw = mp.qdigit(cg)
                if not cw.any():
                    if cg.any():
                        ok = False
                        break
                    cg[0, 0] ^= bg[-1, 0]
                if m == 1:
                    break
                q = mp.ext(mp.reciprocal(cg[:2]), bg[:2])
                low = bg[2:].copy()
                mp.tails(q, q, cg, low, blank(2*m-3, 1), False, False, Counter())
                bg, cg = cg, low
            if not ok:
                continue
            p = np.zeros(35, dtype=I32)
            p[2*s_ord:] = rng.integers(0, 4096, size=35 - 2*s_ord, dtype=I32)
            ds.append(d)
            ps.append(p)

    def build_from_m(m0, cg_init, bg_init, a1_list):
        bg = np.array(bg_init, dtype=I32)[:, None]
        cg = np.array(cg_init, dtype=I32)[:, None]
        for m in range(m0 + 1, 18):
            a0 = int(rng.integers(0, 4096))
            a1 = a1_list[m - m0 - 1]
            alpha = np.array([[a0], [a1]], dtype=I32)
            r = cg.copy()
            c_prev = bg
            mp.tails(alpha, alpha, c_prev, r, blank(2*m-3, 1), False, True, Counter())
            d_pair = mp.ext(c_prev[:2], alpha)
            bg = np.vstack((d_pair, r))
            cg = c_prev
        b_mon = mp.const('grid', bg, True, True)
        c_mon = mp.const('grid', cg, True, True)
        if b_mon[17, 0] == 0:
            return None
        s_inv = I[int(b_mon[17, 0])]
        b_mon = mul(b_mon, s_inv)
        c_mon = mul(c_mon, s_inv)
        tau = int(rng.integers(0, 4096))
        a_mon = np.vstack((c_mon ^ mul(tau, b_mon[:17]), np.array([[tau]], dtype=I32)))
        d = blank(36, 1)
        d[::2] = sq(a_mon)
        d[1::2] = sq(b_mon)
        assert int(d[35, 0]) == 1
        p = rng.integers(0, 4096, size=(35, 1), dtype=I32)
        return d[:, 0], p[:, 0]

    # Targeted f_2 == 1 and u_2 == 0
    for k in range(16):
        a1_list = [int(rng.integers(1, 4096)) for _ in range(15)]
        res = build_from_m(2, [0, int(rng.integers(1, 4096))],
                           [int(rng.integers(0, 4096)), int(rng.integers(0, 4096)),
                            0 if k < 4 else int(rng.integers(1, 4096))], a1_list)
        if res is not None:
            ds.append(res[0])
            ps.append(res[1])

    # Targeted d_2 == 0 in M_2
    for _ in range(8):
        a1_hi = [int(rng.integers(1, 4096)) for _ in range(14)]
        u_t, v_t = 0, 1
        for a1 in a1_hi:
            u_t, v_t = v_t, u_t ^ GF.mul(a1, v_t)
        if v_t != 0:
            a1_3 = GF.div(u_t, v_t)
            res = build_from_m(2, [0, int(rng.integers(1, 4096))],
                               [int(rng.integers(0, 4096)), int(rng.integers(0, 4096)),
                                int(rng.integers(1, 4096))], [a1_3] + a1_hi[::-1])
            if res is not None:
                ds.append(res[0])
                ps.append(res[1])

    # Targeted f_6 == 1 (C^(6)[0] == 0) and f_17 == 1 (C^(17)[0] == 0)
    for m0 in (6, 17):
        for _ in range(4):
            cg_i = [0, int(rng.integers(1, 4096))] + [int(rng.integers(0, 4096)) for _ in range(m0 - 2)]
            bg_i = [int(rng.integers(0, 4096)) for _ in range(m0)] + [int(rng.integers(1, 4096))]
            a1_list = [int(rng.integers(1, 4096)) for _ in range(17 - m0)]
            res = build_from_m(m0, cg_i, bg_i, a1_list)
            if res is not None:
                # Verify no intermediate nonzero C divisible by Q below m0
                x = ref.sqrt_table[res[0][:, None]]
                a, b = x[::2], x[1::2]
                bg = mp.const('grid', b, False, False)
                cg = mp.const('grid', rem(a, b), False, False)
                ok = True
                for m in range(17, 0, -1):
                    cw = mp.qdigit(cg)
                    if not cw.any():
                        if cg.any():
                            ok = False
                            break
                        cg[0, 0] ^= bg[-1, 0]
                    if m == 1:
                        break
                    q = mp.ext(mp.reciprocal(cg[:2]), bg[:2])
                    low = bg[2:].copy()
                    mp.tails(q, q, cg, low, blank(2*m-3, 1), False, False, Counter())
                    bg, cg = cg, low
                if ok:
                    ds.append(res[0])
                    ps.append(res[1])

    return np.array(ds, dtype=I32).T, np.array(ps, dtype=I32).T


def summarize_words(ledger):
    inv_keys = ('inverse', 'gauge_inv')
    inv_c = sum(ledger.get(k, 0) for k in inv_keys)
    mul_c = sum(v for k, v in ledger.items() if k not in inv_keys)
    return dict(M=mul_c, I=inv_c, ledger=dict(ledger))


def main():
    check7()
    quick = '--fast' in sys.argv
    key_ks = (2, 6, 17)
    syn_gate_ks = (2, 5, 6, 7, 17)

    # 1. Synthetic stress test across k_cross = 2, 6, 17 (words + gates)
    ds, ps = make_synthetic_stress()
    xs = ref.sqrt_table[ds]
    us = ref.sqrt_table[ps]
    Ts = us[34]
    payload_s = np.vstack((us[:34:2] ^ mul(xs[1:35:2], Ts), us[1:34:2]))
    y_ref_s = None
    syn_word_curve = {}
    obs_syn = {}
    for kc in range(2, 18):
        a1, b1, y_k, pf_k, ob_k = word_monic_core(xs[::2], xs[1:35:2], payload_s, False,
                                                  k_cross=kc, collect_obs=(kc in (2, 6)))
        a2, b2, z_k, pr_k, _ = word_monic_core(a1, b1, y_k, True, k_cross=kc)
        eq(z_k, payload_s)
        if y_ref_s is None:
            y_ref_s = y_k
        else:
            eq(y_k, y_ref_s)
        sf, sr = summarize_words(pf_k), summarize_words(pr_k)
        syn_word_curve[str(kc)] = dict(
            forward_M=sf['M'], forward_I=sf['I'], return_M=sr['M'], return_I=sr['I'],
            both_M=sf['M'] + sr['M'], both_I=sf['I'] + sr['I'],
            forward_ledger=sf['ledger'], return_ledger=sr['ledger'],
        )
        if kc in (2, 6):
            obs_syn[str(kc)] = dict(ob_k)

    assert obs_syn['2']['f2_one'] >= 10 and obs_syn['2']['d2_zero'] >= 1 and obs_syn['2']['u2_zero'] >= 1
    assert all(obs_syn['2'][f'stop_{m}'] >= 1 for m in range(1, 18))
    assert obs_syn['6']['f6_one'] >= 1

    L_syn = blank(35, ds.shape[1])
    L_syn[:34:2], L_syn[1:34:2], L_syn[34] = y_ref_s[:17], y_ref_s[17:], Ts
    K_syn = dw.apply(ds, L_syn)
    ps_back, L_back = reverse_raw(ds, K_syn)
    eq(ps_back, ps)
    eq(L_back, L_syn)
    src_s, tgt_s = pack_monic_ports(ds, ps, L_syn)

    syn_gates = {}
    for kc in syn_gate_ks:
        rec = gate_verify(src_s, tgt_s, kc)
        syn_gates[str(kc)] = rec
        print(f'VERIFIED synthetic k={kc}', ds.shape[1], 'peak_Q', rec['peak_Q'],
              'fwd_T', rec['forward_T'], 'ret_T', rec['return_T'],
              'both_T', rec['forward_T'] + rec['return_T'], flush=True)
    # Confirm k_cross = 6 is the exact local minimum on gates!
    t_of = lambda kc: syn_gates[str(kc)]['forward_T'] + syn_gates[str(kc)]['return_T']
    assert t_of(6) < t_of(5) and t_of(6) < t_of(7) and t_of(6) < t_of(2) and t_of(6) < t_of(17)

    # 2. Reference cohorts: ALL 103078 inputs on words (k=2, 6, 17)
    rows, P = dw.data()
    start = 0
    cohorts = {}
    X_all, Y_all = [], []
    obs_all = Counter()
    word_prices = None
    for name, length in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        take = 256 if quick and name == 'weighted' else length
        stat = Counter()
        hh = Hs('D_K', 'canonical', 'monic_D_P')
        obs_c = Counter()
        for pos in range(start, start + take, 2048):
            sl = slice(pos, min(pos + 2048, start + take))
            d_raw = rows[sl, :36].T.astype(I32)
            p_raw = P[sl].T.astype(I32)
            old_K = rows[sl, 71:].T.astype(I32)
            dm, pm = monic_scale(d_raw, p_raw)
            x = ref.sqrt_table[dm]
            u = ref.sqrt_table[pm]
            T = u[34]
            payload = np.vstack((u[:34:2] ^ mul(x[1:35:2], T), u[1:34:2]))

            y_main = None
            cur_prices = {}
            for kc in key_ks:
                aa, bb, y_k, pf_k, ob_k = word_monic_core(x[::2], x[1:35:2], payload, False,
                                                          k_cross=kc, collect_obs=True)
                ar, br, z_k, pr_k, _ = word_monic_core(aa, bb, y_k, True, k_cross=kc)
                eq(z_k, payload)
                if y_main is None:
                    y_main = y_k
                    obs_c.update(ob_k)
                    obs_all.update(ob_k)
                else:
                    eq(y_k, y_main)
                    for fk in (f'f{kc}_one', f'd{kc}_zero', f'u{kc}_zero'):
                        if fk in ob_k:
                            obs_c[fk] += ob_k[fk]
                            obs_all[fk] += ob_k[fk]
                cur_prices[str(kc)] = dict(forward=summarize_words(pf_k), return_=summarize_words(pr_k))
            if word_prices is None:
                word_prices = cur_prices
            else:
                assert word_prices == cur_prices

            L_m = blank(35, len(T))
            L_m[:34:2], L_m[1:34:2], L_m[34] = y_main[:17], y_main[17:], T
            K_m = dw.apply(dm, L_m)
            pm_back, Lm_back = reverse_raw(dm, K_m)
            eq(pm_back, pm)
            eq(Lm_back, L_m)
            for h, ix in groups(first(d_raw)):
                eq(rem(K_m[:, ix] ^ old_K[:, ix], d_raw[h:, ix]), blank(35 - h, len(d_raw[0, ix])))

            src_b, tgt_b = pack_monic_ports(dm, pm, L_m)
            X_all.append(src_b)
            Y_all.append(tgt_b)
            stat['rows'] += len(src_b)
            stat['changed_K'] += pop((K_m != old_K).any(axis=0))
            hh['D_K'].update(canonical_bytes(np.vstack((d_raw, K_m))))
            hh['canonical'].update(canonical_bytes(np.vstack((d_raw, old_K))))
            hh['monic_D_P'].update(canonical_bytes(np.vstack((dm[:35], pm))))
        start += length
        hs = hexes(hh)
        if not quick:
            assert hs['canonical'] == read(R9 / 'receipts' / 'dual35.json')['VERIFIED']['cohorts'][name]['hashes']['all_D_K']
            qref = read(ROOT12 / 'receipts' / 'quadratic.json')['VERIFIED']['cohorts'][name]['hashes']['D_K']
            assert hs['D_K'] == qref
        cohorts[name] = dict(counts=dict(stat), constraints=dict(obs_c), hashes=hs, failed=0)
        print('VERIFIED words', name, dict(stat), dict(obs_c), flush=True)

    X_cat = np.vstack(X_all)
    Y_cat = np.vstack(Y_all)
    del X_all, Y_all
    gc.collect()

    # 3. Full ExactGateSim verification on ALL reference inputs for BOTH k_cross=2 (866 Q) and k_cross=6 (867 Q)!
    phys_by_k = {}
    for kc in (2, 6):
        phys = gate_verify(X_cat, Y_cat, kc)
        phys_by_k[str(kc)] = phys
        gc.collect()
        print(f'VERIFIED gates k={kc}', len(X_cat), 'peak_Q', phys['peak_Q'],
              'fwd_T', phys['forward_T'], 'ret_T', phys['return_T'],
              'both_T', phys['forward_T'] + phys['return_T'],
              'signs', phys['sign_lane_pairs'], flush=True)
        print(f'  FWD LEDGER k={kc}', phys['forward_ledger'], flush=True)
        print(f'  RET LEDGER k={kc}', phys['return_ledger'], flush=True)

    if quick:
        return

    qref_phys = read(ROOT12 / 'receipts' / 'quadratic.json')['VERIFIED']['physical']
    q_both_T = qref_phys['forward_T'] + qref_phys['return_T']

    def arch_entry(kc):
        sk = str(kc)
        wp = word_prices[sk]
        entry = dict(
            k_cross=kc,
            words=wp,
            words_both=dict(M=wp['forward']['M'] + wp['return_']['M'],
                            I=wp['forward']['I'] + wp['return_']['I']),
            synthetic_gates=syn_gates[sk],
        )
        if sk in phys_by_k:
            gp = phys_by_k[sk]
            entry['reference_gates'] = gp
            entry['delta_Q_vs_quadratic_889'] = qref_phys['peak_Q'] - gp['peak_Q']
            entry['delta_T_vs_quadratic_106828'] = (gp['forward_T'] + gp['return_T']) - q_both_T
        return entry

    missing = [
        'role exchange for a nonzero multiple of Q',
        'direct input preparation from the 70 raw moments and monic synthesis boundary',
        'Chien scan integration and full qualification',
    ]
    p2 = phys_by_k['2']
    p6 = phys_by_k['6']
    verified = dict(
        spdx='Apache-2.0',
        owner='neon_monic',
        scope='Strictly monic (D*, P*) 70-word (840 Q data) 17-step quadratic solver eliminating the 12 redundant B_17 wires through all 17 steps. Parameterized Hybrid SL_2-Infinity + Projective Q-Gauge family verified on all 103078 reference inputs (words for k=2,6,17; full ExactGateSim gates for k=2 at 866 Q and k=6 at 867 Q) plus synthetic stress suite (words k=2..17; gates k=2,6,17). Excludes nonzero pivots divisible by Q.',
        script_sha256=digest(HERE / 'check.py'),
        place_ascending=[D, 1, 1],
        data_words=70,
        data_Q=840,
        baseline_quadratic_ref=dict(
            peak_Q=qref_phys['peak_Q'],
            forward_T=qref_phys['forward_T'],
            return_T=qref_phys['return_T'],
            both_T=q_both_T,
        ),
        architectures={
            'k2_min_width_866Q': arch_entry(2),
            'k6_min_T_867Q': arch_entry(6),
            'k17_full_projective_gauge_867Q': arch_entry(17),
        },
        word_tradeoff_k2_to_k17=syn_word_curve,
        cohorts=cohorts,
        reference_constraints_total=dict(obs_all),
        synthetic_stress=dict(
            rows=int(ds.shape[1]),
            constraints=obs_syn,
            gate_optimum_check_k5_k6_k7={
                str(kc): dict(
                    peak_Q=syn_gates[str(kc)]['peak_Q'],
                    forward_T=syn_gates[str(kc)]['forward_T'],
                    return_T=syn_gates[str(kc)]['return_T'],
                    both_T=syn_gates[str(kc)]['forward_T'] + syn_gates[str(kc)]['return_T'],
                )
                for kc in syn_gate_ks
            },
        ),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )
    projected = dict(
        build=False,
        new_score=None,
        net_saving=None,
        full_Q=None,
        full_T=None,
        missing=missing,
    )
    handoff = dict(
        spdx='Apache-2.0',
        owner='neon_monic',
        status='VERIFIED_WORDS_AND_GATES',
        build=False,
        net_saving=None,
        new_score=None,
        program='check.py',
        receipt='receipt.json',
        report='REPORT.md',
        data_Q=840,
        min_width_point=dict(
            k_cross=2, peak_Q=p2['peak_Q'], delta_Q_vs_889=889 - p2['peak_Q'],
            forward_T=p2['forward_T'], return_T=p2['return_T'],
            both_T=p2['forward_T'] + p2['return_T'],
            sign_lane_pairs=p2['sign_lane_pairs'],
        ),
        min_T_point=dict(
            k_cross=6, peak_Q=p6['peak_Q'], delta_Q_vs_889=889 - p6['peak_Q'],
            forward_T=p6['forward_T'], return_T=p6['return_T'],
            both_T=p6['forward_T'] + p6['return_T'],
            sign_lane_pairs=p6['sign_lane_pairs'],
        ),
        full_projective_synthetic_point=dict(
            k_cross=17, peak_Q=syn_gates['17']['peak_Q'],
            forward_T=syn_gates['17']['forward_T'], return_T=syn_gates['17']['return_T'],
            both_T=syn_gates['17']['forward_T'] + syn_gates['17']['return_T'],
        ),
        reference_rows=len(X_cat),
        synthetic_rows=int(ds.shape[1]),
        failed=0,
        missing=missing,
    )
    (HERE / 'receipt.json').write_text(
        json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print('VERIFIED RECEIPTS', digest(HERE / 'receipt.json'), digest(HERE / 'handoff.json'), flush=True)


if __name__ == '__main__':
    main()
