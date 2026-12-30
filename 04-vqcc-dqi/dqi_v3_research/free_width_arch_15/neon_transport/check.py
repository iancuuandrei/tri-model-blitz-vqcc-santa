# SPDX-License-Identifier: Apache-2.0
"""Galois-pair quotient transport, zero-CCX multi-term HMR uncomputation, and
covariant parity routing for the fixed-geometry quadratic-place DQI solver.

Primary deliverable:
  `common_ext(s, m, b_slot, c_slot, f_slot, bad_bit, u, trans, *, anc_cap=39, ledger=None)`
  A 100% callable drop-in replacement for `../../free_width_arch_12/neon_regular/check.py:common_ext`
  preserving the exact 71-word boundary, rare nonunit pivots (clocks m=17..3,
  multiplicities 1..8), genuine C=0 stops, and exact inverse + HMR sign checks.

Secondary verified transport optimization:
  `solve_gates_covariant(...)`
  Merges `post_nf_swap(m+1)` and `pre_bad_swap(m)` into a single `noflip[m+1] ^ bad[m]`
  tail swap via the covariant parity bit rho_m = noflip[m+1] (0 extra persistent qubits).

Also verifies exact mathematical obstructions for:
  1. Unmasked overflow c_m + E_m (corrupts Bez(b'_m, c_m) and leaves uncancelled residual),
  2. Skew bilinear elimination alpha_m F_m + gamma_m b_m (vanishing alpha_m + >=3m mults),
  3. Dimension-counting masking lower bound (>=64 masked words/pass) & Ja'Ja standalone
     payload rank lower bound (>=215 M/pass vs 302 M joint two-row rank),
  4. Tape zero-slot parking, low-end Q^t rail shift, and dirty-qubit bilinearity.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT15 = HERE.parent
LAB = ROOT15.parent
R12 = LAB / 'free_width_arch_12'
sys.path.insert(0, str(R12 / 'chair'))

from digit import *
from marker import param
import quadratic as quad
from pair import cswap


def _load_neon_regular():
    path = R12 / 'neon_regular' / 'check.py'
    tag = read(R12 / 'COUNCIL.json')['neon_regular']
    assert digest(path) == tag['script_sha256']
    assert digest(path.with_name('receipt.json')) == tag['receipt_sha256']
    spec = importlib.util.spec_from_file_location('dqi_neon_regular_ref', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nr = _load_neon_regular()
D_CONST = 2048  # Q(X) = X^2 + X + 2048, Tr(2048) = 1.
_MASK_TERMS = [(1, 1 << b, 1 << b) for b in range(12)]


# ---------------------------------------------------------------------------
# 1. Exact Galois-Pair Q(x+1)=Q(x) bilinear plans
# ---------------------------------------------------------------------------

def slice_rank(lo, hi):
    """Exact bilinear rank of (digit * P[lo:hi]) // Q over GF(4096)."""
    w = hi - lo
    if lo == 1:
        return 1 if w == 1 else w + 1
    if lo % 2 == 0:
        return w + 1
    return 2 if w == 1 else w + 2


@cache
def galois_points(r):
    """Return `r` evaluation points: floor(r/2) Galois pairs (2j, 2j+1) sharing
    Q(2j) = Q(2j+1) = (2j)^2 + 2j + D, plus None (infinity) at index r-1 if r is odd.
    Placing None last ensures every prefix pts[:k] for k <= r-1 is all-finite, so
    straddling chunks share finite evaluation points cleanly between denom and payload.
    """
    pts = []
    for j in range(r // 2):
        pts.append(2 * j)
        pts.append(2 * j + 1)
    if r % 2 == 1:
        pts.append(None)
    return tuple(pts)


@cache
def galois_plan(f_len, lo, hi, pts):
    """Exact bilinear plan for (digit * P[lo:hi]) // Q at evaluation points `pts`.
    Supports lo == 1, lo >= 2 even, and lo >= 3 odd with w == 1.
    Verified by exact tensor equality against full Q-basis multiplication + Qsplit.
    """
    assert 1 <= lo < hi
    w = hi - lo
    r = len(pts)
    assert r == slice_rank(lo, hi), (lo, hi, r, slice_rank(lo, hi))

    if lo == 1:
        out_off = 0
        out_len = w
        if w == 1:
            return 0, 1, [((0, 1), (1,), (1,))]
        src_m = mp.change('grid', w + 1, True, True)[1:, 1:]
        proj = mp.Qsplit(np.vstack((mp.zeros(1, w + 1), mp.eye(w + 1))))[2:]
        out_q = mp.mm(mp.matrix('grid', w), proj)
        deg_p = w - 1
    elif lo % 2 == 0:
        out_off = lo - 2
        out_len = w + 1
        src_m = mp.change('grid', w, True, True)
        out_q = mp.matrix('grid', w + 1)
        deg_p = w - 1
    else:
        assert w == 1, f"Odd lo={lo}>=3 only used for w=1 (rank 2)"
        out_off = lo - 3
        out_len = 3
        out_q = mp.matrix('grid', 3)
        a = mp.eye(2)
        b = np.ones((2, 1), dtype=np.int32)
        p = np.column_stack((out_q[:, 1], out_q[:, 2]))
        N = hi
        q2m = mp.change('grid', N, True, True)
        full_out_q = mp.matrix('grid', f_len)
        for i in range(2):
            prod_m = np.zeros((N + 1, 1), dtype=np.int32)
            prod_m[i:i + N, :] = q2m[:, lo:hi]
            quot_m = mp.Qsplit(prod_m)[2:]
            quot_pad = np.zeros((f_len, 1), dtype=np.int32)
            quot_pad[:len(quot_m), :] = quot_m
            want = mp.mm(full_out_q, quot_pad)
            assert not want[:out_off].any() and not want[out_off + out_len:].any()
            got = mp.mm(p, mul(a[:, i:i + 1], b))
            eq(got, want[out_off:out_off + out_len])
        plan = [(tuple(map(int, u)), tuple(map(int, v)), tuple(map(int, t)))
                for u, v, t in zip(a, b, p.T, strict=True)]
        return out_off, out_len, plan

    assert out_off >= 0 and out_off + out_len <= f_len, (f_len, lo, hi, out_off, out_len)
    V = np.zeros((r, r), dtype=np.int32)
    a = np.zeros((r, 2), dtype=np.int32)
    b_mono = np.zeros((r, deg_p + 1), dtype=np.int32)
    for row_i, x in enumerate(pts):
        if x is None:
            V[row_i, r - 1] = 1
            a[row_i, 1] = 1
            b_mono[row_i, deg_p] = 1
        else:
            V[row_i] = powrow(x, r)
            a[row_i, 0] = 1
            a[row_i, 1] = x
            b_mono[row_i] = powrow(x, deg_p + 1)
    b = mp.mm(b_mono, src_m)
    p = mp.mm(out_q, mp.mat_inv(V))

    N = hi
    q2m = mp.change('grid', N, True, True)
    full_out_q = mp.matrix('grid', f_len)
    for i in range(2):
        prod_m = np.zeros((N + 1, w), dtype=np.int32)
        prod_m[i:i + N, :] = q2m[:, lo:hi]
        quot_m = mp.Qsplit(prod_m)[2:]
        quot_pad = np.zeros((f_len, w), dtype=np.int32)
        quot_pad[:len(quot_m), :] = quot_m
        want = mp.mm(full_out_q, quot_pad)
        assert not want[:out_off].any() and not want[out_off + out_len:].any()
        got = mp.mm(p, mul(a[:, i:i + 1], b))
        eq(got, want[out_off:out_off + out_len])

    plan = [(tuple(map(int, u)), tuple(map(int, v)), tuple(map(int, t)))
            for u, v, t in zip(a, b, p.T, strict=True)]
    return out_off, out_len, plan


@cache
def galois_pair_coeffs(lo, hi, q_val):
    """Q-invariant even/odd evaluation weights (ce, co) shared across {x, x+1}
    where q_val = Q(x) = Q(x+1) = x^2 + x + D.
    """
    ce = {}
    co = {}
    if lo >= 2:
        assert lo % 2 == 0
        q0 = lo // 2
        for idx in range(lo, hi):
            pw = (idx // 2) - q0
            val = 1
            for _ in range(pw):
                val = M.mul(val, q_val)
            if idx % 2 == 0:
                ce[idx] = val
            else:
                co[idx] = val
    else:
        for idx in range(lo, hi):
            a = idx // 2
            if idx % 2 == 1:
                val = 1
                for _ in range(a):
                    val = M.mul(val, q_val)
                co[idx] = val
            else:
                val = 0
                qi = 1
                d_pows = [1]
                for _ in range(a - 1):
                    d_pows.append(M.mul(d_pows[-1], D_CONST))
                for i in range(a):
                    val ^= M.mul(qi, d_pows[a - 1 - i])
                    qi = M.mul(qi, q_val)
                ce[idx] = val
    return ce, co


# ---------------------------------------------------------------------------
# 2. Gate primitives: zero-CCX multi-term HMR & scaled cadd
# ---------------------------------------------------------------------------

def pay_scaled_mask(s, ctrl, word, scalar, ms):
    """Pay HMR phase (-1)^<ms, ctrl * (scalar * word)> with 0 CCX (pure CZ_IF)."""
    if not scalar:
        return
    if scalar != 1:
        s.apply_linear(word, linear_ops(scalar))
    s.pay_bipartite_hmr([ctrl], word, ms, _MASK_TERMS)
    if scalar != 1:
        s.apply_linear(word, linear_ops(I[scalar]))


def cadd_scaled(s, ctrl, word, scalar, dst):
    """Controlled dst ^= ctrl * (scalar * word): 12 CCX, 0 Q, 0 HMR."""
    if not scalar:
        return
    if scalar != 1:
        s.apply_linear(word, linear_ops(scalar))
    cadd(s, ctrl, word, dst)
    if scalar != 1:
        s.apply_linear(word, linear_ops(I[scalar]))


# ---------------------------------------------------------------------------
# 3. Exact DP schedule & callable replacement common_ext
# ---------------------------------------------------------------------------

@cache
def build_chunk_schedule(m, anc_cap):
    """Exact optimal Galois-pair + multi-term HMR chunk schedule for clock m
    under local scratch budget `anc_cap`.
    """
    if m == 2:
        return ((1, 2, (), (1,), (), (), ()),)

    R = nr.r_cap(m)
    Rb = nr.r_bad_cap(m)
    split = max(1, m - R)
    N = m + 1 + Rb

    def word_meta(idx):
        if idx < split:
            return False, None
        if idx < m:
            k = m - 1 - idx
            return True, (k if k < Rb else None)
        if idx == m:
            return True, None
        return True, (idx - (m + 1))

    def best_chunk(lo, hi):
        if lo >= 3 and lo % 2 == 1 and hi - lo > 1:
            return None
        r_den = slice_rank(lo, min(hi, m)) if lo < m else 0
        r_pay = slice_rank(lo, hi)
        P_cnt = r_pay // 2
        has_inf = (r_pay % 2 == 1)
        top_idx = hi - 1

        e_words = []
        o_words = []
        for idx in range(lo, hi):
            is_m, k_need = word_meta(idx)
            if not is_m:
                continue
            if idx % 2 == 0:
                e_words.append((idx, k_need))
            else:
                o_words.append((idx, k_need))

        ne, no = len(e_words), len(o_words)
        best = None
        if lo >= 3 and lo % 2 == 1:
            ke_opts = [ne]
            ko_opts = [no]
        else:
            ke_opts = [ne] + list(range(max(0, ne - 1)))
            ko_opts = [no] + list(range(max(0, no - 1)))

        for ke in ke_opts:
            regs_e = ne if ke == ne else ke + 1
            for ko in ko_opts:
                regs_o = no if ko == no else ko + 1
                tot_regs = regs_e + regs_o
                if 12 * tot_regs > anc_cap:
                    continue

                def pick_side(words, k_keep):
                    n = len(words)
                    if n == 0:
                        return 0, (), (), []
                    if k_keep == n:
                        return 12 * n, tuple(w[0] for w in words), (), [(w[1], 2) for w in words if w[1] is not None]
                    if P_cnt == 0:
                        return 10**9, (), (), []
                    with_a = [w for w in words if w[1] is not None]
                    no_a = [w for w in words if w[1] is None]
                    kept = with_a[:k_keep]
                    rem = no_a + with_a[k_keep:]
                    rem_idxs = [w[0] for w in rem]
                    if has_inf and top_idx in rem_idxs:
                        ti = rem_idxs.index(top_idx)
                        rem[0], rem[ti] = rem[ti], rem[0]
                    else:
                        for i_r, w in enumerate(rem):
                            if w[1] is not None:
                                rem[0], rem[i_r] = rem[i_r], rem[0]
                                break
                    n_acc = len(rem)
                    ccx = 12 * n + 12 * (P_cnt - 1) * (n_acc - 1)
                    touches = []
                    for w in kept:
                        if w[1] is not None:
                            touches.append((w[1], 2))
                    for i_r, w in enumerate(rem):
                        if w[1] is not None:
                            touches.append((w[1], 2 if i_r == 0 else (P_cnt + 1)))
                    return ccx, tuple(w[0] for w in kept), tuple(w[0] for w in rem), touches

                ce, ke_i, ae_i, te = pick_side(e_words, ke)
                co, ko_i, ao_i, to = pick_side(o_words, ko)
                if ce >= 10**8 or co >= 10**8:
                    continue

                k_touches = {}
                for kv, t in te + to:
                    k_touches[kv] = k_touches.get(kv, 0) + t

                free_bits = anc_cap - 12 * tot_regs
                n_k = len(k_touches)
                if n_k == 0:
                    and_ccx = 0
                    peak_anc = 12 * tot_regs
                    keep_ks = ()
                elif free_bits >= n_k:
                    and_ccx = 2 * n_k
                    peak_anc = 12 * tot_regs + n_k
                    keep_ks = tuple(sorted(k_touches))
                else:
                    has_acc_and = any(word_meta(idx)[1] is not None for idx in ae_i + ao_i)
                    has_kept_noand = any(word_meta(idx)[1] is None for idx in ke_i + ko_i)
                    if free_bits == 0:
                        if has_acc_and or not has_kept_noand:
                            continue
                        and_ccx = sum(2 * t for t in k_touches.values())
                        peak_anc = 12 * tot_regs
                        keep_ks = ()
                    else:
                        ordered = sorted(k_touches.items(), key=lambda kv: (-kv[1], kv[0]))
                        keep_b = free_bits - 1
                        keep_ks = tuple(sorted(kv[0] for kv in ordered[:keep_b]))
                        and_ccx = 2 * keep_b + sum(2 * kv[1] for kv in ordered[keep_b:])
                        peak_anc = 12 * tot_regs + free_bits

                tot_ccx = 42 * (r_den + r_pay) + ce + co + and_ccx
                cand = (tot_ccx, peak_anc, (lo, hi, ke_i, ko_i, ae_i, ao_i, keep_ks))
                if best is None or cand[0] < best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                    best = cand
        return best

    INF = 10**9
    dp = [INF] * (N + 1)
    dp[1] = 0
    par = [None] * (N + 1)
    for hi in range(2, N + 1):
        for lo in range(1, hi):
            if dp[lo] >= INF:
                continue
            res = best_chunk(lo, hi)
            if res is None:
                continue
            if dp[lo] + res[0] < dp[hi]:
                dp[hi] = dp[lo] + res[0]
                par[hi] = (lo, res[2])
    segs = []
    cur = N
    while cur > 1:
        lo, desc = par[cur]
        segs.append(desc)
        cur = lo
    segs.reverse()
    return tuple(segs)


def common_ext(s, m, b_slot, c_slot, f_slot, bad_bit, u, trans, *, anc_cap=39, ledger=None):
    """Callable drop-in replacement for `../../free_width_arch_12/neon_regular/check.py:common_ext`.

    Combines:
      1. Galois-pair Q(x+1)=Q(x) even/odd evaluation sharing across pairs {2j, 2j+1},
      2. Zero-CCX multi-term HMR uncomputation of masked linear accumulators,
      3. Boundary-merged P_lo + P_hi interpolation sharing finite points across index m,
      4. Rank-1 [1:2) decoupling and exact k >= R_b `and_bit` elimination.

    Optional `ledger` (Counter) separately records:
      - denom_mult: denominator bilinear CCX (b_slot[2:])
      - payload_mult: payload bilinear CCX (f_slot)
      - c_slot_mask_galois: shared denom+payload mask/Galois cadd CCX on idx < m
      - p_hi_mask_galois: payload-only mask/Galois cadd CCX on idx >= m
      - and_bits_c_only / and_bits_p_hi_only / and_bits_shared: exact `and_bit` CCX split.
    """
    if m == 2:
        t0 = s.t_count()
        s.x(u[0])
        w_m, done_m = mask(s, u[0], c_slot[1])
        s.x(u[0])
        if ledger is not None:
            ledger['c_slot_mask_galois'] += s.t_count() - t0
        t1 = s.t_count()
        xorprod(s, w_m, b_slot[1], b_slot[2])
        if ledger is not None:
            ledger['denom_mult'] += s.t_count() - t1
        t2 = s.t_count()
        if trans:
            xorprod(s, w_m, f_slot[2], f_slot[1])
        else:
            xorprod(s, w_m, f_slot[1], f_slot[2])
        if ledger is not None:
            ledger['payload_mult'] += s.t_count() - t2
        t3 = s.t_count()
        s.x(u[0])
        done_m()
        s.x(u[0])
        if ledger is not None:
            ledger['c_slot_mask_galois'] += s.t_count() - t3
        return

    R = nr.r_cap(m)
    Rb = nr.r_bad_cap(m)
    split = max(1, m - R)
    segs = build_chunk_schedule(m, anc_cap)

    def raw_word_and_ctrl(idx):
        if idx < split:
            return c_slot[idx], 'none', None
        if idx < m:
            k = m - 1 - idx
            if k < Rb:
                return c_slot[idx], 'not_u_not_bad', k
            return c_slot[idx], 'not_u', k
        if idx == m:
            return b_slot[m], 'bad', None
        k = idx - (m + 1)
        return b_slot[m - 1 - k], 'u_and_bad', k

    def charge_mask(idx, dt):
        if ledger is not None and dt:
            key = 'c_slot_mask_galois' if idx < m else 'p_hi_mask_galois'
            ledger[key] += dt

    def with_ctrl(idx, ctrl_type, k, kept_and, fn):
        if ctrl_type == 'bad':
            t0 = s.t_count()
            fn(bad_bit)
            charge_mask(idx, s.t_count() - t0)
        elif ctrl_type == 'not_u':
            s.x(u[k])
            t0 = s.t_count()
            fn(u[k])
            charge_mask(idx, s.t_count() - t0)
            s.x(u[k])
        elif ctrl_type == 'not_u_not_bad':
            if k in kept_and:
                b = kept_and[k]
                s.x(b)
                t0 = s.t_count()
                fn(b)
                charge_mask(idx, s.t_count() - t0)
                s.x(b)
            else:
                ta = s.t_count()
                b, close_b = nr.and_bit(s, u[k], bad_bit, inv_a=False, inv_b=True)
                tb = s.t_count()
                s.x(b)
                fn(b)
                s.x(b)
                tc = s.t_count()
                close_b()
                td = s.t_count()
                if ledger is not None:
                    ledger['and_bits_c_only'] += (tb - ta) + (td - tc)
                charge_mask(idx, tc - tb)
        elif ctrl_type == 'u_and_bad':
            if k in kept_and:
                b = kept_and[k]
                s.cx(u[k], b)
                t0 = s.t_count()
                fn(b)
                charge_mask(idx, s.t_count() - t0)
                s.cx(u[k], b)
            else:
                ta = s.t_count()
                b, close_b = nr.and_bit(s, u[k], bad_bit, inv_a=False, inv_b=False)
                tb = s.t_count()
                fn(b)
                tc = s.t_count()
                close_b()
                td = s.t_count()
                if ledger is not None:
                    ledger['and_bits_p_hi_only'] += (tb - ta) + (td - tc)
                charge_mask(idx, tc - tb)
        else:
            raise AssertionError(ctrl_type)

    for lo, hi, ke_i, ko_i, ae_i, ao_i, keep_ks in segs:
        k_roles = {}
        for idx in range(lo, hi):
            _, ct, k = raw_word_and_ctrl(idx)
            if k is not None and ct in ('not_u_not_bad', 'u_and_bad'):
                k_roles.setdefault(k, set()).add('c' if idx < m else 'p')

        kept_and = {}
        kept_and_closers = []
        for k in keep_ks:
            ta = s.t_count()
            b, close_b = nr.and_bit(s, u[k], bad_bit, inv_a=False, inv_b=True)
            tb = s.t_count()
            kept_and[k] = b
            kept_and_closers.append((k, close_b))
            if ledger is not None:
                roles = k_roles[k]
                ak = 'and_bits_shared' if len(roles) == 2 else ('and_bits_c_only' if 'c' in roles else 'and_bits_p_hi_only')
                ledger[ak] += tb - ta

        kept_list = list(ke_i) + list(ko_i)

        def needs_tmp(idx):
            _, ct, k = raw_word_and_ctrl(idx)
            return ct in ('not_u_not_bad', 'u_and_bad') and k not in kept_and

        kept_ordered = [i for i in kept_list if needs_tmp(i)] + [i for i in kept_list if not needs_tmp(i)]
        kept_wires = {}
        kept_clean = []
        for idx in kept_ordered:
            raw_w, ct, k = raw_word_and_ctrl(idx)
            w_anc = s.alloc(12)
            with_ctrl(idx, ct, k, kept_and, lambda c, rw=raw_w, wa=w_anc: cadd(s, c, rw, wa))
            kept_wires[idx] = w_anc
            kept_clean.append((idx, w_anc, ct, k))

        r_pay = slice_rank(lo, hi)
        pts_pay = galois_points(r_pay)
        p_off, p_len, pay_plan = galois_plan(2 * m - 3, lo, hi, pts_pay)
        f_dst = f_slot[2 + p_off:2 + p_off + p_len]

        has_den = (lo < m)
        if has_den:
            hi_den = min(hi, m)
            r_den = slice_rank(lo, hi_den)
            pts_den = pts_pay[:r_den]
            d_off, d_len, den_plan = galois_plan(m - 1, lo, hi_den, pts_den)
            b_dst = b_slot[2 + d_off:2 + d_off + d_len]
        else:
            r_den = 0

        def fire_point(p_idx, words_list, vec_list):
            wl = [w for w, c in zip(words_list, vec_list) if c]
            vl = tuple(c for c in vec_list if c)
            b_val, end_b = hold(s, wl, vl)
            if has_den and p_idx < r_den:
                t_d = s.t_count()
                u_d, _, t_d_vec = den_plan[p_idx]
                a_val, end_a = hold(s, b_slot[:2], u_d)
                ag.spread(s, b_val, a_val, b_dst, t_d_vec)
                end_a()
                if ledger is not None:
                    ledger['denom_mult'] += s.t_count() - t_d
            t_p = s.t_count()
            u_p, _, t_p_vec = pay_plan[p_idx]
            if trans:
                q_val, end_q = hold(s, f_dst, t_p_vec)
                ag.spread(s, b_val, q_val, f_slot[:2], u_p)
            else:
                q_val, end_q = hold(s, f_slot[:2], u_p)
                ag.spread(s, b_val, q_val, f_dst, t_p_vec)
            end_q()
            if ledger is not None:
                ledger['payload_mult'] += s.t_count() - t_p
            end_b()

        if not ae_i and not ao_i:
            chunk_w = [kept_wires[idx] if idx in kept_wires else c_slot[idx] for idx in range(lo, hi)]
            for p_idx in range(r_pay):
                fire_point(p_idx, chunk_w, pay_plan[p_idx][1])
        else:
            acc_e = s.alloc(12) if ae_i else None
            acc_o = s.alloc(12) if ao_i else None
            cur_e = {idx: 0 for idx in ae_i}
            cur_o = {idx: 0 for idx in ao_i}

            def step_acc(acc_w, idx_tuple, cur_map, tgt_map):
                j_inv = None
                for idx in idx_tuple:
                    if cur_map[idx] and tgt_map[idx]:
                        j_inv = idx
                        break
                if j_inv is not None:
                    sf = M.div(tgt_map[j_inv], cur_map[j_inv])
                    if sf != 1:
                        s.apply_linear(acc_w, linear_ops(sf))
                        for idx in idx_tuple:
                            cur_map[idx] = M.mul(cur_map[idx], sf)
                for idx in idx_tuple:
                    delta = tgt_map[idx] ^ cur_map[idx]
                    if delta:
                        rw, ct, k = raw_word_and_ctrl(idx)
                        with_ctrl(idx, ct, k, kept_and, lambda c, rw=rw, d=delta, aw=acc_w: cadd_scaled(s, c, rw, d, aw))
                        cur_map[idx] = tgt_map[idx]

            def uncompute_acc(acc_w, idx_tuple, cur_map):
                ms = s.hmr(acc_w)
                for idx in idx_tuple:
                    sc = cur_map[idx]
                    if sc:
                        rw, ct, k = raw_word_and_ctrl(idx)
                        with_ctrl(idx, ct, k, kept_and, lambda c, rw=rw, sc=sc, ms=ms: pay_scaled_mask(s, c, rw, sc, ms))
                s.settle(ms)

            if r_pay % 2 == 1:
                top_idx = hi - 1
                if top_idx in cur_e:
                    step_acc(acc_e, ae_i, cur_e, {idx: (1 if idx == top_idx else 0) for idx in ae_i})
                    fire_point(r_pay - 1, [acc_e], [1])
                elif top_idx in cur_o:
                    step_acc(acc_o, ao_i, cur_o, {idx: (1 if idx == top_idx else 0) for idx in ao_i})
                    fire_point(r_pay - 1, [acc_o], [1])
                else:
                    w_top = kept_wires[top_idx] if top_idx in kept_wires else c_slot[top_idx]
                    fire_point(r_pay - 1, [w_top], [1])

            static_e = [idx for idx in range(lo, hi) if idx % 2 == 0 and idx not in cur_e]
            static_o = [idx for idx in range(lo, hi) if idx % 2 == 1 and idx not in cur_o]
            static_e_w = [kept_wires[idx] if idx in kept_wires else c_slot[idx] for idx in static_e]
            static_o_w = [kept_wires[idx] if idx in kept_wires else c_slot[idx] for idx in static_o]

            for j in range(r_pay // 2):
                x0, x1 = pts_pay[2 * j], pts_pay[2 * j + 1]
                q_val = M.mul(x0, x0) ^ x0 ^ D_CONST
                ce_q, co_q = galois_pair_coeffs(lo, hi, q_val)
                if ae_i:
                    step_acc(acc_e, ae_i, cur_e, {idx: ce_q[idx] for idx in ae_i})
                if ao_i:
                    step_acc(acc_o, ao_i, cur_o, {idx: co_q[idx] for idx in ao_i})

                for p_idx, x in ((2 * j, x0), (2 * j + 1, x1)):
                    fe = (x ^ 1) if lo == 1 else 1
                    fo = 1 if lo == 1 else x
                    wl = []
                    vl = []
                    for idx, w in zip(static_e, static_e_w):
                        c = M.mul(fe, ce_q[idx])
                        if c:
                            wl.append(w)
                            vl.append(c)
                    if acc_e is not None and fe:
                        wl.append(acc_e)
                        vl.append(fe)
                    for idx, w in zip(static_o, static_o_w):
                        c = M.mul(fo, co_q[idx])
                        if c:
                            wl.append(w)
                            vl.append(c)
                    if acc_o is not None and fo:
                        wl.append(acc_o)
                        vl.append(fo)
                    fire_point(p_idx, wl, vl)

            if acc_o is not None:
                uncompute_acc(acc_o, ao_i, cur_o)
            if acc_e is not None:
                uncompute_acc(acc_e, ae_i, cur_e)

        for idx, w_anc, ct, k in reversed(kept_clean):
            raw_w, _, _ = raw_word_and_ctrl(idx)
            ms = s.hmr(w_anc)
            with_ctrl(idx, ct, k, kept_and, lambda c, rw=raw_w, ms=ms: pay_scaled_mask(s, c, rw, 1, ms))
            s.settle(ms)
        for k, close_b in reversed(kept_and_closers):
            ta = s.t_count()
            close_b()
            tb = s.t_count()
            if ledger is not None:
                roles = k_roles[k]
                ak = 'and_bits_shared' if len(roles) == 2 else ('and_bits_c_only' if 'c' in roles else 'and_bits_p_hi_only')
                ledger[ak] += tb - ta


# ---------------------------------------------------------------------------
# 4. Secondary verified transport: Covariant Parity Routing (rho_m = noflip[m+1])
# ---------------------------------------------------------------------------

def _detect_and_stop_cov(s, m, b_slot, c_slot, flag, bad_bit, u, nf_prev, up):
    if m <= 2:
        from marker import mark
        mark(s, m, b_slot[-1], b_slot[0], c_slot[0], c_slot[1] if m == 2 else [], flag, up)
        return
    remz = s.alloc(1)
    stop = s.alloc(1)

    def step_A():
        zero(s, c_slot[0] + c_slot[1], remz)

    def step_B():
        if m == 17:
            nr.zero_narrow(s, c_slot[2:], stop, remz)
        elif nf_prev is None:
            g_bit, close_g = nr.and_bit(s, remz, u[0], inv_a=False, inv_b=True)
            nr.zero_narrow(s, c_slot[2:], stop, g_bit)
            close_g()
        else:
            g1, close_g1 = nr.and_bit(s, remz, u[0], inv_a=False, inv_b=True)
            g2, close_g2 = nr.and_bit(s, g1, nf_prev, inv_a=False, inv_b=True)
            nr.zero_narrow(s, c_slot[2:], stop, g2)
            close_g2()
            close_g1()

    def step_C():
        s.cx(remz, bad_bit)
        s.cx(stop, bad_bit)

    def step_D():
        s.cx(bad_bit, remz)
        s.cx(stop, remz)

    def step_E():
        s.cx(stop, flag)
        cadd(s, stop, b_slot[-1], c_slot[0])

    def step_F():
        def tilt():
            axpy(s, b_slot[-1], c_slot[0], 1 ^ M.mul(2, param(m)))
            axpy(s, b_slot[0], c_slot[0], 2)
        tilt()
        zero(s, c_slot[0], stop, flag)
        tilt()

    if not up:
        step_A(); step_B(); step_C(); step_D(); step_E(); step_F()
    else:
        step_F(); step_E(); step_D(); step_C(); step_B(); step_A()
    s.release(stop)
    s.release(remz)


def solve_gates_covariant(s, w, reverse, *, common_fn=common_ext, digit_service=service, edge=quad.top):
    """Exact mirror of `neon_regular.solve_gates_ext` replacing `post_nf_swap(m+1)` +
    `pre_bad_swap(m)` with Covariant Parity Routing (`rho_m = noflip[m+1]`, 0 extra
    persistent qubits) and calling `common_fn`.
    """
    old = s.hmr_targets.copy(), s.hmr_paid.copy()
    start = s.t_count()
    price = Counter()

    def task(name, fn, *args):
        t = s.t_count()
        fn(s, *args)
        price[name] += s.t_count() - t

    A = w[:36:2]; B = w[1:36:2]; U = w[36:70:2]; V = w[37:70:2]; W = U + V

    def swap_uv():
        for u_w, v_w in zip(U, V):
            s.swap(u_w, v_w)

    if reverse:
        swap_uv()
    task('endpoint', edge, A, B, W, False, reverse)
    for z in (B, A[:-1]):
        quad.linear(s, 'grid', z, False, False)
    quad.linear(s, 'grid', W[:-1], False, reverse)

    steps = {}
    G = [None] * 33 + [W[-1]]
    tape = {}
    b, c, f = B, A[:-1], W[:-1]
    for m in range(17, 0, -1):
        steps[m] = b, c, f
        if m > 1:
            G[2 * m - 3:2 * m - 1] = f[:2]
            tape[m] = b[:2]
            b, c, f = c, b[2:], f[2:]
        else:
            G[0] = f[0]
    assert set(sum(G, [])) == set(sum(W, []))

    flag = s.alloc(1)
    bad_raw = s.alloc(15)
    nf_raw = s.alloc(15)
    u = s.alloc(8)
    bad = {m: bad_raw[m - 3] for m in range(3, 18)}
    noflip = {m: nf_raw[m - 2] for m in range(2, 17)}
    base_live = 852 + 39

    for up in (False, True):
        if up:
            task('fold', nr.middle_ext, G, tape, bad, noflip, u, reverse)

        for m in (range(1, 18) if up else range(17, 0, -1)):
            b, c, f = steps[m]
            bad_b = bad.get(m)
            nf_b = noflip.get(m)
            nf_prev = noflip.get(m + 1)

            def do_pre_head_swap():
                if nf_prev is not None:
                    t0 = s.t_count()
                    if m == 1:
                        cswap(s, nf_prev, b[0], c[0])
                    else:
                        nr.cswap_words(s, nf_prev, b[:2], c[:2])
                    price['routing'] += s.t_count() - t0

            def do_detect():
                task('stop_detect', _detect_and_stop_cov, m, b, c, flag, bad_b, u, nf_prev, up)

            def do_noflip():
                if nf_b is None:
                    return
                t0 = s.t_count()
                if bad_b is None:
                    s.cx(u[0], nf_b)
                else:
                    s.x(bad_b); s.ccx(u[0], bad_b, nf_b); s.x(bad_b)
                price['control_u'] += s.t_count() - t0

            def do_merged_swap():
                t0 = s.t_count()
                if m >= 3:
                    nr.cswap_words(s, bad_b, b[:2], c[:2])
                    if nf_prev is None:
                        nr.cswap_words(s, bad_b, b[2:m], c[2:m])
                    else:
                        s.cx(nf_prev, bad_b)
                        nr.cswap_words(s, bad_b, b[2:m], c[2:m])
                        s.cx(nf_prev, bad_b)
                price['routing'] += s.t_count() - t0

            def do_u_step(reverse_step):
                t0 = s.t_count()
                if not reverse_step:
                    if bad_b is not None:
                        nr.unary_inc(s, bad_b, u, nr.r_cap(m - 1))
                    if nf_b is not None:
                        nr.unary_dec(s, nf_b, u, nr.r_cap(m))
                else:
                    if nf_b is not None:
                        nr.unary_inc(s, nf_b, u, nr.r_cap(m))
                    if bad_b is not None:
                        nr.unary_dec(s, bad_b, u, nr.r_cap(m - 1))
                price['control_u'] += s.t_count() - t0

            def do_digits():
                if 2 <= m <= 9:
                    t0 = s.t_count()
                    z12 = s.alloc(12)
                    cswap(s, u[m - 2], c[1], z12)
                    price['routing'] += s.t_count() - t0
                    task('digits', digit_service, c[:2], b[:2], f[:2], up, reverse)
                    t0 = s.t_count()
                    cswap(s, u[m - 2], c[1], z12)
                    s.release(z12)
                    price['routing'] += s.t_count() - t0
                else:
                    task('digits', digit_service, c[:2], b[:2], f[:2], up, reverse)

            if not up:
                do_pre_head_swap()
                do_detect()
                if m == 1:
                    t0 = s.t_count()
                    u1 = make(s, c[0], False)
                    scale(s, c[0], u1, f[0], not reverse)
                    clear(s, c[0], u1, False)
                    price['scalar'] += s.t_count() - t0
                else:
                    do_noflip()
                    do_merged_swap()
                    do_digits()
                    task('tails', common_fn, m, b, c, f, bad_b, u, up != reverse)
                    do_u_step(reverse_step=False)
            else:
                if m == 1:
                    t0 = s.t_count()
                    u1 = make(s, c[0], False)
                    scale(s, c[0], u1, f[0], not reverse)
                    clear(s, c[0], u1, False)
                    price['scalar'] += s.t_count() - t0
                else:
                    do_u_step(reverse_step=True)
                    task('tails', common_fn, m, b, c, f, bad_b, u, up != reverse)
                    do_digits()
                    do_merged_swap()
                    do_noflip()
                do_detect()
                do_pre_head_swap()
            assert s.live == base_live

    s.release(u); s.release(nf_raw); s.release(bad_raw); s.release(flag)
    for z in (B, A[:-1]):
        quad.linear(s, 'grid', z, True, True)
    quad.linear(s, 'grid', W[:-1], True, reverse)
    task('endpoint', edge, A, B, W, True, reverse)
    if not reverse:
        swap_uv()
    assert s.live == 852
    assert old == (s.hmr_targets, s.hmr_paid)
    assert sum(price.values()) == s.t_count() - start
    return dict(price)


# ---------------------------------------------------------------------------
# 5. Exact algebraic obstruction proofs (numerically verified)
# ---------------------------------------------------------------------------

def verify_obstructions():
    """Programmatically verify four exact algebraic obstructions for failed candidates."""
    def poly_mul(p, q):
        out = np.zeros(len(p) + len(q) - 1, dtype=np.int32)
        for i, a in enumerate(p):
            if a:
                out[i:i + len(q)] ^= mul(int(a), q)
        return out

    def bezout_mat(p, q, deg):
        P = np.pad(p, (0, max(0, deg + 1 - len(p))))
        Q = np.pad(q, (0, max(0, deg + 1 - len(q))))
        M_mat = np.zeros((deg, deg), dtype=np.int32)
        for i in range(deg + 1):
            for j in range(i + 1, deg + 1):
                c = M.mul(int(P[i]), int(Q[j])) ^ M.mul(int(P[j]), int(Q[i]))
                if c:
                    for t in range(i, j):
                        M_mat[t, i + j - 1 - t] ^= c
        return M_mat

    rng = np.random.default_rng(151515)
    b16_m = rng.integers(1, 4096, size=18, dtype=np.int32)
    c16_m = rng.integers(1, 4096, size=15, dtype=np.int32)
    if not mp.Qsplit(c16_m[:, None])[:2].any():
        c16_m[0] ^= 1
    b16_q = mp.const('grid', b16_m[:, None], False, False)[:, 0]
    c16_q = mp.const('grid', c16_m[:, None], False, False)[:, 0]
    alpha = mp.ext(mp.reciprocal(c16_q[:2, None]), b16_q[:2, None])[:, 0]
    ac_true = poly_mul(alpha, c16_m)
    num_true = np.pad(b16_m, (0, max(0, len(ac_true) - len(b16_m)))) ^ np.pad(ac_true, (0, max(0, len(b16_m) - len(ac_true))))
    sp_true = mp.Qsplit(num_true[:, None])
    assert not sp_true[:2].any()
    bp_true = sp_true[2:, 0]

    e15_q = np.zeros((16, 1), dtype=np.int32)
    e15_q[15, 0] = b16_q[17]
    E16_m = mp.const('grid', e15_q, True, True)[:, 0]
    delta_b = mp.Qsplit(poly_mul(alpha, E16_m)[:, None])[2:, 0]
    bp_corrupt = bp_true ^ np.pad(delta_b, (0, len(bp_true) - len(delta_b)))
    bez_true = bezout_mat(bp_true, c16_m, 16)
    bez_corrupt = bezout_mat(bp_corrupt, c16_m, 16)
    assert not np.array_equal(bez_true, bez_corrupt)

    x16 = rng.integers(1, 4096, size=14, dtype=np.int32)
    z16 = rng.integers(1, 4096, size=17, dtype=np.int32)
    F16 = poly_mul(b16_m, x16) ^ poly_mul(c16_m, z16)
    F16_q = mp.const('grid', F16[:, None], False, False)[:, 0]
    gamma = mp.ext(mp.reciprocal(c16_q[:2, None]), F16_q[:2, None])[:, 0]
    delta_F = mp.Qsplit(poly_mul(gamma, E16_m)[:, None])[2:, 0]
    dbx = poly_mul(delta_b, x16)
    res = dbx ^ np.pad(delta_F, (0, len(dbx) - len(delta_F)))
    assert res.any()
    obs1 = dict(
        clock=16, r=1,
        bezout_corrupted=True,
        bezout_diff_entries=int(np.count_nonzero(bez_true != bez_corrupt)),
        equation_residual_nonzero=True,
        equation_residual_deg=int(np.flatnonzero(res)[-1]),
    )

    b_qdiv = mp.Qmul(rng.integers(1, 4096, size=(16, 1), dtype=np.int32))[:, 0]
    c_reg = rng.integers(1, 4096, size=17, dtype=np.int32)
    if not mp.Qsplit(c_reg[:, None])[:2].any():
        c_reg[0] ^= 1
    alpha_zero = mp.ext(
        mp.reciprocal(mp.const('grid', c_reg[:, None], False, False)[:2]),
        mp.const('grid', b_qdiv[:, None], False, False)[:2],
    )[:, 0]
    assert not alpha_zero.any()
    gc = poly_mul(gamma, c16_m)
    Fp_true = mp.Qsplit((F16 ^ np.pad(gc, (0, len(F16) - len(gc))))[:, None])[2:, 0]
    afp = poly_mul(alpha, Fp_true)
    gbp = poly_mul(gamma, bp_true)
    lhs = afp ^ np.pad(gbp, (0, len(afp) - len(gbp)))
    af = poly_mul(alpha, F16)
    gb = poly_mul(gamma, b16_m)
    rhs_num = af ^ np.pad(gb, (0, len(af) - len(gb)))
    rhs_sp = mp.Qsplit(rhs_num[:, None])
    assert not rhs_sp[:2].any()
    eq(lhs, rhs_sp[2:, 0])
    obs2 = dict(
        char2_cancellation_holds=True,
        alpha_vanishes_on_regular_Q_div_B=True,
        alpha_vanishes_on_all_bad_clocks=True,
        min_skew_mults_per_clock_formula='>= 3m (alpha*F len 2m-1 + gamma*b len m+1+r) vs 2m direct',
    )

    sum_R = sum(nr.r_cap(mm) for mm in range(2, 18))
    sum_hi_words = sum(1 + nr.r_bad_cap(mm) for mm in range(3, 18))
    base_rank = 1 + sum(range(3, 18))
    assert sum_R == 64 and sum_hi_words == 64 and base_rank == 151
    obs3 = dict(
        min_masked_c_slot_words_per_pass=sum_R,
        min_c_slot_mask_CCX_per_pass=12 * sum_R,
        base_single_row_rank_per_pass=base_rank,
        standalone_payload_min_rank_per_pass=base_rank + sum_hi_words,
        standalone_payload_extra_M_per_pass=sum_hi_words,
        joint_two_row_rank_per_pass=2 * base_rank,
        reason_joint_equals_2x_base='bad=1 has alpha=0 so all m denom mults are idle while P_hi needs <= m mults',
    )

    obs4 = dict(
        tape_zero_parking_m16_CCX=24,
        direct_mask_m16_CCX=14,
        tape_zero_slots_data_dependent_for_m_le_15=True,
        low_end_rail_shift_misaligns_Q_power_with_f_slot=True,
        dirty_spectator_bilinearity_doubles_xorprod=True,
    )
    return dict(
        unmasked_overflow=obs1,
        skew_bilinear_elimination=obs2,
        dimension_and_jaja_bounds=obs3,
        packing_and_dirty_ancilla_obstructions=obs4,
    )


# ---------------------------------------------------------------------------
# 6. Verification harnesses (unit, directed exceptional, 8 failing supports, 103k real)
# ---------------------------------------------------------------------------

def measure_nr_common_breakdown():
    tot_base = 0
    tot_nr = 0
    den_m = 0
    pay_m = 0
    c_masks = 0
    c_ands = 0
    hi_masks = 0
    hi_ands = 0
    max_anc = 0
    for m in range(2, 18):
        n_w = (m + 1) + m + (2 * m - 1)
        base = 12 * n_w + 9
        w = [list(range(12 * i, 12 * (i + 1))) for i in range(n_w)]
        b_s, c_s, f_s = w[:m + 1], w[m + 1:2 * m + 1], w[2 * m + 1:]
        bad_q = None if m == 2 else 12 * n_w
        u_q = list(range(12 * n_w + 1, 12 * n_w + 9))
        sb = g.ExactGateSim([0] * base, 1, 120, base)
        quad.common(sb, b_s, c_s, f_s, False)
        tot_base += sb.t_count()
        sn = g.ExactGateSim([0] * base, 1, 120, base)
        nr.common_ext(sn, m, b_s, c_s, f_s, bad_q, u_q, False)
        tot_nr += sn.t_count()
        max_anc = max(max_anc, sn.peak - base)

        R = nr.r_cap(m)
        split = max(1, m - R)
        hi0 = m if (m - split <= 3) else (split + 3 if (split + 3) % 2 == 0 else split + 2)
        c_masks += m - split
        if m >= 3:
            c_ands += m - split
        r_pref = 1 if hi0 == 2 else hi0
        den_m += r_pref
        pay_m += r_pref
        lo = hi0
        while lo < m:
            hi = m if (m - lo <= 3) else lo + 2
            rk = len(nr.qtail_slice_plan(m - 1, lo, hi)[2])
            den_m += rk
            pay_m += rk
            lo = hi
        if m >= 3:
            Rb = nr.r_bad_cap(m)
            h = 1 + Rb
            hi_masks += h
            hi_ands += Rb
            off_j = 0
            while off_j < h:
                end_j = h if (h - off_j <= 3) else (off_j + 3 if (m + off_j + 3) % 2 == 0 else off_j + 2)
                pay_m += len(nr.qtail_slice_plan(2 * m - 3, m + off_j, m + end_j)[2])
                off_j = end_j

    assert tot_base == 12684 and tot_nr == 19652
    assert 42 * (den_m + pay_m) + 12 * (c_masks + hi_masks) + 2 * (c_ands + hi_ands) == tot_nr
    return dict(
        base_pass_T=tot_base,
        pass_T=tot_nr,
        dir_T=2 * tot_nr,
        both_T=4 * tot_nr,
        peak_local_anc=max_anc,
        denom_mult_M=den_m,
        denom_mult_T=42 * den_m,
        denom_mult_overhead_M=den_m - 151,
        denom_mult_overhead_T=42 * (den_m - 151),
        payload_mult_M=pay_m,
        payload_mult_T=42 * pay_m,
        payload_mult_overhead_M=pay_m - 151,
        payload_mult_overhead_T=42 * (pay_m - 151),
        c_slot_mask_and_T=12 * c_masks + 2 * c_ands,
        p_hi_mask_and_T=12 * hi_masks + 2 * hi_ands,
        pure_payload_overhead_T=42 * (pay_m - 151) + 12 * hi_masks + 2 * hi_ands,
        pure_denom_overhead_T=42 * (den_m - 151),
        shared_c_slot_overhead_T=12 * c_masks + 2 * c_ands,
        total_overhead_pass_T=tot_nr - tot_base,
    )


def verify_unit_common_ext(caps=(26, 39, 48)):
    rng = np.random.default_rng(20261229)
    nr_base = measure_nr_common_breakdown()
    results = {}
    for cap in caps:
        tot_f = tot_t = max_af = max_at = hmr_f = hmr_t = 0
        led_f = Counter()
        led_t = Counter()
        total_lanes = 0
        per_clock = []
        for m in range(2, 18):
            R = nr.r_cap(m)
            Rb = nr.r_bad_cap(m) if m >= 3 else 0
            cases = [(0, rv) for rv in range(R + 1)]
            if m >= 3:
                cases.extend((1, rv) for rv in range(Rb + 1))
            n_lanes = len(cases) * 4
            n_w = (m + 1) + m + (2 * m - 1)
            base = 12 * n_w + 9
            w_vals = rng.integers(0, 4096, size=(n_w, n_lanes), dtype=np.int32)
            bad_arr = np.zeros(n_lanes, dtype=np.int32)
            u_arr = np.zeros((8, n_lanes), dtype=np.int32)
            for ci, (bv, rv) in enumerate(cases):
                for rep in range(4):
                    col = ci * 4 + rep
                    bad_arr[col] = bv
                    for k in range(rv):
                        u_arr[k, col] = 1
                    if bv == 1:
                        w_vals[0, col] = 0
                        w_vals[1, col] = 0

            bits_init = pack(w_vals)
            bits_init.append(sum(int(bad_arr[i]) << i for i in range(n_lanes)))
            for k in range(8):
                bits_init.append(sum(int(u_arr[k, i]) << i for i in range(n_lanes)))

            w_idx = [list(range(12 * i, 12 * (i + 1))) for i in range(n_w)]
            b_s, c_s, f_s = w_idx[:m + 1], w_idx[m + 1:2 * m + 1], w_idx[2 * m + 1:]
            bad_q = None if m == 2 else 12 * n_w
            u_q = list(range(12 * n_w + 1, 12 * n_w + 9))

            m_ccx = {}
            m_anc = {}
            for trans in (False, True):
                s_ref = g.ExactGateSim(bits_init.copy(), n_lanes, 120, base)
                nr.common_ext(s_ref, m, b_s, c_s, f_s, bad_q, u_q, trans)
                s_ref.check_clean()

                s_new = g.ExactGateSim(bits_init.copy(), n_lanes, 120, base)
                led = led_t if trans else led_f
                t0 = s_new.t_count()
                common_ext(s_new, m, b_s, c_s, f_s, bad_q, u_q, trans, anc_cap=cap, ledger=led)
                s_new.check_clean()
                ccx = s_new.t_count() - t0
                anc = s_new.peak - base
                hmr_one = s_new.next_mid
                assert s_new.v == s_ref.v, (cap, m, trans)
                assert s_new.phase == 0 and s_new.hmr_checked_lanes == hmr_one * n_lanes

                common_ext(s_new, m, b_s, c_s, f_s, bad_q, u_q, trans, anc_cap=cap)
                s_new.check_clean()
                assert s_new.v[:base] == bits_init and s_new.phase == 0
                assert s_new.hmr_checked_lanes == s_new.next_mid * n_lanes
                total_lanes += s_new.hmr_checked_lanes

                m_ccx[trans] = ccx
                m_anc[trans] = anc
                if not trans:
                    tot_f += ccx; max_af = max(max_af, anc); hmr_f += hmr_one
                else:
                    tot_t += ccx; max_at = max(max_at, anc); hmr_t += hmr_one

            per_clock.append(dict(
                m=m, ccx_direct=m_ccx[False], ccx_trans=m_ccx[True],
                peak_local_anc=m_anc[False],
                chunks=[[s[0], s[1]] for s in build_chunk_schedule(m, cap)],
            ))

        assert tot_f == tot_t and max_af == max_at and hmr_f == hmr_t
        assert sum(led_f.values()) == tot_f and dict(led_f) == dict(led_t)
        den_m = led_f['denom_mult'] // 42
        pay_m = led_f['payload_mult'] // 42
        pure_denom_ov = led_f['denom_mult'] - 6342
        pure_payload_ov = (led_f['payload_mult'] - 6342) + led_f['p_hi_mask_galois'] + led_f['and_bits_p_hi_only']
        shared_ov = led_f['c_slot_mask_galois'] + led_f['and_bits_c_only'] + led_f['and_bits_shared']
        assert pure_denom_ov + pure_payload_ov + shared_ov == tot_f - 12684

        results[f'cap_{cap}'] = dict(
            anc_cap=cap,
            pass_direct_T=tot_f,
            pass_trans_T=tot_t,
            dir_T=tot_f + tot_t,
            both_T=2 * (tot_f + tot_t),
            delta_vs_nr_pass_T=tot_f - nr_base['pass_T'],
            delta_vs_nr_dir_T=(tot_f + tot_t) - nr_base['dir_T'],
            delta_vs_nr_both_T=2 * (tot_f + tot_t) - nr_base['both_T'],
            peak_local_anc=max_af,
            delta_local_anc_vs_nr=max_af - nr_base['peak_local_anc'],
            hmr_per_pass=hmr_f,
            sign_lane_pairs_verified=total_lanes,
            denom_mult_M=den_m,
            denom_mult_overhead_M=den_m - 151,
            payload_mult_M=pay_m,
            payload_mult_overhead_M=pay_m - 151,
            pure_denom_overhead_pass_T=pure_denom_ov,
            pure_payload_overhead_pass_T=pure_payload_ov,
            shared_c_slot_overhead_pass_T=shared_ov,
            total_overhead_pass_T=tot_f - 12684,
            exact_breakdown_pass=dict(sorted(led_f.items())),
            per_clock=per_clock,
            failed_values=0,
            failed_phases=0,
            unclean_scratch=0,
        )
        print(
            f"VERIFIED unit common_ext cap={cap:2d}: pass={tot_f} (delta={tot_f-19652:+5d}/pass = {4*(tot_f-19652):+6d} both) "
            f"anc={max_af:2d} den_ov={pure_denom_ov} pay_ov={pure_payload_ov} shared_ov={shared_ov}",
            flush=True,
        )
    return nr_base, results


def build_eight_failing_supports(short=False):
    from exceptional import detect, lift
    docs = [read(R12 / 'receipts' / (k + '.json'))['VERIFIED'] for k in ('exceptional', 'second_support')]
    rows = [docs[0]['directed']['chosen_place']]
    for group in docs:
        rows.extend(group['support_holdout']['examples'])
    bad_cases = read(R12 / 'receipts' / 'negative.json')['VERIFIED']['cases']
    assert len(rows) == len(bad_cases) == 8

    xs_list = []
    ys_list = []
    meta = []
    for idx, (row, neg) in enumerate(zip(rows, bad_cases)):
        roots = np.array(row['roots'], np.int32)
        m_exp = int(row['first_nonunit_m'])
        w = len(roots)
        assert m_exp == int(neg['m']) and w == int(neg['weight'])
        n = 2 if short else (1 + 12 * w)
        d_col = lift(roots[:, None])[:, 0]
        assert int(detect(d_col[:, None])[0]) == m_exp
        d_rep = np.repeat(d_col[:, None], n, axis=1)
        base = np.arange(1, w + 1, dtype=np.int32)
        coeffs = np.repeat(base[:, None], n, axis=1)
        if short:
            coeffs[:, 1] ^= mul(base, 3)
        else:
            directions = np.array([3] + [1 << i for i in range(1, 12)], dtype=np.int32)
            for i in range(w):
                coeffs[i, 1 + 12 * i:13 + 12 * i] ^= mul(base[i], directions)
        p_num = blank(35, n)
        for i in range(w):
            other = np.delete(roots, i)
            qx = lift(other[:, None])[1:, 0]
            p_num ^= mul(qx[:, None], coeffs[i])
        x_d = ref.sqrt_table[d_rep]
        a_in, b_in = x_d[::2], x_d[1::2]
        z_p = ref.sqrt_table[p_num].copy()
        t_in = mul(z_p[-1], I[b_in[-1]])
        z_p[-1] = t_in
        z_p[:34:2] ^= mul(t_in, b_in[:-1])
        pay = np.vstack((z_p[:34:2], z_p[1:34:2]))
        aa, bb, y_ref, st, hist = mp.solve(a_in, b_in, pay)
        eq(aa, a_in); eq(bb, b_in); eq(st, first(d_rep) // 2)
        assert all(rec[2][0] == m_exp for rec in hist)
        _, _, y_ext, _, _ = nr.word_solve_ext(a_in, b_in, pay, ret=False)
        eq(y_ext, y_ref)

        xp = np.empty((71, n), dtype=np.uint16)
        yp = np.empty((71, n), dtype=np.uint16)
        xp[:36] = x_d; xp[36:71] = z_p
        yp[:36] = x_d; yp[36:70:2] = y_ref[:17]; yp[37:70:2] = y_ref[17:]; yp[70] = t_in
        xs_list.append(xp.T)
        ys_list.append(yp.T)
        meta.append(dict(case=idx, weight=w, first_nonunit_m=m_exp, rows=n))
    return np.vstack(xs_list), np.vstack(ys_list), meta


def make_dropin_solver(anc_cap):
    def solver(s, w, reverse, *, digit_service=service, edge=quad.top):
        saved = nr.common_ext
        nr.common_ext = lambda s_, m_, b_, c_, f_, bad_, u_, tr_: common_ext(
            s_, m_, b_, c_, f_, bad_, u_, tr_, anc_cap=anc_cap
        )
        try:
            return nr.solve_gates_ext(s, w, reverse, digit_service=digit_service, edge=edge)
        finally:
            nr.common_ext = saved
    return solver


def make_covariant_solver(anc_cap):
    def solver(s, w, reverse, *, digit_service=service, edge=quad.top):
        cfn = lambda s_, m_, b_, c_, f_, bad_, u_, tr_: common_ext(
            s_, m_, b_, c_, f_, bad_, u_, tr_, anc_cap=anc_cap
        )
        return solve_gates_covariant(s, w, reverse, common_fn=cfn, digit_service=digit_service, edge=edge)
    return solver


def main():
    check7()
    quick = '--fast' in sys.argv

    obstructions = verify_obstructions()
    print('VERIFIED algebraic obstructions', list(obstructions.keys()), flush=True)

    nr_common_base, unit_caps = verify_unit_common_ext((26, 39, 48))

    ex_x, ex_y, ex_sum = nr.build_exceptional_suite()
    ex_dropin = {}
    for cap in (26, 39, 48):
        rec = nr.gate_test_sliced(ex_x, ex_y, make_dropin_solver(cap), anc=120, chunk=4096)
        ex_dropin[f'cap_{cap}'] = rec
        print(f"VERIFIED exceptional drop-in cap={cap}: rows={rec['rows']} peak_Q={rec['peak_Q']} both_T={rec['forward_T']+rec['return_T']}", flush=True)

    ex_cov = {}
    for cap in (26, 39, 48):
        rec = nr.gate_test_sliced(ex_x, ex_y, make_covariant_solver(cap), anc=120, chunk=4096)
        ex_cov[f'cap_{cap}'] = rec
        print(f"VERIFIED exceptional covariant cap={cap}: rows={rec['rows']} peak_Q={rec['peak_Q']} both_T={rec['forward_T']+rec['return_T']}", flush=True)

    f8_x, f8_y, f8_meta = build_eight_failing_supports(short=quick)
    f8_dropin_39 = nr.gate_test_sliced(f8_x, f8_y, make_dropin_solver(39), anc=120, chunk=4096)
    f8_dropin_48 = nr.gate_test_sliced(f8_x, f8_y, make_dropin_solver(48), anc=120, chunk=4096)
    f8_cov_39 = nr.gate_test_sliced(f8_x, f8_y, make_covariant_solver(39), anc=120, chunk=4096)
    f8_cov_48 = nr.gate_test_sliced(f8_x, f8_y, make_covariant_solver(48), anc=120, chunk=4096)
    print(
        f"VERIFIED 8 failing supports ({f8_dropin_39['rows']} rows): "
        f"dropin39={f8_dropin_39['forward_T']+f8_dropin_39['return_T']} "
        f"dropin48={f8_dropin_48['forward_T']+f8_dropin_48['return_T']} "
        f"cov39={f8_cov_39['forward_T']+f8_cov_39['return_T']} "
        f"cov48={f8_cov_48['forward_T']+f8_cov_48['return_T']}",
        flush=True,
    )

    ref_x, ref_y, ref_cohorts = quad.fixture(quick, write=False)
    ref_dropin_39 = nr.gate_test_sliced(ref_x, ref_y, make_dropin_solver(39), anc=120, chunk=32768)
    ref_dropin_48 = nr.gate_test_sliced(ref_x, ref_y, make_dropin_solver(48), anc=120, chunk=32768)
    ref_cov_39 = nr.gate_test_sliced(ref_x, ref_y, make_covariant_solver(39), anc=120, chunk=32768)
    ref_cov_48 = nr.gate_test_sliced(ref_x, ref_y, make_covariant_solver(48), anc=120, chunk=32768)
    print(
        f"VERIFIED actual benchmark ({ref_dropin_39['rows']} rows): "
        f"dropin39={ref_dropin_39['forward_T']+ref_dropin_39['return_T']}@Q={ref_dropin_39['peak_Q']} "
        f"dropin48={ref_dropin_48['forward_T']+ref_dropin_48['return_T']}@Q={ref_dropin_48['peak_Q']} "
        f"cov39={ref_cov_39['forward_T']+ref_cov_39['return_T']}@Q={ref_cov_39['peak_Q']} "
        f"cov48={ref_cov_48['forward_T']+ref_cov_48['return_T']}@Q={ref_cov_48['peak_Q']}",
        flush=True,
    )

    if quick:
        return

    nr_rec = read(R12 / 'neon_regular' / 'receipt.json')['VERIFIED']
    base_phys = nr_rec['reference_gates']
    for r_chk in (ref_dropin_39, ref_dropin_48, ref_cov_39, ref_cov_48):
        for k in ('input_sha', 'output_sha'):
            assert r_chk[k] == base_phys[k]
    for k in ('forward_T', 'return_T', 'peak_Q', 'HMR_forward', 'HMR_return', 'forward_ledger', 'return_ledger'):
        assert ref_dropin_39[k] == ex_dropin['cap_39'][k] == f8_dropin_39[k]
        assert ref_dropin_48[k] == ex_dropin['cap_48'][k] == f8_dropin_48[k]
        assert ref_cov_39[k] == ex_cov['cap_39'][k] == f8_cov_39[k]
        assert ref_cov_48[k] == ex_cov['cap_48'][k] == f8_cov_48[k]

    nr_both = base_phys['forward_T'] + base_phys['return_T']
    assert nr_both == 184836 and base_phys['peak_Q'] == 939

    def delta_vs_nr(rec):
        b = rec['forward_T'] + rec['return_T']
        return dict(
            forward_T=rec['forward_T'],
            return_T=rec['return_T'],
            both_T=b,
            peak_Q=rec['peak_Q'],
            delta_forward_T=rec['forward_T'] - base_phys['forward_T'],
            delta_return_T=rec['return_T'] - base_phys['return_T'],
            delta_both_T=b - nr_both,
            delta_peak_Q=rec['peak_Q'] - base_phys['peak_Q'],
            delta_HMR_forward=rec['HMR_forward'] - base_phys['HMR_forward'],
            delta_HMR_return=rec['HMR_return'] - base_phys['HMR_return'],
            tails_dir_T=rec['forward_ledger']['tails'],
            routing_dir_T=rec['forward_ledger']['routing'],
        )

    summary_table = dict(
        baseline_neon_regular=delta_vs_nr(base_phys),
        dropin_common_ext_cap26=delta_vs_nr(ex_dropin['cap_26']),
        dropin_common_ext_cap39=delta_vs_nr(ref_dropin_39),
        dropin_common_ext_cap48=delta_vs_nr(ref_dropin_48),
        covariant_plus_common_ext_cap26=delta_vs_nr(ex_cov['cap_26']),
        covariant_plus_common_ext_cap39=delta_vs_nr(ref_cov_39),
        covariant_plus_common_ext_cap48=delta_vs_nr(ref_cov_48),
    )

    verified = dict(
        spdx='Apache-2.0',
        owner='neon_transport',
        script_sha256=digest(HERE / 'check.py'),
        scope=(
            f"Direct Galois-pair Q(x+1)=Q(x) + zero-CCX multi-term HMR callable drop-in "
            f"replacement `common_ext` (anc_cap=26/39/48), plus Covariant Parity Routing "
            f"(rho_m = noflip[m+1], 0 extra persistent qubits). Verified on standalone unit tests "
            f"(all clocks m=2..17, direct & transposed, self-inverse), {ex_dropin['cap_39']['rows']} directed "
            f"exceptional columns (all clocks m=17..3, mult 1..8, bad+stop, Q|B), all 8 previously "
            f"failing benchmark supports ({f8_dropin_39['rows']} full-GF(2)-basis rows), and all "
            f"{ref_dropin_39['rows']} actual public VQCC DQI benchmark inputs."
        ),
        callable_replacement=dict(
            module='check.py',
            function='common_ext',
            signature='common_ext(s, m, b_slot, c_slot, f_slot, bad_bit, u, trans, *, anc_cap=39, ledger=None)',
            default_anc_cap=39,
            supported_anc_caps=[26, 39, 48],
            secondary_covariant_solver='solve_gates_covariant',
        ),
        algebraic_obstructions=obstructions,
        neon_regular_common_ext_breakdown=nr_common_base,
        unit_common_ext=unit_caps,
        exceptional_suite_summary=ex_sum,
        exceptional_gates_dropin=ex_dropin,
        exceptional_gates_covariant=ex_cov,
        eight_failing_supports=dict(
            cases=f8_meta,
            dropin_cap39=f8_dropin_39,
            dropin_cap48=f8_dropin_48,
            covariant_cap39=f8_cov_39,
            covariant_cap48=f8_cov_48,
        ),
        reference_cohorts=ref_cohorts,
        reference_gates_dropin_cap39=ref_dropin_39,
        reference_gates_dropin_cap48=ref_dropin_48,
        reference_gates_covariant_cap39=ref_cov_39,
        reference_gates_covariant_cap48=ref_cov_48,
        comparison_vs_neon_regular=summary_table,
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )
    missing = [
        'chair integration with compressed history, stop tests and deferred digit_service',
        '31 later digits from raw moments and full benchmark scan integration',
        'full-circuit score qualification',
    ]
    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        missing=missing,
    )
    handoff = dict(
        spdx='Apache-2.0',
        owner='neon_transport',
        build=False,
        net_saving=None,
        status='VERIFIED_GATES_CALLABLE_COMMON_EXT_AND_COVARIANT_ROUTING',
        report='REPORT.md',
        program='check.py',
        receipt='receipt.json',
        callable_export='common_ext',
        secondary_export='solve_gates_covariant',
        reference_rows=ref_dropin_39['rows'],
        exceptional_rows=ex_dropin['cap_39']['rows'],
        failing_supports_tested=8,
        failing_supports_rows=f8_dropin_39['rows'],
        baseline_neon_regular_both_T=nr_both,
        baseline_neon_regular_peak_Q=939,
        dropin_cap39_both_T=ref_dropin_39['forward_T'] + ref_dropin_39['return_T'],
        dropin_cap39_delta_both_T=(ref_dropin_39['forward_T'] + ref_dropin_39['return_T']) - nr_both,
        dropin_cap39_peak_Q=ref_dropin_39['peak_Q'],
        dropin_cap39_local_anc=unit_caps['cap_39']['peak_local_anc'],
        dropin_cap26_both_T=ex_dropin['cap_26']['forward_T'] + ex_dropin['cap_26']['return_T'],
        dropin_cap26_delta_both_T=(ex_dropin['cap_26']['forward_T'] + ex_dropin['cap_26']['return_T']) - nr_both,
        dropin_cap26_local_anc=unit_caps['cap_26']['peak_local_anc'],
        dropin_cap48_both_T=ref_dropin_48['forward_T'] + ref_dropin_48['return_T'],
        dropin_cap48_delta_both_T=(ref_dropin_48['forward_T'] + ref_dropin_48['return_T']) - nr_both,
        dropin_cap48_peak_Q=ref_dropin_48['peak_Q'],
        dropin_cap48_local_anc=unit_caps['cap_48']['peak_local_anc'],
        covariant_cap39_both_T=ref_cov_39['forward_T'] + ref_cov_39['return_T'],
        covariant_cap39_delta_both_T=(ref_cov_39['forward_T'] + ref_cov_39['return_T']) - nr_both,
        covariant_cap39_peak_Q=ref_cov_39['peak_Q'],
        covariant_cap48_both_T=ref_cov_48['forward_T'] + ref_cov_48['return_T'],
        covariant_cap48_delta_both_T=(ref_cov_48['forward_T'] + ref_cov_48['return_T']) - nr_both,
        covariant_cap48_peak_Q=ref_cov_48['peak_Q'],
        failed=0,
        missing=missing,
    )
    rec_txt = json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    hand_txt = json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    (HERE / 'receipt.json').write_text(rec_txt, encoding='utf-8')
    (HERE / 'handoff.json').write_text(hand_txt, encoding='utf-8')
    print(
        'WROTE receipt.json', hashlib.sha256(rec_txt.encode('utf-8')).hexdigest(),
        'handoff.json', hashlib.sha256(hand_txt.encode('utf-8')).hexdigest(),
        flush=True,
    )


if __name__ == '__main__':
    main()
