# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
# Optimized m=6, F1=5, F2=1, j=0 Q35 END backend (architecture/o35_end/), 30 December 2026.
"""Drop-in optimized m=6 Q35 backend interchangeable with council58/short_end.make.

Keeps the exact same 35-qubit interface (signed 21-bit parity-encoded U, 6-bit v,
3-bit saturated min(k,7)), unchanged MAIN (HEAD + BM + BM_TAIL), unchanged angles/mask,
and exact T.obs_standard(y, k) phase observable.

END optimizations (-11.00 T for high_t=False: 146.00 -> 135.00 T; backend 511.50 -> 500.50 T):
  1. Factored low-rank [k>=8] = Q1(rank-1) & Q2_stump(2-product stump) on the 29 post-recode
     signals (word[0..24], v[0..1], reg[0..1]), replacing the rank-9 quadratic (9.0 T -> 5.5 T).
  2. Selective HMR sign repayment across the router:
     - HMR(e) -> sat_phase repaid at 0.0 T on wire h in term_exit(3) (eliminates unand3, -1.0 T).
     - HMR(e1) -> z(g) + settle_seven(tl) reusing k7 = tl in term_exit(3) (0.5 T).
  3. Carry sharing from router into close: keep t_ab = a_post & b_post alive from term_exit(0)
     across unfirst() and convert to a_in & b_in via cx(g, t_ab) (-0.50 T in close for high_t=False).
  4. k9-assisted low-bit restoration in close: xor(a, g, k9) + HMR(k9) + 1 CCZ(g, La, Lb, m_k9)
     (0.50 T vs 2.00 T recomputed low(), -1.50 T).
  5. m_g-guarded CANDC/CANDE/CCZ repayment of [k>=8] in close (3.00 T with t_ab carry vs 7.50 T
     unconditional and3 + 9xCCZ + unand3, -4.50 T).
"""
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_COUNCIL58 = _HERE.parent / "council58"
for _p in (str(_HERE), str(_COUNCIL58), str(_COUNCIL58 / "engine"), str(_COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import short_end
import endpoint
import o35_router
from core import ONE
from scale import (
    and3,
    _fi_from_masks,
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    _z_mask,
    _cz_affine_pair,
    _ccz_affine_triple,
)
from logic import factors, evaluate

# Verified m=6, F1=5, F2=1, j=0 low-rank masks on the 29 post-recode signals
# signals = word[0..24] + v[0..1] + reg[0..1] (bit 0 = const 1, bit k+1 = signals[k]).
# Q1 = L0 ^ (La & Lb) equals 1 on all 63 k>=8 rows and survives on 64/192 k==7 rows (127 total).
M6_J0_Q1 = (527343393, 111688726, 985829718)
# Q2_stump = L0_base ^ (w & (L0 ^ (La & Lb))) matches [k>=8] exactly on all 127 Q1==1 rows.
M6_J0_Q2_STUMP = (967839904, 969036311, 53959536, 634884454, 53652587)
# P8 = L0 ^ (La & Lb) matches [k==8] exactly on all 63 k>=8 rows (so P9 = (L0^1, La, Lb) = [k==9]).
M6_J0_P8 = (249185794, 453352586, 743573412)


def _eval_mask_arr(X_mat, mask):
    out = np.zeros(X_mat.shape[0], dtype=np.uint8)
    m = mask
    while m:
        lsb = m & -m
        out ^= X_mat[:, lsb.bit_length() - 1]
        m ^= lsb
    return out


def _verify_masks(cfg, q1_masks, q2_stump, p8_masks):
    u, v, k, y, r = short_end.data(cfg, slice(0, 255))
    assert int(np.min(k)) == 7
    cols = [(w >> b) & 1 for w, n in [(y, 25), (v, 2), (r, 2)] for b in range(n)]
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(col, dtype=np.uint8) for col in cols])
    q1_l0, q1_la, q1_lb = q1_masks
    q1_v = _eval_mask_arr(X, q1_l0) ^ (_eval_mask_arr(X, q1_la) & _eval_mask_arr(X, q1_lb))
    l0_b, w2_m, l0_m, la_m, lb_m = q2_stump
    q2_v = _eval_mask_arr(X, l0_b) ^ (
        _eval_mask_arr(X, w2_m) & (_eval_mask_arr(X, l0_m) ^ (_eval_mask_arr(X, la_m) & _eval_mask_arr(X, lb_m)))
    )
    if not np.array_equal(q1_v & q2_v, (k >= 8).astype(np.uint8)):
        return False
    p8_l0, p8_la, p8_lb = p8_masks
    p8_v = _eval_mask_arr(X[:63], p8_l0) ^ (_eval_mask_arr(X[:63], p8_la) & _eval_mask_arr(X[:63], p8_lb))
    if not np.array_equal(p8_v, (k[:63] == 8).astype(np.uint8)):
        return False
    return True


def _get_masks(cfg):
    if cfg.get("j") == 0 and _verify_masks(cfg, M6_J0_Q1, M6_J0_Q2_STUMP, M6_J0_P8):
        return M6_J0_Q1, M6_J0_Q2_STUMP, M6_J0_P8
    # Fallback dynamic synthesis for non-j=0 configs (e.g. j=1)
    import random
    from synth_classifiers_v2 import search_dual_q1, try_rank1_q2
    from synth_q2_isd import synth_q2_on_surv

    u, v, k, y, r = short_end.data(cfg, slice(0, 255))
    cols = [(w >> b) & 1 for w, n in [(y, 25), (v, 2), (r, 2)] for b in range(n)]
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(col, dtype=np.uint8) for col in cols])
    yk8 = (k >= 8).astype(np.uint8)
    rng = random.Random(20261231 + int(cfg.get("j", 0)))
    best_q1 = search_dual_q1(X, yk8, rng, n_u=1800)
    q1_masks = q2_stump = None
    for item in best_q1[:10]:
        _, la, l0, lb = item[:4]
        q1_v = _eval_mask_arr(X, l0) ^ (_eval_mask_arr(X, la) & _eval_mask_arr(X, lb))
        s_ix = np.flatnonzero(q1_v == 1)
        res = synth_q2_on_surv(X[s_ix], yk8[s_ix], rng)
        if "stump" in res:
            st = res["stump"]
            q1_masks = (l0, la, lb)
            q2_stump = (st["L0_base"], st["w"], st["L0"], st["La"], st["Lb"])
            break
    assert q1_masks is not None and q2_stump is not None
    p8_res = try_rank1_q2(X[:63], (k[:63] == 8).astype(np.uint8), rng, n_trials=20000)
    assert p8_res is not None
    p8_masks = (p8_res[1], p8_res[0], p8_res[2])
    assert _verify_masks(cfg, q1_masks, q2_stump, p8_masks)
    return q1_masks, q2_stump, p8_masks


def _xor_mask_cond(c, xs, mask, tgt, cond):
    if mask & 1:
        c.x(tgt, cond)
    for k, w in enumerate(xs):
        if (mask >> (k + 1)) & 1:
            c.cx(w, tgt, cond)


def _cand_affine_pair(c, xs, mask_a, mask_b, tgt, cond):
    """Compute cond & (L_a(xs) & L_b(xs)) onto clean wire tgt using 1 CANDC (0.50 T expected)."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            _xor_mask_cond(c, xs, mask_b, tgt, cond)
        return
    if not vb:
        if cb:
            _xor_mask_cond(c, xs, mask_a, tgt, cond)
        return
    if va == vb:
        if ca == cb:
            _xor_mask_cond(c, xs, mask_a, tgt, cond)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq:
        c.cx(x, y)
    if ca:
        c.x(A)
    if cb:
        c.x(B)
    c.cand_compute(A, B, tgt, cond)
    if cb:
        c.x(B)
    if ca:
        c.x(A)
    for x, y in reversed(seq):
        c.cx(x, y)


def _cz_wire_mask(c, xs, w_ctrl, mask, bit, guard=None):
    """Apply (-1)^((guard?1) * bit * w_ctrl * L(xs)) with 0 Toffolis."""
    if guard is not None:
        c.push_cond(guard)
    if mask & 1:
        c.z(w_ctrl, bit)
    for k, w in enumerate(xs):
        if (mask >> (k + 1)) & 1:
            c.cz(w_ctrl, w, bit)
    if guard is not None:
        c.pop_cond()


def _cz_affine_pair_guarded(c, xs, mask_a, mask_b, bit, guard):
    """Apply (-1)^(guard * bit * L_a(xs) * L_b(xs)) with 0 Toffolis, keeping PUSH/POP diagonal-only."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            c.push_cond(guard)
            _z_mask(c, xs, mask_b, bit)
            c.pop_cond()
        return
    if not vb:
        if cb:
            c.push_cond(guard)
            _z_mask(c, xs, mask_a, bit)
            c.pop_cond()
        return
    if va == vb:
        if ca == cb:
            c.push_cond(guard)
            _z_mask(c, xs, mask_a, bit)
            c.pop_cond()
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq:
        c.cx(x, y)
    if ca:
        c.x(A)
    if cb:
        c.x(B)
    c.push_cond(guard)
    c.cz(A, B, bit)
    c.pop_cond()
    if cb:
        c.x(B)
    if ca:
        c.x(A)
    for x, y in reversed(seq):
        c.cx(x, y)


def _cand_drop_quad(c, xs, l0_m, la_m, lb_m, tgt, guard):
    """Erase tgt = guard & (L0 ^ (La & Lb)) at 0.00 T via HMR + guarded Clifford Z/CZ."""
    m_loc = c.hmr(tgt)
    c.free_([tgt])
    c.push_cond(guard)
    _z_mask(c, xs, l0_m, m_loc)
    c.pop_cond()
    _cz_affine_pair_guarded(c, xs, la_m, lb_m, m_loc, guard)


def _ccz_wire_affine_wire(c, xs, w1, mask, w2, cond):
    """Apply (-1)^(cond * w1 * L(xs) * w2) using 1 CCZ (0.50 T expected)."""
    cm = mask & 1
    vs = sorted(k for k in range(len(xs)) if (mask >> (k + 1)) & 1)
    if not vs:
        if cm:
            c.cz(w1, w2, cond)
        return
    p = xs[vs[0]]
    rest = [xs[k] for k in vs[1:]]
    for u in rest:
        c.cx(u, p)
    if cm:
        c.x(p)
    c.ccz(w1, p, w2, cond)
    if cm:
        c.x(p)
    for u in reversed(rest):
        c.cx(u, p)


def _ccz_wire_affine_pair(c, xs, w_ctrl, mask_a, mask_b, cond, guard=None):
    """Apply (-1)^((guard?1) * cond * w_ctrl * L_a(xs) * L_b(xs)) using 1 CCZ (0.50 T, or 0.25 T if guarded)."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            _cz_wire_mask(c, xs, w_ctrl, mask_b, cond, guard=guard)
        return
    if not vb:
        if cb:
            _cz_wire_mask(c, xs, w_ctrl, mask_a, cond, guard=guard)
        return
    if va == vb:
        if ca == cb:
            _cz_wire_mask(c, xs, w_ctrl, mask_a, cond, guard=guard)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq:
        c.cx(x, y)
    if ca:
        c.x(A)
    if cb:
        c.x(B)
    if guard is not None:
        c.push_cond(guard)
    c.ccz(w_ctrl, A, B, cond)
    if guard is not None:
        c.pop_cond()
    if cb:
        c.x(B)
    if ca:
        c.x(A)
    for x, y in reversed(seq):
        c.cx(x, y)


def expand_opt(c, F, signals, q1_masks, q2_stump, p8_masks, high_t):
    """Optimized unscale (9.50 T) + close (3.50 T for high_t=False; 5.00 T for high_t=True)."""
    a, b, l = F
    q1_l0, q1_la, q1_lb = q1_masks
    l0_base, w2_m, l0_m, la_m, lb_m = q2_stump
    p8_l0, p8_la, p8_lb = p8_masks
    q1_anf = _fi_from_masks(len(signals), q1_masks)

    # 1. e = a & b & l (2.0 T) -> e1 = e & Q1 (2.0 T) -> HMR(e) = sat_phase (0.0 T, repaid in term_exit(3))
    e = and3(c, F)
    t0 = c.alloc()[0]
    _and_affine_pair(c, signals, q1_la, q1_lb, t0)
    _xor_mask(c, signals, q1_l0, t0)
    e1 = c.and_compute(e, t0)
    m_q1 = c.hmr(t0)
    c.free_([t0])
    _z_mask(c, signals, q1_l0, m_q1)
    _cz_affine_pair(c, signals, q1_la, q1_lb, m_q1)

    c.sat_phase = c.hmr(e)
    c.free_([e])

    # 2. 3.5-T Stump-CCZ Q2 -> g = e1 & Q2_stump (3.5 T)
    t1, t0 = c.alloc(2)
    _and_affine_pair(c, signals, la_m, lb_m, t1)
    _xor_mask(c, signals, l0_m, t1)
    _and_wire_affine(c, signals, t1, w2_m, t0)
    _xor_mask(c, signals, l0_base, t0)
    m_t1 = c.hmr(t1)
    c.free_([t1])
    _z_mask(c, signals, l0_m, m_t1)
    _cz_affine_pair(c, signals, la_m, lb_m, m_t1)
    g = c.and_compute(e1, t0)
    m_t0 = c.hmr(t0)
    c.free_([t0])
    _z_mask(c, signals, l0_base, m_t0)
    _cz_affine_pair(c, signals, w2_m, l0_m, m_t0)
    _ccz_affine_triple(c, signals, w2_m, la_m, lb_m, m_t0)

    # 3. HMR(e1): repay g part immediately (0 T) and defer [k==7]&Q1 to router's term_exit(3) (0.5 T)
    m_e1 = c.hmr(e1)
    c.free_([e1])
    c.z(g, m_e1)
    c.seven_debt = (signals, q1_anf, m_e1)

    # 4. Update F = min(k,7) -> (k0, k1, k2) on g==1 (2.0 T for low bit a ^= g & P8)
    c.cx(g, l)
    c.cx(g, b)
    t = c.alloc()[0]
    _and_affine_pair(c, signals, p8_la, p8_lb, t)
    _xor_mask(c, signals, p8_l0, t)
    c.ccx(g, t, a)
    m_p8 = c.hmr(t)
    c.free_([t])
    _z_mask(c, signals, p8_l0, m_p8)
    _cz_affine_pair(c, signals, p8_la, p8_lb, m_p8)

    def close(k9, t_ab=None):
        # Optional 33rd phase digit (1 on k=8, Y24 on k=9) when high_t=True (+1.0 T; t_ab=None).
        if high_t:
            assert t_ab is None
            top = c.and_compute(k9, signals[24])
            c.xor(top, g, k9)
            c.zp(top, 1 << 61)
            c.xor(top, g, k9)
            c.and_erase(k9, signals[24], top)

        # Quarter-turn S gate on k=9 (0 T Clifford).
        c.zp(k9, 1 << 62)

        # Convert carried t_ab = a_post & b_post into a_in & b_in = (a_post & b_post) ^ g (0 T).
        if t_ab is not None:
            c.cx(g, t_ab)

        # k9-assisted restoration of a: a_in = a_post ^ [k==8] = a_post ^ g ^ k9 (0 T!).
        c.xor(a, g, k9)
        m_k9 = c.hmr(k9)
        c.free_([k9])
        # k9 = g & P9 where P9 = 1 ^ P8 = (p8_l0 ^ 1) ^ (p8_la & p8_lb): repay in 0.50 T!
        p9_l0 = p8_l0 ^ 1
        _cz_wire_mask(c, signals, g, p9_l0, m_k9)
        _ccz_wire_affine_pair(c, signals, g, p8_la, p8_lb, cond=m_k9)

        # Restore b and l to min(k, 7) and measure g (frees g -> 3 total scratch slots).
        c.cx(g, b)
        c.cx(g, l)
        m_g = c.hmr(g)
        c.free_([g])

        # m_g-guarded repayment of (-1)^(m_g * e * Q1 * Q2_stump) (3.00 T with t_ab, 3.50 T without).
        if t_ab is not None:
            e_w = c.alloc()[0]
            c.cand_compute(t_ab, l, e_w, m_g)
            c.and_erase(a, b, t_ab)
        else:
            t_ab_loc = c.alloc()[0]
            c.cand_compute(a, b, t_ab_loc, m_g)
            e_w = c.alloc()[0]
            c.cand_compute(t_ab_loc, l, e_w, m_g)
            c.cand_erase(a, b, t_ab_loc, m_g)
            c.free_([t_ab_loc])

        t0_w = c.alloc()[0]
        _cand_affine_pair(c, signals, q1_la, q1_lb, t0_w, m_g)
        _xor_mask_cond(c, signals, q1_l0, t0_w, m_g)
        e1_w = c.alloc()[0]
        c.cand_compute(e_w, t0_w, e1_w, m_g)
        _cand_drop_quad(c, signals, q1_l0, q1_la, q1_lb, t0_w, m_g)

        # Linear part L0_base of Q2_stump on e1_w (0 T)
        _cz_wire_mask(c, signals, e1_w, l0_base, m_g)
        # Cubic stump part w2_m & (l0_m ^ la_m & lb_m) on e1_w (1.00 T)
        t1_w = c.alloc()[0]
        _cand_affine_pair(c, signals, la_m, lb_m, t1_w, m_g)
        _xor_mask_cond(c, signals, l0_m, t1_w, m_g)
        _ccz_wire_affine_wire(c, signals, e1_w, w2_m, t1_w, cond=m_g)
        _cand_drop_quad(c, signals, l0_m, la_m, lb_m, t1_w, m_g)

        # Erase e1_w via HMR + doubly-guarded CCZ (0.25 T)
        m_e1_c = c.hmr(e1_w)
        c.free_([e1_w])
        _cz_wire_mask(c, signals, e_w, q1_l0, m_e1_c, guard=m_g)
        _ccz_wire_affine_pair(c, signals, e_w, q1_la, q1_lb, cond=m_e1_c, guard=m_g)

        # Erase e_w via HMR + doubly-guarded CCZ(a, b, l) (0.25 T)
        m_e_c = c.hmr(e_w)
        c.free_([e_w])
        c.push_cond(m_g)
        c.ccz(a, b, l, m_e_c)
        c.pop_cond()

    return F + [g], close


def make(cfg, high_t=False):
    """Interchangeable drop-in replacement for council58/short_end.make(cfg, high_t=False)."""
    q1_masks, q2_stump, p8_masks = _get_masks(cfg)
    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    v = list(range(23, 29))
    F = list(range(29, 32))
    reg = list(range(23)) + [32]
    undo = c.rev(c.ops)
    parts = c.summary()
    c.extra = []
    c.tag("END")
    ledger = {}

    def mark(key):
        nonlocal t
        ledger[key] = c.toffolis_exp(c.ops[t:])
        t = len(c.ops)

    t = len(c.ops)
    angles = [(1 << (28 + i)) + x for i, x in enumerate(cfg["phase_fit"]["delta"])]
    c.xor(2, ONE, *F[:2])
    c.zp(2, angles[0])
    c.xor(2, ONE, *F[:2])
    word, restore = endpoint.recode(c, [None] + v, reg)
    mark("digits")

    signals = word + v[:2] + reg[:2]
    flags, close = expand_opt(c, F, signals, q1_masks, q2_stump, p8_masks, high_t)
    mark("unscale")

    coeff = dict(mask=[False] * 33, angles=angles, add_t=False, one_direct_t=True)
    keep_tab = not high_t
    if keep_tab:
        k9, t_ab = o35_router.route(c, flags, word, coeff, keep_tab=True)
    else:
        k9 = o35_router.route(c, flags, word, coeff, keep_tab=False)
        t_ab = None
    mark("router")

    close(k9, t_ab=t_ab)
    mark("close")

    restore()
    mark("restore")

    c.ops.extend(undo)
    return c, dict(stages=parts, endpoint=ledger, arithmetic=c.toffolis_exp(), peak=c.peak)
