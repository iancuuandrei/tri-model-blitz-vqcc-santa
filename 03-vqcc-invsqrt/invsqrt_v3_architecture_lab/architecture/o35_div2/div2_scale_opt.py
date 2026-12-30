# SPDX-License-Identifier: Apache-2.0
"""Optimized drop-in m=6, F2=1, Q=35 DIV2 + D2_LOW + SCALE block.

Replaces baseline D2 (241.5 T) + D2_LOW (5.0 T) + SCALE (17.0 T) = 263.5 T
with 240.5 T (D2 + bundled D2_LOW) + 10.5 T (SCALE) = 251.0 T (-12.50 T net!).

Optimizations implemented:
  1. D2 j=1 `undo_first` (-1.50 T): HMR-measure and free constant framed top bit
     u[18] before rebuilding carries c_2..c_7 (C=5 -> C=6, 0 ghosts, CZ top phase).
  2. D2 j=14 in-place affine carry + generalized live-wire HMR+CCZ (-1.50 T):
     Reconstruct c_1 = 1 ^ (~v0 & s14) in-place on u[-1] (0 T, 0 ancillas),
     compute c_2 = MAJ(v1, b_1, c_1) (1 T), and_erase & permanently free u[-1]
     (0 T -> C=4 for L=4 upper carries -> 5.0 T, 0 ghosts), then erase c_2 via
     exact cubic ANF HMR + 1 conditioned CCZ (0.50 T).
  3. Bundled D2_LOW + j=16..19 (-3.00 T): Reconstruct u[-1] while keeping the
     top `min(len(c.free) - 1, 4)` mux carries w_j live on clean wires (at Q=35:
     w_18, w_17, w_16), consuming and and_erasing them in reverse j=18, 17, 16.
  4. `pay2` enabled on D2 rows j=2..12 and j=15 (via tag 'DIV2'): replaces 12
     CANDC+CANDE repair intervals with 0-ancilla conditioned CCZs (-12 HMRs).
  5. Compressed SCALE_rev (-6.50 T, 16.0 -> 9.50 T):
     - Keep t_ab = a & b live so uncomputing e = a & b & l costs 0 T (-1.0 T).
     - Exact factored Q1(rank-1) & Q2_STUMP(2.5 T) classifier on pure (P_enc, v)
       (26 bits, 0 extra wires, peak 35 qubits, 0-T erases via t_ab & z1 retention,
       direct placement of h onto k[3] via LIFO slot scheduling -> 5.50 T for h|e).
     - Exact 2-hyperplane intersection t = h & L1 & L2 on k>=8 (2.00 T, 0-T erase).

Interface:
  `div2_scale_clean(c, d, v, k)` receives:
    - c: core.Tape with len(c.free) >= 6
    - d: 19 wires (signed 19-bit D from DIV1 with both low residues retired)
    - v: 6 wires (q - 64)
    - k: 4 wires ([a, b, l, h] = 4-bit scale k in 0..9)
  Returns `(p, flags)` with:
    - p: 20 wires holding signed 20-bit scale-encoded P (identical to p0.npy)
    - flags: list(k[:3]) holding min(k, 7); k[3] is freed into c.free
    - v: unchanged; len(c.free) == initial len(c.free) (6 at Q=35), disjoint from p+v+flags
    - All wire allocations are relative to incoming (d, v, k, c.free); no hardcoded indices.

Also provides `div2_scale_carry1(c, d, v, k)` for the optional 1-residual alternative
(keeping u[-1] live through SCALE -> 5 free wires + 1 residue wire).
"""
from __future__ import annotations

import sys
from pathlib import Path

_COUNCIL = Path(__file__).resolve().parents[1] / "council58"
for _p in (_COUNCIL, _COUNCIL / "engine", _COUNCIL / "engine/vendor"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
from core import ONE, NW, plus, row
from front import _compute_s_carry, _erase_s_carry
from scale import (
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    _z_mask,
    _cz_affine_pair,
    _ccz_affine_triple,
)

# Verified exact compressed SCALE_rev masks on 26 signals `p[0..19] + v[0..5]`
# (bit 0 = constant 1; bit 1..20 = p[0..19]; bit 21..26 = v[0..5]).
# Verified on all 255 reachable inputs with k >= 7 (x = 1..255) from council58/p0.npy:
#   Q1 = L0_1 ^ (A_1 & B_1)                     (rank 1, equals 1 on all 63 k>=8, 53 surv k=7)
#   Q2 = L0 ^ (w & (L1 ^ (La & Lb)))            (2.5-T stump; rank(w, La, Lb) = 3)
#   Q1 & Q2 == [k >= 8] on all 255 k >= 7 inputs!
#   L1_lo & L2_lo == [k == 9] on all 63 k >= 8 inputs!
SCALE_Q1 = (6990390, 58496208, 73743776)
SCALE_Q2_STUMP = (29185985, 17778535, 41941102, 123140382, 6679943)
SCALE_LO_PAIR = (97099699, 68316420)


def _and_erase_wire_affine(c, xs, w_ctrl, mask, tgt, free=True):
    """Uncompute tgt = w_ctrl & L(xs) using 0 Toffolis (w_ctrl disjoint from xs)."""
    cm = mask & 1
    vs = sorted(k for k in range(len(xs)) if (mask >> (k + 1)) & 1)
    if not vs:
        if cm:
            c.cx(w_ctrl, tgt)
        if free:
            c.free_([tgt])
        return
    p = xs[vs[0]]
    rest = [xs[k] for k in vs[1:]]
    for u in rest:
        c.cx(u, p)
    if cm:
        c.x(p)
    c.and_erase(w_ctrl, p, tgt, free=free)
    if cm:
        c.x(p)
    for u in reversed(rest):
        c.cx(u, p)


def _emit_div2_j1_to_j14(c, d, v):
    """Emit DIV2 rows j=1..14 for m=6, K_init=11, F=1 with:
      - j=1: `undo_first` (-1.50 T)
      - j=2..13: standard `row` with tag 'DIV2' (`pay2` enabled)
      - j=14: in-place c1 on u[-1] + free u[-1] + generalized HMR+CCZ on c2 (-1.50 T)
    Returns `(u, div)` with `u[-1]` live (4 free wires at Q=35, >=5 at Q>=36).
    """
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(d[-1], sign)
    u = dict(enumerate(list(d) + [sign]))  # u[0..18]=d[0..18], u[19]=sign
    div = [ONE] + list(v) + [ONE]          # 8 bits: [1, v0, v1, v2, v3, v4, v5, 1]

    # --- j = 1 (sh = 10): win = u[10..18] (9 bits), s = u[19] ---
    # Before j=1 forward, u[18] == sign == s, so in the (1 ^ s) frame win[8] == 1.
    # In reverse (`undo_first`), measure & free win[8] first -> C=6 for L=6 carries,
    # repay top carry c_8 = b_7 | c_7 via 0-T CZ -> 6.00 T (saves 1.50 T!).
    s1 = u[19]
    win1 = [u[i] for i in range(10, 19)]
    for z in win1:
        c.xor(z, ONE, s1)
    pos1 = len(c.ops)
    debts1 = NW.fwd(c, div, win1, None)

    def undo_first(win=win1, debts=debts1, div=div):
        top = win[-1]
        bit = c.hmr(top)
        c.free_([top])
        low = win[:-1]  # 8 bits: low[0..7]
        c.flip(low)
        c.x(low[0])
        cw = {1: ("w", low[0], 1)}
        for i in range(1, 8):
            NW._xor_src(c, div[i], low[i])
            NW._xor_lit(c, cw[i], low[i])
            if i < 7:
                p_w = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i + 1))
                cw[i + 1] = ("w", p_w, 0)
        # Pay (-1)^(bit * (~b_7 & ~c_7)). Currently low[7] = ~b_7, cw[7] = c_7.
        t7 = cw[7][1]
        c.x(t7)
        c.cz(t7, low[7], bit)
        c.x(t7)
        for i in (6, 5, 4, 3, 2, 1):
            _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i + 1][1])
        c.flip(low)
        c.reclaim([top])
        c.x(top)

    c.install(pos1, undo_first)
    f1 = c.ops[pos1:]
    c.rows.append(["DIV2", list(win1), div + [None], None, len(c.free), len(c.free),
                   c.toffolis_exp(f1), c.toffolis_exp(c.rev(f1))])
    for z in win1:
        c.xor(z, ONE, s1)

    # --- j = 2..13 ---
    for j in range(2, 14):
        sh = 11 - j
        lo = sh if sh >= 0 else 0
        s = u[20 - j]
        win = [u[i] for i in range(lo, 20 - j)]
        sub = div[lo - sh:]
        if j <= 11:
            cin = None
        elif j == 12:
            cin = s
        else:  # j == 13
            cin = div[1]  # v[0]
        row(c, s, sub, win, cin)

    # --- j = 14 (sh = -3, lo = -1): in-place c1 on u[-1] + free u[-1] + HMR+CCZ(c2) (-1.50 T!) ---
    # Forward: allocate u[-1] = u[7] ^ v[0], run virtual-bit NW.fwd with a=ONE, b=v[0], cin=~s14.
    pos14 = len(c.ops)
    u[-1] = c.alloc()[0]
    c.xor(u[-1], u[7], v[0])
    s14 = u[6]
    win14 = [u[i] for i in range(-1, 6)]  # [u[-1], u0, u1, u2, u3, u4, u5]
    a14, b14 = div[0], div[1]             # ONE, v[0]
    sub14 = div[2:]                       # [v[1], v[2], v[3], v[4], v[5], ONE]
    for w_i in win14:
        c.xor(w_i, ONE, s14)
    c.xor(s14, a14)
    debts14 = NW.fwd(c, [a14] + sub14, [b14] + win14, s14)
    c.xor(s14, a14)
    c.cx(s14, b14)
    for w_i in win14:
        c.xor(w_i, ONE, s14)

    def undo_j14(u=u, v=v, s14=s14, debts14=debts14, sub14=sub14):
        um1 = u[-1]
        u7 = u[7]
        v0, v1 = v[0], v[1]
        tgt_hi = [u[i] for i in range(6)]  # u[0..5]
        src_hi = sub14[1:] + [None]        # [v[2], v[3], v[4], v[5], ONE, None]
        # 1. At entry, um1 == v1 ^ u7 ^ v0 ^ c1 (where c1 = 1 ^ (~v0 & s14)).
        #    Recover c1 in-place on um1 with 0 Toffolis and 0 clean wires!
        c.xor(um1, v1, u7, v0)
        if 1 in debts14:
            c.z(um1, debts14[1])
        # 2. Compute c2 = MAJ(v1, b1, c1) onto clean wire w_c2 (1 AND),
        #    where pre-add framed b1 = u7 ^ v0 ^ 1 ^ s14 formed temporarily in-place on u7.
        c.cx(v0, u7)
        c.xor(u7, ONE, s14)
        c.cx(um1, v1)
        c.cx(um1, u7)
        w_c2 = c.and_compute(v1, u7)
        c.cx(um1, u7)
        c.cx(um1, v1)
        c.cx(um1, w_c2)
        c.xor(u7, ONE, s14)
        c.cx(v0, u7)
        if 2 in debts14:
            c.z(w_c2, debts14[2])
        # 3. Erase c1 = 1 ^ (~v0 & s14) on um1 and PERMANENTLY FREE um1 (0 T -> C=4 for L=4)!
        c.x(um1)
        c.x(v0)
        c.and_erase(v0, s14, um1)
        c.x(v0)
        # 4. Reverse upper 6 bits u[0..5] (L=4 carries <= C=4 free wires -> 5.00 T, 0 ghosts!).
        for w_i in tgt_hi:
            c.xor(w_i, ONE, s14)
        c.flip(tgt_hi)
        sub_d = {k - 2: m for k, m in debts14.items() if k > 2}
        NW.game_add(c, src_hi, tgt_hi, w_c2, sub_d, len(c.free))
        c.flip(tgt_hi)
        for w_i in tgt_hi:
            c.xor(w_i, ONE, s14)
        # 5. Erase c2 via exact cubic ANF HMR + 1 conditioned CCZ (0.50 T):
        #    c2 = 1 ^ s14 ^ u7 ^ v0 ^ (v1&u7) ^ (v1&v0) ^ (u7&s14) ^ (v0 & s14 & (v1^u7)).
        m2 = c.hmr(w_c2)
        c.free_([w_c2])
        c.neg(m2)
        c.z(s14, m2)
        c.z(u7, m2)
        c.z(v0, m2)
        c.cz(v1, u7, m2)
        c.cz(v1, v0, m2)
        c.cz(u7, s14, m2)
        c.cx(u7, v1)
        c.ccz(v0, s14, v1, m2)
        c.cx(u7, v1)

    c.install(pos14, undo_j14)
    f14 = c.ops[pos14:]
    c.rows.append(["DIV2", [b14] + win14, [a14] + sub14 + [None], s14, len(c.free), len(c.free),
                   c.toffolis_exp(f14), c.toffolis_exp(c.rev(f14))])

    return u, div


def _emit_div2_tail_bundled(c, u, div, v):
    """Adaptively bundle DIV2 tail rows with D2_LOW (`hmr(u[-1])`):
    keeps `keep_count = min(len(c.free) - 1, 4)` mux carries live (at Q=35 with 4 free
    wires: keeps w_18, w_17, w_16 -> -3.00 T; at Q>=36 with >=5 free wires: also keeps
    w_15 -> -4.00 T!). Any earlier tail row (j=15 at Q=35) runs unbundled before the bundle.
    """
    keep_count = min(len(c.free) - 1, 4)
    assert keep_count >= 1
    first_bundled = 19 - keep_count  # 16 at Q=35 (keep 16,17,18), 15 at Q>=36 (keep 15..18)
    keep_js = list(range(18, first_bundled - 1, -1))

    # Unbundled tail rows (j=15 at Q=35)
    for j in range(15, first_bundled):
        sh = 11 - j
        s = u[20 - j]
        win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]
        a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win:
            c.xor(w_i, ONE, s)
        c.xor(s, a)
        plus(c, [a] + sub, [b] + win, s)
        c.xor(s, a)
        c.cx(s, b)
        for w_i in win:
            c.xor(w_i, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(first_bundled, 19):
        sh = 11 - j
        s = u[20 - j]
        win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]
        a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win:
            c.xor(w_i, ONE, s)
        c.xor(s, a)
        debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s)
        c.xor(s, a)
        c.cx(s, b)
        for w_i in win:
            c.xor(w_i, ONE, s)

    # j = 19 (sh = -8, lo = -1): 2-bit step on (u[-1], u[0]) with a=v[4], b=v[5]
    s19 = u[1]
    x19, y19 = u[-1], u[0]
    a19, b19 = div[5], div[6]  # v[4], v[5]

    def do_j19():
        i19 = len(c.ops)
        c.cx(a19, b19)
        h19 = c.and_compute(s19, b19)
        c.xor(h19, a19)
        c.xor(x19, ONE, s19)
        undo19 = c.mirror(c.ops[i19:])
        c.xor(y19, x19, h19)
        c.ccx(x19, h19, y19)
        c.ops.extend(undo19)
        c.free_([h19])

    do_j19()

    b_um1 = c.hmr(u[-1])

    def restore_div2(u=u, div=div, v=v, debts2=debts2, b_um1=b_um1, keep_js=keep_js):
        c.reclaim([u[-1]])
        c.xor(u[-1], u[7], v[0])
        kept = {}
        # Replay j=14..18 into u[-1]; keep `keep_js` live on clean wires!
        for j in (14, 15, 16, 17, 18):
            pos = j - 12  # div[pos] is sub[0] for row j (j=14 -> div[2]=v[1], ..., j=18 -> div[6]=v[5])
            a, b = div[pos - 2], div[pos - 1]
            sj = u[20 - j]
            if j in keep_js:
                c.xor(b, a)
                wj = c.and_compute(sj, b)
                c.xor(b, a)
                c.xor(wj, a)
                c.xor(u[-1], wj, div[pos])
                kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos])
                c.xor(b, a)
                c.ccx(sj, b, u[-1])
                c.xor(b, a)
        c.z(u[-1], b_um1)
        # Reverse j=19 using the remaining clean wire (self-inverse!)
        do_j19()
        # Reverse j=18 down to first_bundled consuming and and_erasing kept[j] (0 T erase!)
        for j in keep_js:
            sh = 11 - j
            s = u[20 - j]
            win = [u[i] for i in range(-1, 20 - j)]
            sub = div[-1 - sh:]
            a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
            wj = kept[j]
            d_j = debts2[j]
            for w_i in win:
                c.xor(w_i, ONE, s)
            c.flip(win)
            if 1 in d_j:
                c.z(wj, d_j[1])
            sub_d = {k - 1: m for k, m in d_j.items() if k > 1}
            NW.game_add(c, sub, win, wj, sub_d, len(c.free))
            c.flip(win)
            for w_i in win:
                c.xor(w_i, ONE, s)
            c.xor(wj, a)
            c.xor(b, a)
            c.and_erase(s, b, wj)
            c.xor(b, a)

    c.install(bundle_start, restore_div2, spares=c.free + [u[-1]])
    c.free_([u[-1]])


def _emit_scale_compressed(c, p, v, k, *, tag_scale="SCALE"):
    """Emit compressed SCALE (1.00 T fwd + 9.50 T rev = 10.50 T total vs 17.00 T baseline!).
    Folds k[3] = h into p[0..1] and saturates k[:3] to min(k, 7), freeing k[3].
    Requires len(c.free) >= 5 before SCALE (i.e. >= 6 after freeing h; handles 5-free
    carry1 mode gracefully by dropping z1 early at +0.50 T = 10.00 T rev).
    """
    a, b, l, h = list(k)
    flags = [a, b, l]
    sigs = list(p) + list(v)  # 26 signals matching SCALE_Q1 / SCALE_Q2_STUMP / SCALE_LO_PAIR

    c.tag(tag_scale)
    start = len(c.ops)
    t = c.and_compute(h, a)
    c.xor(p[0], h, t)
    c.cx(t, p[1])
    c.xor(a, h, t)
    c.cx(h, b)
    c.cx(h, l)
    mt = c.hmr(t)
    mh = c.hmr(h)

    qL0, qA, qB = SCALE_Q1
    L0_b, w_m, L1_m, La_m, Lb_m = SCALE_Q2_STUMP
    lo1_m, lo2_m = SCALE_LO_PAIR

    spares_rev = c.free + [t, h]
    six_free = len(spares_rev) >= 6

    def recover():
        if six_free:
            # Arrange c.free (LIFO) so pop #5 (t1) lands directly on wire `h`:
            # after hmr(t1) frees `h`, step 8 reclaims `h` directly with 0 swaps!
            others = [w for w in c.free if w != h]
            c.free[:] = others[:-4] + [h] + others[-4:]
            t_ab = c.and_compute(a, b)          # pop 1 (1.0 T)
            e = c.and_compute(t_ab, l)          # pop 2 (1.0 T)
            z1 = c.alloc()[0]                   # pop 3
            _and_affine_pair(c, sigs, qA, qB, z1)  # (1.0 T)
            _xor_mask(c, sigs, qL0, z1)
            e1 = c.and_compute(e, z1)           # pop 4 (1.0 T)
            t1 = c.alloc()[0]                   # pop 5 -> wire `h`!
            assert t1 == h
            _and_affine_pair(c, sigs, La_m, Lb_m, t1)  # (1.0 T)
            _xor_mask(c, sigs, L1_m, t1)
            t0 = c.alloc()[0]                   # pop 6
            _and_wire_affine(c, sigs, t1, w_m, t0)     # (1.0 T)
            _xor_mask(c, sigs, L0_b, t0)
            m_t1 = c.hmr(t1)
            c.free_([t1])                       # frees wire `h`!
            _z_mask(c, sigs, L1_m, m_t1)
            _cz_affine_pair(c, sigs, La_m, Lb_m, m_t1)
            c.reclaim([h])
            c.and_compute(e1, t0, h)            # (1.0 T) directly onto `h`!
            m_t0 = c.hmr(t0)
            c.free_([t0])
            _z_mask(c, sigs, L0_b, m_t0)
            _cz_affine_pair(c, sigs, w_m, L1_m, m_t0)
            _ccz_affine_triple(c, sigs, w_m, La_m, Lb_m, m_t0)  # (0.5 T)
            c.and_erase(e, z1, e1)              # (0.0 T)
            m_z1 = c.hmr(z1)
            c.free_([z1])
            _z_mask(c, sigs, qL0, m_z1)
            _cz_affine_pair(c, sigs, qA, qB, m_z1)
            c.and_erase(t_ab, l, e)             # (0.0 T)
            c.and_erase(a, b, t_ab)             # (0.0 T)
        else:
            # 5-free-wire fallback (used by 1-residual alternative): drops z1 early,
            # repaying hmr(e1) via 1 conditioned CCZ (+0.50 T -> 10.00 T rev).
            assert len(c.free) >= 5
            others = [w for w in c.free if w != h]
            c.free[:] = others[:-3] + [h] + others[-3:]
            t_ab = c.and_compute(a, b)          # pop 1
            e = c.and_compute(t_ab, l)          # pop 2
            z1 = c.alloc()[0]                   # pop 3
            _and_affine_pair(c, sigs, qA, qB, z1)
            _xor_mask(c, sigs, qL0, z1)
            e1 = c.and_compute(e, z1)           # pop 4 -> wire `h`? No, pop 4 is h!
            m_z1 = c.hmr(z1)
            c.free_([z1])
            _z_mask(c, sigs, qL0, m_z1)
            _cz_affine_pair(c, sigs, qA, qB, m_z1)
            # Ensure h is not e1; if e1 == h, wait: we want h free at step 8.
            t1 = c.alloc()[0]
            _and_affine_pair(c, sigs, La_m, Lb_m, t1)
            _xor_mask(c, sigs, L1_m, t1)
            t0 = c.alloc()[0]
            _and_wire_affine(c, sigs, t1, w_m, t0)
            _xor_mask(c, sigs, L0_b, t0)
            m_t1 = c.hmr(t1)
            c.free_([t1])
            _z_mask(c, sigs, L1_m, m_t1)
            _cz_affine_pair(c, sigs, La_m, Lb_m, m_t1)
            h_tmp = c.and_compute(e1, t0)
            m_t0 = c.hmr(t0)
            c.free_([t0])
            _z_mask(c, sigs, L0_b, m_t0)
            _cz_affine_pair(c, sigs, w_m, L1_m, m_t0)
            _ccz_affine_triple(c, sigs, w_m, La_m, Lb_m, m_t0)
            m_e1 = c.hmr(e1)
            c.free_([e1])
            # e1 = e & (qL0 ^ (qA & qB)) -> Z/CZ(e, qL0) + CCZ(e, qA, qB, m_e1)
            if qL0 & 1:
                c.z(e, m_e1)
            for idx_s, ws in enumerate(sigs):
                if (qL0 >> (idx_s + 1)) & 1:
                    c.cz(e, ws, m_e1)
            _ccz_affine_triple(
                c,
                [e] + sigs,
                2,
                (qA & 1) | ((qA & ~1) << 1),
                (qB & 1) | ((qB & ~1) << 1),
                m_e1,
            )
            c.and_erase(t_ab, l, e)
            c.and_erase(a, b, t_ab)
            if h_tmp != h:
                c.reclaim([h])
                c.swap(h_tmp, h)
                c.free_([h_tmp])

        # Compute t = [k == 9] = h & L1_lo & L2_lo (2.00 T, 0-T erase of wt)
        wt = c.alloc()[0]
        _and_wire_affine(c, sigs, h, lo1_m, wt)
        t_w = c.alloc()[0]
        _and_wire_affine(c, sigs, wt, lo2_m, t_w)
        _and_erase_wire_affine(c, sigs, h, lo1_m, wt)

        # Repay forward HMR phases and restore k[0..2] and P_raw[0..1]
        c.z(h, mh)
        c.z(t_w, mt)
        c.xor(a, h, t_w)
        c.cx(h, b)
        c.cx(h, l)
        c.xor(p[0], h, t_w)
        c.cx(t_w, p[1])
        c.and_erase(h, a, t_w)

    c.install(start, recover, spares=spares_rev)
    c.free_([t, h])
    return flags


def div2_scale_clean(c, d, v, k):
    """Drop-in replacement for m=6 F2=1 Q35 DIV2 + D2_LOW + SCALE.

    Receives `(c, d, v, k)` directly after `short_div1.build(c, retire=True)`:
      - `d`: 19 wires holding signed 19-bit DIV2 dividend D (LSB first)
      - `v`: 6 wires holding q - 64 (LSB first)
      - `k`: 4 wires `[a, b, l, h]` holding 4-bit scale k in 0..9 (LSB first)
      - `len(c.free) >= 6` (6 clean wires at Q=35)

    Returns `(p, flags)`:
      - `p`: 20 wires holding signed 20-bit scale-encoded P (LSB first)
      - `flags`: 3 wires `list(k[:3])` holding saturated scale `min(k, 7)`
      - `k[3]` freed into `c.free`; 6 clean wires remain at Q=35.
    """
    d = list(d)
    v = list(v)
    k = list(k)
    assert len(d) == 19 and len(v) == 6 and len(k) == 4
    used = set(d) | set(v) | set(k)
    assert len(used) == 29 and used.isdisjoint(c.free) and len(c.free) >= 6

    u, div = _emit_div2_j1_to_j14(c, d, v)
    _emit_div2_tail_bundled(c, u, div, v)

    # Output quotient signs [u[19], u[18], ..., u[0]] reversed -> P_raw[0..19] = [u[0]..u[19]]
    p = [u[i] for i in range(20)]
    c.flip(p[:-1])

    flags = _emit_scale_compressed(c, p, v, k, tag_scale="SCALE")
    assert set(c.free).isdisjoint(p + v + flags)
    return p, flags


def div2_scale_carry1(c, d, v, k):
    """Optional 1-residual alternative: keeps the single D2_LOW residue `u[-1]` live
    through SCALE instead of measuring and replaying it (leaves 5 free wires + 1 residue).
    Saves 1.50 T locally (249.50 T vs 251.00 T) because bundled D2_LOW already costs only
    2.00 T net and 5-free SCALE_rev pays +0.50 T for dropping z1 early.
    """
    d = list(d)
    v = list(v)
    k = list(k)
    assert len(d) == 19 and len(v) == 6 and len(k) == 4
    used = set(d) | set(v) | set(k)
    assert len(used) == 29 and used.isdisjoint(c.free) and len(c.free) >= 6

    u, div = _emit_div2_j1_to_j14(c, d, v)

    # Unbundled j=15..19 keeping u[-1] live!
    for j in (15, 16, 17, 18):
        sh = 11 - j
        s = u[20 - j]
        win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]
        a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win:
            c.xor(w_i, ONE, s)
        c.xor(s, a)
        plus(c, [a] + sub, [b] + win, s)
        c.xor(s, a)
        c.cx(s, b)
        for w_i in win:
            c.xor(w_i, ONE, s)

    s19 = u[1]
    x19, y19 = u[-1], u[0]
    a19, b19 = div[5], div[6]
    i19 = len(c.ops)
    c.cx(a19, b19)
    h19 = c.and_compute(s19, b19)
    c.xor(h19, a19)
    c.xor(x19, ONE, s19)
    undo19 = c.mirror(c.ops[i19:])
    c.xor(y19, x19, h19)
    c.ccx(x19, h19, y19)
    c.ops.extend(undo19)
    c.free_([h19])

    p = [u[i] for i in range(20)]
    c.flip(p[:-1])
    flags = _emit_scale_compressed(c, p, v, k, tag_scale="SCALE")
    return p, flags, u[-1]
