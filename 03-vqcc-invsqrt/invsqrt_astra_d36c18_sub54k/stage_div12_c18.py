"""stage_div12_c18.py — Clean-from-Source Apache-2.0 Continued-Root DIV1 (17 rows, F1=5, 4..9-wire DP pebbling!)
+ Fixed-Divisor DIV2 (18 rows, F2=1, 5..6-wire carry-bank 0-premium undo!) for ARCH D36-C18 (Q = 36).

Exact bit-for-bit match to `imodel.div1(Q, delta, rows=17)` and `imodel.div2(Q, D_div2, rows=18)`!

Wire map (entering from stage_nrc.py):
  Input : delta[0..14] on q0..q14, v7[0..6] on q15..q21, q22..q30 clean |0> (9 wires!), f8=q31, f9=q32, s3=q33..q35.
  During DIV1:
    - U_QS = [22, 23, 24, 25, 26] + q0..q14 (pos -5..14; q22..q26 join at rows 5, 6, 7!)
    - s[1] stays on q14, s[2..18] land on q13..q0, q26, q25, q24!
    - SCR_DIV1 = [27, 28, 29, 30] (4 permanent clean scratch wires throughout ALL 17 rows -> s_u = 4..9!)
    - After row 17: q22 (pos -5), q23 (pos -4) HMR-erased; X(q14) -> D_div2[0..17] on [24, 25, 26, 0..14].
  Fold f8 (caller/E2E between DIV1 and DIV2): CX(31, 24); HMR(31) -> frees q31!
  During DIV2:
    - Z1_Q = q27 (copy of z[1] = q14)
    - V2_QS = [23, 24, 25, 26, 0..14] (pos -1..17; q23 joins at row 12 holding z[11] ^ v7[0]!)
    - SCR_DIV2 = [22, 28, 29, 30, 31] (5 permanent clean scratch wires, + q23 on rows 1..11 = 6!)
    - After row 18: q23 HMR-erased; X(q24, q25, q26, q0..q14) -> P19[0..18] on P19_QS = [24, 25, 26, 0..14, 27]!
    - Clean wires exiting DIV2: CLEAN_POST_DIV2 = [22, 23, 28, 29, 30, 31] (6 clean wires!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import kickmix as km
from km_core import (
    AddRecord,
    BitSpec,
    KMCompiler,
    _maj_fwd_and_sum,
    _xor_spec_into,
    add_bits_fwd,
    add_bits_undo,
)
from stage_nrc import Q_F8, Q_F9, Q_S3, Q_V7

U1_QS = [22, 23, 24, 25, 26] + list(range(15))      # 20 wires: pos -5..14 (idx = pos + 5)
SCR_DIV1 = [27, 28, 29, 30]                          # 4 permanent scratch wires during DIV1!
D2_IN_QS = [24, 25, 26] + list(range(15))           # 18 wires: D_div2[0..17] (bit 0=q24, bit 17=q14)
Z1_Q = 27                                            # z[1] = P19[18] (sign bit)
V2_QS = [23] + D2_IN_QS                              # 19 wires: pos -1..17 (idx = pos + 1)
SCR_DIV2 = [22, 28, 29, 30, 31]                      # 5 permanent scratch wires during DIV2 (after f8 fold!)
P19_QS = D2_IN_QS + [Z1_Q]                           # 19 wires: P19[0..18] = [24, 25, 26, 0..14, 27]
CLEAN_POST_DIV2 = [22, 23, 28, 29, 30, 31]           # 6 clean wires after DIV2!


def _sign_q_div1(k: int) -> int:
    """Wire holding s[k] (k in 1..18) in DIV1: pos 15 - k = U1_QS[20 - k]."""
    return U1_QS[20 - k]


def _div1_digit_spec(pos: int, j: int) -> BitSpec:
    """Exact BitSpec for `imodel.div1`'s `digit(pos, j)`!"""
    if pos == 13 - j:
        return 1
    i_q = pos - 6 + j
    if 0 <= i_q <= 6:
        return ("w", Q_V7[i_q])
    i_b = 6 - j - pos
    if 1 <= i_b <= j:
        return ("inv", _sign_q_div1(i_b))
    return 0


def _div2_digit_spec(pos: int, j: int) -> BitSpec:
    """Exact BitSpec for `imodel.div2`'s `digit(pos, j)`!"""
    i = pos - (9 - j)
    if i == 0 or i == 8:
        return 1
    if 1 <= i <= 7:
        return ("w", Q_V7[i - 1])
    return 0


def _compute_mux_cin_fwd(comp: KMCompiler, sel_eq_a: int, sel_eq_b: int, d_eq: BitSpec, d_neq: BitSpec, cin_q: int) -> None:
    """Compute cin_q = d_eq if (sel_eq_a == sel_eq_b) else d_neq = d_neq ^ ((~(sel_eq_a ^ sel_eq_b)) & (d_eq ^ d_neq))!
    Handles BitSpec (0, 1, ('w', q), ('inv', q)) cleanly in <= 1 CCX!
    """
    # Simplify constant or equal cases:
    if d_eq == d_neq:
        _xor_spec_into(comp, d_eq, cin_q)
        return
    # General: prep A = ~(sel_eq_a ^ sel_eq_b) on sel_eq_a, B = d_eq ^ d_neq -> CCX(A, B, cin_q), then XOR d_neq!
    def _unp(sp: BitSpec):
        if isinstance(sp, tuple):
            return sp[1], (1 if sp[0] == "inv" else 0)
        return None, int(sp)

    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xor_const = c1 ^ c2
    # Wait: if q1 == q2 (complementary specs!): d_eq ^ d_neq == 1 -> cin_q = d_neq ^ ~(sel_eq_a ^ sel_eq_b) (0 CCX!)
    if q1 == q2:
        _xor_spec_into(comp, d_neq, cin_q)
        if xor_const:
            comp.x(cin_q)
            comp.cx(sel_eq_a, cin_q)
            comp.cx(sel_eq_b, cin_q)
        return
    # Compute B = xor_const ^ q1 ^ q2 into pivot wire (one of q1, q2 that is not None)
    comp.cx(sel_eq_b, sel_eq_a)
    comp.x(sel_eq_a)
    if q1 is not None and q2 is not None:
        comp.cx(q1, q2)
        if xor_const:
            comp.x(q2)
        comp.ccx(sel_eq_a, q2, cin_q)
        if xor_const:
            comp.x(q2)
        comp.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        assert qb is not None
        if xor_const:
            comp.x(qb)
        comp.ccx(sel_eq_a, qb, cin_q)
        if xor_const:
            comp.x(qb)
    comp.x(sel_eq_a)
    comp.cx(sel_eq_b, sel_eq_a)
    _xor_spec_into(comp, d_neq, cin_q)


def _erase_mux_cin_hmr(comp: KMCompiler, sel_eq_a: int, sel_eq_b: int, d_eq: BitSpec, d_neq: BitSpec, cin_q: int) -> None:
    """Erase cin_q computed by `_compute_mux_cin_fwd` with 0 Toffolis via HMR + CZ!"""
    if d_eq == d_neq:
        _xor_spec_into(comp, d_eq, cin_q)
        return
    def _unp(sp: BitSpec):
        if isinstance(sp, tuple):
            return sp[1], (1 if sp[0] == "inv" else 0)
        return None, int(sp)
    q1, c1 = _unp(d_eq)
    q2, c2 = _unp(d_neq)
    xor_const = c1 ^ c2
    if q1 == q2:
        _xor_spec_into(comp, d_neq, cin_q)
        if xor_const:
            comp.x(cin_q)
            comp.cx(sel_eq_a, cin_q)
            comp.cx(sel_eq_b, cin_q)
        return
    _xor_spec_into(comp, d_neq, cin_q)
    m = comp.hmr(cin_q)
    with comp.cond(m):
        comp.cx(sel_eq_b, sel_eq_a)
        comp.x(sel_eq_a)
        if q1 is not None and q2 is not None:
            comp.cx(q1, q2)
            if xor_const:
                comp.x(q2)
            comp.cz(sel_eq_a, q2)
            if xor_const:
                comp.x(q2)
            comp.cx(q1, q2)
        else:
            qb = q1 if q1 is not None else q2
            assert qb is not None
            if xor_const:
                comp.x(qb)
            comp.cz(sel_eq_a, qb)
            if xor_const:
                comp.x(qb)
        comp.x(sel_eq_a)
        comp.cx(sel_eq_b, sel_eq_a)


def _compute_div2_mux_cin_fwd(comp: KMCompiler, z_q: int, d_if1: BitSpec, d_if0: BitSpec, cin_q: int) -> None:
    """Compute cin_q = d_if1 if z_q == 1 else d_if0 = d_if0 ^ (z_q & (d_if1 ^ d_if0)) in <= 1 CCX!"""
    if d_if1 == d_if0:
        _xor_spec_into(comp, d_if0, cin_q)
        return
    def _unp(sp: BitSpec):
        if isinstance(sp, tuple):
            return sp[1], (1 if sp[0] == "inv" else 0)
        return None, int(sp)
    q1, c1 = _unp(d_if1)
    q2, c2 = _unp(d_if0)
    xor_const = c1 ^ c2
    if q1 == q2:
        _xor_spec_into(comp, d_if0, cin_q)
        if xor_const:
            comp.cx(z_q, cin_q)
        return
    if q1 is not None and q2 is not None:
        comp.cx(q1, q2)
        if xor_const:
            comp.x(q2)
        comp.ccx(z_q, q2, cin_q)
        if xor_const:
            comp.x(q2)
        comp.cx(q1, q2)
    else:
        qb = q1 if q1 is not None else q2
        assert qb is not None
        if xor_const:
            comp.x(qb)
        comp.ccx(z_q, qb, cin_q)
        if xor_const:
            comp.x(qb)
    _xor_spec_into(comp, d_if0, cin_q)


def _erase_div2_mux_cin_hmr(comp: KMCompiler, z_q: int, d_if1: BitSpec, d_if0: BitSpec, cin_q: int) -> None:
    """Erase cin_q computed by `_compute_div2_mux_cin_fwd` with 0 Toffolis via HMR + CZ!"""
    if d_if1 == d_if0:
        _xor_spec_into(comp, d_if0, cin_q)
        return
    def _unp(sp: BitSpec):
        if isinstance(sp, tuple):
            return sp[1], (1 if sp[0] == "inv" else 0)
        return None, int(sp)
    q1, c1 = _unp(d_if1)
    q2, c2 = _unp(d_if0)
    xor_const = c1 ^ c2
    if q1 == q2:
        _xor_spec_into(comp, d_if0, cin_q)
        if xor_const:
            comp.cx(z_q, cin_q)
        return
    _xor_spec_into(comp, d_if0, cin_q)
    m = comp.hmr(cin_q)
    with comp.cond(m):
        if q1 is not None and q2 is not None:
            comp.cx(q1, q2)
            if xor_const:
                comp.x(q2)
            comp.cz(z_q, q2)
            if xor_const:
                comp.x(q2)
            comp.cx(q1, q2)
        else:
            qb = q1 if q1 is not None else q2
            assert qb is not None
            if xor_const:
                comp.x(qb)
            comp.cz(z_q, qb)
            if xor_const:
                comp.x(qb)


def _rebuild_2bit_bottom_div1_c18(comp: KMCompiler, b0_q: int, b1_q: int, tmp_q: int) -> None:
    """Exact 2-bit mod-4 replay of rows j = 7..17 of `imodel.div1` onto clean |0> (b0_q=pos -5, b1_q=pos -4)."""
    # Initial ext at j=7: b0 = s[6] ^ s[5], b1 = s[6] ^ s[4] (0 Tof!)
    s6 = _sign_q_div1(6)
    comp.cx(s6, b0_q); comp.cx(_sign_q_div1(5), b0_q)
    comp.cx(s6, b1_q); comp.cx(_sign_q_div1(4), b1_q)

    for j in range(7, 18):
        sj = _sign_q_div1(j)
        a0 = _div1_digit_spec(-5, j)
        a1 = _div1_digit_spec(-4, j)
        if j <= 16:
            d_eq = _div1_digit_spec(-7, j)
            d_neq = _div1_digit_spec(-6, j)
            _compute_mux_cin_fwd(comp, sj, s6, d_eq, d_neq, tmp_q)
            cin_sp: BitSpec = ("w", tmp_q)
        else:
            cin_sp = _div1_digit_spec(-6, j)

        comp.x(b0_q); comp.cx(sj, b0_q)
        comp.x(b1_q); comp.cx(sj, b1_q)
        _maj_fwd_and_sum(comp, a0, b0_q, cin_sp, b1_q, update_b=True)
        _xor_spec_into(comp, a1, b1_q)
        comp.cx(sj, b1_q); comp.x(b1_q)
        comp.cx(sj, b0_q); comp.x(b0_q)

        if j <= 16:
            _erase_mux_cin_hmr(comp, sj, s6, d_eq, d_neq, tmp_q)


def _rebuild_1bit_bottom_div2_c18(comp: KMCompiler, bot_q: int, z_qs: Sequence[int]) -> None:
    """Exact 1-bit pure-XOR replay of rows j = 12..18 of `imodel.div2` onto clean |0> bot_q (pos -1)!
    Notice: at j=12..18, bit -1 of V2 updates as: bot ^= digit(-1, j) ^ cin_j (ONLY 1 bit -> 0 carry CCXs!!).
    And cin_j = digit(-2, j) if z[j]==1 else digit(-3, j).
    """
    # Initial ext at j=12: bot = z[11] ^ Q[0]
    comp.cx(z_qs[11], bot_q)
    comp.cx(Q_V7[0], bot_q)
    for j in range(12, 19):
        a0 = _div2_digit_spec(-1, j)
        d1 = _div2_digit_spec(-2, j)
        d0 = _div2_digit_spec(-3, j)
        _xor_spec_into(comp, a0, bot_q)
        _compute_div2_mux_cin_fwd(comp, z_qs[j], d1, d0, bot_q)


@dataclass
class Div1C18Row:
    j: int
    sign_q: int
    win: List[int]
    add_rec: AddRecord
    has_mux: bool
    d_eq: Optional[BitSpec] = None
    d_neq: Optional[BitSpec] = None
    undo_scr: List[int] = None  # type: ignore[assignment]


@dataclass
class Div1C18Record:
    rows: List[Div1C18Row]
    m_b0: km.b
    m_b1: km.b


@dataclass
class Div2C18Row:
    j: int
    sign_q: int
    win: List[int]
    add_rec: AddRecord
    has_mux: bool
    d1: Optional[BitSpec] = None
    d0: Optional[BitSpec] = None


@dataclass
class Div2C18Record:
    rows: List[Div2C18Row]
    m_bot: km.b
    z_qs: List[int]


def emit_div1_c18_fwd(comp: KMCompiler) -> Div1C18Record:
    """Exact 17-row continued-root `imodel.div1` forward (150.0 Toffolis!)."""
    low_map = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    anc2 = SCR_DIV1[:2]
    cin_q = SCR_DIV1[2]
    s6 = _sign_q_div1(6)

    rows: List[Div1C18Row] = []
    for j in range(1, 18):
        p = low_map.get(j, -5)
        # Load exact remainder extension bits onto newly joined clean fractional wires (0 Toffolis!)
        if j == 5:
            # pos -1 (U1_QS[4]=q26): 1 ^ s[4] ^ s[3]; pos -2 (U1_QS[3]=q25): 1
            comp.x(U1_QS[4]); comp.cx(_sign_q_div1(4), U1_QS[4]); comp.cx(_sign_q_div1(3), U1_QS[4])
            comp.x(U1_QS[3])
        elif j == 6:
            # pos -3 (U1_QS[2]=q24): 1 ^ s[5] ^ s[4]
            comp.x(U1_QS[2]); comp.cx(_sign_q_div1(5), U1_QS[2]); comp.cx(_sign_q_div1(4), U1_QS[2])
        elif j == 7:
            # pos -4 (U1_QS[1]=q23): s[6] ^ s[4]; pos -5 (U1_QS[0]=q22): s[6] ^ s[5]
            comp.cx(s6, U1_QS[1]); comp.cx(_sign_q_div1(4), U1_QS[1])
            comp.cx(s6, U1_QS[0]); comp.cx(_sign_q_div1(5), U1_QS[0])

        sign_q = _sign_q_div1(j)
        lo_idx = p + 5
        hi_idx = (14 - j) + 5  # top_target = U1_QS[hi_idx] = s[j+1]!
        win = U1_QS[lo_idx : hi_idx + 1]

        if j == 1:
            addend: List[BitSpec] = [1, ("w", sign_q), ("inv", sign_q)] + [("w", Q_V7[i]) for i in range(7)] + [1]
            cin_sp: BitSpec = 0
            has_mux = False; d_eq = d_neq = None
        elif j == 2:
            addend = [1, ("w", sign_q), ("inv", sign_q), ("inv", _sign_q_div1(1))] + [("w", Q_V7[i]) for i in range(7)] + [1]
            cin_sp = 0
            has_mux = False; d_eq = d_neq = None
        else:
            addend = [_div1_digit_spec(pos, j) for pos in range(p, 14 - j)]
            if j <= 5:
                cin_sp = _div1_digit_spec(p - 1, j)
                has_mux = False; d_eq = d_neq = None
            elif j == 6:
                cin_sp = ("w", s6)
                has_mux = False; d_eq = d_neq = None
            elif j <= 16:
                d_eq = _div1_digit_spec(-7, j)
                d_neq = _div1_digit_spec(-6, j)
                _compute_mux_cin_fwd(comp, sign_q, s6, d_eq, d_neq, cin_q)
                cin_sp = ("w", cin_q)
                has_mux = True
            else:
                cin_sp = _div1_digit_spec(-6, j)
                has_mux = False; d_eq = d_neq = None

        assert len(addend) == len(win) - 1, f"j={j}: addend={len(addend)} win={len(win)}"
        for w in win:
            comp.x(w); comp.cx(sign_q, w)
        rec = add_bits_fwd(comp, win[:-1], addend, cin_sp, anc2, top_target=win[-1])
        for w in win:
            comp.cx(sign_q, w); comp.x(w)

        if has_mux:
            _erase_mux_cin_hmr(comp, sign_q, s6, d_eq, d_neq, cin_q)  # type: ignore[arg-type]

        # Available scratch wires during undo of row j:
        # Clean unjoined fractional wires + SCR_DIV1 (4 wires!)
        unjoined = U1_QS[:5] if j <= 4 else (U1_QS[:3] if j == 5 else (U1_QS[:2] if j == 6 else []))
        undo_scr = list(unjoined) + list(SCR_DIV1)
        rows.append(Div1C18Row(j, sign_q, list(win), rec, has_mux, d_eq, d_neq, undo_scr))

    # HMR the 2 bottom leftover fractional wires U1_QS[0]=q22, U1_QS[1]=q23 (0 Tof!)
    m_b0 = comp.hmr(U1_QS[0])
    m_b1 = comp.hmr(U1_QS[1])
    # Convert s[1] on q14 to MSB = 1 - s[1] of D_div2 (so D_div2 = [q24=s18, ..., q14=1-s1])
    comp.x(U1_QS[19])
    return Div1C18Record(rows=rows, m_b0=m_b0, m_b1=m_b1)


def emit_div1_c18_undo(comp: KMCompiler, d1_rec: Div1C18Record) -> None:
    """Exact DP-optimal inverse of `emit_div1_c18_fwd` using 4..9 scratch wires!"""
    comp.x(U1_QS[19])
    _rebuild_2bit_bottom_div1_c18(comp, U1_QS[0], U1_QS[1], tmp_q=SCR_DIV1[0])
    with comp.cond(d1_rec.m_b0):
        comp.z(U1_QS[0])
    with comp.cond(d1_rec.m_b1):
        comp.z(U1_QS[1])

    s6 = _sign_q_div1(6)
    for rm in reversed(d1_rec.rows):
        if rm.has_mux:
            # Use dynamic bit-0 cin_q hooks so ALL 4 scratch wires SCR_DIV1 stay available for pos=1..n-1!
            def _mk_hooks(sq=rm.sign_q, de=rm.d_eq, dn=rm.d_neq):
                return (
                    lambda c, tq: _compute_mux_cin_fwd(c, sq, s6, de, dn, tq),  # type: ignore[arg-type]
                    lambda c, tq: _erase_mux_cin_hmr(c, sq, s6, de, dn, tq),    # type: ignore[arg-type]
                )
            # Check: if n_carries == 11 (j=7) or <=10: dynamic cin_q on 4 wires is strictly better than static on 3!
            # Wait: let's check static on 3 wires vs dyn_cin on 4 wires (in both cases 0 phase err!).
            # With 4 wires total, static cin_q on SCR_DIV1[3] leaves 3 wires [27,28,29] (1.0 Tof for cin_q ONCE!)
            # vs dyn_cin on 4 wires (1.0 + 0.5 Tof at pos=0, saves ~0.75-1.5 Tof on n>=6!).
            # Use dyn_cin for n_carries >= 6 (rows j=7..12), static for n_carries <= 5 (rows j=13..16)!
            if rm.add_rec.n_carries >= 6:
                for w in rm.win:
                    comp.x(w); comp.cx(rm.sign_q, w)
                add_bits_undo(comp, rm.add_rec, rm.undo_scr, cin_hooks=_mk_hooks())
                for w in rm.win:
                    comp.cx(rm.sign_q, w); comp.x(w)
            else:
                cin_q_hold = SCR_DIV1[2]  # MUST match the exact wire stored in rm.add_rec.cin!
                _compute_mux_cin_fwd(comp, rm.sign_q, s6, rm.d_eq, rm.d_neq, cin_q_hold)  # type: ignore[arg-type]
                scr_3 = [q for q in rm.undo_scr if q != cin_q_hold]
                for w in rm.win:
                    comp.x(w); comp.cx(rm.sign_q, w)
                add_bits_undo(comp, rm.add_rec, scr_3)
                for w in rm.win:
                    comp.cx(rm.sign_q, w); comp.x(w)
                _erase_mux_cin_hmr(comp, rm.sign_q, s6, rm.d_eq, rm.d_neq, cin_q_hold)  # type: ignore[arg-type]
        else:
            for w in rm.win:
                comp.x(w); comp.cx(rm.sign_q, w)
            add_bits_undo(comp, rm.add_rec, rm.undo_scr)
            for w in rm.win:
                comp.cx(rm.sign_q, w); comp.x(w)

        # Unload exact remainder extension bits after undoing rows 7, 6, 5 (0 Toffolis!)
        if rm.j == 7:
            comp.cx(_sign_q_div1(5), U1_QS[0]); comp.cx(s6, U1_QS[0])
            comp.cx(_sign_q_div1(4), U1_QS[1]); comp.cx(s6, U1_QS[1])
        elif rm.j == 6:
            comp.cx(_sign_q_div1(4), U1_QS[2]); comp.cx(_sign_q_div1(5), U1_QS[2]); comp.x(U1_QS[2])
        elif rm.j == 5:
            comp.x(U1_QS[3])
            comp.cx(_sign_q_div1(3), U1_QS[4]); comp.cx(_sign_q_div1(4), U1_QS[4]); comp.x(U1_QS[4])


def emit_div2_c18_fwd(comp: KMCompiler, scr_pool: Sequence[int] = SCR_DIV2) -> Div2C18Record:
    """Exact 18-row `imodel.div2` forward (122.0 Toffolis!).
    Input: D_div2[0..17] on D2_IN_QS = [24, 25, 26, 0..14], q23 and q27 clean |0>, scr_pool clean |0>.
    Output: P19[0..18] on P19_QS = [24, 25, 26, 0..14, 27], q23 and scr_pool clean |0>.
    """
    comp.cx(V2_QS[18], Z1_Q)  # copy z[1] = D_div2[17] (q14) onto Z1_Q (q27)!
    anc2 = list(scr_pool[:2])
    cin_q = scr_pool[2]

    # z_qs[j] holds z[j] for j = 1..19: z[1]=Z1_Q, z[j]=V2_QS[20 - j] for j=2..19!
    z_qs = [-1, Z1_Q] + [V2_QS[20 - j] for j in range(2, 20)]

    rows: List[Div2C18Row] = []
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        if j == 12:
            # Join V2_QS[0] = q23 loaded with z[11] ^ Q[0] (0 Toffolis!)
            comp.cx(z_qs[11], V2_QS[0])
            comp.cx(Q_V7[0], V2_QS[0])

        sign_q = z_qs[j]
        # Top target of row j is z_qs[j + 1] = V2_QS[19 - j] (pos 18 - j)!
        # Wait: check imodel.py line 169:
        #   j=1: wrap to 19 bits (pos -1..17), sign z[2] at pos 17 = V2_QS[18]!
        #   j>=2: wrap to (19 - j) + 1 = 20 - j bits (pos -1..18-j), sign z[j+1] at pos 18 - j = V2_QS[19 - j]!
        # Wait: check j=1! For j=1, p=8, T = d << 8 (pos 8..16 -> 9 bits), top_target = pos 17 (V2_QS[18] = q14 = z_qs[2]!)
        # For j=2, p=7, T = d << 7 (pos 7..15 -> 9 bits), top_target = pos 16 (V2_QS[17] = q13 = z_qs[3]!)
        # For ALL j=1..18: hi_pos = 18 - j -> hi_idx = (18 - j) + 1 = 19 - j -> V2_QS[19 - j] == z_qs[j + 1]!
        lo_idx = p + 1
        hi_idx = 19 - j
        win = V2_QS[lo_idx : hi_idx + 1]
        addend = [_div2_digit_spec(pos, j) for pos in range(p, 18 - j)]
        assert len(addend) == len(win) - 1, f"DIV2 j={j}: addend={len(addend)} win={len(win)}"

        if j <= 9:
            cin_sp: BitSpec = 0
            has_mux = False; d1 = d0 = None
        elif j == 10:
            cin_sp = ("w", sign_q)
            has_mux = False; d1 = d0 = None
        elif j == 11:
            cin_sp = _div2_digit_spec(-1, j)
            has_mux = False; d1 = d0 = None
        else:
            d1 = _div2_digit_spec(p - 1, j)
            d0 = _div2_digit_spec(p - 2, j)
            _compute_div2_mux_cin_fwd(comp, sign_q, d1, d0, cin_q)
            cin_sp = ("w", cin_q)
            has_mux = True

        for w in win:
            comp.x(w); comp.cx(sign_q, w)
        rec = add_bits_fwd(comp, win[:-1], addend, cin_sp, anc2, top_target=win[-1])
        for w in win:
            comp.cx(sign_q, w); comp.x(w)

        if has_mux:
            _erase_div2_mux_cin_hmr(comp, sign_q, d1, d0, cin_q)  # type: ignore[arg-type]

        rows.append(Div2C18Row(j, sign_q, list(win), rec, has_mux, d1, d0))

    # HMR bottom wire V2_QS[0] = q23 (0 Tof!)
    m_bot = comp.hmr(V2_QS[0])
    # Flip z[2..19] -> 1 - z[2..19] to form P19[0..18] on P19_QS = [24, 25, 26, 0..14, 27]!
    for q in P19_QS[:-1]:
        comp.x(q)
    return Div2C18Record(rows=rows, m_bot=m_bot, z_qs=z_qs)


def emit_div2_c18_undo(comp: KMCompiler, d2_rec: Div2C18Record, scr_pool: Sequence[int] = SCR_DIV2) -> None:
    """Exact inverse of `emit_div2_c18_fwd` using 5..6 scratch wires (0 undo pebbling premium!)."""
    for q in P19_QS[:-1]:
        comp.x(q)
    _rebuild_1bit_bottom_div2_c18(comp, V2_QS[0], d2_rec.z_qs)
    with comp.cond(d2_rec.m_bot):
        comp.z(V2_QS[0])

    cin_q = scr_pool[2]
    for rm in reversed(d2_rec.rows):
        if rm.has_mux:
            _compute_div2_mux_cin_fwd(comp, rm.sign_q, rm.d1, rm.d0, cin_q)  # type: ignore[arg-type]
            scr_u = [q for q in scr_pool if q != cin_q]
        else:
            # For j <= 11, V2_QS[0] = q23 is clean |0> -> add it to scr_u!
            scr_u = list(scr_pool) + ([V2_QS[0]] if rm.j <= 11 else [])

        for w in rm.win:
            comp.x(w); comp.cx(rm.sign_q, w)
        add_bits_undo(comp, rm.add_rec, scr_u)
        for w in rm.win:
            comp.cx(rm.sign_q, w); comp.x(w)

        if rm.has_mux:
            _erase_div2_mux_cin_hmr(comp, rm.sign_q, rm.d1, rm.d0, cin_q)  # type: ignore[arg-type]
        if rm.j == 12:
            comp.cx(Q_V7[0], V2_QS[0])
            comp.cx(d2_rec.z_qs[11], V2_QS[0])

    comp.cx(V2_QS[18], Z1_Q)


def _self_test() -> None:
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    from stage_nrc import emit_norm_fwd, emit_norm_undo, emit_root_centre_fwd, emit_root_centre_undo
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel

    print("=== stage_div12_c18.py Gate-Level Verification (ARCH D36-C18: Continued-Root DIV1 + DIV2, Q=36) ===", flush=True)
    rng = np.random.default_rng(2028)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    x_bits = ((xs[None, :] >> np.arange(22, dtype=np.int64)[:, None]) & 1).astype(np.bool_)

    k_exp, n_exp, Q_exp, d_exp, delta_exp = norm_root_m(xs, m=7)
    s1_exp, _ = imodel.div1(Q_exp, delta_exp, rows=17)
    D_div2_exp = (1 - s1_exp[1]) << 17
    for j in range(2, 18):
        D_div2_exp = D_div2_exp + (s1_exp[j] << (18 - j))
    D_div2_exp = D_div2_exp + s1_exp[18]
    D_div2_exp = imodel._wrap(D_div2_exp, 18)
    z2_exp, _ = imodel.div2(Q_exp, D_div2_exp, rows=18)
    _, P19_exp = imodel.quotient(z2_exp)

    # 1. FWD check (standalone without f8 fold: scr_pool = [22, 28, 29, 30])
    cf = KMCompiler(36)
    emit_norm_fwd(cf)
    emit_root_centre_fwd(cf)
    emit_div1_c18_fwd(cf)
    emit_div2_c18_fwd(cf, scr_pool=[22, 28, 29, 30])
    circ_f = cf.finish()

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.x_reg, x_bits)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)
    P19_got = sum(out_f[P19_QS[i]] << i for i in range(19))
    P19_got = np.where(P19_got >= (1 << 18), P19_got - (1 << 19), P19_got)
    dirty_f = int(np.sum([out_f[q] for q in [22, 23, 28, 29, 30]]))
    assert np.array_equal(P19_got, P19_exp), f"P19 mismatch! first bad: {np.where(P19_got != P19_exp)[0][:5]}"
    assert dirty_f == 0, f"FWD dirty={dirty_f}"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (2,048 shots!): Q={circ_f.num_qubits}, total_fwd_Tof={tof_f:.2f} (121 NRC + 150 DIV1 + 122 DIV2 = 393.00), 0 err, 0 dirty!")

    # 2. RT check across 3 seeds!
    crt = KMCompiler(36)
    emit_norm_fwd(crt)
    rc_rec = emit_root_centre_fwd(crt)
    d1_rec = emit_div1_c18_fwd(crt)
    d2_rec = emit_div2_c18_fwd(crt, scr_pool=[22, 28, 29, 30])
    emit_div2_c18_undo(crt, d2_rec, scr_pool=[22, 28, 29, 30])
    emit_div1_c18_undo(crt, d1_rec)
    emit_root_centre_undo(crt, rc_rec)
    emit_norm_undo(crt)
    circ_rt = crt.finish()

    tof_rts = []
    for sd in (7, 41, 103):
        sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim_rt.write_across_shots(crt.x_reg, x_bits)
        sim_rt.do(circ_rt)
        out_rt = np.asarray(sim_rt.read_across_shots(crt.qs), dtype=np.int64)
        x_got = sum(out_rt[i] << i for i in range(22))
        dirty_rt = int(np.sum([out_rt[q] for q in range(22, 36)]))
        ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
        assert np.array_equal(x_got, xs), f"RT x mismatch (seed={sd})!"
        assert dirty_rt == 0, f"RT dirty={dirty_rt} (seed={sd})!"
        assert ph_bad == 0, f"RT phase drift={ph_bad}/{n_shots} (seed={sd})!"
        tof_rts.append(sim_rt.operation_statistics().num_toffoli_like / n_shots)
    tof_u = float(np.mean(tof_rts)) - tof_f
    div12_rt = (tof_f - 121.0) + (tof_u - 122.5)
    print(f"  PASS RT (3 x 2,048 shots!): Q={circ_rt.num_qubits}, total_undo={tof_u:.2f}, DIV1+DIV2 RT={div12_rt:.2f} (vs 19ac 575.5!), 0 x err, 0 dirty, 0 phase err!")


if __name__ == "__main__":
    _self_test()
