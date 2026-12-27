"""stage_bm.py — Clean-from-Source Apache-2.0 24-Wire MAIN Division (rows t=18..-7, exact imodel.main_div!)
+ END v7[6,5] Retirement + y[3..5] Build + MAIN_UNDO (3-wire 10.25 Tof/row via y[6] retirement) for ARCH D36-C18 (Q = 36).

Wire map (Q = 36, ZERO SWAPs!):
  Entering MAIN:
    - N20_QS = [22, 24, 25, 26, 0..14, 27] (N_reg20[0..19], with f9 folded on q22)
    - v7[0..6] on q15..q21, s3 on q33..q35
    - Clean wires: [23, 28, 29, 30, 31, 32] (6 clean wires)
  During MAIN:
    - FIELD = N20_QS + [23, 28, 29, 30] (24 wires: pos 0..23)
    - ANC2  = [31, 32] (2 clean carry scratch wires)
    - After t=-7: y[6..27] sit on FIELD[23..2] = [30, 29, 28, 23, 27, 14..0, 26, 25], rem[0..1] on [22, 24]!
  END prep (`emit_end_y35_fwd` / `emit_end_y35_undo`):
    - Compute y[3] onto q31, retire v7[6] (q21, 1 Tof!) -> q21 clean
    - Compute y[4] onto q32, retire v7[5] (q20, 3 Tof!) -> q20 clean
    - Compute y[5] onto q21 -> ALL 25 signs y[3..27] live simultaneously + q20 clean |0>!
  MAIN_UNDO:
    - Erase y[6] (q30) via HMR + y6_from_v7_y78 -> 3 clean scratch wires [30, 31, 32] -> 10.25 Tof/full row!
    - Rebuild y[6] (q30) before t=13 undo, then undo t=13..18!
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import kickmix as km
from km_core import (
    AddRecord,
    BitSpec,
    KMCompiler,
    _xor_spec_into,
    add_bits_fwd,
    add_bits_undo,
)
from stage_div12_c18 import P19_QS, _compute_mux_cin_fwd, _erase_mux_cin_hmr
from stage_nrc import Q_S3, Q_V7
from synth_bool import (
    BoolNet,
    _emit_mcx_clean_dirty,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
    load_bool_net,
)

N20_QS = [22] + list(P19_QS)                     # 20 wires: [22, 24, 25, 26, 0..14, 27]
FIELD = N20_QS + [23, 28, 29, 30]                # 24 wires: pos 0..23
ANC2 = [31, 32]                                  # 2 clean carry wires during MAIN forward
Y_SIGN_QS_6_27 = {j: FIELD[29 - j] for j in range(6, 28)}  # y[6]=FIELD[23]=30 .. y[27]=FIELD[2]=25
# V3 In-Place END_Y35 wire assignment (1-CCX v6 -> y3, in-place v5 -> y5, q32 ALWAYS clean |0>!):
Q_Y4 = 31         # computed FIRST onto q31 using q32 as clean tmp!
Q_Y3 = 21         # Q_V7[6] transformed IN-PLACE into y[3] via 1 single CCX(v5, ~y4, q21)!
Q_Y5 = 20         # Q_V7[5] transformed IN-PLACE into y[5] via v5_xor_y5 using q32 as clean tmp!
Q_END_CLEAN = 32  # q32 stays strictly |0> the entire time!

_NETS_CACHE: Optional[Dict[str, Tuple[BoolNet, List[str]]]] = None


def _get_main_nets() -> Dict[str, Tuple[BoolNet, List[str]]]:
    global _NETS_CACHE
    if _NETS_CACHE is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_bool_nets_v2.json")
        with open(p) as fp:
            raw = json.load(fp)
        _NETS_CACHE = {k: (load_bool_net(v), list(v["in_names"])) for k, v in raw.items()}
    return _NETS_CACHE


def _y6_apply_nd(comp: KMCompiler, nd, wires: Sequence[int], tgt: int, phase_only: bool = False) -> None:
    sa, sb = set(nd.lin_a), set(nd.lin_b)
    da, db = sorted(sa - sb), sorted(sb - sa)
    if da and db: pa, pb, ord_ab = da[-1], db[-1], True
    elif da: pa, pb, ord_ab = da[-1], sorted(sb)[-1], True
    else: pb, pa, ord_ab = db[-1], sorted(sa)[-1], False
    la = [j for j in nd.lin_a if j != pa]; lb = [j for j in nd.lin_b if j != pb]
    def _pr(c, ls, p):
        for j in ls: comp.cx(wires[j], wires[p])
        if c: comp.x(wires[p])
    def _un(c, ls, p):
        if c: comp.x(wires[p])
        for j in reversed(ls): comp.cx(wires[j], wires[p])
    if ord_ab:
        _pr(nd.const_a, la, pa); _pr(nd.const_b, lb, pb)
        if phase_only: comp.cz(wires[pa], wires[pb])
        else: comp.ccx(wires[pa], wires[pb], tgt)
        _un(nd.const_b, lb, pb); _un(nd.const_a, la, pa)
    else:
        _pr(nd.const_b, lb, pb); _pr(nd.const_a, la, pa)
        if phase_only: comp.cz(wires[pa], wires[pb])
        else: comp.ccx(wires[pa], wires[pb], tgt)
        _un(nd.const_a, la, pa); _un(nd.const_b, lb, pb)


def emit_y6_erase_fast(comp: KMCompiler, dst_q: int, t0: int, t1: int) -> None:
    """Exact 3.50-Toffoli component-split HMR erasure of y[6] (`y6_from_v7_y78`, 0 dirty!)."""
    net_y6, n_y6 = _get_main_nets()["y6_from_v7_y78"]
    in_q = _resolve_wires(n_y6, {})  # [v1, v2, v3, v4, v5, v6, y7]
    nds = net_y6.nodes
    m = comp.hmr(dst_q)
    with comp.cond(m):
        # 1 ^ v3 ^ y7 ^ (v6 & (v4 ^ y7))
        comp.neg(); comp.z(in_q[2]); comp.z(in_q[6])
        comp.cx(in_q[6], in_q[3]); comp.cz(in_q[5], in_q[3]); comp.cx(in_q[6], in_q[3])
        # v6 & B (B = nd4 ^ nd6, 3 CCXs!)
        wB = list(in_q) + [-1, -1, -1, -1, t0, t1, dst_q]
        _y6_apply_nd(comp, nds[4], wB, t0)
        _y6_apply_nd(comp, nds[5], wB, t1)
        _y6_apply_nd(comp, nds[6], wB, dst_q)
        comp.cx(t0, dst_q); comp.cz(in_q[5], dst_q); comp.cx(t0, dst_q)
        with comp.cond(comp.hmr(dst_q)): _y6_apply_nd(comp, nds[6], wB, -1, phase_only=True)
        with comp.cond(comp.hmr(t1)): _y6_apply_nd(comp, nds[5], wB, -1, phase_only=True)
        with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[4], wB, -1, phase_only=True)
        # (~v6) & A (A = nd1 ^ nd2 ^ nd3, 4 CCXs!)
        wA = list(in_q) + [t0, t1, dst_q]
        _y6_apply_nd(comp, nds[0], wA, t0)
        _y6_apply_nd(comp, nds[1], wA, t1)
        _y6_apply_nd(comp, nds[2], wA, dst_q)
        comp.x(in_q[5]); comp.cz(in_q[5], t1); comp.cz(in_q[5], dst_q)
        # nd3 = (1 ^ v1 ^ y7) & (1 ^ v2^v3^v4^v5^y7 ^ t0 ^ t1 ^ dst_q)
        comp.cx(in_q[6], in_q[0]); comp.x(in_q[0])
        for qx in (in_q[1], in_q[2], in_q[3], in_q[4], in_q[6], t0, t1): comp.cx(qx, dst_q)
        comp.x(dst_q)
        comp.ccz(in_q[5], in_q[0], dst_q)
        comp.x(dst_q)
        for qx in (t1, t0, in_q[6], in_q[4], in_q[3], in_q[2], in_q[1]): comp.cx(qx, dst_q)
        comp.x(in_q[0]); comp.cx(in_q[6], in_q[0]); comp.x(in_q[5])
        with comp.cond(comp.hmr(dst_q)): _y6_apply_nd(comp, nds[2], wA, -1, phase_only=True)
        with comp.cond(comp.hmr(t1)): _y6_apply_nd(comp, nds[1], wA, -1, phase_only=True)
        with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[0], wA, -1, phase_only=True)


def emit_y6_compute_fast(comp: KMCompiler, dst_q: int, t0: int, t1: int, dirty_dp: Sequence[int]) -> None:
    """Exact 20.0-Toffoli component-split compute of y[6] onto clean dst_q."""
    net_y6, n_y6 = _get_main_nets()["y6_from_v7_y78"]
    in_q = _resolve_wires(n_y6, {})  # [v1, v2, v3, v4, v5, v6, y7]
    nds = net_y6.nodes
    # 1 ^ v3 ^ y7 ^ (v6 & (v4 ^ y7))
    comp.x(dst_q); comp.cx(in_q[2], dst_q); comp.cx(in_q[6], dst_q)
    comp.cx(in_q[6], in_q[3]); comp.ccx(in_q[5], in_q[3], dst_q); comp.cx(in_q[6], in_q[3])
    # v6 & B (7 CCXs!)
    wB = list(in_q) + [-1, -1, -1, -1, t0, t1]
    _y6_apply_nd(comp, nds[4], wB, t0)
    comp.ccx(in_q[5], t0, dst_q)
    _y6_apply_nd(comp, nds[5], wB, t1)
    # nd6 = (1 ^ v3 ^ y7) & (v5 ^ y7 ^ t0 ^ t1) -> fold onto v3 (in_q[2]) & v5 (in_q[4])
    comp.cx(in_q[6], in_q[2]); comp.x(in_q[2])
    for qx in (in_q[6], t0, t1): comp.cx(qx, in_q[4])
    _emit_mcx_clean_dirty(comp, [in_q[5], in_q[2], in_q[4]], dst_q, [], dirty_dp)
    for qx in (t1, t0, in_q[6]): comp.cx(qx, in_q[4])
    comp.x(in_q[2]); comp.cx(in_q[6], in_q[2])
    with comp.cond(comp.hmr(t1)): _y6_apply_nd(comp, nds[5], wB, -1, phase_only=True)
    with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[4], wB, -1, phase_only=True)
    # (~v6) & nd2 (2 CCXs!)
    wA = list(in_q) + [t0, t1]
    _y6_apply_nd(comp, nds[2], wA, t0)
    comp.x(in_q[5]); comp.ccx(in_q[5], t0, dst_q); comp.x(in_q[5])
    with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[2], wA, -1, phase_only=True)
    # (~v6) & (nd1 ^ (L_a3 & L_b3_no_w9)) (7 CCXs!)
    _y6_apply_nd(comp, nds[0], wA, t0)
    _y6_apply_nd(comp, nds[1], wA, t1)
    comp.x(in_q[5]); comp.ccx(in_q[5], t1, dst_q)
    comp.cx(in_q[6], in_q[0]); comp.x(in_q[0])
    for qx in (in_q[2], in_q[3], in_q[4], in_q[6], t0, t1): comp.cx(qx, in_q[1])
    comp.x(in_q[1])
    _emit_mcx_clean_dirty(comp, [in_q[5], in_q[0], in_q[1]], dst_q, [], dirty_dp)
    comp.x(in_q[1])
    for qx in (t1, t0, in_q[6], in_q[4], in_q[3], in_q[2]): comp.cx(qx, in_q[1])
    comp.x(in_q[0]); comp.cx(in_q[6], in_q[0]); comp.x(in_q[5])
    with comp.cond(comp.hmr(t1)): _y6_apply_nd(comp, nds[1], wA, -1, phase_only=True)
    with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[0], wA, -1, phase_only=True)
    # (~v6) & L_a3 & w9 (3 CCXs!)
    _y6_apply_nd(comp, nds[2], wA, t0)
    comp.cx(in_q[6], in_q[0]); comp.x(in_q[0]); comp.x(in_q[5])
    comp.ccx(in_q[5], in_q[0], t1)
    comp.ccx(t0, t1, dst_q)
    with comp.cond(comp.hmr(t1)): comp.cz(in_q[5], in_q[0])
    comp.x(in_q[5]); comp.x(in_q[0]); comp.cx(in_q[6], in_q[0])
    with comp.cond(comp.hmr(t0)): _y6_apply_nd(comp, nds[2], wA, -1, phase_only=True)


def _resolve_wires(names: Sequence[str], extra_map: Dict[str, int]) -> List[int]:
    out = []
    for nm in names:
        if nm in extra_map:
            out.append(extra_map[nm])
        elif nm.startswith("v") and nm[1:].isdigit():
            out.append(Q_V7[int(nm[1:])])
        elif nm.startswith("y") and nm[1:].isdigit():
            j = int(nm[1:])
            if j in Y_SIGN_QS_6_27:
                out.append(Y_SIGN_QS_6_27[j])
            else:
                raise KeyError(f"Unmapped sign {nm}")
        else:
            raise KeyError(f"Unknown wire name {nm}")
    return out


def _main_digit_spec(pos: int, t: int) -> BitSpec:
    """Exact BitSpec for `imodel.main_div`'s `digit(pos, t)`."""
    i = pos - t
    if i == 0 or i == 8:
        return 1
    if 1 <= i <= 7:
        return ("w", Q_V7[i - 1])
    return 0


def _compute_t5_or_cin_fwd(comp: KMCompiler, yc: int, yref: int, d_m2: int, d_m1: int, cin_q: int) -> None:
    """Compute cin_q = d_m1 | (yc ^ yref ^ d_m2) = 1 ^ (~d_m1 & ~(yc ^ yref ^ d_m2)) in 1 CCX!"""
    comp.cx(yc, d_m2)
    comp.cx(yref, d_m2)
    comp.x(d_m2)
    comp.x(d_m1)
    comp.ccx(d_m1, d_m2, cin_q)
    comp.x(cin_q)
    comp.x(d_m1)
    comp.x(d_m2)
    comp.cx(yref, d_m2)
    comp.cx(yc, d_m2)


def _erase_t5_or_cin_hmr(comp: KMCompiler, yc: int, yref: int, d_m2: int, d_m1: int, cin_q: int) -> None:
    """Erase cin_q computed by `_compute_t5_or_cin_fwd` with 0 Toffolis via HMR + CZ!"""
    comp.x(cin_q)
    m = comp.hmr(cin_q)
    with comp.cond(m):
        comp.cx(yc, d_m2)
        comp.cx(yref, d_m2)
        comp.x(d_m2)
        comp.x(d_m1)
        comp.cz(d_m1, d_m2)
        comp.x(d_m1)
        comp.x(d_m2)
        comp.cx(yref, d_m2)
        comp.cx(yc, d_m2)


@dataclass
class MainRowRec:
    t: int
    sign_q: int
    win: List[int]
    add_rec: AddRecord
    cin_kind: str  # "none" | "mux" | "or"
    yref_q: int = -1
    d_eq: Optional[BitSpec] = None
    d_neq: Optional[BitSpec] = None


@dataclass
class MainRecord:
    r18_1: AddRecord
    r18_2: AddRecord
    r16: AddRecord
    r15: AddRecord
    r14: AddRecord
    rows_13_m7: List[MainRowRec]


def emit_main_fwd(comp: KMCompiler) -> MainRecord:
    """Exact 26-row `imodel.main_div(Q, N20, tail=7, top=18)` forward on 24-wire FIELD + 2-wire ANC2 (Q = 36)."""
    nets = _get_main_nets()
    dirty_base = list(FIELD[:14]) + list(Q_S3)

    # 1. Sign-extend N20[19] = q27 into FIELD[20..23] = [23, 28, 29, 30] (0 Tof!)
    for q in FIELD[20:24]:
        comp.cx(FIELD[19], q)

    # 2. Fused t=18 & t=17: FIELD[17..23] += (253 - 6*v7) mod 128 = 3 + (~v7<<1) + (~v7<<2) mod 128 (9 Tof!)
    add_18a: List[BitSpec] = [1] + [("inv", Q_V7[i]) for i in range(6)]
    add_18b: List[BitSpec] = [0, 1] + [("inv", Q_V7[i]) for i in range(5)]
    r18_1 = add_bits_fwd(comp, FIELD[17:24], add_18a, 0, ANC2, top_target=None)
    r18_2 = add_bits_fwd(comp, FIELD[17:24], add_18b, 0, ANC2, top_target=None)

    # 3. Row t=16 (differential framing on FIELD[14..22] — FIELD[23] is NEVER framed!)
    net_y3, n_y3 = nets["y3_pre16"]
    in_y3 = _resolve_wires(n_y3, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y3, in_y3, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.x(w); comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y3, in_y3, ANC2[0], [ANC2[1]], dirty_base)

    add_16: List[BitSpec] = [1] + [("w", Q_V7[i]) for i in range(7)]
    r16 = add_bits_fwd(comp, FIELD[16:24], add_16, 0, ANC2, top_target=None)

    # 4. Row t=15: flip framing of FIELD[14..22] by y[3]^y[4]
    net_y34, n_y34 = nets["y3_xor_y4_pre15"]
    in_y34 = _resolve_wires(n_y34, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y34, in_y34, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y34, in_y34, ANC2[0], [ANC2[1]], dirty_base)

    d_spec: List[BitSpec] = [1] + [("w", Q_V7[i]) for i in range(7)] + [1]
    r15 = add_bits_fwd(comp, FIELD[15:24], d_spec, 0, ANC2, top_target=None)

    # 5. Row t=14: flip framing of FIELD[14..22] by y[4]^y[5], write y[6] onto top_target=FIELD[23]
    net_y45, n_y45 = nets["y4_xor_y5_pre14"]
    in_y45 = _resolve_wires(n_y45, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y45, in_y45, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y45, in_y45, ANC2[0], [ANC2[1]], dirty_base)

    r14 = add_bits_fwd(comp, FIELD[14:23], d_spec, 0, ANC2, top_target=FIELD[23])

    # Unframe FIELD[14..22] by y[5] (now FIELD[23] holds y[6]!)
    net_y5, n_y5 = nets["y5_post14"]
    in_y5 = _resolve_wires(n_y5, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y5, in_y5, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w); comp.x(w)
    emit_bool_net_erase_low_anc(comp, net_y5, in_y5, ANC2[0], [ANC2[1]], dirty_base)

    # 6. Full rows t = 13..0 (14 rows x 8 Tof = 112 Tof) + Tail rows t = -1..-7 (37 Tof)
    rows: List[MainRowRec] = []
    for t in range(13, -1, -1):
        sign_q = FIELD[t + 10]
        win = FIELD[t : t + 10]
        for w in win:
            comp.x(w); comp.cx(sign_q, w)
        rec = add_bits_fwd(comp, win[:-1], d_spec, 0, ANC2, top_target=win[-1])
        for w in win:
            comp.cx(sign_q, w); comp.x(w)
        rows.append(MainRowRec(t, sign_q, list(win), rec, "none"))

    yref_q = FIELD[8]  # y[21], sign of row t = -2!
    for t in range(-1, -8, -1):
        sp = 10 + t
        p = 1 if t == -7 else 0
        sign_q = FIELD[sp]
        win = FIELD[p:sp]  # win[:-1] is target, win[-1] is top_target = FIELD[sp - 1]!
        addend = [_main_digit_spec(pos, t) for pos in range(p, sp - 1)]
        assert len(addend) == len(win) - 1

        cin_kind = "none"
        d_eq: Optional[BitSpec] = None
        d_neq: Optional[BitSpec] = None
        erase_cb = None

        if t == -1:
            cin_sp: BitSpec = ("w", sign_q)
        elif t == -2:
            cin_sp = ("inv", sign_q)
        elif t in (-3, -4):
            cin_kind = "mux"
            d_eq = _main_digit_spec(-2, t)
            d_neq = _main_digit_spec(-1, t)
            # Compute cin onto ANC2[1] (q32) and erase immediately after k=0 of add_bits_fwd!
            _compute_mux_cin_fwd(comp, sign_q, yref_q, d_eq, d_neq, ANC2[1])
            cin_sp = ("w", ANC2[1])
            erase_cb = lambda c, sq=sign_q, yr=yref_q, de=d_eq, dn=d_neq: _erase_mux_cin_hmr(c, sq, yr, de, dn, ANC2[1])
        elif t == -5:
            cin_kind = "or"
            d_eq = _main_digit_spec(-2, t)   # v2 = Q_V7[2]
            d_neq = _main_digit_spec(-1, t)  # v3 = Q_V7[3]
            _compute_t5_or_cin_fwd(comp, sign_q, yref_q, d_eq[1], d_neq[1], ANC2[1])  # type: ignore[index]
            cin_sp = ("w", ANC2[1])
            erase_cb = lambda c, sq=sign_q, yr=yref_q, dm2=d_eq[1], dm1=d_neq[1]: _erase_t5_or_cin_hmr(c, sq, yr, dm2, dm1, ANC2[1])  # type: ignore[index]
        elif t == -6:
            cin_sp = _main_digit_spec(-1, t)
        else:
            assert t == -7
            cin_sp = _main_digit_spec(0, t)

        for w in win:
            comp.x(w); comp.cx(sign_q, w)
        rec = add_bits_fwd(comp, win[:-1], addend, cin_sp, ANC2, top_target=win[-1], cin_erase_after_k0=erase_cb)
        for w in win:
            comp.cx(sign_q, w); comp.x(w)
        rows.append(MainRowRec(t, sign_q, list(win), rec, cin_kind, yref_q, d_eq, d_neq))

    return MainRecord(r18_1, r18_2, r16, r15, r14, rows)


def emit_end_y35_fwd(comp: KMCompiler) -> None:
    """V3 Ultra-Compact IN-PLACE END_Y35 bijection (~18 Tof fwd, 0 dirty borrow!):
      1. Compute y[4] onto q31 using q32 as clean tmp (dst_is_zero=True 2-wire ping-pong!).
      2. Transform q21 (v7[6]) IN-PLACE into y[3] via 1-CCX Theorem: `y3 == v6 ^ (v5 & ~y4)`!
      3. Transform q20 (v7[5]) IN-PLACE into y[5] via `v5_xor_y5(y3, y4, y6, v4, v3, v2)` using q32 clean!
    Leaves ALL 25 signs y[3..27] live simultaneously + q32 = Q_END_CLEAN strictly |0>!
    """
    nets = _get_main_nets()
    dirty_pool = list(FIELD[:20]) + list(Q_S3)

    # 1. y[4] onto q31 (using q32 clean tmp, dst_is_zero=True -> 2-wire ping-pong!)
    net_y4, n_y4 = nets["y4_end_first"]
    emit_bool_net_low_anc(comp, net_y4, _resolve_wires(n_y4, {}), Q_Y4, [Q_END_CLEAN], dirty_pool, dst_is_zero=True)

    # 2. Exact 1-CCX in-place transform: q21 (v6) -> y[3] = v6 ^ (v5 & ~y4)!
    comp.x(Q_Y4)
    comp.ccx(Q_V7[5], Q_Y4, Q_V7[6])
    comp.x(Q_Y4)

    # 3. Exact in-place transform: q20 (v5) -> y[5] = v5 ^ v5_xor_y5(y3, y4, y6, v4, v3, v2) using q32 clean!
    net_v5y5, n_v5y5 = nets["v5_xor_y5"]
    emit_bool_net_low_anc(comp, net_v5y5, _resolve_wires(n_v5y5, {"y3": Q_Y3, "y4": Q_Y4}), Q_Y5, [Q_END_CLEAN], dirty_pool)


def emit_end_y35_undo(comp: KMCompiler) -> None:
    """Exact inverse of V3 `emit_end_y35_fwd` (~15 Tof undo, 0 dirty borrow!)."""
    nets = _get_main_nets()
    dirty_pool = list(FIELD[:20]) + list(Q_S3)

    # 1. Restore q20: y[5] -> v7[5]
    net_v5y5, n_v5y5 = nets["v5_xor_y5"]
    emit_bool_net_low_anc(comp, net_v5y5, _resolve_wires(n_v5y5, {"y3": Q_Y3, "y4": Q_Y4}), Q_Y5, [Q_END_CLEAN], dirty_pool)

    # 2. Restore q21: y[3] -> v7[6] (1 CCX!)
    comp.x(Q_Y4)
    comp.ccx(Q_V7[5], Q_Y4, Q_V7[6])
    comp.x(Q_Y4)

    # 3. Erase y[4] (q31) via 0.5x HMR+CZ (using q32 clean!)
    net_y4, n_y4 = nets["y4_end_first"]
    emit_bool_net_erase_low_anc(comp, net_y4, _resolve_wires(n_y4, {}), Q_Y4, [Q_END_CLEAN], dirty_pool)


def emit_main_undo(comp: KMCompiler, m_rec: MainRecord) -> None:
    """Exact DP-optimal inverse of `emit_main_fwd`!
    Retires y[6] (FIELD[23]=q30) across tail + rows 0..12 so 3 scratch wires [30, 31, 32] give 10.25 Tof/full row!
    """
    nets = _get_main_nets()
    dirty_base = list(FIELD[:14]) + list(Q_S3)
    scr3 = [FIELD[23], ANC2[0], ANC2[1]]  # [30, 31, 32] once y[6] is retired!

    # 1. Retire y[6] (q30 = FIELD[23]) via fast 3.50-Tof component-split HMR -> frees q30 as 3rd scratch wire!
    emit_y6_erase_fast(comp, FIELD[23], ANC2[0], ANC2[1])

    # 2. Undo tail rows t=-7..-1 and full rows t=0..12 on 3 scratch wires [30, 31, 32]!
    for rm in reversed(m_rec.rows_13_m7):
        if rm.t == 13:
            # Rebuild y[6] (FIELD[23]=q30) BEFORE row t=13 undo (since row t=13 uses y[6] as sign_q!)
            emit_y6_compute_fast(comp, FIELD[23], ANC2[0], ANC2[1], dirty_base)
            # Undo row t=13 on 2 scratch wires ANC2!
            for w in rm.win:
                comp.x(w); comp.cx(rm.sign_q, w)
            add_bits_undo(comp, rm.add_rec, ANC2)
            for w in rm.win:
                comp.cx(rm.sign_q, w); comp.x(w)
        elif rm.cin_kind == "mux":
            # Dynamic bit-0 cin hooks on scr3 (or static on ANC2[1] leaving [30, 31] = 2 wires)!
            # With scr3 = [30, 31, 32] (3 wires), dyn_cin uses 3 wires cleanly!
            def _mk_mux_hooks(sq=rm.sign_q, yr=rm.yref_q, de=rm.d_eq, dn=rm.d_neq):
                return (
                    lambda c, tq: _compute_mux_cin_fwd(c, sq, yr, de, dn, tq),  # type: ignore[arg-type]
                    lambda c, tq: _erase_mux_cin_hmr(c, sq, yr, de, dn, tq),    # type: ignore[arg-type]
                )
            for w in rm.win:
                comp.x(w); comp.cx(rm.sign_q, w)
            add_bits_undo(comp, rm.add_rec, scr3, cin_hooks=_mk_mux_hooks())
            for w in rm.win:
                comp.cx(rm.sign_q, w); comp.x(w)
        elif rm.cin_kind == "or":
            def _mk_or_hooks(sq=rm.sign_q, yr=rm.yref_q, dm2=rm.d_eq[1], dm1=rm.d_neq[1]):  # type: ignore[index]
                return (
                    lambda c, tq: _compute_t5_or_cin_fwd(c, sq, yr, dm2, dm1, tq),
                    lambda c, tq: _erase_t5_or_cin_hmr(c, sq, yr, dm2, dm1, tq),
                )
            for w in rm.win:
                comp.x(w); comp.cx(rm.sign_q, w)
            add_bits_undo(comp, rm.add_rec, scr3, cin_hooks=_mk_or_hooks())
            for w in rm.win:
                comp.cx(rm.sign_q, w); comp.x(w)
        else:
            for w in rm.win:
                comp.x(w); comp.cx(rm.sign_q, w)
            add_bits_undo(comp, rm.add_rec, scr3)
            for w in rm.win:
                comp.cx(rm.sign_q, w); comp.x(w)

    # 3. Undo row t=14 (reframe FIELD[14..22] by y[5], undo r14, flip framing by y[4]^y[5])
    net_y5, n_y5 = nets["y5_post14"]
    in_y5 = _resolve_wires(n_y5, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y5, in_y5, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.x(w); comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y5, in_y5, ANC2[0], [ANC2[1]], dirty_base)

    add_bits_undo(comp, m_rec.r14, ANC2)

    net_y45, n_y45 = nets["y4_xor_y5_pre14"]
    in_y45 = _resolve_wires(n_y45, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y45, in_y45, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y45, in_y45, ANC2[0], [ANC2[1]], dirty_base)

    # 4. Undo row t=15
    add_bits_undo(comp, m_rec.r15, ANC2)

    net_y34, n_y34 = nets["y3_xor_y4_pre15"]
    in_y34 = _resolve_wires(n_y34, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y34, in_y34, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w)
    emit_bool_net_erase_low_anc(comp, net_y34, in_y34, ANC2[0], [ANC2[1]], dirty_base)

    # 5. Undo row t=16
    add_bits_undo(comp, m_rec.r16, ANC2)

    net_y3, n_y3 = nets["y3_pre16"]
    in_y3 = _resolve_wires(n_y3, {"f23": FIELD[23]})
    emit_bool_net_low_anc(comp, net_y3, in_y3, ANC2[0], [ANC2[1]], dirty_base, dst_is_zero=True)
    for w in FIELD[14:23]:
        comp.cx(ANC2[0], w); comp.x(w)
    emit_bool_net_erase_low_anc(comp, net_y3, in_y3, ANC2[0], [ANC2[1]], dirty_base)

    # 6. Undo fused t=17 & t=18 (still on ANC2)
    add_bits_undo(comp, m_rec.r18_2, ANC2)
    add_bits_undo(comp, m_rec.r18_1, ANC2)

    # 7. Undo sign-extension of N20[19] onto FIELD[20..23] (0 Tof!)
    for q in FIELD[20:24]:
        comp.cx(FIELD[19], q)


def _self_test() -> None:
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel
    from verify_ho_c18_h4_3m import eval_2zone_ho_h4

    print("=== stage_bm.py Gate-Level Verification (24w MAIN + y[3..5] + v7[6,5] ret + MAIN_UNDO, Q=36) ===", flush=True)
    rng = np.random.default_rng(2030)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18):
        D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y_exp, V_exp = imodel.main_div(Q, N20, tail=7, top=18)

    # Prepare initial 36-qubit state holding N20 on N20_QS, v7 on Q_V7, s3 on Q_S3, rest 0!
    v7 = Q - 128
    s3 = np.minimum(k, 7)
    init_state = np.zeros((36, n_shots), dtype=np.bool_)
    for i in range(20):
        init_state[N20_QS[i]] = ((N20 >> i) & 1).astype(np.bool_)
    for i in range(7):
        init_state[Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3):
        init_state[Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)

    # 1. Test MAIN_FWD + END_Y35_FWD
    cf = KMCompiler(36)
    emit_main_fwd(cf)
    emit_end_y35_fwd(cf)
    circ_f = cf.finish()

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.qs, init_state)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)
    assert np.array_equal(out_f[Q_Y3], y_exp[3]), "y[3] mismatch!"
    assert np.array_equal(out_f[Q_Y4], y_exp[4]), "y[4] mismatch!"
    assert np.array_equal(out_f[Q_Y5], y_exp[5]), "y[5] mismatch!"
    for j in range(6, 28):
        assert np.array_equal(out_f[Y_SIGN_QS_6_27[j]], y_exp[j]), f"y[{j}] mismatch!"
    assert np.array_equal(out_f[FIELD[0]] + 2 * out_f[FIELD[1]], V_exp & 3), "rem[0..1] mismatch!"
    assert int(np.sum(out_f[Q_END_CLEAN])) == 0, "Q_END_CLEAN (q20) dirty!"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (2,048 shots!): Q={circ_f.num_qubits}, MAIN+Y35 fwd_Tof={tof_f:.2f}, ALL y[3..27] & rem[0..1] EXACT, q20 clean!")

    # 2. Test FULL ROUNDTRIP across 3 seeds!
    crt = KMCompiler(36)
    m_rec = emit_main_fwd(crt)
    emit_end_y35_fwd(crt)
    emit_end_y35_undo(crt)
    emit_main_undo(crt, m_rec)
    circ_rt = crt.finish()

    tof_rts = []
    for sd in (7, 41, 103):
        sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim_rt.write_across_shots(crt.qs, init_state)
        sim_rt.do(circ_rt)
        out_rt = np.asarray(sim_rt.read_across_shots(crt.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out_rt != init_state))
        ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
        assert diff == 0, f"RT state mismatch ({diff} bits, seed={sd})!"
        assert ph_bad == 0, f"RT phase drift ({ph_bad}/{n_shots}, seed={sd})!"
        tof_rts.append(sim_rt.operation_statistics().num_toffoli_like / n_shots)
    tof_tot = float(np.mean(tof_rts))
    print(f"  PASS RT (3 x 2,048 shots!): Q={circ_rt.num_qubits}, MAIN+Y35 RT={tof_tot:.2f} (fwd={tof_f:.2f}, undo={tof_tot-tof_f:.2f}), 0 err, 0 dirty, 0 phase err!")


if __name__ == "__main__":
    _self_test()
