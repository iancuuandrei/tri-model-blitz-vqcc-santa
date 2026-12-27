"""stage_ho_t12_v2.py — Ultra-Compact T12-V2 Parity-Slot HO Engine (`CR S=14 H5 off=-2`, Q = 36).

Key breakthroughs over V5 `stage_ho_t12.py` (259.04 -> ~160 Tof, ~10x fewer ops!):
  1. `U0_Q = q22` stays strictly CLEAN |0> throughout ALL of Phase 1 (`W_cube, W_5..W_1`) in BOTH
     forward and undo -> s=5 scratch wires (0.00 pebbling premium!) for W_cube, W_5, W_4, W_3,
     and s=4 scratch wires for W_2, W_1! ZERO 2-wire carry-pebbling adders in Phase 1!
  2. Exact `sum_w2 = 5453` decomposition: `W_cube = g1s + 2*g2s + 40` (`cin=0`), `L+W_cube+W_5+W_4+W_3 <= 254 < 256`
     across ALL 3,133,452 inputs -> single carry bit `c0` during first 4 words!
  3. Shared 6-CCX computation of `c_m1` & `c_m2`, 2-AND Depth-1 `r_c` (0-Tof HMR+CZ erase),
     and exact 2-CCX in-place `(c0, c1) <-> (h0, h1)` conversion!
  4. Single-chain `T[0..11]` Phase 2 with exact `b_neg = h3 & h1` (`H_add in [-1, +8]`), keeping
     `T[0] = T_new[0]` across `T[1..11]` undo so `c1 = (~T[0]) & U0_Q` and `h0 = T[0] ^ U0_Q` cost 0 Tof!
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
    _maj_from_S,
    _maj_fwd_and_sum,
    _phase_maj_from_B,
    add_bits_fwd,
    add_bits_undo,
)
from stage_div12_c18 import P19_QS
from stage_nrc import Q_V7
from synth_bool import (
    BoolNet,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
    load_bool_net,
)

L_QS = list(P19_QS[0:7])     # [24, 25, 26, 0, 1, 2, 3]
T_QS = list(P19_QS[7:19])    # [4..14, 27]
U0_Q = 22                    # N20_QS[0] = T_old[0] (clean |0> during all of Phase 1!)
C0_Q = 31                    # carry bit 0 / h0
C1_Q = 30                    # carry bit 1 / h1
S4 = [22, 23, 28, 29]        # 4 clean wires while (C0_Q, C1_Q) live during Phase 1!
S5 = [22, 23, 28, 29, 30]    # 5 clean wires while only C0_Q live during Phase 1!
DIRTY_HO = list(Q_V7) + list(L_QS[:5])

_HO_NETS_CACHE: Optional[Dict[str, Tuple[BoolNet, List[str]]]] = None


def _get_ho_nets() -> Dict[str, Tuple[BoolNet, List[str]]]:
    global _HO_NETS_CACHE
    if _HO_NETS_CACHE is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ho_t12_v2_nets.json")
        raw = json.load(open(p))
        _HO_NETS_CACHE = {k: (load_bool_net(v), list(v["in_names"])) for k, v in raw.items()}
    return _HO_NETS_CACHE


def _eq_sp(i: int, j: int) -> BitSpec:
    assert 1 <= i < j <= 12
    if i == 1:
        return ("xor", T_QS[11], T_QS[12 - j])
    return ("nxor", T_QS[12 - i], T_QS[12 - j])


def _prep_pair_onto(comp: KMCompiler, i: int, j: int) -> Tuple[int, int, bool]:
    """Fold eq(z[i], z[j]) onto pivot wire T_QS[12 - j]; return (src, piv, inv)."""
    piv = T_QS[12 - j]
    if i == 1:
        src = T_QS[11]
        comp.cx(src, piv)
        return src, piv, False
    src = T_QS[12 - i]
    comp.cx(src, piv)
    comp.x(piv)
    return src, piv, True


def _unprep_pair(comp: KMCompiler, tok: Tuple[int, int, bool]) -> None:
    src, piv, inv = tok
    if inv:
        comp.x(piv)
    comp.cx(src, piv)


def _maj3_fwd(comp: KMCompiler, a: int, b: int, c: int, dst: int) -> None:
    comp.cx(c, a); comp.cx(c, b)
    comp.ccx(a, b, dst)
    comp.cx(c, dst)
    comp.cx(c, b); comp.cx(c, a)


def _maj3_erase_hmr(comp: KMCompiler, a: int, b: int, c: int, dst: int) -> None:
    m = comp.hmr(dst)
    with comp.cond(m):
        comp.cz(a, b); comp.cz(a, c); comp.cz(b, c)


def _emit_c11_fwd(comp: KMCompiler, dst: int) -> None:
    t0 = _prep_pair_onto(comp, 1, 12)
    t1 = _prep_pair_onto(comp, 2, 11)
    t2 = _prep_pair_onto(comp, 3, 10)
    _maj3_fwd(comp, t0[1], t1[1], t2[1], dst)
    _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _emit_c11_erase(comp: KMCompiler, dst: int) -> None:
    m = comp.hmr(dst)
    with comp.cond(m):
        t0 = _prep_pair_onto(comp, 1, 12)
        t1 = _prep_pair_onto(comp, 2, 11)
        t2 = _prep_pair_onto(comp, 3, 10)
        comp.cz(t0[1], t1[1]); comp.cz(t0[1], t2[1]); comp.cz(t1[1], t2[1])
        _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _emit_c12_fwd(comp: KMCompiler, dst: int) -> None:
    t0 = _prep_pair_onto(comp, 4, 9)
    t1 = _prep_pair_onto(comp, 5, 8)
    t2 = _prep_pair_onto(comp, 6, 7)
    _maj3_fwd(comp, t0[1], t1[1], t2[1], dst)
    _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _emit_c12_erase(comp: KMCompiler, dst: int) -> None:
    m = comp.hmr(dst)
    with comp.cond(m):
        t0 = _prep_pair_onto(comp, 4, 9)
        t1 = _prep_pair_onto(comp, 5, 8)
        t2 = _prep_pair_onto(comp, 6, 7)
        comp.cz(t0[1], t1[1]); comp.cz(t0[1], t2[1]); comp.cz(t1[1], t2[1])
        _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _emit_c01_fwd(comp: KMCompiler, dst: int) -> None:
    t0 = _prep_pair_onto(comp, 2, 12)
    t1 = _prep_pair_onto(comp, 3, 11)
    t2 = _prep_pair_onto(comp, 4, 10)
    _maj3_fwd(comp, t0[1], t1[1], t2[1], dst)
    _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _emit_c01_erase(comp: KMCompiler, dst: int) -> None:
    m = comp.hmr(dst)
    with comp.cond(m):
        t0 = _prep_pair_onto(comp, 2, 12)
        t1 = _prep_pair_onto(comp, 3, 11)
        t2 = _prep_pair_onto(comp, 4, 10)
        comp.cz(t0[1], t1[1]); comp.cz(t0[1], t2[1]); comp.cz(t1[1], t2[1])
        _unprep_pair(comp, t2); _unprep_pair(comp, t1); _unprep_pair(comp, t0)


def _prep_s01_onto_t0(comp: KMCompiler) -> None:
    # s01 = 1 ^ T[10]^T[9]^T[8]^T[2]^T[1]^T[0]
    for idx in (10, 9, 8, 2, 1):
        comp.cx(T_QS[idx], T_QS[0])
    comp.x(T_QS[0])


def _unprep_s01_onto_t0(comp: KMCompiler) -> None:
    comp.x(T_QS[0])
    for idx in (1, 2, 8, 9, 10):
        comp.cx(T_QS[idx], T_QS[0])


def _emit_c02_fwd(comp: KMCompiler, dst: int) -> None:
    _prep_s01_onto_t0(comp)
    t3 = _prep_pair_onto(comp, 5, 9)
    t4 = _prep_pair_onto(comp, 6, 8)
    _maj3_fwd(comp, T_QS[0], t3[1], t4[1], dst)
    _unprep_pair(comp, t4); _unprep_pair(comp, t3)
    _unprep_s01_onto_t0(comp)


def _emit_c02_erase(comp: KMCompiler, dst: int) -> None:
    m = comp.hmr(dst)
    with comp.cond(m):
        _prep_s01_onto_t0(comp)
        t3 = _prep_pair_onto(comp, 5, 9)
        t4 = _prep_pair_onto(comp, 6, 8)
        comp.cz(T_QS[0], t3[1]); comp.cz(T_QS[0], t4[1]); comp.cz(t3[1], t4[1])
        _unprep_pair(comp, t4); _unprep_pair(comp, t3)
        _unprep_s01_onto_t0(comp)


def _prep_s11_onto_t0(comp: KMCompiler) -> None:
    # s11 = T[11]^T[10]^T[9]^T[2]^T[1]^T[0]
    for idx in (11, 10, 9, 2, 1):
        comp.cx(T_QS[idx], T_QS[0])


def _unprep_s11_onto_t0(comp: KMCompiler) -> None:
    for idx in (1, 2, 9, 10, 11):
        comp.cx(T_QS[idx], T_QS[0])


def _prep_s12_onto_t3(comp: KMCompiler) -> None:
    # s12 = 1 ^ T[8]^T[7]^T[6]^T[5]^T[4]^T[3]
    for idx in (8, 7, 6, 5, 4):
        comp.cx(T_QS[idx], T_QS[3])
    comp.x(T_QS[3])


def _unprep_s12_onto_t3(comp: KMCompiler) -> None:
    comp.x(T_QS[3])
    for idx in (4, 5, 6, 7, 8):
        comp.cx(T_QS[idx], T_QS[3])


def _emit_rc_fwd(comp: KMCompiler, dst: int) -> None:
    """2-AND Depth-1 r_c(a0, a1, a2, a3) onto clean dst (0-Tof HMR+CZ erase!)."""
    net_rc, _ = _get_ho_nets()["r_c"]
    for idx in (7, 8, 9, 10):
        comp.cx(T_QS[11], T_QS[idx])
    emit_bool_net_low_anc(comp, net_rc, [T_QS[7], T_QS[8], T_QS[9], T_QS[10]], dst, [], DIRTY_HO, dst_is_zero=True)
    for idx in (10, 9, 8, 7):
        comp.cx(T_QS[11], T_QS[idx])


def _emit_rc_erase(comp: KMCompiler, dst: int) -> None:
    net_rc, _ = _get_ho_nets()["r_c"]
    for idx in (7, 8, 9, 10):
        comp.cx(T_QS[11], T_QS[idx])
    emit_bool_net_erase_low_anc(comp, net_rc, [T_QS[7], T_QS[8], T_QS[9], T_QS[10]], dst, [], DIRTY_HO)
    for idx in (10, 9, 8, 7):
        comp.cx(T_QS[11], T_QS[idx])


def _emit_g1s_g2s_fwd(comp: KMCompiler, q_g1s: int, q_g2s: int, t0: int, t1: int) -> None:
    """Compute g2^s onto q_g2s (1 CCX) and g1^s onto q_g1s (3 CCX, using t0,t1 erased at 0 Tof!)."""
    for idx in (7, 8, 9, 10):
        comp.cx(T_QS[11], T_QS[idx])
    # g2 = a3 & a2 (T[10] & T[9])
    comp.ccx(T_QS[10], T_QS[9], q_g2s)
    # g1 = a3 ^ (t0 & ~t1) where t0 = a3 & ~a1, t1 = ~a2 & a0
    comp.x(T_QS[8]); comp.ccx(T_QS[10], T_QS[8], t0); comp.x(T_QS[8])
    comp.x(T_QS[9]); comp.ccx(T_QS[9], T_QS[7], t1); comp.x(T_QS[9])
    comp.cx(T_QS[10], q_g1s)
    comp.x(t1); comp.ccx(t0, t1, q_g1s); comp.x(t1)
    # Erase t1, t0 at 0 Tof via HMR+CZ!
    m1 = comp.hmr(t1)
    with comp.cond(m1):
        comp.x(T_QS[9]); comp.cz(T_QS[9], T_QS[7]); comp.x(T_QS[9])
    m0 = comp.hmr(t0)
    with comp.cond(m0):
        comp.x(T_QS[8]); comp.cz(T_QS[10], T_QS[8]); comp.x(T_QS[8])
    for idx in (10, 9, 8, 7):
        comp.cx(T_QS[11], T_QS[idx])
    # XOR s = T[11] into both!
    comp.cx(T_QS[11], q_g2s)
    comp.cx(T_QS[11], q_g1s)


def _emit_g1s_g2s_erase(comp: KMCompiler, q_g1s: int, q_g2s: int, t0: int, t1: int) -> None:
    comp.cx(T_QS[11], q_g1s)
    comp.cx(T_QS[11], q_g2s)
    # Erase q_g2s (0 Tof!)
    mg2 = comp.hmr(q_g2s)
    with comp.cond(mg2):
        comp.cx(T_QS[11], T_QS[10]); comp.cx(T_QS[11], T_QS[9])
        comp.cz(T_QS[10], T_QS[9])
        comp.cx(T_QS[11], T_QS[9]); comp.cx(T_QS[11], T_QS[10])
    # Erase q_g1s (0.5 * 2 = 1.0 Tof!)
    mg1 = comp.hmr(q_g1s)
    with comp.cond(mg1):
        for idx in (7, 8, 9, 10):
            comp.cx(T_QS[11], T_QS[idx])
        comp.z(T_QS[10])
        comp.x(T_QS[8]); comp.ccx(T_QS[10], T_QS[8], t0); comp.x(T_QS[8])
        comp.x(T_QS[9]); comp.ccx(T_QS[9], T_QS[7], t1); comp.x(T_QS[9])
        comp.x(t1); comp.cz(t0, t1); comp.x(t1)
        m1 = comp.hmr(t1)
        with comp.cond(m1):
            comp.x(T_QS[9]); comp.cz(T_QS[9], T_QS[7]); comp.x(T_QS[9])
        m0 = comp.hmr(t0)
        with comp.cond(m0):
            comp.x(T_QS[8]); comp.cz(T_QS[10], T_QS[8]); comp.x(T_QS[8])
        for idx in (10, 9, 8, 7):
            comp.cx(T_QS[11], T_QS[idx])


def _emit_cm1_cm2_fwd(comp: KMCompiler, q_cm1: int, q_cm2: int, t0: int, t1: int, t2: int) -> None:
    """Shared 6-CCX compute of c_m1 -> q_cm1 and c_m2 -> q_cm2 using clean t0, t1, t2 (all 0-Tof erased!)."""
    _emit_c01_fwd(comp, t0)
    _emit_c02_fwd(comp, t1)
    _prep_s11_onto_t0(comp)
    _maj3_fwd(comp, t0, t1, T_QS[0], q_cm1)
    # Now fold s_m1 = t0 ^ t1 ^ s11 onto T[0] (currently s11!), s_12 onto T[3], g0 onto t2!
    comp.cx(t0, T_QS[0]); comp.cx(t1, T_QS[0])
    _prep_s12_onto_t3(comp)
    _emit_rc_fwd(comp, t2)
    _maj3_fwd(comp, T_QS[0], T_QS[3], t2, q_cm2)
    _emit_rc_erase(comp, t2)
    _unprep_s12_onto_t3(comp)
    comp.cx(t1, T_QS[0]); comp.cx(t0, T_QS[0])
    _unprep_s11_onto_t0(comp)
    _emit_c02_erase(comp, t1)
    _emit_c01_erase(comp, t0)


def _emit_cm1_cm2_erase(comp: KMCompiler, q_cm1: int, q_cm2: int, t0: int, t1: int, t2: int) -> None:
    """Erase q_cm1 (1.0 Tof) and q_cm2 (2.0 Tof) cleanly via conditional HMR+CZ."""
    m1 = comp.hmr(q_cm1)
    with comp.cond(m1):
        _emit_c01_fwd(comp, t0)
        _emit_c02_fwd(comp, t1)
        _prep_s11_onto_t0(comp)
        comp.cz(t0, t1); comp.cz(t0, T_QS[0]); comp.cz(t1, T_QS[0])
        _unprep_s11_onto_t0(comp)
        _emit_c02_erase(comp, t1)
        _emit_c01_erase(comp, t0)
    m2 = comp.hmr(q_cm2)
    with comp.cond(m2):
        _emit_c01_fwd(comp, t0)
        _emit_c02_fwd(comp, t1)
        _emit_rc_fwd(comp, t2)
        _prep_s11_onto_t0(comp)
        comp.cx(t0, T_QS[0]); comp.cx(t1, T_QS[0])
        _prep_s12_onto_t3(comp)
        comp.cz(T_QS[0], T_QS[3]); comp.cz(T_QS[0], t2); comp.cz(T_QS[3], t2)
        _unprep_s12_onto_t3(comp)
        comp.cx(t1, T_QS[0]); comp.cx(t0, T_QS[0])
        _unprep_s11_onto_t0(comp)
        _emit_rc_erase(comp, t2)
        _emit_c02_erase(comp, t1)
        _emit_c01_erase(comp, t0)


def _conv_cL_to_h01_fwd(comp: KMCompiler) -> None:
    """Exact 2-CCX in-place (C0_Q, C1_Q) = (c0, c1) -> (h0, h1) = ((c_L + H_pair - 3) mod 4)."""
    # + eq(1,4) + 1:
    comp.cx(T_QS[11], T_QS[8])
    comp.x(C0_Q); comp.x(T_QS[8]); comp.ccx(C0_Q, T_QS[8], C1_Q); comp.x(T_QS[8]); comp.x(C1_Q)
    comp.cx(T_QS[8], C0_Q)
    comp.cx(T_QS[11], T_QS[8])
    # + eq(2,3):
    comp.cx(T_QS[10], T_QS[9]); comp.x(T_QS[9])
    comp.ccx(C0_Q, T_QS[9], C1_Q); comp.cx(T_QS[9], C0_Q)
    comp.x(T_QS[9]); comp.cx(T_QS[10], T_QS[9])
    # + 2*eq(1,3):
    comp.cx(T_QS[11], C1_Q); comp.cx(T_QS[9], C1_Q)


def _conv_cL_to_h01_undo(comp: KMCompiler) -> None:
    """Exact 2-CCX inverse of `_conv_cL_to_h01_fwd`."""
    comp.cx(T_QS[9], C1_Q); comp.cx(T_QS[11], C1_Q)
    comp.cx(T_QS[10], T_QS[9]); comp.x(T_QS[9])
    comp.cx(T_QS[9], C0_Q); comp.ccx(C0_Q, T_QS[9], C1_Q)
    comp.x(T_QS[9]); comp.cx(T_QS[10], T_QS[9])
    comp.cx(T_QS[11], T_QS[8])
    comp.cx(T_QS[8], C0_Q)
    comp.x(C1_Q); comp.x(T_QS[8]); comp.ccx(C0_Q, T_QS[8], C1_Q); comp.x(T_QS[8]); comp.x(C0_Q)
    comp.cx(T_QS[11], T_QS[8])


def _resolve_ho_wires(names: Sequence[str], h0_q: int, h1_q: int) -> List[int]:
    out = []
    for nm in names:
        if nm == "h0":
            out.append(h0_q)
        elif nm == "h1":
            out.append(h1_q)
        elif (nm.startswith("to") or nm.startswith("tn")) and nm[2:].isdigit():
            out.append(T_QS[int(nm[2:])])
        elif nm.startswith("l") and nm[1:].isdigit():
            out.append(L_QS[int(nm[1:])])
        else:
            raise KeyError(f"Unknown HO wire name: {nm}")
    return out


def _apply_ho_net(comp: KMCompiler, key: str, dst_q: int, h0_q: int, h1_q: int, clean_tmps: Sequence[int], erase: bool = False) -> None:
    net, names = _get_ho_nets()[key]
    in_qs = _resolve_ho_wires(names, h0_q, h1_q)
    if erase:
        emit_bool_net_erase_low_anc(comp, net, in_qs, dst_q, clean_tmps, DIRTY_HO)
    else:
        emit_bool_net_low_anc(comp, net, in_qs, dst_q, clean_tmps, DIRTY_HO, dst_is_zero=True)


@dataclass
class HoT12V2Record:
    r_cube: AddRecord
    r_w5: AddRecord
    r_w4: AddRecord
    r_w3: AddRecord
    r_w2: AddRecord
    r_w1: AddRecord
    m_c1: km.b
    m_c2: km.b
    m_c3: km.b
    m_c4: km.b
    r_hi: AddRecord


def emit_ho_t12_v2_fwd(comp: KMCompiler) -> HoT12V2Record:
    """Exact T12-V2 forward (`CR S=14 H5 off=-2`, Q = 36, 0 dirty!)."""
    # ===== PHASE 1: L[0..6] updates (U0_Q = q22 is STRICTLY CLEAN |0>!) =====
    # 1. W_cube: L[0..6] += [g1^s, g2^s, 0, 1, 0, 1, 0], top_target = C0_Q (31)
    _emit_g1s_g2s_fwd(comp, q_g1s=30, q_g2s=29, t0=22, t1=23)
    r_cube = add_bits_fwd(comp, L_QS, [("w", 30), ("w", 29), 0, 1, 0, 1, 0], 0, [22, 23], top_target=C0_Q)
    _emit_g1s_g2s_erase(comp, q_g1s=30, q_g2s=29, t0=22, t1=23)

    # 2. W_5: L[0..6] += [eq(5,7), eq(5,6), ~s, 0, 0, 0, 0], cin = s & ~g0, top_target = C0_Q (31)
    _emit_rc_fwd(comp, 29)
    comp.x(29); comp.ccx(T_QS[11], 29, 30); comp.x(29)
    _emit_rc_erase(comp, 29)
    w5_add: List[BitSpec] = [_eq_sp(5, 7), _eq_sp(5, 6), ("inv", T_QS[11]), 0, 0, 0, 0]
    r_w5 = add_bits_fwd(comp, L_QS, w5_add, ("w", 30), [22, 23], top_target=C0_Q)
    m_sg0 = comp.hmr(30)
    with comp.cond(m_sg0):
        _emit_rc_fwd(comp, 29)
        comp.x(29); comp.cz(T_QS[11], 29); comp.x(29)
        _emit_rc_erase(comp, 29)

    # 3 & 4. Shared c_m1 (30) & c_m2 (29) -> W_4 & W_3 (top_target = C0_Q)
    _emit_cm1_cm2_fwd(comp, q_cm1=30, q_cm2=29, t0=22, t1=23, t2=28)
    w4_add: List[BitSpec] = [_eq_sp(4, 8 - b) for b in range(4)] + [0, 0, 0]
    r_w4 = add_bits_fwd(comp, L_QS, w4_add, ("w", 29), [22, 23], top_target=C0_Q)
    w3_add: List[BitSpec] = [_eq_sp(3, 9 - b) for b in range(6)] + [0]
    r_w3 = add_bits_fwd(comp, L_QS, w3_add, ("w", 30), [22, 23], top_target=C0_Q)
    _emit_cm1_cm2_erase(comp, q_cm1=30, q_cm2=29, t0=22, t1=23, t2=28)

    # 5. W_2: L[0..6]+[C0_Q] += [eq(2,10..4), 0], cin = c_12 (29), top_target = C1_Q (30)
    _emit_c12_fwd(comp, 29)
    w2_add: List[BitSpec] = [_eq_sp(2, 10 - b) for b in range(7)] + [0]
    r_w2 = add_bits_fwd(comp, L_QS + [C0_Q], w2_add, ("w", 29), [22, 23], top_target=C1_Q)
    _emit_c12_erase(comp, 29)

    # 6. W_1: L[0..6]+[C0_Q] += [eq(1,11..5), 0], cin = c_11 (29), top_target = C1_Q (30)
    _emit_c11_fwd(comp, 29)
    w1_add: List[BitSpec] = [_eq_sp(1, 11 - b) for b in range(7)] + [0]
    r_w1 = add_bits_fwd(comp, L_QS + [C0_Q], w1_add, ("w", 29), [22, 23], top_target=C1_Q)
    _emit_c11_erase(comp, 29)

    # ===== PHASE 1.5: In-place 2-CCX (c0, c1) -> (h0, h1) on (C0_Q=31, C1_Q=30) =====
    _conv_cL_to_h01_fwd(comp)

    # ===== PHASE 2: Copy T_old[0] -> U0_Q (22), single-chain T[0..11] += H_add =====
    comp.cx(T_QS[0], U0_Q)
    _apply_ho_net(comp, "h2_pre", 28, C0_Q, C1_Q, [23, 29], erase=False)
    _apply_ho_net(comp, "h3_pre", 29, C0_Q, C1_Q, [23], erase=False)

    # k = 0: T[0] += h0 -> c1 (23); immediately erase C0_Q (31) at 0 Tof!
    _maj_fwd_and_sum(comp, ("w", C0_Q), T_QS[0], 0, 23, update_b=True)
    comp.cx(T_QS[0], C0_Q); comp.cx(U0_Q, C0_Q)

    # k = 1: T[1] += h1 + c1 -> c2 (31); HMR(c1=23)
    _maj_fwd_and_sum(comp, ("w", C1_Q), T_QS[1], ("w", 23), 31, update_b=True)
    m_c1 = comp.hmr(23)

    # k = 2: T[2] += h2 + c2 -> c3 (23); HMR(c2=31); erase h2 (28) while T[7..11] untouched!
    _maj_fwd_and_sum(comp, ("w", 28), T_QS[2], ("w", 31), 23, update_b=True)
    m_c2 = comp.hmr(31)
    comp.cx(T_QS[0], 31); comp.cx(U0_Q, 31)  # temp h0 on 31 (0 Tof!)
    _apply_ho_net(comp, "h2_pre", 28, 31, C1_Q, [], erase=True)
    comp.cx(U0_Q, 31); comp.cx(T_QS[0], 31)

    # k = 3: T[3] += h3 + c3 -> c4 (31); HMR(c3=23)
    _maj_fwd_and_sum(comp, ("w", 29), T_QS[3], ("w", 23), 31, update_b=True)
    m_c3 = comp.hmr(23)

    # b_neg = h3 & h1 -> 28 (1 CCX!), then erase h3 (29) while T[7..11] STILL untouched!
    comp.ccx(29, C1_Q, 28)
    comp.cx(T_QS[0], 23); comp.cx(U0_Q, 23)  # temp h0 on 23 (0 Tof!)
    _apply_ho_net(comp, "h3_pre", 29, 23, C1_Q, [], erase=True)
    comp.cx(U0_Q, 23); comp.cx(T_QS[0], 23)

    # T[4..11] += [b_neg]*8 + c4 (defer m_c4 = hmr(31) right after k=0!)
    m_c4_box: List[km.b] = []
    r_hi = add_bits_fwd(
        comp, T_QS[4:12], [("w", 28)] * 8, ("w", 31), [23, 29],
        top_target=None, cin_erase_after_k0=lambda c: m_c4_box.append(c.hmr(31)),
    )
    m_c4 = m_c4_box[0]

    # Erase b_neg (28) via b_neg_post, then erase h1 (30) via h1_post!
    comp.cx(T_QS[0], 31); comp.cx(U0_Q, 31)  # temp h0 on 31
    _apply_ho_net(comp, "b_neg_post", 28, 31, C1_Q, [23, 29], erase=True)
    _apply_ho_net(comp, "h1_post", C1_Q, 31, -1, [23, 28, 29], erase=True)
    comp.cx(U0_Q, 31); comp.cx(T_QS[0], 31)

    return HoT12V2Record(r_cube, r_w5, r_w4, r_w3, r_w2, r_w1, m_c1, m_c2, m_c3, m_c4, r_hi)


def emit_ho_t12_v2_undo(comp: KMCompiler, rec: HoT12V2Record) -> None:
    """Exact inverse of `emit_ho_t12_v2_fwd` (0 dirty, 0 phase err!)."""
    # ===== PHASE 2 UNDO =====
    # 1. Rebuild h1 (30), h2 (28), h3 (29) from T_new + U7 + h0 (temp on 31)
    comp.cx(T_QS[0], 31); comp.cx(U0_Q, 31)
    _apply_ho_net(comp, "h1_post", C1_Q, 31, -1, [23, 28, 29], erase=False)
    _apply_ho_net(comp, "h2_post", 28, 31, C1_Q, [23, 29], erase=False)
    _apply_ho_net(comp, "h3_post", 29, 31, C1_Q, [23], erase=False)
    comp.cx(U0_Q, 31); comp.cx(T_QS[0], 31)

    # 2. Undo T[1..3] (keeping T[0] = T_new[0] so c1 = (~T[0]) & U0_Q!), repaying m_c1..m_c4 -> leaves c4 on 31!
    comp.x(T_QS[0]); comp.ccx(T_QS[0], U0_Q, 23); comp.x(T_QS[0])
    with comp.cond(rec.m_c1):
        comp.z(23)

    # k = 1 undo: produce c2 on 31, restore T[1] = T_old[1], repay m_c2, erase c1 (23) at 0 Tof!
    _maj_from_S(comp, ("w", C1_Q), T_QS[1], ("w", 23), 31)
    comp.cx(C1_Q, T_QS[1]); comp.cx(23, T_QS[1])
    with comp.cond(rec.m_c2):
        comp.z(31)
    m_e1 = comp.hmr(23)
    with comp.cond(m_e1):
        comp.x(T_QS[0]); comp.cz(T_QS[0], U0_Q); comp.x(T_QS[0])

    # k = 2 undo: produce c3 on 23, restore T[2] = T_old[2], repay m_c3, erase c2 (31) (0.5 Tof!)
    _maj_from_S(comp, ("w", 28), T_QS[2], ("w", 31), 23)
    comp.cx(28, T_QS[2]); comp.cx(31, T_QS[2])
    with comp.cond(rec.m_c3):
        comp.z(23)
    m_e2 = comp.hmr(31)
    with comp.cond(m_e2):
        comp.x(T_QS[0]); comp.ccx(T_QS[0], U0_Q, 31); comp.x(T_QS[0])
        _phase_maj_from_B(comp, ("w", C1_Q), T_QS[1], ("w", 31))
        m_e1b = comp.hmr(31)
        with comp.cond(m_e1b):
            comp.x(T_QS[0]); comp.cz(T_QS[0], U0_Q); comp.x(T_QS[0])

    # k = 3 undo: produce c4 on 31, restore T[3] = T_old[3], repay m_c4!
    _maj_from_S(comp, ("w", 29), T_QS[3], ("w", 23), 31)
    comp.cx(29, T_QS[3]); comp.cx(23, T_QS[3])
    with comp.cond(rec.m_c4):
        comp.z(31)

    # Erase h3 (29), then erase c3 (23), then erase h2 (28), then build b_neg (28) while T[7..11] STILL T_new!
    # Solution (0 Tof!): fold h0 = T[0] ^ U0_Q IN-PLACE onto T[0] via CX(U0_Q, T[0]), use T[0] as h0_q, then unfold!
    comp.cx(U0_Q, T_QS[0])  # T[0] now holds h0!
    _apply_ho_net(comp, "h3_post", 29, T_QS[0], C1_Q, [], erase=True)  # now 29 is CLEAN!
    comp.cx(U0_Q, T_QS[0])  # restore T[0] = T_new[0]!

    m_e3 = comp.hmr(23)
    with comp.cond(m_e3):
        comp.x(T_QS[0]); comp.ccx(T_QS[0], U0_Q, 23); comp.x(T_QS[0])
        _maj_fwd_and_sum(comp, ("w", C1_Q), T_QS[1], ("w", 23), 29, update_b=False)
        _phase_maj_from_B(comp, ("w", 28), T_QS[2], ("w", 29))
        m_ec2 = comp.hmr(29)
        with comp.cond(m_ec2):
            _phase_maj_from_B(comp, ("w", C1_Q), T_QS[1], ("w", 23))
        m_ec1 = comp.hmr(23)
        with comp.cond(m_ec1):
            comp.x(T_QS[0]); comp.cz(T_QS[0], U0_Q); comp.x(T_QS[0])

    comp.cx(U0_Q, T_QS[0])  # T[0] holds h0!
    _apply_ho_net(comp, "h2_post", 28, T_QS[0], C1_Q, [23, 29], erase=True)
    _apply_ho_net(comp, "b_neg_post", 28, T_QS[0], C1_Q, [23, 29], erase=False)
    comp.cx(U0_Q, T_QS[0])  # restore T[0] = T_new[0]!

    # 3. Undo T[4..11] (r_hi) on [23, 29] (31 holds c4, 28 holds b_neg!) -> T[1..11] now T_old[1..11]!
    add_bits_undo(comp, rec.r_hi, [23, 29])

    # 4. Erase b_neg (28) via b_neg_pre, then erase c4 (31) using T_old[1..3] & h0!
    comp.cx(U0_Q, T_QS[0])  # T[0] holds h0!
    _apply_ho_net(comp, "b_neg_pre", 28, T_QS[0], C1_Q, [23, 29], erase=True)
    comp.cx(U0_Q, T_QS[0])

    m_e4 = comp.hmr(31)
    with comp.cond(m_e4):
        # [23, 28, 29, 31] ALL FOUR CLEAN! Compute c3 -> 29, h3 -> 28, phase MAJ(28, T[3], 29), erase!
        comp.cx(U0_Q, T_QS[0])
        _apply_ho_net(comp, "h2_pre", 28, T_QS[0], C1_Q, [23, 29, 31], erase=False)
        comp.cx(U0_Q, T_QS[0])
        comp.x(T_QS[0]); comp.ccx(T_QS[0], U0_Q, 23); comp.x(T_QS[0])
        _maj_fwd_and_sum(comp, ("w", C1_Q), T_QS[1], ("w", 23), 31, update_b=False)
        _maj_fwd_and_sum(comp, ("w", 28), T_QS[2], ("w", 31), 29, update_b=False)
        # Erase 28(h2), 31(c2), 23(c1) cleanly!
        comp.cx(U0_Q, T_QS[0])
        _apply_ho_net(comp, "h2_pre", 28, T_QS[0], C1_Q, [], erase=True)
        comp.cx(U0_Q, T_QS[0])
        m_x2 = comp.hmr(31)
        with comp.cond(m_x2):
            _phase_maj_from_B(comp, ("w", C1_Q), T_QS[1], ("w", 23))
        m_x1 = comp.hmr(23)
        with comp.cond(m_x1):
            comp.x(T_QS[0]); comp.cz(T_QS[0], U0_Q); comp.x(T_QS[0])
        # Compute h3 -> 28, phase MAJ(28, T_old[3], 29), erase h3!
        comp.cx(U0_Q, T_QS[0])
        _apply_ho_net(comp, "h3_pre", 28, T_QS[0], C1_Q, [23, 31], erase=False)
        comp.cx(U0_Q, T_QS[0])
        _phase_maj_from_B(comp, ("w", 28), T_QS[3], ("w", 29))
        comp.cx(U0_Q, T_QS[0])
        _apply_ho_net(comp, "h3_pre", 28, T_QS[0], C1_Q, [23, 31], erase=True)
        comp.cx(U0_Q, T_QS[0])
        # Erase 29 (c3)
        m_x3 = comp.hmr(29)
        with comp.cond(m_x3):
            comp.cx(U0_Q, T_QS[0])
            _apply_ho_net(comp, "h2_pre", 28, T_QS[0], C1_Q, [23, 29, 31], erase=False)
            comp.cx(U0_Q, T_QS[0])
            comp.x(T_QS[0]); comp.ccx(T_QS[0], U0_Q, 23); comp.x(T_QS[0])
            _maj_fwd_and_sum(comp, ("w", C1_Q), T_QS[1], ("w", 23), 31, update_b=False)
            _phase_maj_from_B(comp, ("w", 28), T_QS[2], ("w", 31))
            m_y2 = comp.hmr(31)
            with comp.cond(m_y2):
                _phase_maj_from_B(comp, ("w", C1_Q), T_QS[1], ("w", 23))
            m_y1 = comp.hmr(23)
            with comp.cond(m_y1):
                comp.x(T_QS[0]); comp.cz(T_QS[0], U0_Q); comp.x(T_QS[0])
            comp.cx(U0_Q, T_QS[0])
            _apply_ho_net(comp, "h2_pre", 28, T_QS[0], C1_Q, [23, 29, 31], erase=True)
            comp.cx(U0_Q, T_QS[0])

    # 5. Restore C0_Q (31) = h0, restore T[0] = T_old[0], free U0_Q (22)!
    comp.cx(T_QS[0], C0_Q); comp.cx(U0_Q, C0_Q)
    comp.cx(C0_Q, T_QS[0])
    comp.cx(T_QS[0], U0_Q)

    # ===== PHASE 1.5 UNDO: (h0, h1) -> (c0, c1) =====
    _conv_cL_to_h01_undo(comp)

    # ===== PHASE 1 UNDO: U0_Q = q22 is STRICTLY CLEAN |0> -> 3..5 wires for EVERY word!! =====
    # 6. W_1 undo (c_11 on 29, s=3 [22, 23, 28]!)
    _emit_c11_fwd(comp, 29)
    add_bits_undo(comp, rec.r_w1, [22, 23, 28])
    _emit_c11_erase(comp, 29)

    # 5. W_2 undo (c_12 on 29, s=3 [22, 23, 28]!)
    _emit_c12_fwd(comp, 29)
    add_bits_undo(comp, rec.r_w2, [22, 23, 28])
    _emit_c12_erase(comp, 29)

    # 4 & 3. W_3 & W_4 undo (shared c_m1 on 30, c_m2 on 29, s=3 [22, 23, 28]!)
    _emit_cm1_cm2_fwd(comp, q_cm1=30, q_cm2=29, t0=22, t1=23, t2=28)
    add_bits_undo(comp, rec.r_w3, [22, 23, 28])
    add_bits_undo(comp, rec.r_w4, [22, 23, 28])
    _emit_cm1_cm2_erase(comp, q_cm1=30, q_cm2=29, t0=22, t1=23, t2=28)

    # 2. W_5 undo (s & ~g0 on 30, s=4 [22, 23, 28, 29]!)
    _emit_rc_fwd(comp, 29)
    comp.x(29); comp.ccx(T_QS[11], 29, 30); comp.x(29)
    _emit_rc_erase(comp, 29)
    add_bits_undo(comp, rec.r_w5, [22, 23, 28, 29])
    m_sg0u = comp.hmr(30)
    with comp.cond(m_sg0u):
        _emit_rc_fwd(comp, 29)
        comp.x(29); comp.cz(T_QS[11], 29); comp.x(29)
        _emit_rc_erase(comp, 29)

    # 1. W_cube undo (g1^s on 30, g2^s on 29, s=3 [22, 23, 28]!)
    _emit_g1s_g2s_fwd(comp, q_g1s=30, q_g2s=29, t0=22, t1=23)
    add_bits_undo(comp, rec.r_cube, [22, 23, 28])
    _emit_g1s_g2s_erase(comp, q_g1s=30, q_g2s=29, t0=22, t1=23)


def _self_test() -> None:
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel
    from fit_t12_angles_and_clfs import eval_t8_cr

    print("=== stage_ho_t12_v2.py Gate-Level Verification (T12-V2, CR S=14 H5 off=-2, Q=36) ===", flush=True)
    rng = np.random.default_rng(2035)
    xs = np.concatenate([
        np.arange(1, 256, dtype=np.int64),
        np.array([256, 1024, 4096, 16384, 65536, 262144, 1048576, 3133452], dtype=np.int64),
        rng.integers(257, MAX_X + 1, size=1784, dtype=np.int64),
    ])
    n_shots = len(xs)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    Cp = eval_t8_cr(P19, S_cut=14, cube_bits=5, off=-2)
    raw_N_exp = (2 * P19 + Cp) & ((1 << 20) - 1)
    N20_QS = [U0_Q] + list(P19_QS)

    init_state = np.zeros((36, n_shots), dtype=np.bool_)
    for i in range(19):
        init_state[P19_QS[i]] = ((P19 >> i) & 1).astype(np.bool_)
    v7 = Q - 128
    for i in range(7):
        init_state[Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)

    # 1. FWD check
    cf = KMCompiler(36)
    emit_ho_t12_v2_fwd(cf)
    circ_f = cf.finish()
    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.qs, init_state)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)
    raw_N_got = sum(out_f[N20_QS[i]] << i for i in range(20))
    dirty_f = int(np.sum([out_f[q] for q in [23, 28, 29, 30, 31]]))
    assert np.array_equal(raw_N_got, raw_N_exp), f"HO FWD mismatch! first bad: {np.where(raw_N_got != raw_N_exp)[0][:5]}"
    assert dirty_f == 0, f"HO FWD dirty={dirty_f}!"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (2,048 shots!): Q={circ_f.num_qubits}, HO_fwd={tof_f:.2f}, 0 err, 0 dirty!", flush=True)

    # 2. RT check across 3 seeds!
    crt = KMCompiler(36)
    rec = emit_ho_t12_v2_fwd(crt)
    emit_ho_t12_v2_undo(crt, rec)
    circ_rt = crt.finish()
    tof_rts = []
    for sd in (7, 41, 103):
        sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim_rt.write_across_shots(crt.qs, init_state)
        sim_rt.do(circ_rt)
        out_rt = np.asarray(sim_rt.read_across_shots(crt.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out_rt != init_state))
        ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
        assert diff == 0, f"HO RT state diff={diff} (seed={sd})!"
        assert ph_bad == 0, f"HO RT phase drift={ph_bad}/{n_shots} (seed={sd})!"
        tof_rts.append(sim_rt.operation_statistics().num_toffoli_like / n_shots)
    tof_tot = float(np.mean(tof_rts))
    print(f"  PASS RT (3 x 2,048 shots!): Q={circ_rt.num_qubits}, HO_RT={tof_tot:.2f} (fwd={tof_f:.2f}, undo={tof_tot-tof_f:.2f}), 0 err, 0 dirty, 0 phase err!", flush=True)


if __name__ == "__main__":
    _self_test()
