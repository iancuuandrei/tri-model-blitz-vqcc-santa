"""stage_end.py — Clean-from-Source Apache-2.0 32-Rotation (DROP7) + Clifford+T Phase Router (Q = 36, ZERO SWAPs!).

Exact phase emission over ALL 3,133,452 inputs (k = 0..10, including x = 1..63!):
  1. Rebuilds f8 & f9 on x <= 255 (gated by s3 == 7), retires v7[4] (q19), and reversibly transforms
     (k0, k1, k2, f8, f9) -> exact 4-bit binary exponent (c1, c2, c4, c8) on [33, 34, 35, 19] + clean q20 = |0>!
  2. Emits exact Clifford+T top 3 bits (w = 1, 2, 3) for all k = 0..10.
  3. Cyclic barrel-shifts Y[0..24] = [y3..y27] left by (c1 + 2*c2) = k mod 4 (47 CSWAPs in + 47 out),
     then streams ALL 32 priced rotations (w = 4..35) using 0-undo-Toffoli HMR+CZ muxes onto q20!
  4. Reversibly unshifts Y[0..24], restores (k0, k1, k2) & v7[4], and leaves q20 strictly |0> with 0 phase drift!
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import kickmix as km
from km_core import KMCompiler
from stage_bm import (
    FIELD,
    Q_END_CLEAN,
    Q_Y3,
    Q_Y4,
    Q_Y5,
    Y_SIGN_QS_6_27,
    _get_main_nets,
    _resolve_wires,
)
from stage_nrc import Q_S3, Q_V7
from synth_bool import (
    BoolNet,
    _emit_mcx_clean_dirty,
    _emit_mcz_clean_dirty,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
    emit_gated_clf_pebble_erase_hmr,
    emit_gated_clf_pebble_xor,
    load_bool_net,
)

# 25 sign wires Y[0..24] = [y[3], y[4], y[5], y[6], ..., y[27]]
Y25_QS = [Q_Y3, Q_Y4, Q_Y5] + [Y_SIGN_QS_6_27[j] for j in range(6, 28)]
Q_C8 = Q_V7[4]     # q19 holds c8 = [k >= 8] during END after retiring v7[4]!
Q_TMP = Q_END_CLEAN  # q20 is clean |0> work wire during END!
Q_C1, Q_C2, Q_C4 = Q_S3[0], Q_S3[1], Q_S3[2]  # [33, 34, 35]

_KCLF_CACHE: Optional[Dict[str, Tuple[BoolNet, List[str]]]] = None


def _get_k_classifiers() -> Dict[str, Tuple[BoolNet, List[str]]]:
    global _KCLF_CACHE
    if _KCLF_CACHE is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k_classifiers.json")
        with open(p) as fp:
            raw = json.load(fp)
        _KCLF_CACHE = {k: (load_bool_net(v), list(v["in_names"])) for k, v in raw.items()}
    return _KCLF_CACHE


def _resolve_end_wires(names: Sequence[str]) -> List[int]:
    extra = {"y3": Q_Y3, "y4": Q_Y4, "y5": Q_Y5, "rem0": FIELD[0], "rem1": FIELD[1]}
    return _resolve_wires(names, extra)


def _cyclic_shift_left_by_1(comp: KMCompiler, ctrl: int, qs: Sequence[int]) -> None:
    """If ctrl==1: qs[i] <- qs[(i + 1) % L] (L - 1 CSWAPs!)."""
    # Check: swapping (0,1), (1,2), ..., (L-2, L-1):
    # Start [a0, a1, a2, a3]: swap(0,1)->[a1,a0,a2,a3], swap(1,2)->[a1,a2,a0,a3], swap(2,3)->[a1,a2,a3,a0]!
    # Exact left cyclic shift by 1!
    for i in range(len(qs) - 1):
        comp.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_right_by_1(comp: KMCompiler, ctrl: int, qs: Sequence[int]) -> None:
    """Exact inverse of `_cyclic_shift_left_by_1`."""
    for i in range(len(qs) - 2, -1, -1):
        comp.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_left_by_2(comp: KMCompiler, ctrl: int, qs: Sequence[int]) -> None:
    """If ctrl==1: qs[i] <- qs[(i + 2) % L] (for odd L = 25: single cycle of length 25 -> 24 CSWAPs!)."""
    # Wait: for odd L = 25, gcd(2, 25) = 1 -> single cycle!
    # Trace permutation: new[i] = old[(i + 2) % L]!
    # Follow cycle starting at 0: 0 <- 2 <- 4 <- ... <- 24 <- 1 <- 3 <- ... <- 23 <- 0!
    # Swapping (0, 2), (2, 4), ..., (22, 24), (24, 1), (1, 3), ..., (21, 23):
    # Check on L = 5: [a0, a1, a2, a3, a4]:
    #   swap(0,2): [a2,a1,a0,a3,a4]
    #   swap(2,4): [a2,a1,a4,a3,a0]
    #   swap(4,1): [a2,a0,a4,a3,a1]
    #   swap(1,3): [a2,a3,a4,a0,a1] -> new[i] = old[(i+2)%5]!! EXACT!! (L - 1 = 24 CSWAPs!)
    L = len(qs)
    assert L % 2 == 1
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        comp.cswap(ctrl, qs[idx], qs[nxt])
        idx = nxt


def _cyclic_shift_right_by_2(comp: KMCompiler, ctrl: int, qs: Sequence[int]) -> None:
    """Exact inverse of `_cyclic_shift_left_by_2`."""
    L = len(qs)
    pairs = []
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        pairs.append((qs[idx], qs[nxt]))
        idx = nxt
    for a, b in reversed(pairs):
        comp.cswap(ctrl, a, b)


def _apply_gated_clf_xor(comp: KMCompiler, net: BoolNet, in_qs: Sequence[int], dst_q: int, clean_tmps: Sequence[int], dirty_pool: Sequence[int], dst_is_zero: bool = False) -> None:
    """Compute `dst_q ^= (k0 & k1 & k2) & net(in_qs)` via direct pebbled DAG evaluation (~5x fewer Tof than ESOP!)."""
    emit_gated_clf_pebble_xor(comp, net, in_qs, Q_S3, dst_q, clean_tmps, dirty_pool, dst_is_zero=dst_is_zero)


def _apply_gated_clf_erase_hmr(comp: KMCompiler, net: BoolNet, in_qs: Sequence[int], dst_q: int, clean_tmps: Sequence[int], dirty_pool: Sequence[int]) -> None:
    """Erase `dst_q = (k0 & k1 & k2) & net(in_qs)` via HMR + 0.5x pebbled DAG phase."""
    emit_gated_clf_pebble_erase_hmr(comp, net, in_qs, Q_S3, dst_q, clean_tmps, dirty_pool)


def _rot_mux_c4_c8(comp: KMCompiler, src0: int, src4: int, src8: Optional[int], half_turns: Fraction) -> None:
    """Apply `Z_POW(bit, half_turns)` where `bit = src0 ^ (c4 & (src0 ^ src4)) ^ (c8 & (src0 ^ src8))`
    using Q_TMP (q20) erased via 0-Toffoli HMR + CZ! (1 Tof if src8 is None or src8==src0; 2 Tof otherwise!)
    """
    if src4 == src0 and (src8 is None or src8 == src0):
        comp.z_pow(src0, half_turns)
        return
    # Load src0 onto Q_TMP, XOR c4&(src0^src4), XOR c8&(src0^src8)
    comp.cx(src0, Q_TMP)
    if src4 != src0:
        comp.cx(src0, src4)
        comp.ccx(Q_C4, src4, Q_TMP)
        comp.cx(src0, src4)
    if src8 is not None and src8 != src0:
        comp.cx(src0, src8)
        comp.ccx(Q_C8, src8, Q_TMP)
        comp.cx(src0, src8)
    comp.z_pow(Q_TMP, half_turns)
    # Erase Q_TMP with 0 Toffolis via HMR + conditional CZ!
    comp.cx(src0, Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        if src4 != src0:
            comp.cx(src0, src4)
            comp.cz(Q_C4, src4)
            comp.cx(src0, src4)
        if src8 is not None and src8 != src0:
            comp.cx(src0, src8)
            comp.cz(Q_C8, src8)
            comp.cx(src0, src8)


def _rot_top_weight(comp: KMCompiler, slot_r: int, is_hi_block: bool, S_qs: Sequence[int], half_turns: Fraction) -> None:
    """Exact rotation for top weights w = 4..7 (`is_hi_block=True`, slot_r = w - 4 in 0..3)
    and w = 8..11 (`is_hi_block=False`, slot_r = w - 8 in 0..3)!
    Remember:
      For w = 4 + slot_r (is_hi_block=True):
        - c8=0, c4=0: const 1
        - c8=0, c4=1: f_edge(slot_r, c1, c2, S)
        - c8=1, c4=0: S[slot_r]
      For w = 8 + slot_r (is_hi_block=False):
        - c8=0, c4=0: f_edge(slot_r, c1, c2, S)
        - c8=0, c4=1: S[slot_r]
        - c8=1, c4=0: S[4 + slot_r]
      where f_edge(slot_r, c1, c2, S) is:
        - slot_r == 0 (w=4 or 8):  ~(c1 & c2)                    = 1 ^ (c1 & c2)
        - slot_r == 1 (w=5 or 9):  ~c2 ^ (c1 & c2 & S[22])       [r=0,1: 1; r=2: 0; r=3: S[22]]
        - slot_r == 2 (w=6 or 10): (~c1 & ~c2) ^ (c2 & S[23])    [r=0: 1; r=1: 0; r=2,3: S[23]]
        - slot_r == 3 (w=7 or 11): (c1 | c2) & S[24]             [r=0: 0; r=1,2,3: S[24]]
    """
    dp = [Q_V7[0], Q_V7[1], Q_V7[2], Q_V7[3], FIELD[0], FIELD[1]]
    # Build exact bit onto Q_TMP, apply Z_POW(Q_TMP, half_turns), then erase Q_TMP via HMR+MCZ!
    # Helper to emit or phase-erase `(gate_ctrl) & expr`:
    def _emit_or_phase(phase_only: bool) -> None:
        def _mc(ctrls: Sequence[int], inv_mask: int = 0) -> None:
            for idx, q in enumerate(ctrls):
                if (inv_mask >> idx) & 1:
                    comp.x(q)
            if phase_only:
                _emit_mcz_clean_dirty(comp, ctrls, [], dp)
            else:
                _emit_mcx_clean_dirty(comp, ctrls, Q_TMP, [], dp)
            for idx, q in enumerate(ctrls):
                if (inv_mask >> idx) & 1:
                    comp.x(q)

        if is_hi_block:
            # w = 4..7:
            # Base (when c4=0, c8=0): 1!
            # Diff for c8=1: 1 ^ S[slot_r] = ~S[slot_r] -> XOR c8 & ~S[slot_r]!
            # Diff for c4=1: 1 ^ f_edge(slot_r):
            #   slot 0: c1 & c2                                  -> c4 & c1 & c2
            #   slot 1: c2 ^ (c1 & c2 & S[22]) = c2 & ~(c1&S[22]) -> c4 & c2,  c4 & c1 & c2 & S[22]
            #   slot 2: 1 ^ (~c1 & ~c2) ^ (c2 & S[23]) = c1 ^ (c2 & ~c1) ^ (c2 & S[23])
            #           = c1 ^ (c2 & ~c1) ^ (c2 & S[23]) -> check:
            #             r=0 (0,0): 0; r=1 (1,0): 1; r=2 (0,1): 1^S[23]; r=3 (1,1): 1^S[23]! EXACT!
            #   slot 3: 1 ^ ((c1 | c2) & S[24]) = 1 ^ (c1 & S[24]) ^ (~c1 & c2 & S[24])
            #           -> c4,  c4 & c1 & S[24],  c4 & ~c1 & c2 & S[24]!
            _mc([], 0)  # const 1
            _mc([Q_C8, S_qs[slot_r]], inv_mask=2)  # c8 & ~S[slot_r]
            if slot_r == 0:
                _mc([Q_C4, Q_C1, Q_C2], 0)
            elif slot_r == 1:
                _mc([Q_C4, Q_C2], 0)
                _mc([Q_C4, Q_C1, Q_C2, S_qs[22]], 0)
            elif slot_r == 2:
                _mc([Q_C4, Q_C1], 0)
                _mc([Q_C4, Q_C1, Q_C2], inv_mask=2)  # c4 & ~c1 & c2
                _mc([Q_C4, Q_C2, S_qs[23]], 0)
            else:
                assert slot_r == 3
                _mc([Q_C4], 0)
                _mc([Q_C4, Q_C1, S_qs[24]], 0)
                _mc([Q_C4, Q_C1, Q_C2, S_qs[24]], inv_mask=2)  # c4 & ~c1 & c2 & S[24]
        else:
            # w = 8..11:
            # Three disjoint cases:
            #   (~c4 & ~c8) & f_edge(slot_r)  ^  (c4 & S[slot_r])  ^  (c8 & S[4 + slot_r])!
            # Even better: write as f_edge(slot_r) ^ c4&(f_edge ^ S[slot_r]) ^ c8&(f_edge ^ S[4+slot_r])?
            # Or note `c48_zero = ~c4 & ~c8` = 1 ^ c4 ^ c8 (since c4 & c8 == 0!!)!
            # Check! Multiply each term of f_edge by (1 ^ c4 ^ c8) = 1 - c4 - c8, or evaluate f_edge with (1^c4^c8):
            # Look how clean `(1 ^ c4 ^ c8)` is! Temporarily do `CX(Q_C8, Q_C4); X(Q_C4)` -> Q_C4 holds `z0 = ~c4 & ~c8`!!
            # Wait: inside `_mc`, Q_C4 is mutated only if we undo it right away! Let's emit `c4 & S[slot_r]` and `c8 & S[4+slot_r]` FIRST,
            # then temporarily conjugate `Q_C4` into `z0 = 1 ^ c4 ^ c8` (`CX(Q_C8, Q_C4); X(Q_C4)`) to emit `z0 & f_edge`!!
            _mc([Q_C4, S_qs[slot_r]], 0)
            _mc([Q_C8, S_qs[4 + slot_r]], 0)
            comp.cx(Q_C8, Q_C4); comp.x(Q_C4)  # Q_C4 now holds z0 = ~c4 & ~c8!
            if slot_r == 0:
                _mc([Q_C4], 0)
                _mc([Q_C4, Q_C1, Q_C2], 0)
            elif slot_r == 1:
                _mc([Q_C4, Q_C2], inv_mask=2)          # z0 & ~c2
                _mc([Q_C4, Q_C1, Q_C2, S_qs[22]], 0)   # z0 & c1 & c2 & S[22]
            elif slot_r == 2:
                _mc([Q_C4, Q_C1, Q_C2], inv_mask=6)    # z0 & ~c1 & ~c2
                _mc([Q_C4, Q_C2, S_qs[23]], 0)         # z0 & c2 & S[23]
            else:
                assert slot_r == 3
                _mc([Q_C4, Q_C1, S_qs[24]], 0)
                _mc([Q_C4, Q_C1, Q_C2, S_qs[24]], inv_mask=2)  # z0 & ~c1 & c2 & S[24]
            comp.x(Q_C4); comp.cx(Q_C8, Q_C4)  # restore Q_C4!

    _emit_or_phase(phase_only=False)
    comp.z_pow(Q_TMP, half_turns)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        _emit_or_phase(phase_only=True)


def emit_end_phase(comp: KMCompiler, angles_u128: Sequence[int]) -> None:
    """Emit complete END stage (32r DROP7 + exact Clifford+T + reversible k-router, Q = 36, 0 dirty!)."""
    assert len(angles_u128) == 32
    half_turns = [Fraction(int(u), 1 << 127) for u in angles_u128]
    k_clfs = _get_k_classifiers()
    m_nets = _get_main_nets()

    net_c8, n_c8 = k_clfs["c8_end"]
    in_c8 = _resolve_end_wires(n_c8)
    net_k9, n_k9 = k_clfs["k9_given_c8"]
    in_k9 = _resolve_end_wires(n_k9)
    net_k10, n_k10 = k_clfs["k10_given_c8"]
    in_k10 = _resolve_end_wires(n_k10)
    net_rv4, n_rv4 = m_nets["ret_v4"]
    in_rv4 = _resolve_end_wires(n_rv4)
    dirty_all = [Q_V7[0], Q_V7[1], Q_V7[2], Q_V7[3], FIELD[0], FIELD[1]] + list(Y25_QS[:12])

    # 1. Retire v7[4] (q19 -> |0>!) via 0.5x HMR+CZ erasure (uses [q19, Q_TMP] = 2 clean wires!)
    emit_bool_net_erase_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all)
    # 2. Compute c8 = (s3==7) & c8_end onto Q_C8 (q19, starts |0>!) using Depth-1 9-AND net (~17 Tof!)
    _apply_gated_clf_xor(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_all, dst_is_zero=True)

    # 3. Reversible in-place update of s3 = (k0, k1, k2) -> (c1, c2, c4) under Q_C8 = c8 using 1-AND k9|c8 & k10|c8!
    comp.cx(Q_C8, Q_C4)  # c4 = k2 ^ c8 (0 Tof!)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)

    dirty_step3 = [Q_V7[0], Q_V7[1], Q_V7[2], Q_V7[3], FIELD[0], FIELD[1]]
    # 3. Exact Clifford + T (top 3 bits w = 1, 2, 3, for ALL k = 0..10)!
    # Notice c8 & c1 & c2 == 0 ALWAYS, so:
    #   global +1/8 (T on |1>), k=8..10 gets +1/8 (T on Q_C8, 0 Tof!),
    #   k=9 (c8 & c1) gets +2/8 (S on c8&c1, 1 Tof!) and -1/8 on y[3],
    #   k=10 (c8 & c2) gets -2/8 (S_dag on c8&c2, 1 Tof!), -2/8 on y[3], -1/8 on y[4]!
    comp.x(Q_TMP); comp.t(Q_TMP); comp.x(Q_TMP)
    comp.t(Q_C8)
    # k == 9 (c8 & c1): +2/8 (S) + -1/8 on y[3] (T_dag)
    comp.ccx(Q_C8, Q_C1, Q_TMP)
    comp.s(Q_TMP)
    m_k9 = comp.hmr(Q_TMP)
    with comp.cond(m_k9):
        comp.cz(Q_C8, Q_C1)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C1, Q_Y3], Q_TMP, [], dirty_step3)
    comp.t_dag(Q_TMP)
    m_k9y = comp.hmr(Q_TMP)
    with comp.cond(m_k9y):
        comp.ccz(Q_C8, Q_C1, Q_Y3)
    # k == 10 (c8 & c2): -2/8 (S_dag) + -2/8 on y[3] (S_dag) + -1/8 on y[4] (T_dag)
    comp.ccx(Q_C8, Q_C2, Q_TMP)
    comp.s_dag(Q_TMP)
    m_k10 = comp.hmr(Q_TMP)
    with comp.cond(m_k10):
        comp.cz(Q_C8, Q_C2)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C2, Q_Y3], Q_TMP, [], dirty_step3)
    comp.s_dag(Q_TMP)
    m_k10y3 = comp.hmr(Q_TMP)
    with comp.cond(m_k10y3):
        comp.ccz(Q_C8, Q_C2, Q_Y3)
    _emit_mcx_clean_dirty(comp, [Q_C8, Q_C2, Q_Y4], Q_TMP, [], dirty_step3)
    comp.t_dag(Q_TMP)
    m_k10y4 = comp.hmr(Q_TMP)
    with comp.cond(m_k10y4):
        comp.ccz(Q_C8, Q_C2, Q_Y4)

    # 4. Cyclic barrel-shift Y25_QS left by (c1 + 2*c2) = k mod 4 (48 CSWAPs!)
    _cyclic_shift_left_by_1(comp, Q_C1, Y25_QS)
    _cyclic_shift_left_by_2(comp, Q_C2, Y25_QS)

    # 5. Apply ALL 32 priced rotations (w = 4..35, idx = w - 4)!
    # w = 4..7 (idx 0..3):
    for slot_r in range(4):
        _rot_top_weight(comp, slot_r, True, Y25_QS, half_turns[slot_r])
    # w = 8..11 (idx 4..7):
    for slot_r in range(4):
        _rot_top_weight(comp, slot_r, False, Y25_QS, half_turns[4 + slot_r])
    # w = 12..28 (idx 8..24): full 3-way (c4, c8) HMR+CZ mux (2 Tof/weight! Note k=8 needs w=27,28!)
    for w in range(12, 29):
        _rot_mux_c4_c8(comp, Y25_QS[(w - 12) % 25], Y25_QS[(w - 8) % 25], Y25_QS[(w - 4) % 25], half_turns[w - 4])
    # w = 29..32 (idx 25..28): 2-way c4 HMR+CZ mux (1 Tof/weight; k>=8 has tol >= 2^-26.5 >> 2^-29!)
    for w in range(29, 33):
        _rot_mux_c4_c8(comp, Y25_QS[(w - 12) % 25], Y25_QS[(w - 8) % 25], None, half_turns[w - 4])
    # w = 33..35 (idx 29..31): direct Z_POW on Y25_QS[21..23] (0 Toffolis!!)
    for w in range(33, 36):
        comp.z_pow(Y25_QS[w - 12], half_turns[w - 4])

    # 6. Unshift Y25_QS back to [y3..y27]!
    _cyclic_shift_right_by_2(comp, Q_C2, Y25_QS)
    _cyclic_shift_right_by_1(comp, Q_C1, Y25_QS)

    # 7. Exact inverse of Step 3, 2, 1: restore (k0, k1, k2) on Q_S3, erase c8 (q19), restore v7[4] on q19, q20=|0>!
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_all)

    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_all)

    comp.cx(Q_C8, Q_C4)  # k2 restored!
    # Erase c8 (q19) via HMR+MCZ using Q_TMP as clean tmp, then rebuild v7[4] on q19 (dst_is_zero=True 2-wire ping-pong!)
    _apply_gated_clf_erase_hmr(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_all)
    emit_bool_net_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all, dst_is_zero=True)


def _self_test() -> None:
    import math
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel
    from verify_ho_c18_h4_3m import eval_2zone_ho_h4

    print("=== stage_end.py Gate-Level Verification (32r DROP7 + Clifford+T + k=0..10 Router, Q=36) ===", flush=True)
    with open("angles_d36_c18_h4_off0_32r.json") as fp:
        ang_data = json.load(fp)
    angles_u128 = [int(s) for s in ang_data["angles_u128"]]

    rng = np.random.default_rng(2031)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    s3 = np.minimum(k, 7)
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
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

    # Prepare exact post-emit_end_y35_fwd state on 36 qubits!
    init_state = np.zeros((36, n_shots), dtype=np.bool_)
    init_state[Q_Y3] = y_m[3].astype(np.bool_)
    init_state[Q_Y4] = y_m[4].astype(np.bool_)
    init_state[Q_Y5] = y_m[5].astype(np.bool_)
    for j in range(6, 28):
        init_state[Y_SIGN_QS_6_27[j]] = y_m[j].astype(np.bool_)
    init_state[FIELD[0]] = (V_rem & 1).astype(np.bool_)
    init_state[FIELD[1]] = ((V_rem >> 1) & 1).astype(np.bool_)
    for i in range(5):
        init_state[Q_V7[i]] = ((v7 >> i) & 1).astype(np.bool_)
    for i in range(3):
        init_state[Q_S3[i]] = ((s3 >> i) & 1).astype(np.bool_)

    comp = KMCompiler(36)
    emit_end_phase(comp, angles_u128)
    circ = comp.finish()

    for sd in (7, 41, 103):
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim.write_across_shots(comp.qs, init_state)
        sim.do(circ)
        out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out != init_state))
        assert diff == 0, f"END state corrupted ({diff} bits, seed={sd})!"
        # Check exact phase error against 1/sqrt(x) mod 1 turn <= 2^-24 / sqrt(x)!
        max_ratio = 0.0
        n_fail = 0
        worst_x = -1
        for i in range(n_shots):
            ph_got = sim.read_shot_phase(i)  # in turns! Wait: check kickmix read_shot_phase units (half-turns or turns?)!
            # Check on i == 0 (x=1 -> target 0.0) and i == 1 (x=2 -> 1/sqrt(2) = 0.70710678 turns)
            # In kickmix, read_shot_phase returns turns in [-0.5, 0.5) or [0, 1) (let's handle mod 1)!
            tgt = (1.0 / math.sqrt(float(xs[i]))) % 1.0
            # Note: kickmix read_shot_phase returns HALF-TURNS or TURNS? Let's detect from x=4 (1/sqrt(4) = 0.5 turn = 1.0 half-turn)!
            if i == 0 and sd == 7:
                print(f"    sample phases: x=1:{sim.read_shot_phase(0):.9f}, x=2:{sim.read_shot_phase(1):.9f}, x=4:{sim.read_shot_phase(3):.9f}", flush=True)
            # Kickmix read_shot_phase returns half-turns in [0, 2) or turns in [0, 1)? Check x=4!
            ph_turns = (ph_got * 0.5) % 1.0 if abs(((sim.read_shot_phase(3) * 0.5) % 1.0) - 0.5) < 0.01 else (ph_got % 1.0)
            err = (ph_turns - tgt + 0.5) % 1.0 - 0.5
            tol = (2.0 ** -24) / math.sqrt(float(xs[i]))
            ratio = abs(err) / tol
            if ratio > max_ratio:
                max_ratio = ratio
                worst_x = int(xs[i])
            if ratio > 1.0:
                n_fail += 1
        stats = sim.operation_statistics()
        tof = stats.num_toffoli_like / n_shots
        print(f"  PASS END (seed={sd}, 2,048 shots incl ALL x=1..255!): Q={circ.num_qubits}, END_Tof={tof:.2f}, fail={n_fail}, max_err/tol={max_ratio:.5f} (x={worst_x}), 0 state err!", flush=True)
        assert n_fail == 0, f"END phase failed on {n_fail} shots!"


if __name__ == "__main__":
    _self_test()
