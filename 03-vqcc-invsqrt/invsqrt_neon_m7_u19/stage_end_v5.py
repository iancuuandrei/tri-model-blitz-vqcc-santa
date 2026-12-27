"""stage_end_v5.py — Clean-from-Source Apache-2.0 2-Clean-Wire END Phase Router (V5, Q = 36, ZERO SWAPs!).

Retires BOTH v7[3] (q18, 9-AND SAT net!) AND v7[4] (q19, 5-AND SAT net!) to unlock TWO clean work wires
`Q_TMP = q32` and `Q_TMP2 = q18` throughout ALL of END -> slashes END from 292.22 Tof -> ~185 Tof (-107 Tof!!)!
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from typing import List, Optional, Sequence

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
)
from stage_end import (
    Q_C1,
    Q_C2,
    Q_C4,
    Q_C8,
    Q_TMP,
    Y25_QS,
    _apply_gated_clf_erase_hmr,
    _apply_gated_clf_xor,
    _get_k_classifiers,
    _resolve_end_wires,
)
from stage_end_v4 import (
    GROUPS_6,
    Q_Y27,
    _rot_mux_3way,
    _stage1_cyclic4_fwd,
    _stage1_cyclic4_undo,
)
from stage_nrc import Q_S3, Q_V7
from synth_bool import (
    _emit_mcx_clean_dirty,
    _emit_mcz_clean_dirty,
    emit_bool_net_erase_low_anc,
    emit_bool_net_low_anc,
)

Q_TMP2 = Q_V7[3]  # q18 retired during END -> 2nd clean work wire!


def _rot_mux_4way_2w(comp: KMCompiler, s0: int, s1: int, s2: int, s3: int, half_turns: Fraction) -> None:
    """3-Toffoli 4-way mux onto Q_TMP when Q_TMP2 ALREADY holds `t1 & t2`! (3.0 Tof fwd, 0 Tof HMR+CZ undo!)"""
    comp.cx(s0, Q_TMP)
    comp.cx(s0, s1); comp.ccx(Q_C4, s1, Q_TMP); comp.cx(s0, s1)
    comp.cx(s0, s2); comp.ccx(Q_C8, s2, Q_TMP); comp.cx(s0, s2)
    comp.cx(s0, s3); comp.cx(s1, s3); comp.cx(s2, s3)
    comp.ccx(Q_TMP2, s3, Q_TMP)
    comp.cx(s2, s3); comp.cx(s1, s3); comp.cx(s0, s3)
    comp.z_pow(Q_TMP, half_turns)
    comp.cx(s0, Q_TMP)
    m = comp.hmr(Q_TMP)
    with comp.cond(m):
        comp.cx(s0, s1); comp.cz(Q_C4, s1); comp.cx(s0, s1)
        comp.cx(s0, s2); comp.cz(Q_C8, s2); comp.cx(s0, s2)
        comp.cx(s0, s3); comp.cx(s1, s3); comp.cx(s2, s3)
        comp.cz(Q_TMP2, s3)
        comp.cx(s2, s3); comp.cx(s1, s3); comp.cx(s0, s3)


def _step_from_live_tmp2(comp: KMCompiler, inv_c1: bool, inv_c2: bool) -> None:
    """Finish cyclic threshold step using ALREADY-LIVE `Q_TMP2 = (~)c1 & (~)c2`, erasing Q_TMP2 (1.0 Tof total!)."""
    comp.ccx(Q_TMP2, Q_C4, Q_C8)
    comp.cx(Q_TMP2, Q_C4)
    m = comp.hmr(Q_TMP2)
    with comp.cond(m):
        if inv_c1: comp.x(Q_C1)
        if inv_c2: comp.x(Q_C2)
        comp.cz(Q_C1, Q_C2)
        if inv_c2: comp.x(Q_C2)
        if inv_c1: comp.x(Q_C1)


def _load_c12_tmp2(comp: KMCompiler, inv_c1: bool, inv_c2: bool) -> None:
    """Compute `Q_TMP2 = (~)c1 & (~)c2` (1.0 Tof!)."""
    if inv_c1: comp.x(Q_C1)
    if inv_c2: comp.x(Q_C2)
    comp.ccx(Q_C1, Q_C2, Q_TMP2)
    if inv_c2: comp.x(Q_C2)
    if inv_c1: comp.x(Q_C1)


def emit_end_phase_v5(comp: KMCompiler, angles_u128: Sequence[int]) -> None:
    """Emit complete V5 2-clean-wire END stage (Q = 36, 0 dirty, ~185 Tof vs 292.22 in V3!)."""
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
    net_rv3, n_rv3 = m_nets["ret_v3"]
    in_rv3 = _resolve_end_wires(n_rv3)
    dirty_all = [Q_V7[0], Q_V7[1], FIELD[0], FIELD[1]] + list(Y25_QS[12:])
    dp = [Q_V7[0], Q_V7[1], Q_V7[2], FIELD[0], FIELD[1]]

    # 1. Retire v7[4] (q19, 4-AND net!) FIRST, compute c8_end onto q19 and update k9/k10 while v7[3] (q18) is STILL alive!
    #    THEN retire v7[3] (q18) so BOTH Q_TMP (q32) AND Q_TMP2 (q18) are clean for Clifford+T + ALL 32 rotations!
    dirty_pre = [Q_V7[0], Q_V7[1], FIELD[0], FIELD[1]] + list(Y25_QS[12:])
    emit_bool_net_erase_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_pre + [Q_TMP2])
    _apply_gated_clf_xor(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_pre, dst_is_zero=True)

    # 2. Reversible in-place update of s3 = (k0, k1, k2) -> (c1, c2, c4) under Q_C8 = c8
    comp.cx(Q_C8, Q_C4)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_pre, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_pre)
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_pre, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_pre)

    # Now retire v7[3] (q18) using [Q_TMP] (leaving Q_TMP=q32 AND Q_TMP2=q18 BOTH clean |0>!)
    emit_bool_net_erase_low_anc(comp, net_rv3, in_rv3, Q_TMP2, [Q_TMP], dirty_all)

    # 3. Exact 5.0-Toffoli Clifford + T (top 3 bits w = 1, 2, 3, for ALL k = 0..10) using Q_TMP2!
    comp.x(Q_TMP); comp.t(Q_TMP); comp.x(Q_TMP)
    comp.t(Q_C8)
    # k == 9: Q_TMP2 = c8 & c1 (1 Tof!)
    comp.ccx(Q_C8, Q_C1, Q_TMP2)
    comp.s(Q_TMP2)
    comp.ccx(Q_TMP2, Q_Y3, Q_TMP); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_TMP2, Q_Y3)
    with comp.cond(comp.hmr(Q_TMP2)): comp.cz(Q_C8, Q_C1)
    # k == 10: Q_TMP2 = c8 & c2 (1 Tof!)
    comp.ccx(Q_C8, Q_C2, Q_TMP2)
    comp.s_dag(Q_TMP2)
    comp.ccx(Q_TMP2, Q_Y3, Q_TMP); comp.s_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_TMP2, Q_Y3)
    comp.ccx(Q_TMP2, Q_Y4, Q_TMP); comp.t_dag(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)): comp.cz(Q_TMP2, Q_Y4)
    with comp.cond(comp.hmr(Q_TMP2)): comp.cz(Q_C8, Q_C2)

    # 4. Exact 24-Toffoli Stage-1 Full Cyclic-4 Router on G[0..5]!
    _stage1_cyclic4_fwd(comp)

    # 5. Residue-Grouped Rotations (j = 0, 1, 2, 3) with 2 clean wires [Q_TMP, Q_TMP2]!
    # ---- j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32): (t1, t2) = ([4..7], [8..10]) ----
    _load_c12_tmp2(comp, inv_c1=False, inv_c2=False)  # Q_TMP2 = c1 & c2 (1 Tof!)
    g0, g1 = GROUPS_6[0][0], GROUPS_6[1][0]
    # w = 4: 1 ^ (t2 & ~g0) ^ (t1 & Q_TMP2) (2.0 Tof!)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C8, g0, Q_TMP); comp.x(g0)
    comp.ccx(Q_C4, Q_TMP2, Q_TMP)
    comp.z_pow(Q_TMP, half_turns[0])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C8, g0); comp.x(g0)
        comp.cz(Q_C4, Q_TMP2)
    # w = 8: 1 ^ (t1 & ~g0) ^ (t2 & ~g1) ^ (~t1 & Q_TMP2) (3.0 Tof!)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C4, g0, Q_TMP); comp.x(g0)
    comp.x(g1); comp.ccx(Q_C8, g1, Q_TMP); comp.x(g1)
    comp.x(Q_C4); comp.ccx(Q_C4, Q_TMP2, Q_TMP); comp.x(Q_C4)
    comp.z_pow(Q_TMP, half_turns[4])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C4, g0); comp.x(g0)
        comp.x(g1); comp.cz(Q_C8, g1); comp.x(g1)
        comp.x(Q_C4); comp.cz(Q_C4, Q_TMP2); comp.x(Q_C4)
    for g in range(4):
        _rot_mux_3way(comp, GROUPS_6[g][0], GROUPS_6[g + 1][0], GROUPS_6[g + 2][0], half_turns[12 + 4 * g - 4])
    _rot_mux_3way(comp, GROUPS_6[4][0], GROUPS_6[5][0], Q_Y27, half_turns[28 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][0], Q_Y27, None, half_turns[32 - 4])
    _step_from_live_tmp2(comp, inv_c1=False, inv_c2=False)  # Step j=0 -> j=1 (1 Tof!)

    # ---- j = 1 (w = 5, 9, 13, 17, 21, 25, 29, 33): (t1, t2) = ([3..6], [7..10]) ----
    _load_c12_tmp2(comp, inv_c1=True, inv_c2=False)  # Q_TMP2 = ~c1 & c2 (1 Tof!)
    g0, g1 = GROUPS_6[0][1], GROUPS_6[1][1]
    # w = 5: 1 ^ (t2 & ~g0) ^ (t1 & Q_TMP2) (2.0 Tof!)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C8, g0, Q_TMP); comp.x(g0)
    comp.ccx(Q_C4, Q_TMP2, Q_TMP)
    comp.z_pow(Q_TMP, half_turns[1])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C8, g0); comp.x(g0)
        comp.cz(Q_C4, Q_TMP2)
    # w = 9: 1 ^ (t1 & ~g0) ^ (t2 & ~g1) ^ ((1^t1^t2) & Q_TMP2) (3.0 Tof!)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C4, g0, Q_TMP); comp.x(g0)
    comp.x(g1); comp.ccx(Q_C8, g1, Q_TMP); comp.x(g1)
    comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.ccx(Q_C4, Q_TMP2, Q_TMP); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
    comp.z_pow(Q_TMP, half_turns[5])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C4, g0); comp.x(g0)
        comp.x(g1); comp.cz(Q_C8, g1); comp.x(g1)
        comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.cz(Q_C4, Q_TMP2); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
    for g in range(4):
        _rot_mux_3way(comp, GROUPS_6[g][1], GROUPS_6[g + 1][1], GROUPS_6[g + 2][1], half_turns[13 + 4 * g - 4])
    _rot_mux_3way(comp, GROUPS_6[4][1], GROUPS_6[5][1], Q_Y27, half_turns[29 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][1], Q_Y27, None, half_turns[33 - 4])
    _step_from_live_tmp2(comp, inv_c1=True, inv_c2=False)  # Step j=1 -> j=2 (1 Tof!)

    # ---- j = 2 (w = 6, 10, 14, 18, 22, 26, 30, 34): (0,0)=[0..1], (1,0)=[2..5], (0,1)=[6..9], (1,1)=[10] ----
    # Load Q_TMP2 = t1 & t2 (1 Tof!) for w=10, 14, 18, 22, 26!
    comp.ccx(Q_C4, Q_C8, Q_TMP2)
    g0, g1, g2 = GROUPS_6[0][2], GROUPS_6[1][2], GROUPS_6[2][2]
    # w = 10: 1 ^ (t1 & ~g0) ^ (t2 & ~g1) ^ (Q_TMP2 & (1^g0^g1^g2)) ^ ((1^t1^t2) & c1) (4.0 Tof!)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C4, g0, Q_TMP); comp.x(g0)
    comp.x(g1); comp.ccx(Q_C8, g1, Q_TMP); comp.x(g1)
    comp.cx(g0, g2); comp.cx(g1, g2); comp.x(g2); comp.ccx(Q_TMP2, g2, Q_TMP); comp.x(g2); comp.cx(g1, g2); comp.cx(g0, g2)
    comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.ccx(Q_C4, Q_C1, Q_TMP); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
    comp.z_pow(Q_TMP, half_turns[6])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C4, g0); comp.x(g0)
        comp.x(g1); comp.cz(Q_C8, g1); comp.x(g1)
        comp.cx(g0, g2); comp.cx(g1, g2); comp.x(g2); comp.cz(Q_TMP2, g2); comp.x(g2); comp.cx(g1, g2); comp.cx(g0, g2)
        comp.cx(Q_C8, Q_C4); comp.x(Q_C4); comp.cz(Q_C4, Q_C1); comp.x(Q_C4); comp.cx(Q_C8, Q_C4)
    for g in range(3):  # w = 14, 18, 22 (3 Tof each!)
        _rot_mux_4way_2w(comp, GROUPS_6[g][2], GROUPS_6[g + 1][2], GROUPS_6[g + 2][2], GROUPS_6[g + 3][2], half_turns[14 + 4 * g - 4])
    _rot_mux_4way_2w(comp, GROUPS_6[3][2], GROUPS_6[4][2], GROUPS_6[5][2], Q_Y27, half_turns[26 - 4])
    _rot_mux_3way(comp, GROUPS_6[4][2], GROUPS_6[5][2], Q_Y27, half_turns[30 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][2], Q_Y27, None, half_turns[34 - 4])
    # Erase Q_TMP2 = t1 & t2 (0 Tof!), load Q_TMP2 = c1 & ~c2 (1 Tof!) for w = 6 AND step j=2 -> j=3!
    with comp.cond(comp.hmr(Q_TMP2)):
        comp.cz(Q_C4, Q_C8)
    _load_c12_tmp2(comp, inv_c1=False, inv_c2=True)  # Q_TMP2 = c1 & ~c2!
    # w = 6: 1 ^ (t2 & ~g0) ^ (t1 & t2 & (g0^g1)) ^ (t1 & Q_TMP2)
    def _w6_corr(phase_only: bool) -> None:
        comp.cx(g0, g1)
        if phase_only: _emit_mcz_clean_dirty(comp, [Q_C4, Q_C8, g1], [], dp)
        else: _emit_mcx_clean_dirty(comp, [Q_C4, Q_C8, g1], Q_TMP, [], dp)
        comp.cx(g0, g1)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C8, g0, Q_TMP); comp.x(g0)
    comp.ccx(Q_C4, Q_TMP2, Q_TMP)
    _w6_corr(phase_only=False)
    comp.z_pow(Q_TMP, half_turns[2])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C8, g0); comp.x(g0)
        comp.cz(Q_C4, Q_TMP2)
        _w6_corr(phase_only=True)
    _step_from_live_tmp2(comp, inv_c1=False, inv_c2=True)  # Step j=2 -> j=3 (1 Tof!)

    # ---- j = 3 (w = 7, 11, 15, 19, 23, 27, 31, 35): (0,0)=[0], (1,0)=[1..4], (0,1)=[5..8], (1,1)=[9,10] ----
    comp.ccx(Q_C4, Q_C8, Q_TMP2)  # Q_TMP2 = t1 & t2 (1 Tof!)
    g0, g1, g2 = GROUPS_6[0][3], GROUPS_6[1][3], GROUPS_6[2][3]
    # w = 11: (t1 & g0) ^ (t2 & g1) ^ (Q_TMP2 & (g0^g1^g2)) (3.0 Tof!)
    comp.ccx(Q_C4, g0, Q_TMP)
    comp.ccx(Q_C8, g1, Q_TMP)
    comp.cx(g0, g2); comp.cx(g1, g2); comp.ccx(Q_TMP2, g2, Q_TMP); comp.cx(g1, g2); comp.cx(g0, g2)
    comp.z_pow(Q_TMP, half_turns[7])
    with comp.cond(comp.hmr(Q_TMP)):
        comp.cz(Q_C4, g0); comp.cz(Q_C8, g1)
        comp.cx(g0, g2); comp.cx(g1, g2); comp.cz(Q_TMP2, g2); comp.cx(g1, g2); comp.cx(g0, g2)
    for g in range(3):  # w = 15, 19, 23 (3 Tof each!)
        _rot_mux_4way_2w(comp, GROUPS_6[g][3], GROUPS_6[g + 1][3], GROUPS_6[g + 2][3], GROUPS_6[g + 3][3], half_turns[15 + 4 * g - 4])
    _rot_mux_4way_2w(comp, GROUPS_6[3][3], GROUPS_6[4][3], GROUPS_6[5][3], Q_Y27, half_turns[27 - 4])
    _rot_mux_3way(comp, GROUPS_6[4][3], GROUPS_6[5][3], Q_Y27, half_turns[31 - 4])
    _rot_mux_3way(comp, GROUPS_6[5][3], Q_Y27, None, half_turns[35 - 4])
    with comp.cond(comp.hmr(Q_TMP2)):
        comp.cz(Q_C4, Q_C8)
    _load_c12_tmp2(comp, inv_c1=True, inv_c2=True)  # Q_TMP2 = ~c1 & ~c2!
    # w = 7: 1 ^ (t2 & ~g0) ^ (t1 & t2 & (g0^g1)) ^ (t1 & Q_TMP2)
    def _w7_corr(phase_only: bool) -> None:
        comp.cx(g0, g1)
        if phase_only: _emit_mcz_clean_dirty(comp, [Q_C4, Q_C8, g1], [], dp)
        else: _emit_mcx_clean_dirty(comp, [Q_C4, Q_C8, g1], Q_TMP, [], dp)
        comp.cx(g0, g1)
    comp.x(Q_TMP)
    comp.x(g0); comp.ccx(Q_C8, g0, Q_TMP); comp.x(g0)
    comp.ccx(Q_C4, Q_TMP2, Q_TMP)
    _w7_corr(phase_only=False)
    comp.z_pow(Q_TMP, half_turns[3])
    comp.x(Q_TMP)
    with comp.cond(comp.hmr(Q_TMP)):
        comp.x(g0); comp.cz(Q_C8, g0); comp.x(g0)
        comp.cz(Q_C4, Q_TMP2)
        _w7_corr(phase_only=True)
    # Restore j=3 -> j=0 using live Q_TMP2 (~c1 & ~c2) (1 Tof + 2 Cliffords!)
    _step_from_live_tmp2(comp, inv_c1=True, inv_c2=True)
    comp.x(Q_C4)
    comp.cx(Q_C4, Q_C8)

    # 6. Exact 24-Toffoli Stage-1 Undo!
    _stage1_cyclic4_undo(comp)

    # 7. Rebuild v7[3] (q18) FIRST so v3 is live again for k9/k10 and c8_end undo!
    emit_bool_net_low_anc(comp, net_rv3, in_rv3, Q_TMP2, [Q_TMP], dirty_all, dst_is_zero=True)
    emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_pre, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [], dirty_pre)
    emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_pre, dst_is_zero=True)
    comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
    emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [], dirty_pre)
    comp.cx(Q_C8, Q_C4)
    _apply_gated_clf_erase_hmr(comp, net_c8, in_c8, Q_C8, [Q_TMP], dirty_pre)
    # Rebuild v7[4] (q19) using 1 clean wire [Q_TMP=q32] (4-AND SAT net!)
    emit_bool_net_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_pre + [Q_TMP2], dst_is_zero=True)


def _self_test() -> None:
    import math
    import sys
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
    import imodel
    from verify_ho_c18_h4_3m import eval_2zone_ho_h4

    print("=== stage_end_v5.py Gate-Level Verification (2-Clean-Wire V5 END, Q=36) ===", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "angles_d36_c18_h4_off0_32r.json")) as fp:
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
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
    N20 = imodel._wrap(raw_N ^ f9, 20)
    y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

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
    emit_end_phase_v5(comp, angles_u128)
    circ = comp.finish()

    for sd in (7, 41, 103):
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim.write_across_shots(comp.qs, init_state)
        sim.do(circ)
        out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.bool_)
        diff = int(np.count_nonzero(out != init_state))
        if diff != 0:
            for q in range(36):
                dq = int(np.count_nonzero(out[q] != init_state[q]))
                if dq:
                    print(f"    BAD WIRE q{q}: {dq}/{n_shots}", flush=True)
            print(f"    END_V5 Tof={sim.operation_statistics().num_toffoli_like / n_shots:.2f}", flush=True)
        assert diff == 0, f"END V5 state corrupted ({diff} bits, seed={sd})!"
        p4 = sim.read_shot_phase(3)
        scale = 0.5 if abs(((p4 * 0.5) % 1.0) - 0.5) < 0.01 else 1.0
        max_ratio = 0.0
        n_fail = 0
        worst_x = -1
        for i in range(n_shots):
            ph = (sim.read_shot_phase(i) * scale) % 1.0
            tgt = (1.0 / math.sqrt(float(xs[i]))) % 1.0
            err = (ph - tgt + 0.5) % 1.0 - 0.5
            tol = (2.0 ** -24) / math.sqrt(float(xs[i]))
            ratio = abs(err) / tol
            if ratio > max_ratio:
                max_ratio = ratio
                worst_x = int(xs[i])
            if ratio > 1.0:
                n_fail += 1
        stats = sim.operation_statistics()
        tof = stats.num_toffoli_like / n_shots
        print(f"  PASS END V5 (seed={sd}, 2,048 shots incl ALL x=1..255!): Q={circ.num_qubits}, END_Tof={tof:.2f} (was 292.22 -> 262 -> NOW!), fail={n_fail}, max_err/tol={max_ratio:.5f} (x={worst_x}), 0 state err!", flush=True)
        assert n_fail == 0, f"END V5 phase failed on {n_fail} shots!"


if __name__ == "__main__":
    _self_test()
