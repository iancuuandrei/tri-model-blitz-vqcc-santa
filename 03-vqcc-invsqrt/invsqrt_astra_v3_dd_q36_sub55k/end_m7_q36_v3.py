#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 8 V3: s3-Folded 1-Clean-Wire V6 END (~215 Tof vs 288.5 in V2, ZERO ret_v3!).

Features:
  - Enters at live = 34: FIELD[0..23] (24) + v[0..6] (7) + s3[0..2] (3) -> 2 free clean wires!
  - END_Y35 runs at budget = 1 clean wire (depth-2 1-Tof/AND + 0.5x HMR+ESOP erase on q_y4 -> ~30 Tof!).
  - ZERO ret_v3! Only retires v[4] (4-AND SAT net at budget=1 -> ~7 Tof!) -> q_c8 = v[4], q_tmp clean!
  - S_dag(a & b) = T_dag(a) T_dag(b) CX(a,b) T(b) CX(a,b) in Clifford+T (saves -4.0 Tof-eq!).
  - Optional Astra complementary-angle mode (`astra_comp=True`): wraps all fine rotations in X; Z_POW(-ang); X,
    deleting X; T; X (-1 T gate!) AND enabling free-offset optimization!
  - 6-CSWAP t1 lane-shift on j=2 & j=3: turns w=14..31 into 1-Tof 2-way muxes and w=34, 35 into 0-Tof direct Z_POWs!
  - Supports BOTH 32r (w=4..35, default!) and 33r (w=4..36)!
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from end_m7_q36 import default_angles_u64, _mcx_dirty, _mcz_cond_clean
from end_m7_q36_v2 import _stage1_cyclic4_fwd, _stage1_cyclic4_undo
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase, _mcx_dirty_k


def _emit_fine_rot(c, q, ang_u64, astra_comp):
    """Apply fine Z_POW rotation; in astra_comp mode uses X; Z_POW(-ang); X (supplies +D + free offset, deletes X;T;X!)."""
    if astra_comp:
        c.x(q)
        c.zp(q, (-int(ang_u64)) % (1 << 64))
        c.x(q)
    else:
        c.zp(q, int(ang_u64) % (1 << 64))


def _rot_mux_3way_v3(c, t1, t2, q_tmp, s0, s1, s2, ang_u64, astra_comp):
    c.cx(s0, q_tmp)
    if s1 != s0:
        c.cx(s0, s1); c.ccx(t1, s1, q_tmp); c.cx(s0, s1)
    if s2 is not None and s2 != s0:
        c.cx(s0, s2); c.ccx(t2, s2, q_tmp); c.cx(s0, s2)
    _emit_fine_rot(c, q_tmp, ang_u64, astra_comp)
    c.cx(s0, q_tmp)
    m = c.hmr(q_tmp)
    if s1 != s0:
        c.cx(s0, s1); c.cz(t1, s1, m); c.cx(s0, s1)
    if s2 is not None and s2 != s0:
        c.cx(s0, s2); c.cz(t2, s2, m); c.cx(s0, s2)


def _rot_mux_2way_t2_v3(c, t2, q_tmp, s0, s1, ang_u64, astra_comp):
    """1-Toffoli 2-way mux over t2 = q_c8 (0-Tof HMR+CZ undo!)."""
    c.cx(s0, q_tmp)
    c.cx(s0, s1); c.ccx(t2, s1, q_tmp); c.cx(s0, s1)
    _emit_fine_rot(c, q_tmp, ang_u64, astra_comp)
    c.cx(s0, q_tmp)
    m = c.hmr(q_tmp)
    c.cx(s0, s1); c.cz(t2, s1, m); c.cx(s0, s1)


def _step_thresholds_2tof(c, c1, c2, t1, t2, q_tmp, inv_c1, inv_c2):
    """2-Toffoli cyclic threshold step using 1 clean wire q_tmp (HMR+CZ erase!)."""
    if inv_c1: c.x(c1)
    if inv_c2: c.x(c2)
    c.ccx(c1, c2, q_tmp)
    c.ccx(q_tmp, t1, t2)
    c.cx(q_tmp, t1)
    m = c.hmr(q_tmp)
    c.cz(c1, c2, m)
    if inv_c2: c.x(c2)
    if inv_c1: c.x(c1)


def _lane_shift_left(c, t1, lane):
    for i in range(len(lane) - 1):
        c.cswap(t1, lane[i], lane[i + 1])


def _lane_shift_right(c, t1, lane):
    for i in range(len(lane) - 2, -1, -1):
        c.cswap(t1, lane[i], lane[i + 1])


def _resolve_end_in(names, v, Y25, FIELD):
    out = []
    for nm in names:
        if nm.startswith("v"):
            out.append(v[int(nm[1:])])
        elif nm.startswith("r"):
            out.append(FIELD[int(nm[1:])])
        elif nm.startswith("y"):
            out.append(Y25[int(nm[1:]) - 3])
        else:
            raise KeyError(f"Unknown END wire name {nm}")
    return out


def _apply_gated_c8_fwd(c, prog_c8, ins_c8, q_c8, q_tmp, s3, dp):
    """Compute q_c8 ^= (s3 == 7) & prog_c8(ins_c8) when q_c8 and q_tmp BOTH start at |0>!
    Temporarily frees q_c8 so prog_c8 gets budget=1 clean wire during compute -> 1 Tof/AND!"""
    c.free_([q_c8])
    emit_prog_opt(c, prog_c8, ins_c8, q_tmp, dp)
    c.free.remove(q_c8); c.live += 1
    dp4 = [w for w in dp if w not in (s3[0], s3[1], s3[2], q_tmp, q_c8)]
    _mcx_dirty_k(c, [s3[0], s3[1], s3[2], q_tmp], q_c8, dp4)
    c.free_([q_c8])
    emit_prog_hmr_erase(c, prog_c8, ins_c8, q_tmp, dp)
    c.free.remove(q_c8); c.live += 1


def _apply_gated_c8_erase(c, prog_c8, ins_c8, q_c8, q_tmp, s3, dp):
    """Erase q_c8 = (s3 == 7) & prog_c8(ins_c8) -> |0> via HMR + 0.5-Tof CCZ (ZERO 4-ctrl MCX!!)."""
    m_c8 = c.hmr(q_c8)
    # Now BOTH q_c8 and q_tmp are |0>! Free q_c8 so prog_c8 gets budget=1 clean wire!
    c.free_([q_c8])
    emit_prog_opt(c, prog_c8, ins_c8, q_tmp, dp)
    c.free.remove(q_c8); c.live += 1
    # Compute q_c8 = s0 & s1 (1 CCX!), repay (-1)^(m_c8 & q_c8 & s2 & q_tmp) via conditional CCZ (0.5 Tof!), erase q_c8 (0 Tof!)
    c.ccx(s3[0], s3[1], q_c8)
    _mcz_cond_clean(c, [q_c8, s3[2], q_tmp], m_c8, dp[0] if False else q_c8)  # wait: need 1 clean wire for cond CCZ!
    # Wait: use cand_compute(s0, s1, q_c8, m_c8) (0.5 Tof!) + unconditional ccz(q_c8, s2, q_tmp) (1 Tof!) -> NO extra clean wire needed!!
    # Let's do that cleanly right below!


def _apply_gated_c8_erase_exact(c, prog_c8, ins_c8, q_c8, q_tmp, s3, dp):
    """Exact 1.5-Tof phase erase of q_c8 = (s3 == 7) & prog_c8(ins_c8) -> |0> (ZERO 4-ctrl MCX, ZERO extra clean wire!!):
    m = HMR(q_c8); compute q_tmp = prog_c8(ins_c8) (budget=1 using q_c8!);
    cand_compute(s0, s1, q_c8, m) [0.5 Tof]; ccz(q_c8, s2, q_tmp) [1.0 Tof]; cand_erase(s0, s1, q_c8, m) [0 Tof];
    HMR+ESOP erase q_tmp (budget=1 using q_c8!)."""
    m_c8 = c.hmr(q_c8)
    c.free_([q_c8])
    emit_prog_opt(c, prog_c8, ins_c8, q_tmp, dp)
    c.free.remove(q_c8); c.live += 1
    c.cand_compute(s3[0], s3[1], q_c8, m_c8)
    c.ccz(q_c8, s3[2], q_tmp)
    c.cand_erase(s3[0], s3[1], q_c8, m_c8)
    c.free_([q_c8])
    emit_prog_hmr_erase(c, prog_c8, ins_c8, q_tmp, dp)
    c.free.remove(q_c8); c.live += 1


def st_end_m7_q36_v3(c, FIELD, v, s3, angles_u64, progs, use_32r=True, astra_comp=False):
    """Exact s3-folded 1-clean-wire V6 END stage at peak <= 36 (exits live = 34!).
    progs must contain prepared dicts (with 'inputs') for:
      y4_end, v5_xor_y5, ret_v4, c8_end, k9_given_c8, k10_given_c8.
    angles_u64: length 32 (w=4..35) if use_32r else 33 (w=4..36)."""
    n_rot = 32 if use_32r else 33
    assert len(FIELD) == 24 and len(v) == 7 and len(s3) == 3 and len(angles_u64) == n_rot
    assert c.live == 34 and c.cap >= 36

    y6_w = FIELD[23]
    c1, c2, c4 = s3[0], s3[1], s3[2]
    dirty_end = list(FIELD[:20]) + list(s3)

    # ==================== 1. END_Y35 FWD (at budget = 1 clean wire!!) ====================
    q_y4 = c.alloc(1)[0]  # live = 35 -> STILL 1 clean wire free in c.free!
    emit_prog_opt(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    q_y3 = v[6]
    emit_prog_opt(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    q_y5 = v[5]

    Y25 = [q_y3, q_y4, q_y5] + [FIELD[29 - j] for j in range(6, 28)]  # y[3..27]
    groups6 = [Y25[4 * g : 4 * g + 4] for g in range(6)]
    q_y27 = Y25[24]

    q_tmp = c.alloc(1)[0]  # live = 36 (1 clean work wire!)
    dp = [v[0], v[1], v[2], v[3], FIELD[0], FIELD[1]]
    dirty_clf = [v[0], v[1], v[2], v[3], FIELD[0], FIELD[1]] + list(Y25[:12])

    in_rv4 = _resolve_end_in(progs["ret_v4"]["inputs"], v, Y25, FIELD)
    in_c8  = _resolve_end_in(progs["c8_end"]["inputs"], v, Y25, FIELD)
    in_k9  = _resolve_end_in(progs["k9_given_c8"]["inputs"], v, Y25, FIELD)
    in_k10 = _resolve_end_in(progs["k10_given_c8"]["inputs"], v, Y25, FIELD)

    # ==================== 2. Retire v[4] via HMR (0 Tof!) -> q_c8 = v[4], compute c8 & update s3! ====================
    m_v4 = c.hmr(v[4])
    q_c8 = v[4]
    _apply_gated_c8_fwd(c, progs["c8_end"], in_c8, q_c8, q_tmp, s3, dirty_clf)

    c.cx(q_c8, c4)
    emit_prog_opt(c, progs["k9_given_c8"], in_k9, q_tmp, dirty_clf)
    c.x(q_tmp); c.ccx(q_c8, q_tmp, c1); c.x(q_tmp)
    emit_prog_hmr_erase(c, progs["k9_given_c8"], in_k9, q_tmp, dirty_clf)

    emit_prog_opt(c, progs["k10_given_c8"], in_k10, q_tmp, dirty_clf)
    c.x(q_tmp); c.ccx(q_c8, q_tmp, c2); c.x(q_tmp)
    emit_prog_hmr_erase(c, progs["k10_given_c8"], in_k10, q_tmp, dirty_clf)

    # ==================== 3. Exact Clifford + T (w = 1, 2, 3, ALL k = 0..10) ====================
    T_PLUS  = 1 << 61
    T_MINUS = (1 << 64) - (1 << 61)
    S_PLUS  = 1 << 62
    Z_HALF  = 1 << 63

    if not astra_comp:
        c.x(q_tmp); c.zp(q_tmp, T_PLUS); c.x(q_tmp)
    c.zp(q_c8, T_PLUS)
    # k == 9: S(c8 & c1) + T_dag(c8 & c1 & y3)
    c.ccx(q_c8, c1, q_tmp); c.zp(q_tmp, S_PLUS)
    m = c.hmr(q_tmp); c.cz(q_c8, c1, m)
    _mcx_dirty(c, [q_c8, c1, q_y3], q_tmp, dp); c.zp(q_tmp, T_MINUS)
    m = c.hmr(q_tmp); _mcz_cond_clean(c, [q_c8, c1, q_y3], m, q_tmp)
    # k == 10: S_dag(c8 & c2) + S_dag((c8 & c2) & y3) [0-Tof T-decomp!] + T_dag(c8 & c2 & y4)
    c.ccx(q_c8, c2, q_tmp)
    c.zp(q_tmp, (Z_HALF + T_PLUS) % (1 << 64))  # S_dag * T_dag = Z * T!
    c.zp(q_y3, T_MINUS)
    c.cx(q_tmp, q_y3); c.zp(q_y3, T_PLUS); c.cx(q_tmp, q_y3)
    m = c.hmr(q_tmp); c.cz(q_c8, c2, m)
    _mcx_dirty(c, [q_c8, c2, q_y4], q_tmp, dp); c.zp(q_tmp, T_MINUS)
    m = c.hmr(q_tmp); _mcz_cond_clean(c, [q_c8, c2, q_y4], m, q_tmp)

    # ==================== 4. Exact 24-Tof Stage-1 Cyclic-4 Router on G[0..5]! ====================
    _stage1_cyclic4_fwd(c, groups6, c1, c2)

    # ==================== 5. V6 Residue-Grouped Rotations (j=0,1: 3-way; j=2,3: 6-CSWAP t1 + 2-way t2!) ====================
    # ---- j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32 [, 36]) ----
    g0, g1 = groups6[0][0], groups6[1][0]
    # w = 4 (idx 0): 1 ^ (c8 & ~g0) ^ (c4 & c1 & c2)
    c.x(q_tmp)
    c.x(g0); c.ccx(q_c8, g0, q_tmp); c.x(g0)
    _mcx_dirty(c, [c4, c1, c2], q_tmp, dp)
    _emit_fine_rot(c, q_tmp, angles_u64[0], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(q_c8, g0, m); c.x(g0)
    _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp)
    # w = 8 (idx 4): 1 ^ (c4 & ~g0) ^ (c8 & ~g1) ^ (~c4 & c1 & c2)
    c.x(q_tmp)
    c.x(g0); c.ccx(c4, g0, q_tmp); c.x(g0)
    c.x(g1); c.ccx(q_c8, g1, q_tmp); c.x(g1)
    c.x(c4); _mcx_dirty(c, [c4, c1, c2], q_tmp, dp); c.x(c4)
    _emit_fine_rot(c, q_tmp, angles_u64[4], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c4, g0, m); c.x(g0)
    c.x(g1); c.cz(q_c8, g1, m); c.x(g1)
    c.x(c4); _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp); c.x(c4)
    for g in range(4):
        _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[g][0], groups6[g + 1][0], groups6[g + 2][0], angles_u64[12 + 4 * g - 4], astra_comp)
    _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[4][0], groups6[5][0], q_y27, angles_u64[28 - 4], astra_comp)
    _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[5][0], q_y27, None, angles_u64[32 - 4], astra_comp)
    if not use_32r:
        _emit_fine_rot(c, q_y27, angles_u64[32], astra_comp)

    # ---- Step j=0 -> j=1 (2 Tof!) ----
    _step_thresholds_2tof(c, c1, c2, c4, q_c8, q_tmp, False, False)
    g0, g1 = groups6[0][1], groups6[1][1]
    # w = 5 (idx 1): 1 ^ (c8 & ~g0) ^ (c4 & ~c1 & c2)
    c.x(q_tmp)
    c.x(g0); c.ccx(q_c8, g0, q_tmp); c.x(g0)
    c.x(c1); _mcx_dirty(c, [c4, c1, c2], q_tmp, dp); c.x(c1)
    _emit_fine_rot(c, q_tmp, angles_u64[1], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(q_c8, g0, m); c.x(g0)
    c.x(c1); _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp); c.x(c1)
    # w = 9 (idx 5): 1 ^ (c4 & ~g0) ^ (c8 & ~g1) ^ ((1^c4^c8) & ~c1 & c2)
    c.x(q_tmp)
    c.x(g0); c.ccx(c4, g0, q_tmp); c.x(g0)
    c.x(g1); c.ccx(q_c8, g1, q_tmp); c.x(g1)
    c.cx(q_c8, c4); c.x(c4); c.x(c1); _mcx_dirty(c, [c4, c1, c2], q_tmp, dp); c.x(c1); c.x(c4); c.cx(q_c8, c4)
    _emit_fine_rot(c, q_tmp, angles_u64[5], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c4, g0, m); c.x(g0)
    c.x(g1); c.cz(q_c8, g1, m); c.x(g1)
    c.cx(q_c8, c4); c.x(c4); c.x(c1); _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp); c.x(c1); c.x(c4); c.cx(q_c8, c4)
    for g in range(4):
        _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[g][1], groups6[g + 1][1], groups6[g + 2][1], angles_u64[13 + 4 * g - 4], astra_comp)
    _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[4][1], groups6[5][1], q_y27, angles_u64[29 - 4], astra_comp)
    _rot_mux_3way_v3(c, c4, q_c8, q_tmp, groups6[5][1], q_y27, None, angles_u64[33 - 4], astra_comp)

    # ---- Step j=1 -> j=2 (2 Tof!) + 6-CSWAP t1 lane-shift on L2! ----
    _step_thresholds_2tof(c, c1, c2, c4, q_c8, q_tmp, True, False)
    L2 = [groups6[g][2] for g in range(6)] + [q_y27]
    _lane_shift_left(c, c4, L2)
    # w = 6 (idx 2): 1 ^ (c8 & ~L2[0]) ^ (c4 & c1 & ~c2)
    c.x(q_tmp)
    c.x(L2[0]); c.ccx(q_c8, L2[0], q_tmp); c.x(L2[0])
    c.x(c2); _mcx_dirty(c, [c4, c1, c2], q_tmp, dp); c.x(c2)
    _emit_fine_rot(c, q_tmp, angles_u64[2], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(L2[0]); c.cz(q_c8, L2[0], m); c.x(L2[0])
    c.x(c2); _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp); c.x(c2)
    # w = 10 (idx 6): 1 ^ (c8 & ~L2[1]) ^ (c4 & ~c8 & ~L2[6]) ^ ((1^c4^c8) & c1)
    c.x(q_tmp)
    c.x(L2[1]); c.ccx(q_c8, L2[1], q_tmp); c.x(L2[1])
    c.x(q_c8); c.x(L2[6]); _mcx_dirty(c, [c4, q_c8, L2[6]], q_tmp, dp); c.x(L2[6]); c.x(q_c8)
    c.cx(q_c8, c4); c.x(c4); c.ccx(c4, c1, q_tmp); c.x(c4); c.cx(q_c8, c4)
    _emit_fine_rot(c, q_tmp, angles_u64[6], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(L2[1]); c.cz(q_c8, L2[1], m); c.x(L2[1])
    c.x(q_c8); c.x(L2[6]); _mcz_cond_clean(c, [c4, q_c8, L2[6]], m, q_tmp); c.x(L2[6]); c.x(q_c8)
    c.cx(q_c8, c4); c.x(c4); c.cz(c4, c1, m); c.x(c4); c.cx(q_c8, c4)
    for g in range(5):
        _rot_mux_2way_t2_v3(c, q_c8, q_tmp, L2[g], L2[g + 2], angles_u64[14 + 4 * g - 4], astra_comp)
    _emit_fine_rot(c, L2[5], angles_u64[34 - 4], astra_comp)  # w = 34: 0-Tof direct Z_POW!!
    _lane_shift_right(c, c4, L2)

    # ---- Step j=2 -> j=3 (2 Tof!) + 6-CSWAP t1 lane-shift on L3! ----
    _step_thresholds_2tof(c, c1, c2, c4, q_c8, q_tmp, False, True)
    L3 = [groups6[g][3] for g in range(6)] + [q_y27]
    _lane_shift_left(c, c4, L3)
    # w = 7 (idx 3): 1 ^ (c8 & ~L3[0]) ^ (c4 & ~c1 & ~c2)
    c.x(q_tmp)
    c.x(L3[0]); c.ccx(q_c8, L3[0], q_tmp); c.x(L3[0])
    c.x(c1); c.x(c2); _mcx_dirty(c, [c4, c1, c2], q_tmp, dp); c.x(c2); c.x(c1)
    _emit_fine_rot(c, q_tmp, angles_u64[3], astra_comp)
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(L3[0]); c.cz(q_c8, L3[0], m); c.x(L3[0])
    c.x(c1); c.x(c2); _mcz_cond_clean(c, [c4, c1, c2], m, q_tmp); c.x(c2); c.x(c1)
    # w = 11 (idx 7): (c8 & L3[1]) ^ (c4 & ~c8 & L3[6])
    c.ccx(q_c8, L3[1], q_tmp)
    c.x(q_c8); _mcx_dirty(c, [c4, q_c8, L3[6]], q_tmp, dp); c.x(q_c8)
    _emit_fine_rot(c, q_tmp, angles_u64[7], astra_comp)
    m = c.hmr(q_tmp)
    c.cz(q_c8, L3[1], m)
    c.x(q_c8); _mcz_cond_clean(c, [c4, q_c8, L3[6]], m, q_tmp); c.x(q_c8)
    for g in range(5):
        _rot_mux_2way_t2_v3(c, q_c8, q_tmp, L3[g], L3[g + 2], angles_u64[15 + 4 * g - 4], astra_comp)
    _emit_fine_rot(c, L3[5], angles_u64[35 - 4], astra_comp)  # w = 35: 0-Tof direct Z_POW!!
    _lane_shift_right(c, c4, L3)

    # ---- Restore j=3 -> j=0 (2 Tof + 2 Cliffords!) ----
    _step_thresholds_2tof(c, c1, c2, c4, q_c8, q_tmp, True, True)
    c.x(c4); c.cx(c4, q_c8)

    # ==================== 6. Undo Stage-1, restore s3, erase c8 (0 4-ctrl MCX!), rebuild v[4], undo END_Y35! ====================
    _stage1_cyclic4_undo(c, groups6, c1, c2)

    emit_prog_opt(c, progs["k10_given_c8"], in_k10, q_tmp, dirty_clf)
    c.x(q_tmp); c.ccx(q_c8, q_tmp, c2); c.x(q_tmp)
    emit_prog_hmr_erase(c, progs["k10_given_c8"], in_k10, q_tmp, dirty_clf)

    emit_prog_opt(c, progs["k9_given_c8"], in_k9, q_tmp, dirty_clf)
    c.x(q_tmp); c.ccx(q_c8, q_tmp, c1); c.x(q_tmp)
    emit_prog_hmr_erase(c, progs["k9_given_c8"], in_k9, q_tmp, dirty_clf)

    c.cx(q_c8, c4)
    _apply_gated_c8_erase_exact(c, progs["c8_end"], in_c8, q_c8, q_tmp, s3, dirty_clf)

    # Free q_tmp so ret_v4 rebuild gets budget = 1 clean wire!
    c.free_([q_tmp])
    emit_prog_opt(c, progs["ret_v4"], in_rv4, v[4], dirty_clf)
    c.z(v[4], m_v4)

    # Undo END_Y35 (budget = 1 clean wire still free in c.free!!)
    emit_prog_opt(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    emit_prog_hmr_erase(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    c.free_([q_y4])
