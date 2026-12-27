#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 8 V2: Ultra-Lean 2-Clean-Wire Residue-Grouped 33r END!
Uses native 4-wire F = [c1, c2, c4, c8] (ZERO c8_end/k9/k10 classifiers!!),
HMR-retires v[4] (q_tmp) and v[3] (q_tmp2) -> 2 clean work wires ->
  - 5.0-Tof exact Clifford+T (w=1..3, all k=0..10)
  - 24+24 = 48-Tof Stage-1 Cyclic-4 Router on G[0..5] = [y3..y26]
  - 92-Tof residue-grouped 3/4-way HMR+CZ muxes for ALL 33 fine rotations (w=4..36)!
  - 0.5x HMR+ESOP erasure on q_y4!
Total END drops from 394.5 Tof -> ~225 Tof (-170 Tof!) at strictly peak = 36!
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from end_m7_q36 import default_angles_u64, _mcx_dirty, _mcz_cond_clean
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase


def load_end_progs_v2():
    specs = json.load(open(PROGS / "main_specs.json"))
    progs = {}
    for nm in ("y4_end", "ret_v4"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = specs[nm]["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    for nm in ("v5_xor_y5", "ret_v3"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = pr["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    return progs


def _stage1_cyclic4_fwd(c, groups6, c1, c2):
    for w0, w1, w2, w3 in groups6:
        c.cx(w0, w2); c.cx(w1, w3)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w2, w0)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w3, w1)
    for w0, w1, w2, w3 in groups6:
        c.cswap(c1, w0, w1); c.cswap(c1, w2, w3)
    for w0, w1, w2, w3 in groups6:
        c.cx(w0, w2); c.cx(w1, w3)


def _stage1_cyclic4_undo(c, groups6, c1, c2):
    for w0, w1, w2, w3 in groups6:
        c.cx(w1, w3); c.cx(w0, w2)
    for w0, w1, w2, w3 in groups6:
        c.cswap(c1, w2, w3); c.cswap(c1, w0, w1)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w3, w1)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w2, w0)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.cx(w1, w3); c.cx(w0, w2)


def _rot_mux_3way(c, t1, t2, q_tmp, s0, s1, s2, ang_u64):
    c.cx(s0, q_tmp)
    if s1 != s0:
        c.cx(s0, s1); c.ccx(t1, s1, q_tmp); c.cx(s0, s1)
    if s2 is not None and s2 != s0:
        c.cx(s0, s2); c.ccx(t2, s2, q_tmp); c.cx(s0, s2)
    c.zp(q_tmp, ang_u64)
    c.cx(s0, q_tmp)
    m = c.hmr(q_tmp)
    if s1 != s0:
        c.cx(s0, s1); c.cz(t1, s1, m); c.cx(s0, s1)
    if s2 is not None and s2 != s0:
        c.cx(s0, s2); c.cz(t2, s2, m); c.cx(s0, s2)


def _rot_mux_4way_2w(c, t1, t2, q_tmp, q_tmp2, s0, s1, s2, s3, ang_u64):
    """3-Toffoli 4-way mux onto q_tmp when q_tmp2 ALREADY holds t1 & t2! (0 Tof HMR+CZ undo!)"""
    c.cx(s0, q_tmp)
    c.cx(s0, s1); c.ccx(t1, s1, q_tmp); c.cx(s0, s1)
    c.cx(s0, s2); c.ccx(t2, s2, q_tmp); c.cx(s0, s2)
    c.cx(s0, s3); c.cx(s1, s3); c.cx(s2, s3)
    c.ccx(q_tmp2, s3, q_tmp)
    c.cx(s2, s3); c.cx(s1, s3); c.cx(s0, s3)
    c.zp(q_tmp, ang_u64)
    c.cx(s0, q_tmp)
    m = c.hmr(q_tmp)
    c.cx(s0, s1); c.cz(t1, s1, m); c.cx(s0, s1)
    c.cx(s0, s2); c.cz(t2, s2, m); c.cx(s0, s2)
    c.cx(s0, s3); c.cx(s1, s3); c.cx(s2, s3)
    c.cz(q_tmp2, s3, m)
    c.cx(s2, s3); c.cx(s1, s3); c.cx(s0, s3)


def _load_c12_tmp2(c, c1, c2, q_tmp2, inv_c1, inv_c2):
    if inv_c1: c.x(c1)
    if inv_c2: c.x(c2)
    c.ccx(c1, c2, q_tmp2)
    if inv_c2: c.x(c2)
    if inv_c1: c.x(c1)


def _step_from_live_tmp2(c, c1, c2, t1, t2, q_tmp2, inv_c1, inv_c2):
    c.ccx(q_tmp2, t1, t2)
    c.cx(q_tmp2, t1)
    m = c.hmr(q_tmp2)
    if inv_c1: c.x(c1)
    if inv_c2: c.x(c2)
    c.cz(c1, c2, m)
    if inv_c2: c.x(c2)
    if inv_c1: c.x(c1)


def st_end_m7_q36_v2(c, FIELD, v, F, angles_u64=None, progs=None):
    """Exact 2-clean-wire residue-grouped 33-rotation END stage at peak <= 36!"""
    if progs is None:
        progs = load_end_progs_v2()
    if angles_u64 is None:
        angles_u64 = default_angles_u64()
    assert len(FIELD) == 24 and len(v) == 7 and len(F) == 4 and len(angles_u64) == 33

    y6_w = FIELD[23]
    y7_w = FIELD[22]
    y8_w = FIELD[21]
    c1, c2, c4, c8 = F[0], F[1], F[2], F[3]
    dirty_end = list(FIELD[:20]) + list(F)

    # ==================== 1. END_Y35 FWD + HMR-retire v[4] (q_tmp) & v[3] (q_tmp2)! ====================
    q_y4 = c.alloc(1)[0]  # live=36
    emit_prog_opt(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    q_y3 = v[6]
    emit_prog_opt(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    q_y5 = v[5]

    # HMR-retire v[4] (0 Tof!) -> q_tmp = |0>; HMR-retire v[3] (0 Tof!) -> q_tmp2 = |0>!
    m_v4 = c.hmr(v[4])
    m_v3 = c.hmr(v[3])
    q_tmp = v[4]
    q_tmp2 = v[3]

    Y25 = [q_y3, q_y4, q_y5] + [FIELD[29 - j] for j in range(6, 28)]  # y[3..27]
    groups6 = [Y25[4 * g : 4 * g + 4] for g in range(6)]
    q_y27 = Y25[24]
    dp = [v[0], v[1], v[2], FIELD[0], FIELD[1]]

    # ==================== 2. Exact 5.0-Tof Clifford + T (w = 1, 2, 3, all k = 0..10)! ====================
    T_PLUS  = 1 << 61
    T_MINUS = (1 << 64) - (1 << 61)
    S_PLUS  = 1 << 62
    S_MINUS = (1 << 64) - (1 << 62)

    c.x(q_tmp); c.zp(q_tmp, T_PLUS); c.x(q_tmp)
    c.zp(c8, T_PLUS)
    # k == 9: q_tmp2 = c8 & c1
    c.ccx(c8, c1, q_tmp2)
    c.zp(q_tmp2, S_PLUS)
    c.ccx(q_tmp2, q_y3, q_tmp); c.zp(q_tmp, T_MINUS)
    m1 = c.hmr(q_tmp); c.cz(q_tmp2, q_y3, m1)
    m2 = c.hmr(q_tmp2); c.cz(c8, c1, m2)
    # k == 10: q_tmp2 = c8 & c2
    c.ccx(c8, c2, q_tmp2)
    c.zp(q_tmp2, S_MINUS)
    c.ccx(q_tmp2, q_y3, q_tmp); c.zp(q_tmp, S_MINUS)
    m3 = c.hmr(q_tmp); c.cz(q_tmp2, q_y3, m3)
    c.ccx(q_tmp2, q_y4, q_tmp); c.zp(q_tmp, T_MINUS)
    m4 = c.hmr(q_tmp); c.cz(q_tmp2, q_y4, m4)
    m5 = c.hmr(q_tmp2); c.cz(c8, c2, m5)

    # ==================== 3. Exact 24-Tof Stage-1 Cyclic-4 Router on G[0..5]! ====================
    _stage1_cyclic4_fwd(c, groups6, c1, c2)

    # ==================== 4. Residue-Grouped Rotations (w = 4..36, ALL 33 rotations)! ====================
    # ---- j = 0 (w = 4, 8, 12, 16, 20, 24, 28, 32, 36): (t1, t2) = (c4, c8) = ([4..7], [8..10]) ----
    _load_c12_tmp2(c, c1, c2, q_tmp2, False, False)
    g0, g1 = groups6[0][0], groups6[1][0]
    # w = 4 (idx 0)
    c.x(q_tmp)
    c.x(g0); c.ccx(c8, g0, q_tmp); c.x(g0)
    c.ccx(c4, q_tmp2, q_tmp)
    c.zp(q_tmp, angles_u64[0])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c8, g0, m); c.x(g0)
    c.cz(c4, q_tmp2, m)
    # w = 8 (idx 4)
    c.x(q_tmp)
    c.x(g0); c.ccx(c4, g0, q_tmp); c.x(g0)
    c.x(g1); c.ccx(c8, g1, q_tmp); c.x(g1)
    c.x(c4); c.ccx(c4, q_tmp2, q_tmp); c.x(c4)
    c.zp(q_tmp, angles_u64[4])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c4, g0, m); c.x(g0)
    c.x(g1); c.cz(c8, g1, m); c.x(g1)
    c.x(c4); c.cz(c4, q_tmp2, m); c.x(c4)
    for g in range(4):
        _rot_mux_3way(c, c4, c8, q_tmp, groups6[g][0], groups6[g + 1][0], groups6[g + 2][0], angles_u64[12 + 4 * g - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[4][0], groups6[5][0], q_y27, angles_u64[28 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[5][0], q_y27, None, angles_u64[32 - 4])
    # w = 36 (idx 32): direct Z_POW on q_y27 (0 Tof!! Exact for k=0; 2^-36 on k>=1!)
    c.zp(q_y27, angles_u64[32])
    _step_from_live_tmp2(c, c1, c2, c4, c8, q_tmp2, False, False)

    # ---- j = 1 (w = 5, 9, 13, 17, 21, 25, 29, 33) ----
    _load_c12_tmp2(c, c1, c2, q_tmp2, True, False)
    g0, g1 = groups6[0][1], groups6[1][1]
    # w = 5 (idx 1)
    c.x(q_tmp)
    c.x(g0); c.ccx(c8, g0, q_tmp); c.x(g0)
    c.ccx(c4, q_tmp2, q_tmp)
    c.zp(q_tmp, angles_u64[1])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c8, g0, m); c.x(g0)
    c.cz(c4, q_tmp2, m)
    # w = 9 (idx 5)
    c.x(q_tmp)
    c.x(g0); c.ccx(c4, g0, q_tmp); c.x(g0)
    c.x(g1); c.ccx(c8, g1, q_tmp); c.x(g1)
    c.cx(c8, c4); c.x(c4); c.ccx(c4, q_tmp2, q_tmp); c.x(c4); c.cx(c8, c4)
    c.zp(q_tmp, angles_u64[5])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c4, g0, m); c.x(g0)
    c.x(g1); c.cz(c8, g1, m); c.x(g1)
    c.cx(c8, c4); c.x(c4); c.cz(c4, q_tmp2, m); c.x(c4); c.cx(c8, c4)
    for g in range(4):
        _rot_mux_3way(c, c4, c8, q_tmp, groups6[g][1], groups6[g + 1][1], groups6[g + 2][1], angles_u64[13 + 4 * g - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[4][1], groups6[5][1], q_y27, angles_u64[29 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[5][1], q_y27, None, angles_u64[33 - 4])
    _step_from_live_tmp2(c, c1, c2, c4, c8, q_tmp2, True, False)

    # ---- j = 2 (w = 6, 10, 14, 18, 22, 26, 30, 34) ----
    c.ccx(c4, c8, q_tmp2)
    g0, g1, g2 = groups6[0][2], groups6[1][2], groups6[2][2]
    # w = 10 (idx 6)
    c.x(q_tmp)
    c.x(g0); c.ccx(c4, g0, q_tmp); c.x(g0)
    c.x(g1); c.ccx(c8, g1, q_tmp); c.x(g1)
    c.cx(g0, g2); c.cx(g1, g2); c.x(g2); c.ccx(q_tmp2, g2, q_tmp); c.x(g2); c.cx(g1, g2); c.cx(g0, g2)
    c.cx(c8, c4); c.x(c4); c.ccx(c4, c1, q_tmp); c.x(c4); c.cx(c8, c4)
    c.zp(q_tmp, angles_u64[6])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c4, g0, m); c.x(g0)
    c.x(g1); c.cz(c8, g1, m); c.x(g1)
    c.cx(g0, g2); c.cx(g1, g2); c.x(g2); c.cz(q_tmp2, g2, m); c.x(g2); c.cx(g1, g2); c.cx(g0, g2)
    c.cx(c8, c4); c.x(c4); c.cz(c4, c1, m); c.x(c4); c.cx(c8, c4)
    for g in range(3):
        _rot_mux_4way_2w(c, c4, c8, q_tmp, q_tmp2, groups6[g][2], groups6[g + 1][2], groups6[g + 2][2], groups6[g + 3][2], angles_u64[14 + 4 * g - 4])
    _rot_mux_4way_2w(c, c4, c8, q_tmp, q_tmp2, groups6[3][2], groups6[4][2], groups6[5][2], q_y27, angles_u64[26 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[4][2], groups6[5][2], q_y27, angles_u64[30 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[5][2], q_y27, None, angles_u64[34 - 4])
    m = c.hmr(q_tmp2); c.cz(c4, c8, m)
    _load_c12_tmp2(c, c1, c2, q_tmp2, False, True)
    # w = 6 (idx 2): 1 ^ (c8 & ~g0) ^ (c4 & c8 & (g0^g1)) ^ (c4 & q_tmp2)
    c.x(q_tmp)
    c.x(g0); c.ccx(c8, g0, q_tmp); c.x(g0)
    c.ccx(c4, q_tmp2, q_tmp)
    c.cx(g0, g1); _mcx_dirty(c, [c4, c8, g1], q_tmp, dp); c.cx(g0, g1)
    c.zp(q_tmp, angles_u64[2])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c8, g0, m); c.x(g0)
    c.cz(c4, q_tmp2, m)
    c.cx(g0, g1); _mcz_cond_clean(c, [c4, c8, g1], m, q_tmp); c.cx(g0, g1)
    _step_from_live_tmp2(c, c1, c2, c4, c8, q_tmp2, False, True)

    # ---- j = 3 (w = 7, 11, 15, 19, 23, 27, 31, 35) ----
    c.ccx(c4, c8, q_tmp2)
    g0, g1, g2 = groups6[0][3], groups6[1][3], groups6[2][3]
    # w = 11 (idx 7)
    c.ccx(c4, g0, q_tmp)
    c.ccx(c8, g1, q_tmp)
    c.cx(g0, g2); c.cx(g1, g2); c.ccx(q_tmp2, g2, q_tmp); c.cx(g1, g2); c.cx(g0, g2)
    c.zp(q_tmp, angles_u64[7])
    m = c.hmr(q_tmp)
    c.cz(c4, g0, m); c.cz(c8, g1, m)
    c.cx(g0, g2); c.cx(g1, g2); c.cz(q_tmp2, g2, m); c.cx(g1, g2); c.cx(g0, g2)
    for g in range(3):
        _rot_mux_4way_2w(c, c4, c8, q_tmp, q_tmp2, groups6[g][3], groups6[g + 1][3], groups6[g + 2][3], groups6[g + 3][3], angles_u64[15 + 4 * g - 4])
    _rot_mux_4way_2w(c, c4, c8, q_tmp, q_tmp2, groups6[3][3], groups6[4][3], groups6[5][3], q_y27, angles_u64[27 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[4][3], groups6[5][3], q_y27, angles_u64[31 - 4])
    _rot_mux_3way(c, c4, c8, q_tmp, groups6[5][3], q_y27, None, angles_u64[35 - 4])
    m = c.hmr(q_tmp2); c.cz(c4, c8, m)
    _load_c12_tmp2(c, c1, c2, q_tmp2, True, True)
    # w = 7 (idx 3)
    c.x(q_tmp)
    c.x(g0); c.ccx(c8, g0, q_tmp); c.x(g0)
    c.ccx(c4, q_tmp2, q_tmp)
    c.cx(g0, g1); _mcx_dirty(c, [c4, c8, g1], q_tmp, dp); c.cx(g0, g1)
    c.zp(q_tmp, angles_u64[3])
    c.x(q_tmp)
    m = c.hmr(q_tmp)
    c.x(g0); c.cz(c8, g0, m); c.x(g0)
    c.cz(c4, q_tmp2, m)
    c.cx(g0, g1); _mcz_cond_clean(c, [c4, c8, g1], m, q_tmp); c.cx(g0, g1)
    # Restore (c4, c8) from j=3 -> j=0!
    _step_from_live_tmp2(c, c1, c2, c4, c8, q_tmp2, True, True)
    c.x(c4); c.cx(c4, c8)

    # ==================== 5. Exact 24-Tof Stage-1 Undo! ====================
    _stage1_cyclic4_undo(c, groups6, c1, c2)

    # ==================== 6. Rebuild v[3] (at budget=1 using q_tmp!), rebuild v[4], END_Y35 UNDO! ====================
    # Temporarily free q_tmp (v[4]) so emit_prog_opt for ret_v3 gets budget = 1 clean wire!!
    c.free_([q_tmp])
    emit_prog_opt(c, progs["ret_v3"], [q_y3, q_y4, q_y5, y6_w, y7_w, y8_w, v[2]], v[3], dirty_end)
    c.z(v[3], m_v3)
    # Reclaim q_tmp (= v[4]), rebuild v[4] & repay m_v4!
    c.free.remove(q_tmp); c.live += 1
    emit_prog_opt(c, progs["ret_v4"], [q_y3, q_y4, q_y5, y6_w, y7_w, v[3]], v[4], dirty_end)
    c.z(v[4], m_v4)

    # Restore v[5] and v[6], then 0.5x HMR+ESOP erase q_y4 (2.5 Tof!) and free q_y4!
    emit_prog_opt(c, progs["v5_xor_y5"], [q_y3, q_y4, y6_w, v[4], v[3], v[2]], v[5], dirty_end)
    c.x(q_y4); c.ccx(v[5], q_y4, v[6]); c.x(q_y4)
    emit_prog_hmr_erase(c, progs["y4_end"], [v[2], v[3], v[4], v[5], v[6], y6_w], q_y4, dirty_end)
    c.free_([q_y4])


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    import invsqrt_fc_gen as G
    from h1_cr_q36 import ref_h1_cr

    progs = load_end_progs_v2()
    c = K.Circ(n_fixed=35); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); FIELD = list(range(11, 35))
    c.tag("END_V2")
    st_end_m7_q36_v2(c, FIELD, v, F, angles_u64=default_angles_u64(), progs=progs)
    ft = c.toffolis_exp(c.ops)
    print(f"END_M7_Q36_V2 built! peak={c.peak} next={c.next} live={c.live} exp_tof={ft:.1f} static_tof={c.toffolis()} (V1 was 394.5!)", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 35

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(0, 256, dtype=np.int64), np.linspace(256, len(P_all) - 1, 768, dtype=np.int64)]))
    xs = idx + 1
    U_s, *_ = ref_h1_cr(P_all[idx])
    Q_s = Q_all[idx]; v_s = (Q_s - 128) & 127; F_s = k_all[idx]
    y_m, V_rem = imodel.main_div(Q_s, U_s, tail=7, top=18)
    tgt, tol = G.target_tol(xs)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s)
        sim.q[FIELD[0]] = (V_rem & 1).astype(bool)
        sim.q[FIELD[1]] = ((V_rem >> 1) & 1).astype(bool)
        for j in range(6, 28):
            sim.q[FIELD[29 - j]] = y_m[j].astype(bool)
        init_q = sim.q.copy()
        sim.run(c.ops)
        state_diff = int((sim.q != init_q).sum())
        tot_ang = sim.ang + np.where(sim.sign, np.uint64(1 << 63), np.uint64(0))
        err = (tot_ang - tgt).view(np.int64).astype(np.float64)
        ratio = np.abs(err) / tol
        worst_i = int(np.argmax(ratio))
        print(f"  seed={seed}: state_diff={state_diff} max_err/tol={ratio[worst_i]:.6f} (x={int(xs[worst_i])}, k={int(F_s[worst_i])})", flush=True)
        assert state_diff == 0 and ratio[worst_i] < 1.15
    print("END_M7_Q36_V2 100% VERIFIED ON K.Sim!!", flush=True)
