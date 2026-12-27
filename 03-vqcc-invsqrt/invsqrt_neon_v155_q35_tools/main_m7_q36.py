#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 Stage 7: 24-Wire MAIN Division (rows t=18..-7, exact imodel.main_div!)
with 0-clean Cuccaro on t=18..13 & t=-3..-5, y[6] retirement after t=13 (dropping live=35->34, C=2!),
and NW.block at C=2 on ALL full rows t=12..0 and tail rows t=-1,-2,-6 (plus 1-CCX t=-7)!

Entry: U[0..19] (20w), v[0..6] (7w), F[0..3] (4w) -> live=31, cap=36.
Exit:  FIELD[0..23] (24w: rem[0..1] + y[27..6]), v[0..6] (7w), F[0..3] (4w) -> live=35, peak=36!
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
import invsqrt_fc_narrow as NW
from h1_cr_q36 import emit_prog_1out, _reclaim


def load_main_progs():
    specs = json.load(open(PROGS / "main_specs.json"))
    names = ["y3_pre16", "y3_xor_y4_pre15", "y4_xor_y5_pre14", "y5_post14", "y6_v6_0", "y6_v6_1"]
    progs = {}
    for nm in names:
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        pr["inputs"] = specs[nm]["inputs"]
        progs[nm] = pr
    return progs


def _cuccaro_add_0clean(c, src_specs, tgt, cin=None, top_target=None):
    """Exact 0-clean-wire Cuccaro MAJ/UMA adder:
      - If cin is None: requires src_specs[0] == NW.ONE (carry out of bit 0 is tgt[0], sum bit 0 is ~tgt[0]).
      - If cin is an int qubit: bit 0 enters MAJ(cin, tgt[0], src[0]).
      - If top_target is None: top bit only computes sum (0 CCX).
      - If top_target is an int qubit: requires src_specs[-1] == NW.ONE; XORs carry-out into top_target (1 CCX).
    Each element of src_specs is NW.ONE, int wire, or ("inv", int wire). All qubit wires must be distinct.
    """
    n = len(tgt)
    assert len(src_specs) == n
    invs = []
    src_w = []
    for sp in src_specs:
        if sp == NW.ONE:
            src_w.append(NW.ONE)
        elif isinstance(sp, tuple) and sp[0] == "inv":
            invs.append(sp[1])
            src_w.append(sp[1])
        else:
            assert isinstance(sp, int)
            src_w.append(sp)

    for w in invs:
        c.x(w)

    if cin is None:
        assert src_w[0] == NW.ONE
        c_cur = tgt[0]
        start_i = 1
    else:
        assert isinstance(cin, int)
        c_cur = cin
        start_i = 0

    for i in range(start_i, n - 1):
        a = src_w[i]
        b = tgt[i]
        assert isinstance(a, int)
        c.cx(a, b)
        c.cx(a, c_cur)
        c.ccx(c_cur, b, a)
        c_cur = a

    # Top bit i = n - 1
    if top_target is None:
        c.cx(c_cur, tgt[n - 1])
        if src_w[n - 1] == NW.ONE:
            c.x(tgt[n - 1])
        else:
            c.cx(src_w[n - 1], tgt[n - 1])
    else:
        assert src_w[n - 1] == NW.ONE
        # Carry out of (c_cur, tgt[n-1], 1) is c_cur | tgt[n-1] = 1 ^ (~c_cur & ~tgt[n-1])
        c.x(c_cur); c.x(tgt[n - 1])
        c.ccx(c_cur, tgt[n - 1], top_target)
        c.x(top_target)
        c.x(tgt[n - 1]); c.x(c_cur)
        c.cx(c_cur, tgt[n - 1]); c.x(tgt[n - 1])

    # UMA unwind
    for i in range(n - 2, start_i - 1, -1):
        prev_c = cin if (i == start_i and cin is not None) else (tgt[0] if i == start_i else src_w[i - 1])
        a = src_w[i]
        b = tgt[i]
        c.ccx(prev_c, b, a)
        c.cx(a, prev_c)
        c.cx(prev_c, b)

    for w in reversed(invs):
        c.x(w)

    if cin is None:
        c.x(tgt[0])


def _main_digit_spec(pos, t, v):
    i = pos - t
    if i == 0 or i == 8:
        return NW.ONE
    if 1 <= i <= 7:
        return v[i - 1]
    return None


def _emit_y6_into(c, progs, v, y7, dst, dirty_pool):
    """Toggle dst ^= y[6](v[1..6], y7) using 1 clean temp wire (live <= cap)!
    Uses y6_v6_1 (3 ANDs) and y6_v6_0 (5 ANDs) via 1-wire mux onto dst."""
    ins = [v[1], v[2], v[3], v[4], v[5], y7]
    # Note: caller has dst allocated (live=35, 1 free wire t_m!).
    # Wait: compute f1 into t_m (0 spare clean), ccx(v[6], t_m, dst), erase t_m;
    #       compute f0 into t_m (0 spare clean), ccx(~v[6], t_m, dst), erase t_m!
    # Wait: even cheaper! Compute f0 directly into dst FIRST (with t_m FREE -> 1 clean temp for y6_v6_0!!),
    # then allocate t_m, compute f1 into t_m? No, dst holds f0, so ccx(v[6], t_m, dst) needs t_m = f0 ^ f1.
    # Let's check: with t_m allocated (0 spare), how many Tof is y6_v6_1 (3 ANDs) + y6_v6_0 (5 ANDs)?
    # Even better: check if y6_v6_0 has depth <= 2: computing f0 into t_m at budget=0 vs budget=1!
    t_m = c.alloc(1)[0]
    dp = [w for w in dirty_pool if w not in ins and w != dst and w != t_m and w != v[6]]
    # Branch v6 == 1:
    emit_prog_1out(c, progs["y6_v6_1"], ins, t_m, dp)
    c.ccx(v[6], t_m, dst)
    emit_prog_1out(c, progs["y6_v6_1"], ins, t_m, dp)
    # Branch v6 == 0:
    emit_prog_1out(c, progs["y6_v6_0"], ins, t_m, dp)
    c.x(v[6]); c.ccx(v[6], t_m, dst); c.x(v[6])
    emit_prog_1out(c, progs["y6_v6_0"], ins, t_m, dp)
    c.free_([t_m])


def st_main_m7_q36(c, U, v, F, progs=None):
    """Exact 26-row imodel.main_div(Q, U, tail=7, top=18) at peak <= 36!
    Entry: live=31 (U=20, v=7, F=4). Exit: FIELD[0..23] (24w: rem[0..1] + y[27..6]), live=35!"""
    if progs is None:
        progs = load_main_progs()
    assert len(U) == 20 and len(v) == 7 and len(F) == 4

    # 1. Allocate FIELD[20..23] and sign-extend from U[19] -> live=35 (1 free wire!)
    ext = c.alloc(4)
    for w in ext:
        c.cx(U[19], w)
    FIELD = list(U) + ext  # 24 wires: pos 0..23
    dirty_base = list(FIELD[:14]) + list(F)

    def _resolve_in(nm_list):
        out = []
        for nm in nm_list:
            if nm.startswith("v"):
                out.append(v[int(nm[1:])])
            elif nm in ("f16", "f15", "f14", "fp"):
                out.append(FIELD[23])
            else:
                raise KeyError(nm)
        return out

    # 2. Fused t=18 & t=17 (0-clean Cuccaro! 10 + 8 = 18 CCX)
    _cuccaro_add_0clean(c, [NW.ONE] + [("inv", v[i]) for i in range(6)], FIELD[17:24])
    _cuccaro_add_0clean(c, [NW.ONE] + [("inv", v[i]) for i in range(5)], FIELD[18:24])

    # 3. Row t=16: frame FIELD[14..22] by ~y[3] using y3_pre16 onto 1 clean wire t_m!
    t_m = c.alloc(1)[0]
    in_y3 = _resolve_in(progs["y3_pre16"]["inputs"])
    emit_prog_1out(c, progs["y3_pre16"], in_y3, t_m, dirty_base)
    for w in FIELD[14:23]:
        c.x(w); c.cx(t_m, w)
    emit_prog_1out(c, progs["y3_pre16"], in_y3, t_m, dirty_base)
    c.free_([t_m])
    _cuccaro_add_0clean(c, [NW.ONE] + list(v), FIELD[16:24])

    # 4. Row t=15: flip framing of FIELD[14..22] by y[3]^y[4]
    t_m = c.alloc(1)[0]
    in_y34 = _resolve_in(progs["y3_xor_y4_pre15"]["inputs"])
    emit_prog_1out(c, progs["y3_xor_y4_pre15"], in_y34, t_m, dirty_base)
    for w in FIELD[14:23]:
        c.cx(t_m, w)
    emit_prog_1out(c, progs["y3_xor_y4_pre15"], in_y34, t_m, dirty_base)
    c.free_([t_m])
    d_spec = [NW.ONE] + list(v) + [NW.ONE]
    _cuccaro_add_0clean(c, d_spec, FIELD[15:24])

    # 5. Row t=14: flip framing by y[4]^y[5], add into FIELD[14..22] with top_target=FIELD[23] -> FIELD[23] == y[6]!
    t_m = c.alloc(1)[0]
    in_y45 = _resolve_in(progs["y4_xor_y5_pre14"]["inputs"])
    emit_prog_1out(c, progs["y4_xor_y5_pre14"], in_y45, t_m, dirty_base)
    for w in FIELD[14:23]:
        c.cx(t_m, w)
    emit_prog_1out(c, progs["y4_xor_y5_pre14"], in_y45, t_m, dirty_base)
    c.free_([t_m])
    _cuccaro_add_0clean(c, d_spec, FIELD[14:23], top_target=FIELD[23])

    # Unframe FIELD[14..22] by y[5] (FIELD[23] now holds y[6]!)
    t_m = c.alloc(1)[0]
    in_y5 = _resolve_in(progs["y5_post14"]["inputs"])
    emit_prog_1out(c, progs["y5_post14"], in_y5, t_m, dirty_base)
    for w in FIELD[14:23]:
        c.cx(t_m, w); c.x(w)
    emit_prog_1out(c, progs["y5_post14"], in_y5, t_m, dirty_base)
    c.free_([t_m])

    # 6. Row t=13 (sign_q = FIELD[23] = y[6], win = FIELD[13..22] -> writes y[7] onto FIELD[22]!)
    sign_13 = FIELD[23]
    win_13 = FIELD[13:23]
    for w in win_13:
        c.x(w); c.cx(sign_13, w)
    _cuccaro_add_0clean(c, d_spec, win_13[:-1], top_target=win_13[-1])
    for w in win_13:
        c.cx(sign_13, w); c.x(w)

    # 7. Retire y[6] (FIELD[23]) via HMR -> live drops 35 -> 34 (C = 2 free wires at Q = 36!!)!
    # We create bid_ret placeholder now, and populate its undo block AFTER bid_reb creates m_reb
    # so BOTH m_ret and m_reb phase debts are paid with 0 extra Toffolis on FIELD[23]!
    y6_wire = FIELD[23]
    y7_wire = FIELD[22]
    bid_ret = len(c.blocks); c.blocks[bid_ret] = None; c.ops.append(("BBEG", bid_ret))
    m_ret = c.hmr(y6_wire)
    c.free_([y6_wire])
    c.ops.append(("BEND", bid_ret))

    # 8. Rows t = 12..0 (13 full rows at live=34, C=2 -> NW.block: 8 fwd + 14 undo = 22 Tof/row!)
    for t in range(12, -1, -1):
        sign_q = FIELD[t + 10]
        win = FIELD[t : t + 10]
        for w in win:
            c.x(w); c.cx(sign_q, w)
        NW.block(c, d_spec, win, None)
        for w in win:
            c.cx(sign_q, w); c.x(w)

    # 9. Tail rows t = -1..-7 (at live=34, C=2!)
    yref_q = FIELD[8]  # y[21], sign of row t = -2!
    for t in range(-1, -8, -1):
        sp = 10 + t
        p = 1 if t == -7 else 0
        sign_q = FIELD[sp]
        win = FIELD[p:sp]  # len = sp - p; top_target = win[-1]
        addend = [_main_digit_spec(pos, t, v) for pos in range(p, sp - 1)]
        assert len(addend) == len(win) - 1

        if t == -1:
            for w in win: c.x(w); c.cx(sign_q, w)
            NW.block(c, addend, win, sign_q)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t == -2:
            for w in win: c.x(w); c.cx(sign_q, w)
            c.x(sign_q)
            NW.block(c, addend, win, sign_q)
            c.x(sign_q)
            for w in win: c.cx(sign_q, w); c.x(w)
        elif t in (-3, -4):
            d_eq = _main_digit_spec(-2, t, v)
            d_neq = _main_digit_spec(-1, t, v)
            assert isinstance(d_eq, int) and isinstance(d_neq, int)
            q_cin = c.alloc(1)[0]
            # q_cin = d_neq ^ ((~(sign_q ^ yref_q)) & (d_eq ^ d_neq))
            c.cx(yref_q, sign_q); c.x(sign_q); c.cx(d_neq, d_eq)
            c.and_compute(sign_q, d_eq, q_cin)
            c.cx(d_neq, d_eq); c.x(sign_q); c.cx(yref_q, sign_q)
            c.cx(d_neq, q_cin)
            for w in win: c.x(w); c.cx(sign_q, w)
            _cuccaro_add_0clean(c, addend, win[:-1], cin=q_cin, top_target=win[-1])
            for w in win: c.cx(sign_q, w); c.x(w)
            c.cx(d_neq, q_cin)
            c.cx(yref_q, sign_q); c.x(sign_q); c.cx(d_neq, d_eq)
            c.and_erase(sign_q, d_eq, q_cin)
            c.cx(d_neq, d_eq); c.x(sign_q); c.cx(yref_q, sign_q)
        elif t == -5:
            d_m2 = _main_digit_spec(-2, t, v)  # v[2]
            d_m1 = _main_digit_spec(-1, t, v)  # v[3]
            q_cin = c.alloc(1)[0]
            # q_cin = 1 ^ (~d_m1 & ~(sign_q ^ yref_q ^ d_m2))
            c.cx(sign_q, d_m2); c.cx(yref_q, d_m2); c.x(d_m2); c.x(d_m1)
            c.and_compute(d_m1, d_m2, q_cin)
            c.x(q_cin)
            c.x(d_m1); c.x(d_m2); c.cx(yref_q, d_m2); c.cx(sign_q, d_m2)
            for w in win: c.x(w); c.cx(sign_q, w)
            _cuccaro_add_0clean(c, addend, win[:-1], cin=q_cin, top_target=win[-1])
            for w in win: c.cx(sign_q, w); c.x(w)
            c.cx(sign_q, d_m2); c.cx(yref_q, d_m2); c.x(d_m2); c.x(d_m1)
            c.x(q_cin)
            c.and_erase(d_m1, d_m2, q_cin)
            c.x(d_m1); c.x(d_m2); c.cx(yref_q, d_m2); c.cx(sign_q, d_m2)
        elif t == -6:
            cin_w = _main_digit_spec(-1, t, v)  # v[4]
            for w in win: c.x(w); c.cx(sign_q, w)
            NW.block(c, addend, win, cin_w)
            for w in win: c.cx(sign_q, w); c.x(w)
        else:
            assert t == -7  # win = [FIELD[1], FIELD[2]], addend = [ONE], cin = v[6] -> 1 CCX!
            cin_w = _main_digit_spec(0, t, v)  # v[6]
            for w in win: c.x(w); c.cx(sign_q, w)
            c.x(win[0]); c.x(cin_w)
            c.ccx(win[0], cin_w, win[1])
            c.x(win[1]); c.x(cin_w); c.x(win[0])
            c.cx(cin_w, win[0]); c.x(win[0])
            for w in win: c.cx(sign_q, w); c.x(w)

    # 10. Rebuild y[6] back onto y6_wire (= FIELD[23]) via BBEG/BEND!
    # Forward: reclaim y6_wire (live 34->35), compute y[6] onto y6_wire!
    # Undo (runs FIRST on mirror): HMR(y6_wire) -> m_reb, free y6_wire (live 35->34 so t=-7..12 undo runs at C=2!!)!
    bid_reb = len(c.blocks); c.blocks[bid_reb] = None; c.ops.append(("BBEG", bid_reb))
    _reclaim(c, y6_wire)
    _emit_y6_into(c, progs, v, y7_wire, y6_wire, dirty_base)
    c.ops.append(("BEND", bid_reb))

    # Populate bid_reb undo (runs first in mirror -> creates m_reb and frees y6_wire!)
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    m_reb = c.hmr(y6_wire)
    c.free_([y6_wire])
    c.blocks[bid_reb] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # Populate bid_ret undo (runs after t=-7..12 undo -> rebuilds y[6] on y6_wire & pays BOTH m_ret and m_reb!)
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    c.live = 34
    c.free = [y6_wire] + [w for w in range(36) if w not in FIELD and w not in v and w not in F]
    _reclaim(c, y6_wire)
    _emit_y6_into(c, progs, v, y7_wire, y6_wire, dirty_base)
    c.z(y6_wire, m_ret)
    c.z(y6_wire, m_reb)
    c.blocks[bid_ret] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    return FIELD


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    from h1_cr_q36 import ref_h1_cr

    progs = load_main_progs()
    c = K.Circ(n_fixed=31); c.cap = 36; c.narrow = True; c.blocks = {}
    v = list(range(0, 7)); F = list(range(7, 11)); U = list(range(11, 31))
    c.tag("MAIN")
    FIELD = st_main_m7_q36(c, U, v, F, progs=progs)
    fwd_ops = list(c.ops)
    mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
    ft = c.toffolis(fwd_ops); ut = c.toffolis_exp(mir_ops)
    print(f"MAIN_M7_Q36 built! peak={c.peak} next={c.next} live={c.live} fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f}", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 35

    z = np.load(WORK / "m7_cr_cache.npz")
    P_all = z["P19"].astype(np.int64); Q_all = z["Q"].astype(np.int64); k_all = z["k"].astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(0, 256, dtype=np.int64), np.linspace(256, len(P_all) - 1, 768, dtype=np.int64)]))
    U_s, *_ = ref_h1_cr(P_all[idx])
    Q_s = Q_all[idx]; v_s = (Q_s - 128) & 127; F_s = k_all[idx]
    y_exp, V_exp = imodel.main_div(Q_s, U_s, tail=7, top=18)

    for seed in (7, 42):
        sim = K.Sim(len(idx), c.next + 2, seed=seed)
        sim.set_word(v, v_s); sim.set_word(F, F_s); sim.set_word(U, U_s & ((1 << 20) - 1))
        sim.run(fwd_ops)
        bad_y = 0
        for j in range(6, 28):
            got = sim.q[FIELD[29 - j]].astype(np.int64)
            bad_y += int((got != y_exp[j]).sum())
        rem_got = sim.q[FIELD[0]].astype(np.int64) + 2 * sim.q[FIELD[1]].astype(np.int64)
        bad_rem = int((rem_got != (V_exp & 3)).sum())
        sim.run(mir_ops)
        ok_u = np.array_equal(sim.get_word(U), U_s & ((1 << 20) - 1))
        ok_v = np.array_equal(sim.get_word(v), v_s)
        ok_F = np.array_equal(sim.get_word(F), F_s)
        others = [w for w in range(31, c.next)]
        ok_a = not sim.q[others].any() if others else True
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: bad_y={bad_y} bad_rem={bad_rem} undo=(U={ok_u}, v={ok_v}, F={ok_F}, anc={ok_a}, sign={ok_s})", flush=True)
        assert bad_y == 0 and bad_rem == 0 and ok_u and ok_v and ok_F and ok_a and ok_s
    print("MAIN_M7_Q36 100% VERIFIED ON K.Sim!!", flush=True)
