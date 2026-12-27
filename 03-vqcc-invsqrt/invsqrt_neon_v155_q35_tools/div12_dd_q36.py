#!/usr/bin/env python3
"""Clean-from-Source Apache-2.0 Peak-36 DIV1 = delta/d (F1=4 or 5, 18 rows -> D19) + DIV2 (d<<8, F2=1, 18 rows -> P19)!

Features:
  - NORM_q34 (peak 34) + ROOT (35) + CENTRE (35/36) -> 182.5 Tof
  - DIV1 = delta/d (d << 5, 18 rows -> 19-bit signed D19): 5..9 free wires, 1 bottom wire (F1=4) or 2 (F1=5)!
  - Optional 2-CCX reversible s3 bijection `(F0..F3, 0) -> (s0..s2, f9, f8)` + `f8` fold onto `D19[0]`!
  - DIV2 (d << 8, F2=1, 18 rows -> 19-bit signed P19): ZERO z1 copy (z[1] stays on D19[18]!), 5..6 free wires!
  - Uses FCPOL + C1ADD + C1UNDO on all NW.block adders!
"""
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["C1ADD"] = "1"
os.environ["C1UNDO"] = "1"
os.environ["C1CCZ"] = "1"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fc_g8 as F8
import invsqrt_fc2_patch_norm as PN
from test_main_end_m6_q36 import st_norm_q34
from main_m7_q36_v2 import apply_c1_patches
from div12_cr_q36 import (
    _reclaim, _xor_spec, _mux_cin_compute, _mux_cin_erase_hmr,
    _fadd_specs, _add_2bit_mod4,
)


def emit_f4_to_s3_bijection(c, F, w_f8):
    """Exact 2-CCX reversible bijection `(F0, F1, F2, F3, 0) -> (s0, s1, s2, f9, f8)` for ALL k = 0..10!
    After: F[0..2] = s3 = min(k, 7), F[3] = f9 = (k in {9, 10}), w_f8 = f8 = (k in {8, 9})."""
    F0, F1, F2, F3 = F
    c.cx(F3, F2)
    c.cx(F3, w_f8)
    c.ccx(F3, F1, w_f8)
    c.x(F0); c.ccx(w_f8, F0, F3); c.x(F0)
    c.cx(w_f8, F0); c.cx(F3, F0)
    c.cx(w_f8, F1)


def st_div1_dd_q36(c, delta, v, F1=4, rows=18):
    """Exact DIV1 = delta/d (d << 5, rows=18) at peak <= 36 -> 19-bit signed D19[0..18]!"""
    assert len(delta) == 15 and len(v) == 7 and F1 in (4, 5) and rows == 18
    s1_copy = c.alloc(1)[0]
    c.cx(delta[14], s1_copy)
    U = {pos: delta[pos] for pos in range(15)}

    def s_w(k):
        return s1_copy if k == 1 else U[16 - k]

    def digit(pos, j):
        i = pos - (6 - j)
        if i == 0 or i == 8:
            return A.ONE
        if 1 <= i <= 7:
            return v[i - 1]
        return None

    for j in range(1, rows + 1):
        # Lazily allocate fractional wires U[-1], ..., U[-F1] right when first needed!
        if 6 - j < 0 and (6 - j) >= -F1 and (6 - j) not in U:
            U[6 - j] = c.alloc(1)[0]
        p = max(6 - j, -F1)
        hi_pos = 15 - j
        tgt = [U[pos] for pos in range(p, hi_pos + 1)]
        sj = s_w(j)
        src = [digit(pos, j) for pos in range(p, hi_pos)] + [None]

        if 6 - j >= -F1:
            _fadd_specs(c, sj, src, tgt, cin_spec=None)
        elif 6 - j == -F1 - 1:
            _fadd_specs(c, sj, src, tgt, cin_spec=sj)
        else:
            d1, d0 = digit(p - 1, j), digit(p - 2, j)
            if d1 == d0:
                _fadd_specs(c, sj, src, tgt, cin_spec=d1)
            else:
                ct = c.alloc(1)[0]
                _mux_cin_compute(c, sj, None, d1, d0, ct)
                _fadd_specs(c, sj, src, tgt, cin_spec=ct)
                _mux_cin_erase_hmr(c, sj, None, d1, d0, ct)

    # HMR-erase bottom leftover wire(s): F1=4 -> 1 wire U[-4]; F1=5 -> 2 wires U[-5], U[-4]!
    if F1 == 4:
        bot = U[-4]
        bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
        m_bot = c.hmr(bot)
        c.free_([bot])
        c.ops.append(("BEND", bid))

        save_ops, save_live, save_free = c.ops, c.live, list(c.free)
        c.ops = []
        _reclaim(c, bot)
        # Replay rows j = 10..18 mod 2 on U[-4]:
        # j=10: digit(-4,10)=ONE, cin=0; j=11: digit(-4,11)=v[0], cin=s_w(11); j=12..18: digit(-4,j) ^ mux
        c.x(bot)
        c.cx(v[0], bot); c.cx(s_w(11), bot)
        for j in range(12, rows + 1):
            _xor_spec(c, digit(-4, j), bot)
            _mux_cin_compute(c, s_w(j), None, digit(-5, j), digit(-6, j), bot)
        c.z(bot, m_bot)
        c.blocks[bid] = c.ops
        c.ops, c.live, c.free = save_ops, save_live, save_free
    else:
        assert F1 == 5
        b0, b1 = U[-5], U[-4]
        bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
        m_b0 = c.hmr(b0); m_b1 = c.hmr(b1)
        c.free_([b0, b1])
        c.ops.append(("BEND", bid))

        save_ops, save_live, save_free = c.ops, c.live, list(c.free)
        c.ops = []
        _reclaim(c, b0); _reclaim(c, b1)
        # Before j=11: b0=0, b1=1 (from j=10 which had p=-4, digit(-4,10)=ONE, cin=0!)
        c.x(b1)
        for j in range(11, rows + 1):
            sj = s_w(j)
            a0, a1 = digit(-5, j), digit(-4, j)
            if j == 11:
                cin_sp = None; ct = None
            elif j == 12:
                cin_sp = sj; ct = None
            else:
                d1, d0 = digit(-6, j), digit(-7, j)
                if d1 == d0:
                    cin_sp = d1; ct = None
                else:
                    ct = c.alloc(1)[0]
                    _mux_cin_compute(c, sj, None, d1, d0, ct)
                    cin_sp = ct
            c.x(b0); c.cx(sj, b0); c.x(b1); c.cx(sj, b1)
            _add_2bit_mod4(c, a0, a1, cin_sp, b0, b1)
            c.cx(sj, b1); c.x(b1); c.cx(sj, b0); c.x(b0)
            if ct is not None:
                _mux_cin_compute(c, sj, None, d1, d0, ct)
                c.free_([ct])
        c.z(b0, m_b0); c.z(b1, m_b1)
        c.blocks[bid] = c.ops
        c.ops, c.live, c.free = save_ops, save_live, save_free

    # D19[0..18] = [s19, s18, ..., s2, 1-s1] = [U[-3], U[-2], U[-1], U[0]..U[14], s1_copy]!
    c.x(s1_copy)
    D19 = [U[-3], U[-2], U[-1]] + [delta[i] for i in range(15)] + [s1_copy]
    return D19


def st_div2_dd_q36(c, D19, v, F2=1, rows=18):
    """Exact DIV2 (d << 8, F2=1, rows=18) at peak <= 36 -> 19-bit signed P19[0..18]! ZERO z1 copy!"""
    assert len(D19) == 19 and len(v) == 7 and F2 == 1 and rows == 18
    V = {pos: D19[pos] for pos in range(19)}

    def z_w(k):
        return V[19 - k]  # z[1] stays on V[18]=D19[18] UNTOUCHED! z[2] -> V[17], ..., z[19] -> V[0]!

    def digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8:
            return A.ONE
        if 1 <= i <= 7:
            return v[i - 1]
        return None

    for j in range(1, rows + 1):
        if j == 10:
            V[-1] = c.alloc(1)[0]
        p = max(9 - j, -F2)
        hi_pos = 18 - j
        tgt = [V[pos] for pos in range(p, hi_pos + 1)]
        zj = z_w(j)
        src = [digit(pos, j) for pos in range(p, hi_pos)] + [None]

        if 9 - j >= -F2:
            _fadd_specs(c, zj, src, tgt, cin_spec=None)
        elif 9 - j == -F2 - 1:
            _fadd_specs(c, zj, src, tgt, cin_spec=zj)
        else:
            d1, d0 = digit(p - 1, j), digit(p - 2, j)
            if d1 == d0:
                _fadd_specs(c, zj, src, tgt, cin_spec=d1)
            else:
                ct = c.alloc(1)[0]
                _mux_cin_compute(c, zj, None, d1, d0, ct)
                _fadd_specs(c, zj, src, tgt, cin_spec=ct)
                _mux_cin_erase_hmr(c, zj, None, d1, d0, ct)

    # HMR-erase bottom 1 remainder wire V[-1] (pure mod-2 XOR replay on undo!)
    bot = V[-1]
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    m_bot = c.hmr(bot)
    c.free_([bot])
    c.ops.append(("BEND", bid))

    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _reclaim(c, bot)
    # j=10: digit(-1,10)=ONE, cin=0; j=11: digit(-1,11)=v[0], cin=z_w(11); j=12..18: digit(-1,j) ^ mux
    c.x(bot)
    c.cx(v[0], bot); c.cx(z_w(11), bot)
    for j in range(12, rows + 1):
        _xor_spec(c, digit(-1, j), bot)
        _mux_cin_compute(c, z_w(j), None, digit(-2, j), digit(-3, j), bot)
    c.z(bot, m_bot)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free

    # Flip z[2..19] -> P19[0..18] = [1-z19, ..., 1-z2, z1]!
    for pos in range(18):
        c.x(D19[pos])
    return list(D19)


def build_dd_to_p19(F1=4, cap=36, f8_fold_cb=None):
    """Build NORM_q34 + ROOT + CENTRE + DIV1_DD + [optional s3/f8 fold] + DIV2_DD!
    If f8_fold_cb(c, s3, v, D19, w_f8) is provided, folds f8 -> D19[0] (exits live=30: v(7)+s3(3)+f9(1)+P19(19))!
    Otherwise keeps F[0..3] (exits live=30: v(7)+F(4)+P19(19))!"""
    apply_c1_patches()
    PN._OPT.update(cu=False, debt=True, code8=True, p1free=True, odd10=True, n25=False)
    F8.G.st_norm = st_norm_q34
    cfg = dict(F8.CFG, m=7, F1=F1, cap=cap, narrow=1, opt=1, nocorr=1, fc2=[])
    c, regs = F8.build(cfg, ["root", "centre"])
    c.cap = cap
    delta = list(regs["X"][:15])
    v = list(regs["v"])
    F = list(regs["F"])
    c.tag("DIV1_DD")
    D19 = st_div1_dd_q36(c, delta, v, F1=F1, rows=18)

    if f8_fold_cb is not None:
        c.tag("F8_FOLD")
        w_f8 = c.alloc(1)[0]
        emit_f4_to_s3_bijection(c, F, w_f8)
        s3 = F[:3]
        f9 = F[3]
        bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
        c.cx(w_f8, D19[0])
        m_f8 = c.hmr(w_f8)
        c.free_([w_f8])
        c.ops.append(("BEND", bid))

        save_ops, save_live, save_free = c.ops, c.live, list(c.free)
        c.ops = []
        _reclaim(c, w_f8)
        f8_fold_cb(c, s3, v, D19, w_f8)
        c.z(w_f8, m_f8)
        c.cx(w_f8, D19[0])
        c.blocks[bid] = c.ops
        c.ops, c.live, c.free = save_ops, save_live, save_free
        F_out = (s3, f9)
    else:
        F_out = F

    c.tag("DIV2_DD")
    P19 = st_div2_dd_q36(c, D19, v, F2=1, rows=18)
    return c, regs["X"], v, F_out, P19


if __name__ == "__main__":
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    from bench_v3_frontends import div1_dd_s5, div2_19b_s8

    x = np.unique(np.concatenate([
        np.arange(1, 256, dtype=np.int64),
        F8.sample_x(512),
        np.arange(F8.MAX_X - 64, F8.MAX_X + 1, dtype=np.int64),
    ]))
    _, k_ref, Q_ref, _, delta_ref = F8.ref_chain(x, 7)

    # First verify 2-CCX s3 bijection on all k = 0..10!
    cb = K.Circ(n_fixed=5); cb.cap = 8
    emit_f4_to_s3_bijection(cb, [0, 1, 2, 3], 4)
    ks = np.arange(11, dtype=np.int64)
    simb = K.Sim(11, 6, seed=1)
    simb.set_word([0, 1, 2, 3], ks)
    simb.run(cb.ops)
    s3_got = simb.get_word([0, 1, 2])
    f9_got = simb.q[3].astype(np.int64)
    f8_got = simb.q[4].astype(np.int64)
    assert np.array_equal(s3_got, np.minimum(ks, 7))
    assert np.array_equal(f9_got, ((ks == 9) | (ks == 10)).astype(np.int64))
    assert np.array_equal(f8_got, ((ks == 8) | (ks == 9)).astype(np.int64))
    simb.run(K.Circ.mirror_blocks(cb.ops, {}))
    assert np.array_equal(simb.get_word([0, 1, 2, 3]), ks) and not simb.q[4].any()
    print("2-CCX (F0..F3,0) -> (s0..s2,f9,f8) BIJECTION 100% VERIFIED FOR ALL k=0..10!!", flush=True)

    for F1 in (4, 5):
        t0 = time.time()
        c, X, v, F, P19 = build_dd_to_p19(F1=F1, cap=36)
        fwd_ops = list(c.ops)
        mir_ops = K.Circ.mirror_blocks(fwd_ops, c.blocks)
        ft = c.toffolis_exp(fwd_ops); ut = c.toffolis_exp(mir_ops)
        sc = c.stage_counts()
        print(f"\nDIV12_DD (F1={F1}, F2=1, cap=36) built in {time.time()-t0:.2f}s: peak={c.peak} next={c.next} live={c.live} "
              f"fwd={ft:.1f} undo={ut:.1f} tot={ft+ut:.1f} (DIV12_CR was 808.5!)", flush=True)
        print(f"  stages={c.stage_peaks} counts={sc}", flush=True)
        assert c.peak <= 36 and c.next <= 36 and c.live == 30

        s1_r = div1_dd_s5(Q_ref, delta_ref, F1=F1, rows=18)
        D19_r = (1 - s1_r[1]) << 18
        for j in range(2, 19): D19_r = D19_r + (s1_r[j] << (19 - j))
        D19_r = imodel._wrap(D19_r + s1_r[19], 19)
        z2_r = div2_19b_s8(Q_ref, D19_r, F2=1, rows=18)
        _, P19_ref = imodel.quotient(z2_r)

        for seed in (7, 42):
            sim = K.Sim(len(x), c.next + 2, seed=seed)
            sim.set_word(X, x)
            sim.run(fwd_ops)
            bad_p = int((sim.get_word(P19, signed=True) != P19_ref).sum())
            sim.run(mir_ops)
            ok_x = np.array_equal(sim.get_word(X), x)
            others = [w for w in range(c.next) if w not in X]
            ok_a = not sim.q[others].any()
            ok_s = not sim.sign.any()
            print(f"  seed={seed}: P19_bad={bad_p}/{len(x)} ok_x={ok_x} ok_a={ok_a} ok_s={ok_s}", flush=True)
            assert bad_p == 0 and ok_x and ok_a and ok_s
    print("\nALL DIV12_DD (F1=4 AND F1=5) TESTS PASSED 100% BIT-EXACT AT Q=36!!", flush=True)
