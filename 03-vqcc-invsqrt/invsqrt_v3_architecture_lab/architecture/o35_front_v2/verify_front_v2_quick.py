# SPDX-License-Identifier: Apache-2.0
"""Fast gate-level audit + 5-seed random-HMR K.Sim + symbolic proof smoke test
for ALL standalone blocks (DIV1_a14, DIV1_a15, DIV2_dm1) and ALL 4 complete Q35 frontends
(a14_d2m18, a14_d2base, j61_d2m17, a15_d2base)!"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qd = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qd):
        os.environ["QHDL_SCRIPTS"] = _qd

import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"o35_div1", ARCH/"o35_div2", ARCH/"o35_curve", ARCH/"neon58_short", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
import short_audit as SA
import explore_short as E
import full_domain_verify as FD
from audit_cost import count as audit_count
from branches import proof_batch
from front_v2_opt import (
    build_div1_v2,
    emit_div2_dm1_clean,
    build_u5_front_a14_d2m18,
    build_u5_front_a14_d2base,
    build_u5_front_j61_d2m17,
    build_u5_front_a15_d2base,
)
from diag_and_pareto import div2_partial

N = SA.N
SMALL_N = SA.SPECS[0]["small_n"]
rng = np.random.default_rng(20261230)
xs_s = np.unique(np.r_[np.arange(1, 2049), rng.integers(2049, N + 1, size=6144)])
k_s, _, q_s, dr_s = FD.norm_root_full_m(xs_s, 6, small_n=SMALL_N)
v_s = q_s - 64

print("=== 1. STANDALONE DIV1_a14 (339.25 T) & DIV1_a15 (342.75 T) ===", flush=True)
for au in (14, 15):
    c, d_w, left = build_div1_v2(retire=True, adapt_upto=au)
    rev = c.rev(c.ops)
    tf, tr = c.toffolis_exp(), c.toffolis_exp(rev)
    assert c.peak == 35 and len(c.free) == 6 and left == []
    # Reference D
    U = dr_s.astype(np.int64) << 5; s1 = {1: (U < 0).astype(np.int64)}; B_acc = q_s.astype(np.int64).copy()
    for j in range(1, 19):
        sj = s1[j]; bj = 1 - sj; sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            Tv = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5)); cin = 0
        else:
            Bf = (B_acc << 1) | bj; rsh = -(sq_pos + 7)
            if rsh == -1: Tv = Bf << 1; cin = 1
            elif rsh == 1: Tv = Bf >> 1; cin = sj
            else:
                Tv = Bf >> rsh; dm1 = (Bf >> (rsh - 1)) & 1; dm2 = (Bf >> (rsh - 2)) & 1
                cin = np.where(sj == s1[7], dm2, dm1) if j <= au else dm1
        U = E._wrap(U - (1 - 2 * sj) * (Tv + cin), 21 - j)
        s1[j + 1] = (U < 0).astype(np.int64); B_acc = (B_acc << 1) | bj
    D_ref = E.div2_dividend_m(s1, 18)
    for seed in (11, 22, 33):
        sim = core.K.Sim(len(xs_s), 35, seed=seed)
        sim.set_word(range(16), dr_s); sim.set_word(range(16, 22), v_s); sim.set_word(range(22, 26), k_s)
        init = sim.q.copy(); sim.run(c.ops)
        assert np.array_equal(sim.get_word(d_w, True), D_ref), f"DIV1 a{au} D mismatch!"
        assert not sim.q[c.free].any()
        sim.run(rev)
        assert np.array_equal(sim.q, init) and not sim.ang.any() and not sim.sign.any()
    print(f"  [PASS] DIV1_a{au}: peak={c.peak}, free={len(c.free)}, fwd={tf:.2f}, rev={tr:.2f}, TOTAL={tf+tr:.2f} T (vs j6_1 345.75: {tf+tr-345.75:+.2f} T)", flush=True)

print("\n=== 2. STANDALONE DIV2_dm1 (226.50 T, 0.00 T D2_LOW, virtual u[-1]!) ===", flush=True)
# Test both (j12='s', j13='v0', ext_inv=False) and (j12='s', j13='1ms', ext_inv=True)!
# Use D_ref from a15 above
for j12m, j13m, einv in [("s", "v0", False), ("s", "1ms", True), ("1ms", "s", True)]:
    c2 = core.Tape(35)
    c2.free = list(range(29, 35))
    d_w2 = list(range(19)); v_w2 = list(range(19, 25))
    p_w2 = emit_div2_dm1_clean(c2, d_w2, v_w2, j12_mode=j12m, j13_mode=j13m, ext_inv=einv)
    rev2 = c2.rev(c2.ops)
    tf2, tr2 = c2.toffolis_exp(), c2.toffolis_exp(rev2)
    assert c2.peak <= 35 and len(c2.free) == 5  # sign allocated -> 5 free before SCALE frees k[3]
    # Reference P_raw
    d_int = 2 * q_s + 1; V = D_ref.astype(np.int64) << 1; z2 = {1: (V < 0).astype(np.int64)}
    for j in range(1, 20):
        sj = z2[j]; sh = 11 - j
        if sh >= 0: Tv = d_int << (sh + 1); cin = 0; ext = 0
        elif sh == -1: Tv = (d_int >> 1) << 1; cin = (sj if j12m == "s" else 1 - sj) << 1; ext = 0
        elif sh == -2:
            Tv = (d_int >> 2) << 1
            cin = ((q_s & 1) if j13m == "v0" else (sj if j13m == "s" else 1 - sj)) << 1; ext = 0
        else:
            rsh = -(sh + 1); Tv = d_int >> rsh; cin = (d_int >> (rsh - 1)) & 1
            ext = ((1 if einv else 0) ^ z2[13] ^ (q_s & 1)) if sh == -3 else 0
        V = E._wrap(V + ext - (1 - 2 * sj) * (Tv + cin), max(1, 10 + sh))
        z2[j + 1] = (V < 0).astype(np.int64)
    Praw_ref = -(z2[1] << 19)
    for jj in range(2, 21): Praw_ref += (1 - z2[jj]) << (20 - jj)
    for seed in (101, 202, 303):
        sim = core.K.Sim(len(xs_s), 35, seed=seed)
        sim.set_word(d_w2, D_ref); sim.set_word(v_w2, v_s)
        init = sim.q.copy(); sim.run(c2.ops)
        assert np.array_equal(sim.get_word(p_w2, True), Praw_ref), f"DIV2_dm1 ({j12m},{j13m},{einv}) mismatch!"
        assert not sim.q[c2.free].any()
        sim.run(rev2)
        assert np.array_equal(sim.q, init) and not sim.ang.any() and not sim.sign.any()
    print(f"  [PASS] DIV2_dm1({j12m:3s},{j13m:3s},inv={int(einv)}): peak={c2.peak}, free={len(c2.free)}, fwd={tf2:.2f}, rev={tr2:.2f}, TOTAL={tf2+tr2:.2f} T (vs 240.50: {tf2+tr2-240.50:+.2f} T!)", flush=True)

print("\n=== 3. COMPLETE Q35 U5 FRONTENDS (audit_cost + 5-seed K.Sim + symbolic proof!) ===", flush=True)
for nm, fn, db_p in [
    ("a14_d2m18",      build_u5_front_a14_d2m18,                      HERE / "p_a14_d2m18.npy"),
    ("a14_d2base",     build_u5_front_a14_d2base,                     HERE / "p_f5_a14_d2base.npy"),
    ("j61_d2m17_nb15", lambda: build_u5_front_j61_d2m17(False),       HERE / "p_j61_d2m17.npy"),
    ("j61_d2m17_b15",  lambda: build_u5_front_j61_d2m17(True),        HERE / "p_j61_d2m17.npy"),
    ("a15_d2base",     build_u5_front_a15_d2base,                     HERE / "p_f5_a15_d2base.npy"),
]:
    db = np.load(db_p, mmap_mode="r")
    c, p_w, v_w, k_sat = fn()
    rev = c.rev(c.ops)
    tf, tr = c.toffolis_exp(), c.toffolis_exp(rev)
    tot = tf + tr
    stages = c.summary()
    c_fwd = list(c.ops)
    free_sp = list(c.free)
    for seed in (101, 202, 303, 404, 505):
        sim = core.K.Sim(len(xs_s), 35, seed=seed)
        sim.set_word(range(22), xs_s)
        init = sim.q.copy(); sim.run(c_fwd)
        assert np.array_equal(sim.get_word(p_w, True), db["p"][xs_s - 1].astype(np.int64)), f"{nm} P mismatch!"
        assert np.array_equal(sim.get_word(v_w), db["q"][xs_s - 1].astype(np.int64) - 64), f"{nm} v mismatch!"
        assert np.array_equal(sim.get_word(k_sat), np.minimum(7, db["k"][xs_s - 1].astype(np.int64))), f"{nm} k mismatch!"
        assert not sim.q[free_sp].any()
        sim.run(rev)
        assert np.array_equal(sim.q, init)
        actual = sim.ang + (sim.sign.astype(np.uint64) << 63)
        expect = (SA.offset(xs_s) + (((16 <= xs_s) & (xs_s <= 63)) | (xs_s <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(actual, expect), f"{nm} phase mismatch!"
    # Emit KMX + audit_cost + proof_batch on 8192 inputs
    c.ops = c_fwd + list(rev)
    kmx_p = HERE / f"front_{nm}.kmx"
    kmx_p.write_bytes(core.K.kmx_text(c, list(range(22))).encode("ascii"))
    aud = audit_count(kmx_p)
    assert abs(aud["expected"] - tot) < 1e-12
    pr = proof_batch(kmx_p, xs_s, {})
    assert pr["residual_signs"] == 0 and pr["input_restored"] and pr["scratch_clean"]
    print(f"  [PASS] {nm:15s}: peak={c.peak} free={len(free_sp)} fwd={tf:6.2f} rev={tr:6.2f} TOTAL={tot:6.2f} T (audit={aud['expected']:.2f} T, vs j6_1: {tot-761.75:+.2f} T) | residual_signs=0 | stages={stages}", flush=True)
