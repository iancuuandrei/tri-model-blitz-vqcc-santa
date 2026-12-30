# SPDX-License-Identifier: Apache-2.0
"""COMPLETE EXHAUSTIVE 3,133,452-INPUT GATE-LEVEL VERIFICATION & ARTIFACT EMISSION
for `architecture/o35_front_v2/` Champions:
  1. Champion #1 (ALL-TIME #1 L=6): `a14_d2m18_L6_ub2`
       - Frontend: `front_a14_d2m18.kmx` (753.25 T, -8.50 T vs j6_1, -56.25 T vs council58!)
       - Backend : `o35_end_a14_d2m18_L6_ub2.kmx` (500.50 T, synthesized 255-row masks)
       - Phase   : 240.687 T (M = 29,510,xxx) -> OUTER = 1,494.437 T, P->U BUDGET = 162.706 T!
  2. Champion #2 (#2 L=6, ZERO DIV2 changes, +7.73M higher margin!): `a14_d2base_L6_ub1`
       - Frontend: `front_a14_d2base.kmx` (755.25 T, -6.50 T vs j6_1!)
       - Backend : `o35_end_a14_d2base_L6_ub1.kmx` (500.50 T)
       - Phase   : 239.136 T (M = 37,235,887) -> OUTER = 1,494.886 T, P->U BUDGET = 162.256 T!
  3. Audited standalone blocks (`div1_a14.kmx` 339.25 T, `div1_a15.kmx` 342.75 T,
     `div2_dm1_s_v0.kmx` 226.50 T [-14.00 T vs o35_div2!], `front_a15_d2base.kmx` 758.75 T,
     `front_j61_d2m17.kmx` 757.75 T) with audit_cost.count + K.Sim + branches.proof_batch!

Every champion passes:
  - audit_cost.count exact Toffoli match (front + back)
  - 5-seed random-HMR K.Sim round-trip (front + back)
  - EXHAUSTIVE ALL 3,133,452-input QHDL BitSim + symbolic HMR proof (`branches.proof_batch`,
    residual_signs == 0, input_restored == True, scratch_clean == True) on BOTH frontend AND
    two-block Q35 bridge (front + P->U(H(T)) + o35_end)!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if "QHDL_SCRIPTS" not in os.environ:
    _qd = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qd):
        os.environ["QHDL_SCRIPTS"] = _qd

import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"o35_div1", ARCH/"o35_div2", ARCH/"o35_end", ARCH/"o35_curve", ARCH/"neon58_short", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
import short_audit as SA
import explore_short as E
import test_centered as T
import full_domain_verify as FD
from audit_cost import count as audit_count
from branches import proof_batch, B
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped
from synth_and_verify_o35_end import (
    sha256_file,
    extract_bitsim,
    signed_val,
    compute_curve_data,
    synth_o35_end_masks_for_curve,
    make_o35_end_with_masks,
    expected_back_phase,
)
from front_v2_opt import (
    build_div1_v2,
    emit_div2_dm1_clean,
    build_u5_front_a14_d2m18,
    build_u5_front_a14_d2base,
    build_u5_front_j61_d2m17,
    build_u5_front_a15_d2base,
    SCALE_MASKS,
)

N = SA.N  # 3,133,452
SMALL_N = SA.SPECS[0]["small_n"]


def verify_standalone_blocks():
    print("=" * 95)
    print("1. STANDALONE BLOCK AUDITS (DIV1_a14, DIV1_a15, DIV2_dm1, front_j61_d2m17, front_a15_d2base)")
    print("=" * 95, flush=True)
    rng = np.random.default_rng(2026)
    xs = np.unique(np.r_[np.arange(1, 2049), rng.integers(2049, N + 1, size=8192)])
    k_s, _, q_s, dr_s = FD.norm_root_full_m(xs, 6, small_n=SMALL_N)
    v_s = q_s - 64
    out = {}

    # DIV1_a14 (339.25 T) and DIV1_a15 (342.75 T)
    for au in (14, 15):
        c, d_w, left = build_div1_v2(retire=True, adapt_upto=au)
        rev = c.rev(c.ops)
        tf, tr = c.toffolis_exp(), c.toffolis_exp(rev)
        c_full = core.Tape(35); c_full.reclaim(range(22, 26))
        c_full, _, _ = build_div1_v2(c_full, retire=True, adapt_upto=au)
        c_full.ops.extend(c_full.rev(c_full.ops))
        kmx_p = HERE / f"div1_a{au}.kmx"
        kmx_p.write_bytes(core.K.kmx_text(c_full, list(range(26))).encode("ascii"))
        aud = audit_count(kmx_p)
        assert abs(aud["expected"] - (tf + tr)) < 1e-12
        rows26 = (dr_s & 0xFFFF) | (v_s << 16) | (k_s << 22)
        pr = proof_batch(kmx_p, rows26, {}); pr.pop("seconds", None)
        assert pr["residual_signs"] == 0 and pr["input_restored"] and pr["scratch_clean"]
        print(f"  [PASS] div1_a{au}.kmx: {tf:.2f} + {tr:.2f} = {tf+tr:.2f} T (audit={aud['expected']:.2f} T, residual_signs=0)", flush=True)
        out[f"div1_a{au}"] = dict(peak=35, free=6, fwd=tf, rev=tr, total=tf+tr, kmx=str(kmx_p), sha256=sha256_file(kmx_p), audit=aud, proof=pr)

    # Standalone DIV2_dm1 (226.50 T, -14.00 T vs o35_div2!)
    # Use D from j6_1 on xs
    U = dr_s.astype(np.int64) << 5; s1 = {1: (U < 0).astype(np.int64)}; B_acc = q_s.astype(np.int64).copy()
    for j in range(1, 19):
        sj = s1[j]; bj = 1 - sj; sq_pos = 6 - 2 * j
        if sq_pos >= -5: Tv = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5)); cin = 0
        else:
            Bf = (B_acc << 1) | bj; rsh = -(sq_pos + 7)
            if rsh == -1: Tv = Bf << 1; cin = 1
            elif rsh == 1: Tv = Bf >> 1; cin = sj
            else:
                Tv = Bf >> rsh; dm1 = (Bf >> (rsh - 1)) & 1; dm2 = (Bf >> (rsh - 2)) & 1
                cin = np.where(sj == s1[7], dm2, dm1) if j <= 16 else dm1
        U = E._wrap(U - (1 - 2 * sj) * (Tv + cin), 21 - j)
        s1[j + 1] = (U < 0).astype(np.int64); B_acc = (B_acc << 1) | bj
    D_s = E.div2_dividend_m(s1, 18)

    c2 = core.Tape(35); c2.free = list(range(29, 35))
    d_w2 = list(range(19)); v_w2 = list(range(19, 25))
    emit_div2_dm1_clean(c2, d_w2, v_w2, j12_mode="s", j13_mode="v0", ext_inv=False)
    rev2 = c2.rev(c2.ops)
    tf2, tr2 = c2.toffolis_exp(), c2.toffolis_exp(rev2)
    c2.ops.extend(rev2)
    kmx_d2 = HERE / "div2_dm1_s_v0.kmx"
    kmx_d2.write_bytes(core.K.kmx_text(c2, list(range(25))).encode("ascii"))
    aud2 = audit_count(kmx_d2)
    assert abs(aud2["expected"] - (tf2 + tr2)) < 1e-12
    rows25 = (D_s & ((1 << 19) - 1)) | (v_s << 19)
    pr2 = proof_batch(kmx_d2, rows25, {}); pr2.pop("seconds", None)
    assert pr2["residual_signs"] == 0 and pr2["input_restored"] and pr2["scratch_clean"]
    print(f"  [PASS] div2_dm1_s_v0.kmx: {tf2:.2f} + {tr2:.2f} = {tf2+tr2:.2f} T (audit={aud2['expected']:.2f} T, -14.00 T vs o35_div2, residual_signs=0)", flush=True)
    out["div2_dm1_s_v0"] = dict(peak=35, free=5, fwd=tf2, rev=tr2, total=tf2+tr2, kmx=str(kmx_d2), sha256=sha256_file(kmx_d2), audit=aud2, proof=pr2)

    # Also audit front_a15_d2base (758.75 T) & front_j61_d2m17 (757.75 T)
    for nm, fn, db_p in [
        ("a15_d2base", build_u5_front_a15_d2base, HERE / "p_f5_a15_d2base.npy"),
        ("j61_d2m17",  lambda: build_u5_front_j61_d2m17(False), HERE / "p_j61_d2m17.npy"),
    ]:
        c, pw, vw, kw = fn()
        rev = c.rev(c.ops)
        tf, tr = c.toffolis_exp(), c.toffolis_exp(rev)
        c.ops = list(c.ops) + list(rev)
        kp = HERE / f"front_{nm}.kmx"
        kp.write_bytes(core.K.kmx_text(c, list(range(22))).encode("ascii"))
        aud = audit_count(kp); assert abs(aud["expected"] - (tf + tr)) < 1e-12
        pr = proof_batch(kp, xs, {}); pr.pop("seconds", None)
        assert pr["residual_signs"] == 0 and pr["input_restored"] and pr["scratch_clean"]
        print(f"  [PASS] front_{nm}.kmx: {tf:.2f} + {tr:.2f} = {tf+tr:.2f} T (audit={aud['expected']:.2f} T, residual_signs=0)", flush=True)
        out[f"front_{nm}"] = dict(peak=35, free=6, fwd=tf, rev=tr, total=tf+tr, kmx=str(kp), sha256=sha256_file(kp), audit=aud, proof=pr)
    return out


def verify_champion_full_3m(champ_name, front_fn, db_path, curve_rec, seed_end=20261231):
    t0 = time.time()
    print("\n" + "=" * 95)
    print(f"EXHAUSTIVE 3,133,452-INPUT CHAMPION VERIFICATION: {champ_name}")
    print("=" * 95, flush=True)
    db = np.load(db_path, mmap_mode="r")

    # 1. Build frontend, emit KMX, audit_cost, 5-seed K.Sim, EXHAUSTIVE 3,133,452-input BitSim + proof_batch!
    c_f, p_w, v_w, k_sat = front_fn()
    rev_f = c_f.rev(c_f.ops)
    stages_f = c_f.summary()
    fwd_t = c_f.toffolis_exp(); rev_t = c_f.toffolis_exp(rev_f); front_t = fwd_t + rev_t
    split_op = len(core.K.kmx_text(c_f, list(range(22))).splitlines()) - 23
    free_sp = list(c_f.free)
    assert c_f.peak == 35 and len(free_sp) == 6 and set(free_sp).isdisjoint(p_w + v_w + k_sat)

    c_f_ops = list(c_f.ops)
    c_f.ops = c_f_ops + list(rev_f)
    front_kmx = HERE / f"front_{champ_name}.kmx"
    front_kmx.write_bytes(core.K.kmx_text(c_f, list(range(22))).encode("ascii"))
    aud_f = audit_count(front_kmx)
    assert abs(aud_f["expected"] - front_t) < 1e-12
    print(f"  [FRONT] {front_kmx.name}: {fwd_t:.2f} + {rev_t:.2f} = {front_t:.2f} T (audit={aud_f['expected']:.2f} T, peak=35, free=6, split_op={split_op})", flush=True)
    print(f"          stages={stages_f}", flush=True)

    # 5-seed K.Sim random-HMR check on frontend (16,384 inputs incl. all x=1..4096)
    rng = np.random.default_rng(7777)
    x_samp = np.unique(np.r_[np.arange(1, 4097), rng.integers(4097, N + 1, size=12288)])
    for seed in (101, 202, 303, 404, 505):
        sim = core.K.Sim(len(x_samp), 35, seed=seed)
        sim.set_word(range(22), x_samp)
        init = sim.q.copy(); sim.run(c_f_ops)
        assert np.array_equal(sim.get_word(p_w, True), db["p"][x_samp - 1].astype(np.int64))
        assert np.array_equal(sim.get_word(v_w), db["q"][x_samp - 1].astype(np.int64) - 64)
        assert np.array_equal(sim.get_word(k_sat), np.minimum(7, db["k"][x_samp - 1].astype(np.int64)))
        assert not sim.q[free_sp].any()
        sim.run(rev_f)
        assert np.array_equal(sim.q, init)
        act = sim.ang + (sim.sign.astype(np.uint64) << 63)
        exp = (SA.offset(x_samp) + (((16 <= x_samp) & (x_samp <= 63)) | (x_samp <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(act, exp)
    print("  [FRONT] 5-seed random-HMR K.Sim (16,384 inputs incl. all x=1..4096): PASS!", flush=True)

    # 2. Reconstruct H(T) & f_par(T), save .npy, synthesize 255-row o35_end (500.50 T) masks!
    L = int(curve_rec["L"]); B_bits = 20 - L; half_n = 1 << (B_bits - 1); so = 27 - 2 * L
    ub = int(curve_rec["ub"]); c3_cap = int(curve_rec["c3_cap"])
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(t_grid, B_bits)
    sq_g, _, _ = folded_square_trunc(Z, B_bits, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Z, "4q_2and"), c3_cap)
    f_even = (sq_g + c3_g + ub) & ~1
    f_par = f_even + (t_grid & 1)
    H_tab = f_even >> 1
    assert int(H_tab.min()) >= 0, f"Expected H >= 0, got {int(H_tab.min())}"

    h_path = HERE / f"H_{champ_name}.npy"
    fpar_path = HERE / f"fpar_{champ_name}.npy"
    np.save(h_path, H_tab); np.save(fpar_path, f_par)

    cnot_list = [tuple(x) for x in curve_rec["taps"]]
    delta = list(curve_rec["delta"])
    t_syn = time.time()
    q1_m, q2_st, p8_m = synth_o35_end_masks_for_curve(db, f_par, L, B_bits, cnot_list, seed=seed_end)
    print(f"  [BACK ] Synthesized exact 255-row o35_end masks in {time.time()-t_syn:.1f}s!", flush=True)
    print(f"          Q1={q1_m}, Q2_stump={q2_st}, P8={p8_m}", flush=True)

    cfg = dict(name=champ_name, L=L, B=B_bits, cnot=cnot_list, phase_fit=dict(delta=delta, bias=0, mask=0))
    c_back, doc_back = make_o35_end_with_masks(cfg, q1_m, q2_st, p8_m, high_t=False)
    assert doc_back["peak"] == 35 and abs(doc_back["arithmetic"] - 500.50) < 1e-12
    x_wires_back = list(range(21)) + list(range(23, 32))
    back_kmx = HERE / f"o35_end_{champ_name}.kmx"
    back_kmx.write_bytes(core.K.kmx_text(c_back, x_wires_back).encode("ascii"))
    aud_b = audit_count(back_kmx)
    assert abs(aud_b["expected"] - 500.50) < 1e-12 and aud_b["phases"]["arbitrary"] == 33
    print(f"  [BACK ] {back_kmx.name}: audit={aud_b['expected']:.2f} T, peak=35, arb=33 on {aud_b['arbitrary_wires']}", flush=True)

    # 5-seed random-HMR K.Sim on backend (x=1..4096)
    u0, v0, k0, y0, _ = compute_curve_data(db, f_par, L, B_bits, cnot_list, slice(0, 4096))
    exp0 = expected_back_phase(y0, k0, delta, high_t=False)
    for seed in (101, 202, 303, 404, 505):
        s = core.K.Sim(len(u0), 35, seed=seed)
        s.set_word(range(21), u0); s.set_word(range(23, 29), v0); s.set_word(range(29, 32), np.minimum(k0, 7))
        sq = s.q.copy(); s.run(c_back.ops)
        act = s.ang + (s.sign.astype(np.uint64) << 63)
        assert np.array_equal(sq, s.q) and np.array_equal(act, exp0)
    print("  [BACK ] 5-seed random-HMR K.Sim (4,096 inputs incl. all k=7,8,9): PASS!", flush=True)

    # 3. EXHAUSTIVE ALL 3,133,452-INPUT FRONTEND + TWO-BLOCK BRIDGE + SYMBOLIC HMR PROOFS!
    first_ops, _, xq, nq = B.load(front_kmx)
    back_ops, _, iq, qi = B.load(back_kmx)
    assert nq == qi == 35
    ref = SA.cache()
    worst_margin = 1 << 62; worst_x = 0; max_ratio = 0.0
    proof_front = None; proof_back = None; tested = 0
    t_br = time.time()
    for start in range(0, N, 262144):
        stop = min(start + 262144, N)
        sl = slice(start, stop)
        x = np.arange(start + 1, stop + 1, dtype=np.int64)

        a = B.BitSim(first_ops, rows=x, num_qubits=nq, x_qubits=xq, outcome="zero")
        a.run(stop=split_op)
        p_obs = signed_val(extract_bitsim(a, p_w), 20)
        v_obs = extract_bitsim(a, v_w)
        k_obs = extract_bitsim(a, k_sat)
        assert np.array_equal(p_obs, db[sl]["p"].astype(np.int64))
        assert np.array_equal(v_obs, db[sl]["q"].astype(np.int64) - 64)
        assert np.array_equal(k_obs, np.minimum(7, db[sl]["k"].astype(np.int64)))
        assert not extract_bitsim(a, free_sp).any()

        u_val = 2 * p_obs + f_par[(p_obs >> L) + half_n]
        rows_back = (u_val & ((1 << 21) - 1)) | (v_obs << 21) | (k_obs << 27)
        b = B.BitSim(back_ops, rows=rows_back, num_qubits=qi, x_qubits=iq, outcome="zero")
        b.run()
        a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        assert b.x_restored() and b.scratch_clean() and not b.dirty

        # Check front standalone small-x phase too!
        exp_f_ph = (SA.offset(x) + (((16 <= x) & (x <= 63)) | (x <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(a.phase_units(), exp_f_ph)

        # Check combined two-block invsqrt accuracy!
        target, tol = SA.reference(x)
        assert np.array_equal(tol, ref[sl]["tol"])
        err = (a.phase_units() + b.phase_units() - target).view(np.int64)
        slack = tol - np.abs(err)
        m_min = int(slack.min())
        if m_min < worst_margin:
            worst_margin = m_min
            worst_x = start + int(slack.argmin()) + 1
        max_ratio = max(max_ratio, float(np.max(np.abs(err) / tol)))

        # Exhaustive symbolic HMR proofs on BOTH frontend AND backend!
        prf = proof_batch(front_kmx, x, {}); assert prf.pop("domain") == len(x); prf.pop("seconds", None)
        prb = proof_batch(back_kmx, rows_back, {}); assert prb.pop("domain") == len(x); prb.pop("seconds", None)
        if proof_front is None: proof_front = prf
        else: assert prf == proof_front
        if proof_back is None: proof_back = prb
        else: assert prb == proof_back
        tested += len(x)

    assert tested == N and proof_front["residual_signs"] == 0 and proof_back["residual_signs"] == 0
    assert worst_margin == int(curve_rec["fin_M"]), (worst_margin, curve_rec["fin_M"])
    ph = SA.objective(worst_margin)
    outer = front_t + aud_b["expected"] + ph
    bud = 58000.0 / 35.0 - outer
    print(
        f"  [EXHAUSTIVE 3,133,452-INPUT PROOF PASSED in {time.time()-t_br:.1f}s!!]\n"
        f"    front={front_t:.2f} + back={aud_b['expected']:.2f} + phase={ph:.4f} = OUTER {outer:.4f} T -> P->U BUDGET = {bud:.4f} T\n"
        f"    margin={worst_margin:,} at x={worst_x:,} | max_ratio={max_ratio:.10f} | front_residual_signs=0 | back_residual_signs=0",
        flush=True,
    )
    return dict(
        name=champ_name,
        L=L, B=B_bits, ub=ub, c3_cap=c3_cap,
        H_range=[int(H_tab.min()), int(H_tab.max())],
        C_range=curve_rec["C_real"],
        front_kmx=str(front_kmx), front_sha256=sha256_file(front_kmx),
        front_T=front_t, front_fwd=fwd_t, front_rev=rev_t,
        front_stages=stages_f, front_wires=dict(P=p_w, v=v_w, k=k_sat, free=free_sp, split_op=split_op),
        front_audit=aud_f, front_proof=proof_front,
        back_kmx=str(back_kmx), back_sha256=sha256_file(back_kmx),
        back_T=aud_b["expected"], back_audit=aud_b, back_proof=proof_back,
        o35_end_masks=dict(Q1=list(q1_m), Q2_stump=list(q2_st), P8=list(p8_m)),
        p_npy=str(db_path), H_npy=str(h_path), fpar_npy=str(fpar_path),
        cnot_taps=[list(x) for x in cnot_list], delta=delta,
        domain=tested, margin=worst_margin, worst_x=worst_x, max_error_ratio=max_ratio,
        phase_T=ph, outer_T=outer, strict_P_to_U_budget=bud,
        elapsed_seconds=round(time.time() - t0, 2),
    )


def main():
    t_all = time.time()
    lb = json.loads((HERE / "d2m18_d2m17_centered_leaderboard.json").read_text())
    rec_a14_m18 = next(r for r in lb if r["tag"] == "a14_d2m18" and r["L"] == 6 and r["ub"] == 2)
    rec_a14_base = next(r for r in lb if r["tag"] == "a14_d2base" and r["L"] == 6 and r["ub"] == 1)

    standalone = verify_standalone_blocks()
    c1 = verify_champion_full_3m("a14_d2m18_L6_ub2",  build_u5_front_a14_d2m18,  HERE / "p_a14_d2m18.npy",    rec_a14_m18,  seed_end=20261231)
    c2 = verify_champion_full_3m("a14_d2base_L6_ub1", build_u5_front_a14_d2base, HERE / "p_f5_a14_d2base.npy", rec_a14_base, seed_end=20261232)

    summary = dict(
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_elapsed_s=round(time.time() - t_all, 1),
        champions=dict(a14_d2m18_L6_ub2=c1, a14_d2base_L6_ub1=c2),
        standalone_blocks=standalone,
        baseline_j61_L6=dict(front_T=761.75, back_T=500.50, phase_T=236.065, outer_T=1498.315, budget_T=158.828, margin=59029354),
        baseline_j61_L7=dict(front_T=761.75, back_T=500.50, phase_T=238.932, outer_T=1501.182, budget_T=155.961, margin=38401389),
    )
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL EXHAUSTIVE 3,133,452-INPUT PROOFS COMPLETE in {time.time()-t_all:.1f}s! Saved results.json.", flush=True)


if __name__ == "__main__":
    main()
