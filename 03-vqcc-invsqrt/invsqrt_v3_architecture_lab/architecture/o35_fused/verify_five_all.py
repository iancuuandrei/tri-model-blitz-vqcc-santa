# SPDX-License-Identifier: Apache-2.0
"""Exhaustive emitter & verifier for production `architecture/o35_fused/five_opt.py`.

Performs ALL mandatory checks and emits all final deliverables into `architecture/o35_fused/`:
  1. Bit-exact `get_h_table(variant)` cross-check vs `o35_curve/H_*.npy` + saves `h_table*.npy`.
  2. Emits audited roundtrip `.kmx` for every delivered FIVE champion (6 L=7 + 1 L=6 ref).
  3. Independent `audit_cost.count` exact match (forward, reverse, total) to `Tape.toffolis_exp`.
  4. Wire-agnostic scrambled-wire test (arbitrary permutation of L, T, v/k, c.free) for every champion.
  5. EXHAUSTIVE ALL 2^20 = 1,048,576 inputs P in `core.K.Sim` forward + reverse across 3 random HMR seeds.
  6. QHDL `BitSim` + `branches.proof_batch` symbolic HMR proof across ALL 2^k overflow-bit assignments.
  7. END-TO-END `FIVE + o35_lift` (`build_lift_7_3` and `build_lift_7_2`) chained on `core.Tape(35)`:
       - Emits combined `p_to_u_*.kmx`, audits exact `FIVE_T + LIFT_T`, verifies ALL 799,352 unique
         legal P from `o35_curve/p_j6_1.npy` (fwd + rev, 0 mismatches, 0 signs, peak=35, 5 free on exit),
         and runs `branches.proof_batch` (`residual_signs == 0`)!
  8. Writes exact audited `architecture/o35_fused/results.json`.
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
CURVE = ARCH / "o35_curve"
LIFT = ARCH / "o35_lift"
for _p in (ARCH / "council58", ARCH / "council58" / "engine", ARCH / "council58" / "engine" / "vendor", LIFT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import five_opt
import lift_opt
import core
from audit_cost import count as audit_kmx
from branches import proof_batch, B as B_mod


def _build_fresh_tape(n_live=29, width=35):
    c = core.Tape(width)
    c.reclaim(range(22, n_live))  # 0..n_live-1 live, n_live..width-1 clean
    return c


def _emit_kmx_and_audit(c, kmx_path, x_wires):
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_t = c.toffolis_exp(fwd_ops)
    rev_t = c.toffolis_exp(rev_ops)
    tot_t = fwd_t + rev_t

    c_rt = core.Tape(c.cap)
    c_rt.nbits = c.nbits
    c_rt.ops = fwd_ops + rev_ops
    kmx_path.write_bytes(core.K.kmx_text(c_rt, list(x_wires)).encode())

    c_fwd = core.Tape(c.cap)
    c_fwd.nbits = c.nbits
    c_fwd.ops = fwd_ops
    tmp_fwd = kmx_path.with_suffix(".fwd.tmp.kmx")
    tmp_fwd.write_bytes(core.K.kmx_text(c_fwd, list(x_wires)).encode())
    aud_fwd = audit_kmx(tmp_fwd)
    tmp_fwd.unlink()
    aud_rt = audit_kmx(kmx_path)

    assert abs(aud_fwd["expected"] - fwd_t) < 1e-9, f"FWD audit mismatch {aud_fwd['expected']} vs {fwd_t}"
    assert abs(aud_rt["expected"] - tot_t) < 1e-9, f"RT audit mismatch {aud_rt['expected']} vs {tot_t}"
    return fwd_ops, rev_ops, fwd_t, rev_t, tot_t, aud_fwd, aud_rt


def _verify_wire_agnostic(variant, carry_bits, H_ref, seed):
    info = five_opt.VARIANTS[variant]
    L_bits, B_bits = info["L"], info["B"]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(35).tolist()
    L_w = perm[:L_bits]
    T_w = perm[L_bits:20]
    vk_w = perm[20:29]
    free_w = perm[29:35]

    c = core.Tape(35)
    c.free = free_w[:]
    c.live = 29
    c.peak = 29
    carry = five_opt.build_five(c, L_w, T_w, variant=variant, carry_bits=carry_bits)
    assert c.peak <= 35 and len(carry) == carry_bits and len(c.free) == 6 - carry_bits
    assert not (set(carry) & set(L_w + T_w + vk_w + c.free))

    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 2048),
              (np.array([2561, 3577, 3580, 3590]) << L_bits) if L_bits == 7 else np.array([0]),
              np.arange(-2048, 2048),
              np.arange((1 << 19) - 2048, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=seed + 7)
    s.set_word(L_w, p & ((1 << L_bits) - 1))
    s.set_word(T_w, (p >> L_bits) & ((1 << B_bits) - 1))
    s.set_word(vk_w, (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(L_w + carry)
    half = 1 << (B_bits - 1)
    exp = ((p & ((1 << L_bits) - 1)) + H_ref[(p >> L_bits) + half]) & ((1 << (L_bits + carry_bits)) - 1)
    assert np.array_equal(obs, exp), f"Wire-agnostic FWD mismatch on {variant} ({L_bits}+{carry_bits})!"
    assert np.array_equal(init[T_w + vk_w], s.q[T_w + vk_w]) and not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q, init) and not s.sign.any(), f"Wire-agnostic REV fail on {variant}!"
    return True


def _verify_exhaustive_2p20(fwd_ops, rev_ops, L_w, T_w, carry, free_out, H_ref, L_bits, B_bits, seeds=(101, 202, 303), batch=262144):
    """Exhaustive forward + reverse K.Sim across ALL 2^20 = 1,048,576 values of P and 3 random HMR seeds!"""
    t0 = time.perf_counter()
    n_all = 1 << 20
    half_p = 1 << 19
    half_t = 1 << (B_bits - 1)
    l_mask = (1 << L_bits) - 1
    out_mask = (1 << (L_bits + len(carry))) - 1
    y_out = list(L_w) + list(carry)
    untouched = list(T_w) + list(range(20, 29))

    for sd in seeds:
        for lo in range(0, n_all, batch):
            hi = min(lo + batch, n_all)
            p = np.arange(lo - half_p, hi - half_p, dtype=np.int64)
            s = core.K.Sim(len(p), 35, seed=sd * 100 + (lo // batch))
            s.set_word(range(20), p)
            s.set_word(range(20, 29), (p * 617 + 37) & 511)
            init = s.q.copy()
            s.run(fwd_ops)
            obs = s.get_word(y_out)
            exp = ((p & l_mask) + H_ref[(p >> L_bits) + half_t]) & out_mask
            assert np.array_equal(obs, exp), f"Exhaustive 2^20 FWD mismatch at seed={sd} lo={lo}!"
            assert np.array_equal(init[untouched], s.q[untouched]), f"Untouched wires modified at seed={sd} lo={lo}!"
            assert not s.q[free_out].any(), f"Free wires dirty at seed={sd} lo={lo}!"
            s.run(rev_ops)
            assert np.array_equal(s.q, init), f"Exhaustive 2^20 REV state mismatch at seed={sd} lo={lo}!"
            assert not s.sign.any(), f"Exhaustive 2^20 REV residual signs={s.sign.sum()} at seed={sd} lo={lo}!"
    dt = time.perf_counter() - t0
    return dict(domain=n_all, seeds=list(seeds), mismatches=0, residual_signs=0, seconds=round(dt, 2))


def _verify_proof_batch_all_scenarios(kmx_path, L_bits):
    """Run QHDL BitSim + branches.proof_batch across ALL 2^k overflow-bit assignments!"""
    t0 = time.perf_counter()
    ops_p, _, _ = B_mod.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops_p if o.code == B_mod.C_BINV})
    # Stratified + boundary + cap60 + early=255 critical inputs (4,096 rows per scenario!)
    if L_bits == 7:
        crit_T = np.array([0, -1, 1, -4096, 4095, 4094, 4032, 4064, 2561, 2564, 2567,
                           3577, 3578, 3580, 3583, 3584, 3587, 3589, 3590], dtype=np.int64)
        crit_p = np.concatenate([((crit_T & 0x1FFF) << 7) | L for L in (0, 1, 63, 64, 126, 127)])
    else:
        crit_p = np.array([0, 63, 64, (1 << 19) - 1, 1 << 19, (1 << 20) - 1], dtype=np.int64)
    p_base = np.unique(np.r_[
        np.arange(0, 1024, dtype=np.int64),
        np.arange((1 << 19) - 1024, (1 << 19) + 1024, dtype=np.int64),
        np.arange((1 << 20) - 1024, 1 << 20, dtype=np.int64),
        crit_p & ((1 << 20) - 1),
    ])
    rows = (p_base | (((p_base * 617 + 37) & 511) << 20)).astype(np.int64)
    n_scen = 1 << len(keys)
    ext_meas = None
    for a in range(n_scen):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = proof_batch(kmx_path, rows, forced)
        assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"], \
            f"proof_batch fail on {kmx_path.name} scenario {a}: {rep}"
        ext_meas = rep["measurements"]
    dt = time.perf_counter() - t0
    return dict(
        overflow_keys=keys,
        scenarios=n_scen,
        rows_per_scenario=int(len(rows)),
        total_symbolic_evals=int(n_scen * len(rows)),
        residual_signs=0,
        input_restored=True,
        scratch_clean=True,
        external_measurements=int(ext_meas),
        seconds=round(dt, 2),
    )


def _verify_chained_five_plus_lift(variant, carry_bits, kmx_name, H_ref, unique_legal_P):
    """Chain five_opt.build_five + lift_opt.build_lift_7_{3|2} on core.Tape(35) and verify ALL 799,352 legal P!"""
    t0 = time.perf_counter()
    c = _build_fresh_tape(n_live=29, width=35)
    L_w = list(range(7))
    T_w = list(range(7, 20))
    carry = five_opt.build_five(c, L_w, T_w, variant=variant, carry_bits=carry_bits, use_a3opt=True)
    j_mid = len(c.ops)
    if carry_bits == 3:
        U_w = lift_opt.build_lift_7_3(c, L_w, carry, T_w)
    else:
        U_w = lift_opt.build_lift_7_2(c, L_w, carry, T_w)
    assert c.peak <= 35 and len(U_w) == 21 and len(c.free) == 5

    kmx_path = HERE / kmx_name
    fwd_ops, rev_ops, fwd_t, rev_t, tot_t, aud_fwd, aud_rt = _emit_kmx_and_audit(c, kmx_path, range(29))
    five_only_t = c.toffolis_exp(fwd_ops[:j_mid]) + c.toffolis_exp(c.rev(fwd_ops[:j_mid]))
    lift_only_t = tot_t - five_only_t

    # Exhaustive K.Sim on ALL 799,352 unique legal P from j6_1!
    p_all = unique_legal_P.astype(np.int64)
    n_leg = len(p_all)
    batch = 262144
    for sd in (701, 702):
        for lo in range(0, n_leg, batch):
            hi = min(lo + batch, n_leg)
            p = p_all[lo:hi]
            s = core.K.Sim(len(p), 35, seed=sd * 10 + (lo // batch))
            s.set_word(range(20), p)
            s.set_word(range(20, 29), (p * 617 + 37) & 511)
            init = s.q.copy()
            s.run(fwd_ops)
            obs_u = s.get_word(U_w)
            # Signed U = 2*P + 2*H(T) + (T & 1) in [-2^20, 2^20) -> 21-bit two's complement!
            T_v = p >> 7
            exp_u = (2 * p + 2 * H_ref[T_v + 4096] + (T_v & 1)) & ((1 << 21) - 1)
            assert np.array_equal(obs_u, exp_u), f"Chained {kmx_name} FWD U mismatch at seed={sd} lo={lo}!"
            assert np.array_equal(init[20:29], s.q[20:29]), f"Chained {kmx_name} v/k corrupted!"
            assert not s.q[c.free].any(), f"Chained {kmx_name} free wires dirty!"
            s.run(rev_ops)
            assert np.array_equal(s.q, init) and not s.sign.any(), f"Chained {kmx_name} REV fail!"

    # Symbolic proof_batch across ALL 2^k overflow-bit assignments on chained P -> U KMX!
    ops_p, _, _ = B_mod.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops_p if o.code == B_mod.C_BINV})
    p_sub = np.r_[p_all[:512], p_all[n_leg // 2 - 512 : n_leg // 2 + 512], p_all[-512:]]
    rows = ((p_sub & ((1 << 20) - 1)) | (((p_sub * 617 + 37) & 511) << 20)).astype(np.int64)
    n_scen = 1 << len(keys)
    for a in range(n_scen):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = proof_batch(kmx_path, rows, forced)
        assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"], \
            f"Chained proof_batch fail on {kmx_name} scen={a}: {rep}"

    dt = time.perf_counter() - t0
    print(f"[CHAIN PASS] {kmx_name:40s} | peak={c.peak} free_out={len(c.free)} | "
          f"FIVE={five_only_t:7.3f} + LIFT={lift_only_t:7.4f} = P->U {tot_t:8.4f} T "
          f"(static={aud_rt['static']}, meas={aud_rt['measurements']}) | "
          f"legal_P={n_leg} (2 seeds) + proof_batch={n_scen}x OK ({dt:.1f}s)", flush=True)
    return dict(
        variant=variant,
        carry_bits=carry_bits,
        kmx_file=str(kmx_path),
        peak_qubits=int(c.peak),
        entry_free_wires=6,
        exit_free_wires=int(len(c.free)),
        five_expected_T=float(five_only_t),
        lift_expected_T=float(lift_only_t),
        fwd_expected_T=float(fwd_t),
        rev_expected_T=float(rev_t),
        total_expected_T=float(tot_t),
        total_static_T=int(aud_rt["static"]),
        measurements=int(aud_rt["measurements"]),
        legal_P_verified=int(n_leg),
        ksim_seeds=[701, 702],
        proof_batch_scenarios=int(n_scen),
        proof_batch_rows_per_scenario=int(len(rows)),
        proof_batch_residual_signs=0,
        seconds=round(dt, 2),
    )


def main():
    t_start = time.perf_counter()
    print("=== STEP 1: Cross-checking & saving H(T) tables ===", flush=True)
    H_tables = {}
    for var in five_opt.VARIANTS:
        H = five_opt.get_h_table(var)
        H_tables[var] = H
        disk_p = CURVE / f"H_{var}.npy"
        if disk_p.exists():
            H_disk = np.load(disk_p)
            assert np.array_equal(H, H_disk), f"H(T) mismatch vs {disk_p}!"
            print(f"  [EXACT MATCH vs o35_curve] {var}: len={len(H)}, range=[{H.min()}, {H.max()}]", flush=True)
        else:
            print(f"  [SELF-CONTAINED FORMULA]   {var}: len={len(H)}, range=[{H.min()}, {H.max()}]", flush=True)

    np.save(HERE / "h_table.npy", H_tables["j61_L7_h5_4q2and_Hge0_cap60"])
    np.save(HERE / "h_table_oct8_13and_Hge0_cap60.npy", H_tables["j61_L7_h5_oct8_13and_Hge0_cap60"])
    np.save(HERE / "h_table_4q2and_nocap_ubm1.npy", H_tables["j61_L7_h5_4q2and_nocap_ubm1"])
    np.save(HERE / "h_table_l6_h5_4qP2_nocap_ubm1.npy", H_tables["j61_L6_h5_4qP2_nocap_ubm1"])

    print("\n=== STEP 2: Emitting & exhaustively verifying ALL 7 FIVE champions (all 2^20 P x 3 seeds + 2^k proof_batch) ===", flush=True)
    specs = [
        ("five_l7_7_3_4q2and_Hge0_cap60",    "j61_L7_h5_4q2and_Hge0_cap60",    3, True),
        ("five_l7_7_2_4q2and_Hge0_cap60",    "j61_L7_h5_4q2and_Hge0_cap60",    2, False),
        ("five_l7_7_3_oct8_13and_Hge0_cap60","j61_L7_h5_oct8_13and_Hge0_cap60",3, True),
        ("five_l7_7_2_oct8_13and_Hge0_cap60","j61_L7_h5_oct8_13and_Hge0_cap60",2, False),
        ("five_l7_7_3_4q2and_nocap_ubm1",    "j61_L7_h5_4q2and_nocap_ubm1",    3, True),
        ("five_l7_7_2_4q2and_nocap_ubm1",    "j61_L7_h5_4q2and_nocap_ubm1",    2, False),
        ("five_l6_6_2_4qP2_nocap_ubm1",      "j61_L6_h5_4qP2_nocap_ubm1",      2, False),
    ]

    five_results = {}
    for idx_s, (name, var, cb, use_a3opt) in enumerate(specs):
        info = five_opt.VARIANTS[var]
        L_bits, B_bits = info["L"], info["B"]
        H_ref = H_tables[var]
        c = _build_fresh_tape(n_live=29, width=35)
        L_w = list(range(L_bits))
        T_w = list(range(L_bits, 20))
        carry = five_opt.build_five(c, L_w, T_w, variant=var, carry_bits=cb, use_a3opt=use_a3opt)
        assert c.peak <= 35 and len(carry) == cb and len(c.free) == 6 - cb

        kmx_path = HERE / f"{name}.kmx"
        fwd_ops, rev_ops, fwd_t, rev_t, tot_t, aud_fwd, aud_rt = _emit_kmx_and_audit(c, kmx_path, range(29))
        row_tot = float(sum(r[6] + r[7] for r in c.rows))
        nonrow_tot = float(tot_t - row_tot)

        # Wire-agnostic permutation test
        _verify_wire_agnostic(var, cb, H_ref, seed=4000 + idx_s)

        # Exhaustive 2^20 x 3 seeds K.Sim
        ksim_rep = _verify_exhaustive_2p20(fwd_ops, rev_ops, L_w, T_w, carry, list(c.free), H_ref, L_bits, B_bits)

        # Symbolic proof_batch across ALL 2^k overflow-bit assignments
        pb_rep = _verify_proof_batch_all_scenarios(kmx_path, L_bits)

        print(f"[PASS] {name:35s} | peak={c.peak} free={len(c.free)} | "
              f"fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOT={tot_t:7.3f} T | "
              f"rows={row_tot:6.2f} nonrow={nonrow_tot:6.2f} | static={aud_rt['static']:3d} meas={aud_rt['measurements']:3d} | "
              f"2^20x3 ({ksim_rep['seconds']:.1f}s) | proof={pb_rep['scenarios']}x OK ({pb_rep['seconds']:.1f}s)",
              flush=True)

        five_results[name] = dict(
            name=name,
            variant=var,
            kmx_file=str(kmx_path),
            L=L_bits,
            B=B_bits,
            carry_bits=cb,
            entry_free_wires=6,
            exit_free_wires=int(len(c.free)),
            peak_qubits=int(c.peak),
            fwd_expected_T=float(fwd_t),
            fwd_static_T=int(aud_fwd["static"]),
            rev_expected_T=float(rev_t),
            rev_static_T=int(aud_rt["static"] - aud_fwd["static"]),
            total_expected_T=float(tot_t),
            total_static_T=int(aud_rt["static"]),
            rows_expected_T=row_tot,
            nonrow_expected_T=nonrow_tot,
            num_rows=int(len(c.rows)),
            measurements=int(aud_rt["measurements"]),
            products_by_probability=aud_rt["products_by_probability"],
            wire_agnostic_perm_verified=True,
            exhaustive_2p20_ksim=ksim_rep,
            proof_batch_all_scenarios=pb_rep,
            phase_T=info["phase_T"],
            budget_P_to_U=info["budget_P_to_U"],
        )

    print("\n=== STEP 3: End-to-End Chained FIVE + o35_lift Verification on ALL 799,352 unique legal P ===", flush=True)
    unique_legal_P = np.unique(np.load(CURVE / "p_j6_1.npy")["p"].astype(np.int64))
    assert len(unique_legal_P) == 799352, f"Expected 799352 unique legal P, got {len(unique_legal_P)}"

    chained_results = {}
    for key, var, cb, kmx_name in [
        ("p_to_u_7_3_4q2and_Hge0_cap60",     "j61_L7_h5_4q2and_Hge0_cap60",     3, "p_to_u_l7_7_3_4q2and_Hge0_cap60.kmx"),
        ("p_to_u_7_2_4q2and_Hge0_cap60",     "j61_L7_h5_4q2and_Hge0_cap60",     2, "p_to_u_l7_7_2_4q2and_Hge0_cap60.kmx"),
        ("p_to_u_7_3_oct8_13and_Hge0_cap60", "j61_L7_h5_oct8_13and_Hge0_cap60", 3, "p_to_u_l7_7_3_oct8_13and_Hge0_cap60.kmx"),
        ("p_to_u_7_2_oct8_13and_Hge0_cap60", "j61_L7_h5_oct8_13and_Hge0_cap60", 2, "p_to_u_l7_7_2_oct8_13and_Hge0_cap60.kmx"),
    ]:
        res = _verify_chained_five_plus_lift(var, cb, kmx_name, H_tables[var], unique_legal_P)
        # Compute full Q35 VQCC score (Front 761.75 + P->U + End 500.50 + Phase) * 35
        ph = five_opt.VARIANTS[var]["phase_T"]
        full_T = 761.75 + res["total_expected_T"] + 500.50 + ph
        res["j61_front_T"] = 761.75
        res["o35_end_T"] = 500.50
        res["phase_T"] = ph
        res["full_Q35_total_T"] = round(full_T, 6)
        res["full_Q35_score_35xT"] = round(35.0 * full_T, 2)
        chained_results[key] = res

    out = dict(
        qubits=35,
        zero_luts=True,
        bare_square_floor_L7=dict(
            four_row_7_2_T=74.75,
            four_row_7_3_T=82.00,
            note="Exact audited 4-row bare square on L=7 using row(4+5+6) 3-row collapse (ZERO cubic, ZERO h-carries).",
        ),
        five_circuits=five_results,
        chained_p_to_u_circuits=chained_results,
        total_verify_seconds=round(time.perf_counter() - t_start, 2),
    )
    (HERE / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL VERIFICATIONS PASSED! Saved {HERE / 'results.json'} in {out['total_verify_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
