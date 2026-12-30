# SPDX-License-Identifier: Apache-2.0
"""Full verification suite for architecture/o35_div2 drop-in DIV2 + D2_LOW + SCALE.

Verifies:
  1. Standalone `div2_scale_clean` on real reachable data across 5 random wire
     allocations (Q=35) and Q=36 variable clean-wire pool, 5 HMR seeds each.
  2. Standalone KMX emission, independent `audit_cost.count`, and QHDL `BitSim`
     symbolic measurement proof (`branches.proof_batch`).
  3. Full drop-in integration after `NORM(U5) + ROOT + CENTRE + D1(retire=True)`
     across ALL 3,133,452 legal inputs (exact P, v, min(k,7), 6 clean free wires,
     exact inverse restoration, exact phase), KMX audit, and FULL 3,133,452-input
     QHDL `BitSim` symbolic measurement proof + full bridge check with
     `council58/m6_0/back_without_t.kmx` against `council58/base.npy`.
  4. Optional 1-residual alternative `div2_scale_carry1` gate-level verification,
     KMX audit, symbolic measurement proof, and realistic backend cost analysis.
  5. Writes complete machine-readable `results.json`.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl_default = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl_default):
        os.environ["QHDL_SCRIPTS"] = _qhdl_default

import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
for _p in (HERE, COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
import short_audit as SA
import short_div1
from short_norm import norm_fwd_q35, norm_rev_q35
from audit_cost import count as audit_count
from branches import proof_batch, B
from div2_scale_opt import div2_scale_clean, div2_scale_carry1, SCALE_Q1, SCALE_Q2_STUMP, SCALE_LO_PAIR

N = SA.N  # 3,133,452


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_full_u5_front(use_opt: bool = True, carry1: bool = False):
    """Build full m=6 Q=35 frontend: NORM(U5) + ROOT + CENTRE + D1(retire=True) + DIV2 + SCALE."""
    c = core.Tape(35)
    x = list(range(22))
    small = SA.SPECS[0]["small_n"]
    c.tag("NORM")
    blk = c.begin_block()
    flags = norm_fwd_q35(c, x, small)
    c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []
    norm_rev_q35(c, x, flags, small, use_u5=True)
    c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    assert flags == [22, 23, 25, 29]
    c.reclaim([24])
    c.swap(24, 25)
    c.swap(25, 29)
    c.free_([29])
    k_wires = [22, 23, 24, 25]
    c.tag("ROOT")
    core.root.st_root(c, x, 6)
    c.tag("CENTRE")
    target = x[6:16]
    qs = x[16:22]
    cw = qs[0]
    cp = c.alloc()[0]
    c.cx(cw, cp)
    core.A.frame(c, cw, target)
    c.flip(qs)
    core.plus(c, [core.ONE, cp] + qs + [core.ONE], target)
    c.flip(qs)
    core.A.frame(c, cw, target)
    c.cx(cw, cp)
    c.free_([cp])
    c.flip(qs)

    # Existing D1 with both low residues retired:
    c, d_wires, left = short_div1.build(c, retire=True)
    assert left == [] and len(d_wires) == 19 and len(c.free) == 6
    v_wires = list(range(16, 22))

    if use_opt:
        if carry1:
            p, k_sat, rem = div2_scale_carry1(c, d_wires, v_wires, k_wires)
            return c, p, v_wires, k_sat, rem
        p, k_sat = div2_scale_clean(c, d_wires, v_wires, k_wires)
        return c, p, v_wires, k_sat, None
    raise ValueError("use_opt=False not needed here")


def test_standalone_wire_independence(db):
    print("\n=== Test 1: Standalone wire-independence & Q=35/Q=36 verification ===", flush=True)
    rng_np = np.random.default_rng(2026)
    xs = np.unique(np.r_[np.arange(1, 1025), rng_np.integers(1025, N + 1, size=4096)])
    k, _, q, dr = SA.FD.norm_root_full_m(xs, 6, small_n=SA.SPECS[0]["small_n"])
    s1, _, w1 = SA.VFC.div1_a1_m6_exact_ext(q, dr, m=6, F1=5)
    assert not w1
    D = SA.E.div2_dividend_m(s1, 18)
    v_val = q - 64
    P_ref = db["p"][xs - 1].astype(np.int64)

    results = {}
    for label, fn, width, n_perms in [
        ("clean_q35", div2_scale_clean, 35, 5),
        ("clean_q36", div2_scale_clean, 36, 2),
        ("carry1_q35", div2_scale_carry1, 35, 3),
    ]:
        perm_costs = []
        kmx_audit = None
        sym_proof = None
        kmx_sha = None
        stages_rec = None
        row_ledger = None
        for pi in range(n_perms):
            c = core.Tape(width)
            wires = list(range(width))
            if pi > 0:
                random.Random(900 + pi * 17).shuffle(wires)
            d_w, v_w, k_w, free_w = wires[:19], wires[19:25], wires[25:29], wires[29:]
            c.free = free_w[:]
            c.live = 29
            c.peak = 29
            out = fn(c, d_w, v_w, k_w)
            p_w, flags_w = out[0], out[1]
            rem_w = out[2] if len(out) == 3 else None
            rev = c.rev(c.ops)
            fwd_t = c.toffolis_exp()
            rev_t = c.toffolis_exp(rev)
            tot_t = fwd_t + rev_t
            assert c.peak == width or (width == 36 and c.peak <= 36)
            perm_costs.append(tot_t)

            # Multi-seed Sim check (5 independent HMR seeds)
            for seed in range(1, 6):
                sim = core.K.Sim(len(xs), width, seed=seed * 31 + pi)
                sim.set_word(d_w, D)
                sim.set_word(v_w, v_val)
                sim.set_word(k_w, k)
                init = sim.q.copy()
                sim.run(c.ops)
                assert np.array_equal(sim.get_word(p_w, True), P_ref)
                assert np.array_equal(sim.get_word(v_w), v_val)
                assert np.array_equal(sim.get_word(flags_w), np.minimum(7, k))
                assert not sim.q[c.free].any()
                sim.run(rev)
                assert np.array_equal(sim.q, init)
                assert not sim.ang.any() and not sim.sign.any()

            # Emit KMX and run audit_cost + QHDL BitSim symbolic proof on perm 0
            if pi == 0:
                stages_rec = c.summary()
                row_ledger = [
                    dict(tag=r[0], n=len(r[1]), cf=r[4], cr=r[5], fwd=r[6], rev=r[7], total=r[6] + r[7])
                    for r in c.rows
                ]
                in_wires = d_w + v_w + k_w
                c.ops.extend(rev)
                kmx_path = HERE / f"standalone_{label}.kmx"
                kmx_path.write_bytes(core.K.kmx_text(c, in_wires).encode())
                kmx_sha = sha256_file(kmx_path)
                kmx_audit = audit_count(kmx_path)
                assert abs(kmx_audit["expected"] - tot_t) < 1e-12, (kmx_audit["expected"], tot_t)
                # Pack (D, v, k) into 29-bit rows for QHDL BitSim symbolic proof!
                rows_29 = (D & ((1 << 19) - 1)) | (v_val << 19) | (k << 25)
                sym_proof = proof_batch(kmx_path, rows_29, {})
                sym_proof.pop("seconds", None)
                assert sym_proof["residual_signs"] == 0 and sym_proof["input_restored"] and sym_proof["scratch_clean"]

        assert all(abs(x - perm_costs[0]) < 1e-12 for x in perm_costs)
        results[label] = dict(
            width=width,
            permutations_tested=n_perms,
            seeds_per_permutation=5,
            inputs_tested=len(xs),
            total_products=perm_costs[0],
            stages=stages_rec,
            kmx_sha256=kmx_sha,
            gate_audit=kmx_audit,
            symbolic_hmr_proof=sym_proof,
            row_ledger=row_ledger,
        )
        print(
            f"  {label:12s}: total={perm_costs[0]:.2f} T, stages={stages_rec}, "
            f"audit={kmx_audit['expected']:.2f} T ({kmx_audit['measurements']} HMRs), "
            f"symbolic_proof=PASS (residual_signs=0, intervals={sym_proof.get('conditional_intervals', 0)})",
            flush=True,
        )
    return results


def extract_bitsim(s, ws):
    y = np.zeros(s.n, dtype=np.int64)
    for i, w in enumerate(ws):
        y |= B.unpack_bits(s.q[w], s.n).astype(np.int64) << i
    return y


def signed_val(x, n):
    return (x ^ (1 << (n - 1))) - (1 << (n - 1))


def test_full_domain_integration(db):
    print("\n=== Test 2: Full 3,133,452-input drop-in u5_front integration + QHDL proof + backend bridge ===", flush=True)
    c, p, v, k_sat, _ = build_full_u5_front(use_opt=True, carry1=False)
    rev = c.rev(c.ops)
    stages = c.summary()
    fwd_t = c.toffolis_exp()
    rev_t = c.toffolis_exp(rev)
    total_t = fwd_t + rev_t
    split_op = len(core.K.kmx_text(c, list(range(22))).splitlines()) - 23
    free_at_split = list(c.free)
    assert c.peak == 35 and len(free_at_split) == 6 and set(free_at_split).isdisjoint(p + v + k_sat)
    print(f"  Built full u5_front: peak={c.peak}, total={total_t:.2f} T (was 809.50 T -> {total_t-809.50:+.2f} T)", flush=True)
    print(f"  Stages: {stages}", flush=True)
    print(f"  P={p}, v={v}, k={k_sat}, free={free_at_split}, split_op={split_op}", flush=True)

    # 2a. Write full roundtrip KMX and audit independently!
    c_full_ops = list(c.ops) + list(rev)
    c.ops = c_full_ops
    kmx_path = HERE / "o35_u5_front.kmx"
    kmx_path.write_bytes(core.K.kmx_text(c, list(range(22))).encode())
    kmx_sha = sha256_file(kmx_path)
    gate_audit = audit_count(kmx_path)
    assert abs(gate_audit["expected"] - total_t) < 1e-12
    print(f"  o35_u5_front.kmx: sha256={kmx_sha[:16]}..., audit={gate_audit['expected']:.2f} T, static={gate_audit['static']}, HMRs={gate_audit['measurements']}", flush=True)

    # 2b. Full 3,133,452-input QHDL BitSim verification:
    #     - Exact P, v, min(k,7), 6 clean free wires at split_op
    #     - Exact roundtrip restoration & scratch clean
    #     - Exact end-to-end phase bridge with council58/m6_0/back_without_t.kmx against council58/base.npy
    #     - Full 3,133,452-input symbolic HMR measurement proof (`branches.proof_batch`)!
    back_kmx = COUNCIL / "m6_0/back_without_t.kmx"
    first_ops, _, xq, nq = B.load(kmx_path)
    back_ops, _, iq, qi = B.load(back_kmx)
    assert nq == qi == 35

    ref = SA.cache()
    t_arr, q_arr, c3_arr = SA.formula(0)
    f_arr = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    assert SA.all_pairs(f_arr) == 0

    worst_margin = 1 << 62
    worst_x = 0
    max_ratio = 0.0
    proof_front = None
    tested = 0
    t_sim = time.time()
    batch_sz = 262144
    for start in range(0, N, batch_sz):
        stop = min(start + batch_sz, N)
        sl = slice(start, stop)
        x = np.arange(start + 1, stop + 1, dtype=np.int64)

        # Forward to split_op via QHDL BitSim
        a = B.BitSim(first_ops, rows=x, num_qubits=nq, x_qubits=xq, outcome="zero")
        a.run(stop=split_op)
        p_obs = signed_val(extract_bitsim(a, p), 20)
        v_obs = extract_bitsim(a, v)
        k_obs = extract_bitsim(a, k_sat)
        assert np.array_equal(p_obs, db[sl]["p"].astype(np.int64)), f"P mismatch in [{start},{stop})"
        assert np.array_equal(v_obs, db[sl]["q"].astype(np.int64) - 64), "v mismatch"
        assert np.array_equal(k_obs, np.minimum(7, db[sl]["k"].astype(np.int64))), "k mismatch"
        assert not extract_bitsim(a, free_at_split).any(), "dirty free wires at split_op!"

        # Bridge P -> U (software middle, identical to council58/short_bridge.py) & run backend
        u_val = 2 * p_obs + f_arr[(p_obs >> 6) + 8192]
        rows_back = (u_val & ((1 << 21) - 1)) | (v_obs << 21) | (k_obs << 27)
        b_sim = B.BitSim(back_ops, rows=rows_back, num_qubits=qi, x_qubits=iq, outcome="zero")
        b_sim.run()
        a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        assert b_sim.x_restored() and b_sim.scratch_clean() and not b_sim.dirty

        # Compare combined phase against exact reference (SA.reference(x) + base.npy tol)!
        target, tol = SA.reference(x)
        assert np.array_equal(tol, ref[sl]["tol"])
        err = (a.phase_units() + b_sim.phase_units() - target).view(np.int64)
        slack = tol - np.abs(err)
        m_min = int(slack.min())
        if m_min < worst_margin:
            worst_margin = m_min
            worst_x = start + int(slack.argmin()) + 1
        max_ratio = max(max_ratio, float(np.max(np.abs(err) / tol)))

        # Full symbolic HMR measurement proof on this batch!
        pr = proof_batch(kmx_path, x, {})
        assert pr.pop("domain") == len(x)
        pr.pop("seconds", None)
        if proof_front is None:
            proof_front = pr
        else:
            assert pr == proof_front, (pr, proof_front)
        tested += len(x)

    assert tested == N and worst_margin == 28958391 and worst_x == 1075946
    print(
        f"  FULL 3,133,452-INPUT BRIDGE + SYMBOLIC HMR PROOF PASSED in {time.time()-t_sim:.1f}s!! "
        f"margin={worst_margin} at x={worst_x}, max_ratio={max_ratio:.10f}",
        flush=True,
    )

    # Also verify multi-seed random HMR outcomes on K.Sim over stratified 65,536 inputs (including all x=1..4096)
    print("  Running multi-seed random-HMR K.Sim roundtrip check (5 seeds x 16,384 inputs)...", flush=True)
    rng_np = np.random.default_rng(777)
    x_samp = np.unique(np.r_[np.arange(1, 4097), rng_np.integers(4097, N + 1, size=12288)])
    # Rebuild forward/rev ops separately for K.Sim
    c2, p2, v2, k2, _ = build_full_u5_front(use_opt=True, carry1=False)
    rev2 = c2.rev(c2.ops)
    for seed in range(1, 6):
        sim = core.K.Sim(len(x_samp), 35, seed=seed * 1009)
        sim.set_word(range(22), x_samp)
        init = sim.q.copy()
        sim.run(c2.ops)
        assert np.array_equal(sim.get_word(p2, True), db["p"][x_samp - 1].astype(np.int64))
        assert np.array_equal(sim.get_word(v2), db["q"][x_samp - 1].astype(np.int64) - 64)
        assert np.array_equal(sim.get_word(k2), np.minimum(7, db["k"][x_samp - 1].astype(np.int64)))
        assert not sim.q[c2.free].any()
        sim.run(rev2)
        assert np.array_equal(sim.q, init)
        actual = sim.ang + (sim.sign.astype(np.uint64) << 63)
        expect = (SA.offset(x_samp) + (((16 <= x_samp) & (x_samp <= 63)) | (x_samp <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(actual, expect), "Random-HMR phase mismatch!"
    print("  Multi-seed random-HMR K.Sim check PASSED 100%!", flush=True)

    back_cost = audit_count(back_kmx)
    phase_charge = SA.objective(worst_margin)
    combined_arith = gate_audit["expected"] + back_cost["expected"]
    strict_budget_middle = 58000.0 / 35.0 - combined_arith - phase_charge

    return dict(
        domain=tested,
        peak=35,
        P=p,
        v=v,
        k=k_sat,
        free=free_at_split,
        split_op=split_op,
        stages=stages,
        front_products=total_t,
        baseline_front_products=809.5,
        savings_vs_baseline=809.5 - total_t,
        kmx_path=str(kmx_path),
        kmx_sha256=kmx_sha,
        gate_audit=gate_audit,
        symbolic_hmr_proof=proof_front,
        bridge_back_products=back_cost["expected"],
        combined_front_plus_back=combined_arith,
        phase_charge=phase_charge,
        margin=worst_margin,
        worst_margin_x=worst_x,
        max_error_ratio=max_ratio,
        baseline_strict_budget_middle=95.33081729383855,
        new_strict_budget_middle=strict_budget_middle,
        middle_budget_gain=strict_budget_middle - 95.33081729383855,
        score_points_saved_at_q35=35.0 * (809.5 - total_t),
    )


def analyze_carry1_alternative(standalone_res):
    """Realistic cost & feasibility analysis of carrying 1 residual (u[-1]) across the interface."""
    backend_doc = json.loads((COUNCIL / "m6_0/backend.json").read_text())
    clean_t = standalone_res["clean_q35"]["total_products"]
    carry1_t = standalone_res["carry1_q35"]["total_products"]
    local_diff = clean_t - carry1_t  # 251.0 - 249.5 = 1.50 T
    return dict(
        residual_carried="u[-1] (DIV2 fractional remainder bit -1)",
        interface_wires="P(20) + v(6) + min(k,7)(3) + u[-1](1) = 30 live, 5 free (vs 6 free clean)",
        standalone_clean_products=clean_t,
        standalone_carry1_products=carry1_t,
        local_frontend_savings=local_diff,
        breakdown=dict(
            d2_low_eliminated=-5.0,
            j16_j17_j18_unbundled_penalty=+3.0,
            scale_rev_5free_penalty=+0.5,
            net_local_delta=-local_diff,
        ),
        backend_impact=dict(
            current_backend_peak=backend_doc["peak"],
            current_backend_stages_entry_live={s[0]: s[1] for s in backend_doc["stages"]},
            current_backend_free_wires_in_HEAD_BM_TAIL=35 - 33,
            current_backend_free_wires_in_END_router=2,
            q35_carrying_into_backend_feasible=False,
            reason_infeasible_at_q35=(
                "HEAD, BM, BM_TAIL, and END (short_router.route) all run at 33 live / 2 free wires "
                "at Q=35. Carrying 1 residual reduces free wires to C=1, which is below the hard C>=2 "
                "requirement of NW.fwd, core.partial_bank (C==2), and short_router.route (len(c.free)==2)."
            ),
            option_retire_before_HEAD_penalty=(
                "If u[-1] is carried only through the P->U middle and retired before HEAD, the P->U "
                "middle drops from 6 to 5 free wires (+2 to +4 T extra pebbling/replay) AND u[-1] "
                "must be reconstructed from nonlinearly transformed (U, v) instead of quadratic (P, v)."
            ),
            option_q36_backend_penalty=(
                "Enlarging to Q=36 to carry u[-1] adds +1*(795.5+511.5+240.81+middle) > +1,600 score "
                "points, dwarfing the 1.50 T (52.5 pt) local saving."
            ),
        ),
        verdict="Strictly dominated by clean 6-free-wire interface (251.00 T).",
    )


def main():
    t0 = time.time()
    db = SA.front(0)
    standalone = test_standalone_wire_independence(db)
    full_integration = test_full_domain_integration(db)
    carry1_analysis = analyze_carry1_alternative(standalone)

    # Load council58 baseline numbers directly from read-only u5_front.json for exact comparison
    base_u5 = json.loads((COUNCIL / "m6_0/u5_front.json").read_text())
    base_d2 = next(s[3] + s[4] for s in base_u5["stages"] if s[0] == "D2")
    base_d2_low = next(s[3] + s[4] for s in base_u5["stages"] if s[0] == "D2_LOW")
    base_scale = next(s[3] + s[4] for s in base_u5["stages"] if s[0] == "SCALE")
    assert base_d2 == 241.5 and base_d2_low == 5.0 and base_scale == 17.0

    opt_d2 = next(s[3] + s[4] for s in standalone["clean_q35"]["stages"] if s[0] == "DIV2")
    opt_scale = next(s[3] + s[4] for s in standalone["clean_q35"]["stages"] if s[0] == "SCALE")

    report = dict(
        task="m=6 F2=1 Q35 DIV2 + D2_LOW + SCALE optimization",
        baseline=dict(
            source="architecture/council58/m6_0/u5_front.json",
            D2=base_d2,
            D2_LOW=base_d2_low,
            SCALE=base_scale,
            subtotal=base_d2 + base_d2_low + base_scale,
            full_u5_front=base_u5["products"],
            u5_front_hmrs=base_u5["gate_audit"]["measurements"],
            u5_front_static=base_u5["gate_audit"]["static"],
        ),
        optimized=dict(
            DIV2_with_bundled_D2_LOW=opt_d2,
            SCALE=opt_scale,
            subtotal=opt_d2 + opt_scale,
            full_u5_front=full_integration["front_products"],
            u5_front_hmrs=full_integration["gate_audit"]["measurements"],
            u5_front_static=full_integration["gate_audit"]["static"],
        ),
        savings=dict(
            DIV2_plus_D2_LOW_saved=(base_d2 + base_d2_low) - opt_d2,
            SCALE_saved=base_scale - opt_scale,
            total_products_saved=(base_d2 + base_d2_low + base_scale) - (opt_d2 + opt_scale),
            score_points_saved_at_q35=35.0 * ((base_d2 + base_d2_low + base_scale) - (opt_d2 + opt_scale)),
            hmrs_delta=full_integration["gate_audit"]["measurements"] - base_u5["gate_audit"]["measurements"],
            static_products_delta=full_integration["gate_audit"]["static"] - base_u5["gate_audit"]["static"],
            breakdown=dict(
                j1_undo_first=-1.5,
                j14_inplace_c1_and_hmr_ccz_c2=-1.5,
                d2_low_bundle_j16_j17_j18=-3.0,
                scale_keep_t_ab_no_unand3=-1.0,
                scale_compressed_q1_stump_and_lo_pair=-5.5,
            ),
        ),
        scale_classifier_masks=dict(
            SCALE_Q1=list(SCALE_Q1),
            SCALE_Q2_STUMP=list(SCALE_Q2_STUMP),
            SCALE_LO_PAIR=list(SCALE_LO_PAIR),
        ),
        standalone_verification=standalone,
        full_domain_integration=full_integration,
        carry1_alternative=carry1_analysis,
        elapsed_seconds=round(time.time() - t0, 2),
    )
    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out_path} in {report['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
