# SPDX-License-Identifier: Apache-2.0
"""Verification and benchmarking suite for architecture/o35_end.

Checks:
  1. Interchangeability with council58/short_end.make(cfg, high_t=False) and make(cfg, high_t=True).
  2. Exact gate-level K.Sim verification (qubit restoration, clean scratch, peak Q=35, exact phases,
     exact HMR signs across multiple random seeds) on quick (65,536) or full (3,133,452) domain.
  3. Independent KMX text emission and audit_cost.count verification (exact expected products,
     probability buckets, 33 arbitrary phases on <=4 wires, direct_t / clifford counts).
  4. Independent QHDL BitSim replay AND exact symbolic all-outcome HMR sign proof (branches.proof_batch)
     over every reachable backend input.
  5. Optional full Q35 bridge check joining council58/m6_0/u5_front.kmx + o35_end back_without_t.kmx.
"""
import os, sys, json, hashlib, time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
for _p in (str(HERE), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Point QHDL_SCRIPTS to local manwithacat-tools if unset
if "QHDL_SCRIPTS" not in os.environ:
    cand = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
    if cand.exists():
        os.environ["QHDL_SCRIPTS"] = str(cand)

import numpy as np
import short_end
import o35_end
from audit_cost import count
from branches import proof_batch, B


def expected_phase_units(y, k, fit, high_t):
    w = short_end.T.obs_standard(y, k)
    exp = (w.astype(np.uint64) << 28) + short_end.apply(w, fit["delta"]).astype(np.uint64)
    if not high_t:
        # When high_t=False, the k=8,9 33rd-bit eighth-turn (1<<61) is attributed to the front end!
        # Wait: let's check what short_end.make(cfg, high_t=False) actually omits:
        # short_end.py lines 99-105: top = (g ^ k9) ^ (k9 & y24) -> 1 on k=8, y24 on k=9!
        # Wait: in obs_standard, bit 33 is ((w >> 33) & 1)!
        # Let's subtract ((w >> 33) & 1) << 61!
        exp = exp - (((w >> 33) & 1).astype(np.uint64) << 61)
    return exp


def verify_mode(cfg, high_t, quick=True, do_qhdl=True, emit_kmx=True):
    t0 = time.time()
    mode_name = "high_t_true" if high_t else "high_t_false"
    print(f"\n================ VERIFYING o35_end.make(cfg, high_t={high_t}) ({'QUICK' if quick else 'FULL'}) ================", flush=True)

    c_base, doc_base = short_end.make(cfg, high_t=high_t)
    c_opt, doc_opt = o35_end.make(cfg, high_t=high_t)

    assert doc_opt["peak"] == 35, f"Peak Q={doc_opt['peak']} != 35"
    assert doc_opt["stages"] == doc_base["stages"], "MAIN stages changed unexpectedly!"
    end_base = sum(doc_base["endpoint"].values())
    end_opt = sum(doc_opt["endpoint"].values())
    saved = doc_base["arithmetic"] - doc_opt["arithmetic"]
    print(f"  Baseline arithmetic : {doc_base['arithmetic']:.2f} T (END = {end_base:.2f} T: {doc_base['endpoint']})", flush=True)
    print(f"  o35_end  arithmetic : {doc_opt['arithmetic']:.2f} T (END = {end_opt:.2f} T: {doc_opt['endpoint']})", flush=True)
    print(f"  Net saved           : {saved:.2f} T | Peak Q = {doc_opt['peak']}", flush=True)

    # 1. K.Sim verification (including multiple random HMR seeds on x=1..4096!)
    fit = cfg["phase_fit"]
    assert fit["bias"] == 0 and fit["mask"] == 0
    ref = short_end.cache()
    N_lim = 65536 if quick else short_end.N
    x_wires = list(range(21)) + list(range(23, 32))

    # Multi-seed HMR check on x=1..4096 (covers ALL k=7,8,9 plus k=5,6!)
    u0, v0, k0, y0, r0 = short_end.data(cfg, slice(0, 4096))
    exp0 = expected_phase_units(y0, k0, fit, high_t)
    for seed in (101, 202, 303, 404, 505):
        s = short_end.core.K.Sim(len(u0), 35, seed=seed)
        s.set_word(range(21), u0)
        s.set_word(range(23, 29), v0)
        s.set_word(range(29, 32), np.minimum(k0, 7))
        start_q = s.q.copy()
        s.run(c_opt.ops)
        actual = s.ang + (s.sign.astype(np.uint64) << 63)
        diff = (actual - exp0).view(np.int64)
        if np.any(start_q != s.q) or np.any(diff):
            bad_q = np.flatnonzero(np.any(start_q != s.q, 1))
            bad_p = np.flatnonzero(diff)
            raise AssertionError(
                f"Multi-seed K.Sim FAIL seed={seed}: bad_q={bad_q.tolist()}, "
                f"n_phase_err={len(bad_p)}, first_x={(bad_p[:10]+1).tolist()}, "
                f"k={k0[bad_p[:10]].tolist()}, diff={diff[bad_p[:10]].tolist()}"
            )
    print("  K.Sim multi-seed HMR check (5 seeds x 4,096 inputs incl. all k=7,8,9): PASS (0 errors)", flush=True)

    # Full or quick K.Sim sweep
    margin = 1 << 62
    worst = 0
    ratio = 0.0
    tested = 0
    for sl in short_end.batches(N_lim):
        u, v, k, y, r = short_end.data(cfg, sl)
        s = short_end.core.K.Sim(len(u), 35, seed=182 + sl.start)
        s.set_word(range(21), u)
        s.set_word(range(23, 29), v)
        s.set_word(range(29, 32), np.minimum(k, 7))
        start_q = s.q.copy()
        s.run(c_opt.ops)
        actual = s.ang + (s.sign.astype(np.uint64) << 63)
        exp = expected_phase_units(y, k, fit, high_t)
        diff = (actual - exp).view(np.int64)
        assert not np.any(start_q != s.q), f"Qubit restoration failed in {sl}"
        assert not np.any(diff), f"Phase mismatch in {sl}: {int(np.count_nonzero(diff))}"
        if high_t:
            err = (actual - ref[sl]["ref"]).view(np.int64)
            tol = ref[sl]["tol"]
            slk = tol - np.abs(err)
            if int(slk.min()) < margin:
                margin = int(slk.min())
                worst = sl.start + int(np.argmin(slk)) + 1
            ratio = max(ratio, float(np.max(np.abs(err) / tol)))
        tested += len(k)
    print(f"  K.Sim sweep ({tested:,} inputs): PASS (0 qubit/scratch/phase errors)", flush=True)
    if high_t:
        print(f"    margin={margin:,} at x={worst:,}, max_ratio={ratio:.10f}", flush=True)

    # 2. Emit KMX & run independent audit_cost.count()
    kmx_name = "o35_backend_with_t.kmx" if high_t else "o35_backend_without_t.kmx"
    kmx_path = HERE / kmx_name
    kmx_text = short_end.core.K.kmx_text(c_opt, x_wires)
    if emit_kmx:
        kmx_path.write_bytes(kmx_text.encode("ascii"))
    kmx_sha = hashlib.sha256(kmx_path.read_bytes()).hexdigest()
    aud = count(kmx_path)
    assert abs(aud["expected"] - doc_opt["arithmetic"]) < 1e-12, (aud["expected"], doc_opt["arithmetic"])
    assert aud["phases"]["arbitrary"] == 33, aud["phases"]
    assert len(aud["arbitrary_wires"]) <= 4, aud["arbitrary_wires"]
    assert aud["phases"].get("direct_t", 0) == (1 if high_t else 0), aud["phases"]
    assert aud["phases"].get("clifford", 0) == 1, aud["phases"]
    print(f"  audit_cost.count: expected={aud['expected']:.2f} T (static={aud['static']}, meas={aud['measurements']}, "
          f"arb={aud['phases']['arbitrary']} on {aud['arbitrary_wires']}, prob_buckets={aud['products_by_probability']})", flush=True)

    # 3. Independent QHDL BitSim + EXACT symbolic all-outcome HMR sign proof (branches.proof_batch)
    qhdl_proof = None
    if do_qhdl:
        ops, _, xq, nq = B.load(kmx_path)
        assert nq == 35 and xq == x_wires
        total_q = 0
        first_proof = None
        for start in range(0, N_lim, 262144):
            sl = slice(start, min(start + 262144, N_lim))
            u, v, k, y, r = short_end.data(cfg, sl)
            rows = (u & ((1 << 21) - 1)) | (v << 21) | (np.minimum(k, 7) << 27)
            pr = proof_batch(kmx_path, rows, {})
            pr.pop("seconds")
            dom = pr.pop("domain")
            total_q += dom
            if first_proof is None:
                first_proof = pr
            else:
                assert pr == first_proof, (pr, first_proof)
            b = B.BitSim(ops, rows=rows, num_qubits=nq, x_qubits=xq, outcome="zero")
            b.run()
            assert b.x_restored() and b.scratch_clean() and not b.dirty
            actual_q = b.phase_units()
            exp_q = expected_phase_units(y, k, fit, high_t)
            assert np.array_equal(actual_q, exp_q), f"QHDL BitSim phase mismatch in {sl}"
        assert total_q == N_lim
        qhdl_proof = dict(domain=total_q, **first_proof)
        print(f"  QHDL BitSim + symbolic HMR proof ({total_q:,} inputs): PASS! "
              f"residual_signs={qhdl_proof['residual_signs']}, cond_intervals={qhdl_proof['conditional_intervals']}, "
              f"assignments={qhdl_proof['assignments_checked']}, largest_group={qhdl_proof['largest_group']}", flush=True)

    res = dict(
        mode=mode_name,
        high_t=high_t,
        peak=doc_opt["peak"],
        baseline_arithmetic=doc_base["arithmetic"],
        baseline_end=end_base,
        baseline_endpoint=doc_base["endpoint"],
        arithmetic=doc_opt["arithmetic"],
        end_total=end_opt,
        endpoint=doc_opt["endpoint"],
        saved_products=saved,
        stages=doc_opt["stages"],
        audit=aud,
        kmx_file=str(kmx_path),
        kmx_sha256=kmx_sha,
        checked_inputs=tested,
        qhdl_proof=qhdl_proof,
        elapsed_seconds=round(time.time() - t0, 2),
    )
    if high_t:
        res.update(
            margin=margin,
            worst_margin_x=worst,
            max_ratio=ratio,
            phase_charge=short_end.objective(margin),
        )
    return res


def verify_u5_bridge(cfg, back_kmx_path, quick=True):
    """Verify full two-block Q35 bridge: read-only council58/m6_0/u5_front.kmx + o35_end back_without_t.kmx!"""
    t0 = time.time()
    print(f"\n================ VERIFYING Q35 U5 BRIDGE ({'QUICK' if quick else 'FULL'}) ================", flush=True)
    folder = COUNCIL58 / "m6_0"
    rec = json.loads((folder / "u5_front.json").read_text())
    pre = folder / "u5_front.kmx"
    assert hashlib.sha256(pre.read_bytes()).hexdigest() == rec["kmx_sha256"]
    pivot = rec["split_op"]
    p_wires = rec["P"]
    free_after = rec["free"]
    assert len(free_after) == 6

    first, _, xq, nq = B.load(pre)
    end, _, iq, qi = B.load(back_kmx_path)
    assert nq == qi == 35

    ref = short_end.cache()
    db = short_end.front(0)
    t_arr, q_arr, c3_arr = short_end.formula(0)
    f_arr = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    N_lim = 65536 if quick else short_end.N

    def extract(s, ws):
        out = np.zeros(s.n, np.int64)
        for i, w in enumerate(ws):
            out |= B.unpack_bits(s.q[w], s.n).astype(np.int64) << i
        return out

    def signed(x, n):
        return (x ^ (1 << (n - 1))) - (1 << (n - 1))

    worst = 1 << 62
    wx = 0
    ratio = 0.0
    total = 0
    for start in range(0, N_lim, 262144):
        sl = slice(start, min(start + 262144, N_lim))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        a = B.BitSim(first, rows=x, num_qubits=nq, x_qubits=xq, outcome="zero")
        a.run(stop=pivot)
        p = signed(extract(a, p_wires), 20)
        v = extract(a, range(16, 22))
        k = extract(a, range(22, 25))
        assert np.array_equal(p, db[sl]["p"])
        assert np.array_equal(k, np.minimum(7, db[sl]["k"]))
        assert np.array_equal(v, db[sl]["q"].astype(np.int64) - 64)
        assert not extract(a, free_after).any()
        u = 2 * p + f_arr[(p >> 6) + 8192]
        rows = (u & ((1 << 21) - 1)) | (v << 21) | (np.minimum(k, 7) << 27)
        b = B.BitSim(end, rows=rows, num_qubits=qi, x_qubits=iq, outcome="zero")
        b.run()
        a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        assert b.x_restored() and b.scratch_clean() and not b.dirty
        target, tol = short_end.reference(x)
        err = (a.phase_units() + b.phase_units() - target).view(np.int64)
        slack = tol - np.abs(err)
        if int(slack.min()) < worst:
            worst = int(slack.min())
            wx = start + int(slack.argmin()) + 1
        ratio = max(ratio, float(np.max(np.abs(err) / tol)))
        total += len(x)

    front_cost = count(pre)
    back_cost = count(back_kmx_path)
    combined = front_cost["expected"] + back_cost["expected"]
    ph = short_end.objective(worst)
    budget_rem = 58000.0 / 35.0 - combined - ph
    print(f"  U5 Bridge ({total:,} inputs): PASS! margin={worst:,} at x={wx:,}, max_ratio={ratio:.10f}", flush=True)
    print(f"  u5_front ({front_cost['expected']:.2f}) + o35_back ({back_cost['expected']:.2f}) = {combined:.2f} T; "
          f"phase = {ph:.6f} T -> strict remaining budget for P->U = {budget_rem:.6f} T (was 95.330817 T, +{budget_rem - 95.330817294:.2f} T!)", flush=True)
    return dict(
        domain=total,
        margin=worst,
        worst_margin_x=wx,
        max_error_ratio=ratio,
        front_expected=front_cost["expected"],
        back_expected=back_cost["expected"],
        arithmetic_two_blocks=combined,
        phase_charge=ph,
        strict_budget_remaining_under_58k=budget_rem,
        baseline_budget_remaining=95.3308172938387,
        elapsed_seconds=round(time.time() - t0, 2),
    )


def main():
    quick = "--full" not in sys.argv
    cfg = json.loads((COUNCIL58 / "body_select0.json").read_text())
    r_false = verify_mode(cfg, high_t=False, quick=quick, do_qhdl=True, emit_kmx=True)
    r_true = verify_mode(cfg, high_t=True, quick=quick, do_qhdl=True, emit_kmx=True)
    bridge = verify_u5_bridge(cfg, Path(r_false["kmx_file"]), quick=quick)
    out = dict(
        scope="full_domain_3133452" if not quick else "quick_65536",
        high_t_false=r_false,
        high_t_true=r_true,
        u5_bridge=bridge,
    )
    out_file = HERE / ("results.json" if not quick else "results_quick.json")
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_file}", flush=True)


if __name__ == "__main__":
    main()
