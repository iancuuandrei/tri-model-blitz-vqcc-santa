# SPDX-License-Identifier: Apache-2.0
"""EXHAUSTIVE 3,133,452-INPUT FULL-CIRCUIT VERIFICATION of architecture/o35_l7_mid/invsqrt_l7_q35.{kmx,kmb}!

Independently verifies across ALL N = 3,133,452 legal inputs (x = 1..3,133,452):
  1. Independent gate & probability audit (`audit_cost.count`): Q=35, arbitrary_wires<=4, exact expected T.
  2. Exact Kickmix v2 binary (`.kmb`) integrity: header magic/ver/Q/ops + byte-exact `binary.encode` match + SHA-256.
  3. Full-domain end-to-end QHDL `BitSim` (`outcome="zero"`) across ALL 3,133,452 inputs:
     - `x_restored() == True`, `scratch_clean() == True`, `dirty == 0`
     - Exact phase observable vs `isqrt((1 << 130) // x)` (`failures == 0`, exact `worst_margin`, `worst_x`,
       `max_error_ratio < 1.0`, exact analytical rotation cost & official `Q * C` score!).
  4. Exhaustive symbolic HMR sign proof (`branches.proof_batch`) across ALL 2^k `BIT_INVERT` branches
     x ALL 3,133,452 legal inputs -> `residual_signs == 0`, `input_restored == True`, `scratch_clean == True`.
  5. Multi-seed randomized-measurement QHDL `BitSim` (`outcome in {101, 202, 303}`, `count_toffoli=True`)
     on 32,768 stratified + worst-case + edge (`x <= 4096`, `C == -1`, `C == 32`, `worst_x`) inputs:
     verifies exact input restoration, clean scratch, 0 dirty, exact phase identity vs `outcome="zero"`,
     and empirical expected Toffoli count!
"""
import os, sys, json, math, time, hashlib, struct, itertools
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl):
        os.environ["QHDL_SCRIPTS"] = _qhdl

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNCIL = ROOT / "architecture" / "council58"
SHORT = ROOT / "architecture" / "neon58_short"
CURVE = ROOT / "architecture" / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_cost import count as audit_kmx
from binary import encode as kmb_encode
from branches import proof_batch, B
import short_audit as SA
from verify_full_domain_taps import load_front_db

N = SA.N  # 3,133,452


def main():
    t0 = time.perf_counter()
    kmx_path = HERE / "invsqrt_l7_q35.kmx"
    kmb_path = HERE / "invsqrt_l7_q35.kmb"
    assert kmx_path.exists() and kmb_path.exists(), "Run build_l7_full.py first!"

    # 1. Independent audit_cost.count & KMB integrity
    kmx_bytes = kmx_path.read_bytes()
    kmb_bytes = kmb_path.read_bytes()
    kmx_sha = hashlib.sha256(kmx_bytes).hexdigest()
    kmb_sha = hashlib.sha256(kmb_bytes).hexdigest()
    aud = audit_kmx(kmx_path)
    assert len(aud["arbitrary_wires"]) <= 4, aud["arbitrary_wires"]

    txt = kmx_bytes.decode("ascii")
    assert kmb_encode(txt) == kmb_bytes, "KMB does not match binary.encode(KMX)!"
    assert kmb_bytes[:16] == bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    ver, nq_kmb, nbits_kmb, nreg_kmb, nops_kmb = struct.unpack("<4IQ", kmb_bytes[16:40])
    assert ver == 2 and nq_kmb == 35 and nreg_kmb == 1 and nops_kmb == len(txt.splitlines()) - 23
    print(f"=== 1. AUDIT & KMB INTEGRITY PASS ===", flush=True)
    print(f"  KMX: {kmx_path.name} ({len(kmx_bytes):,} B, ops={nops_kmb:,}, sha256={kmx_sha[:16]}...)", flush=True)
    print(f"  KMB: {kmb_path.name} ({len(kmb_bytes):,} B, ver={ver}, Q={nq_kmb}, bits={nbits_kmb}, sha256={kmb_sha[:16]}...)", flush=True)
    print(f"  audit_cost.count: expected={aud['expected']:.4f} T, static={aud['static']}, meas={aud['measurements']}, "
          f"phases={aud['phases']}, arb_wires={aud['arbitrary_wires']}", flush=True)

    # 2. Full-domain 3,133,452-input QHDL BitSim (outcome="zero") + exact phase error check
    ops, _, xq = B.parse_kmx(kmx_path)
    assert xq == list(range(22)), xq

    t1 = time.perf_counter()
    worst_margin = 1 << 63
    worst_x = -1
    max_ratio = 0.0
    failures = 0
    step = 262144
    print(f"\n=== 2. FULL-DOMAIN 3,133,452-INPUT QHDL BitSim (outcome='zero') ===", flush=True)
    for lo in range(1, N + 1, step):
        hi = min(N + 1, lo + step)
        rows = np.arange(lo, hi, dtype=np.int64)
        sl = slice(lo - 1, hi - 1)
        sim = B.BitSim(ops, rows=rows, num_qubits=35, x_qubits=xq, outcome="zero")
        sim.run()
        assert sim.x_restored(), f"x not restored in [{lo}, {hi})"
        assert sim.scratch_clean(), f"scratch not clean in [{lo}, {hi})"
        assert not sim.dirty, f"dirty={sim.dirty} in [{lo}, {hi})"
        got_phase = sim.phase_units()
        target, tol_r = SA.reference(rows)
        tol = tol_r.astype(np.int64)
        diff = (got_phase - target).view(np.int64)
        err = np.abs(diff)
        margin = tol - err
        bad = int(np.sum(margin <= 0))
        failures += bad
        m_min = int(margin.min())
        if m_min < worst_margin:
            worst_margin = m_min
            worst_x = int(rows[int(np.argmin(margin))])
        r_max = float((err / tol).max())
        if r_max > max_ratio:
            max_ratio = r_max
    assert failures == 0 and worst_margin > 0
    r_arb = int(aud["phases"]["arbitrary"])
    eps = math.pi * worst_margin / (2 ** 64) / r_arb
    phase_T = r_arb * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
    direct_t_eq = aud["phases"].get("direct_t", 0) / 4.0
    total_T = aud["expected"] + phase_T + direct_t_eq
    score = 35.0 * total_T
    dt_bitsim = time.perf_counter() - t1
    print(f"  [PASS] ALL {N:,} inputs verified in {dt_bitsim:.1f}s!", flush=True)
    print(f"  failures=0, worst_margin={worst_margin:,} (at x={worst_x}), max_error_ratio={max_ratio:.10f}", flush=True)
    print(f"  phase_T={phase_T:.6f} T (r={r_arb}), direct_t/4={direct_t_eq:.4f} T, TOTAL_T={total_T:.6f} T, Q*C={score:.2f}!!", flush=True)

    # 3. Exhaustive symbolic HMR sign proof across ALL 2^k BIT_INVERT branches x ALL 3,133,452 inputs!
    t2 = time.perf_counter()
    invs = sorted({o.bit for o in ops if o.code == B.C_BINV})
    print(f"\n=== 3. EXHAUSTIVE SYMBOLIC HMR PROOF: ALL {1<<len(invs)} BIT_INVERT BRANCHES (bits={invs}) x ALL {N:,} INPUTS ===", flush=True)
    branch_summaries = []
    tot_residual_signs = 0
    pb_step = 393216
    for br_idx, vals in enumerate(itertools.product((0, 1), repeat=len(invs))):
        forced = dict(zip(invs, vals))
        br_dom = 0
        br_rs = 0
        br_t0 = time.perf_counter()
        last_rep = None
        for lo in range(1, N + 1, pb_step):
            hi = min(N + 1, lo + pb_step)
            rows = np.arange(lo, hi, dtype=np.int64)
            rep = proof_batch(kmx_path, rows, forced)
            assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"]
            br_dom += rep["domain"]
            br_rs += rep["residual_signs"]
            last_rep = rep
        assert br_dom == N and br_rs == 0
        tot_residual_signs += br_rs
        branch_summaries.append(dict(
            branch=br_idx,
            forced=forced,
            domain=br_dom,
            residual_signs=br_rs,
            conditional_intervals=last_rep["conditional_intervals"],
            assignments_checked=last_rep["assignments_checked"],
            largest_group=last_rep["largest_group"],
            seconds=round(time.perf_counter() - br_t0, 2),
        ))
        print(f"  Branch {br_idx:2d}/{1<<len(invs)} forced={vals}: domain={br_dom:,}, residual_signs=0, "
              f"intervals={last_rep['conditional_intervals']}, max_grp={last_rep['largest_group']} ({time.perf_counter()-br_t0:.1f}s)", flush=True)
    dt_proof = time.perf_counter() - t2
    print(f"  [PASS] ALL {1<<len(invs)} branches x ALL {N:,} inputs -> residual_signs=0 ({dt_proof:.1f}s)!!", flush=True)

    # 4. Multi-seed randomized-measurement QHDL BitSim (3 seeds x ~32K stratified + edge inputs)
    t3 = time.perf_counter()
    db7 = load_front_db("j6_1")
    p_all = db7["p"].astype(np.int64)
    H_k10 = np.load(HERE / "H_K10_ex_nh5_off119.npy")
    C_all = ((p_all & 127) + H_k10[(p_all >> 7) + 4096]) >> 7
    x_cneg = np.flatnonzero(C_all == -1) + 1
    x_c32 = np.flatnonzero(C_all == 32) + 1
    rng = np.random.default_rng(20261230)
    x_rand = rng.integers(1, N + 1, size=24576, dtype=np.int64)
    x_test = np.unique(np.r_[np.arange(1, 4097, dtype=np.int64), x_cneg, x_c32, [worst_x], x_rand])
    sim0 = B.BitSim(ops, rows=x_test, num_qubits=35, x_qubits=xq, outcome="zero")
    sim0.run()
    ph0 = sim0.phase_units()
    seed_stats = []
    print(f"\n=== 4. MULTI-SEED RANDOMIZED MEASUREMENT BitSim ({len(x_test):,} stratified+edge inputs x 3 seeds) ===", flush=True)
    for seed in (101, 202, 303):
        sim = B.BitSim(ops, rows=x_test, num_qubits=35, x_qubits=xq, outcome=seed, count_toffoli=True)
        sim.run()
        assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
        assert np.array_equal(sim.phase_units(), ph0), f"Phase mismatch under random outcome seed={seed}!"
        emp_T = sim.toffoli_rows / float(len(x_test))
        seed_stats.append(dict(seed=seed, n_inputs=len(x_test), empirical_T=round(emp_T, 4)))
        print(f"  seed={seed}: PASS! x_restored=True, scratch_clean=True, exact phase match, empirical_T={emp_T:.4f} T (audit={aud['expected']:.4f} T)", flush=True)
    dt_rand = time.perf_counter() - t3

    out = dict(
        status="PASS",
        N=N,
        qubits=35,
        kmx_path=str(kmx_path),
        kmb_path=str(kmb_path),
        kmx_sha256=kmx_sha,
        kmb_sha256=kmb_sha,
        kmx_bytes=len(kmx_bytes),
        kmb_bytes=len(kmb_bytes),
        ops=nops_kmb,
        audit=aud,
        worst_margin=worst_margin,
        worst_x=worst_x,
        max_error_ratio=max_ratio,
        failures=failures,
        phase_T=phase_T,
        direct_t_eq=direct_t_eq,
        total_T=total_T,
        score_Q_x_C=score,
        bit_invert_bits=invs,
        n_branches_proved=len(branch_summaries),
        total_residual_signs=tot_residual_signs,
        branches=branch_summaries,
        random_seeds=seed_stats,
        timing_s=dict(
            bitsim_3m=round(dt_bitsim, 2),
            proof_batch_3m_all_branches=round(dt_proof, 2),
            random_seeds=round(dt_rand, 2),
            total=round(time.perf_counter() - t0, 2),
        ),
    )
    (HERE / "verify_full_3133452.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[EXHAUSTIVE VERIFICATION COMPLETE IN {time.perf_counter()-t0:.1f}s] "
          f"ALL {N:,} INPUTS x ALL {len(branch_summaries)} BRANCHES PASSED (Q=35, TOTAL={total_T:.6f} T, SCORE={score:.2f})!!", flush=True)


if __name__ == "__main__":
    main()
