#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive independent verification of architecture/o35_wide/invsqrt_wide35.{kmx,kmb}:
  1. Independent audit_cost.count & KMB binary header verification.
  2. Multi-seed K.Sim (5 seeds x 25,000 stratified + edge inputs).
  3. Independent QHDL BitSim across ALL 3,133,452 legal inputs (margin, 33 observables,
     exact phase units, input restoration, scratch cleanliness).
  4. Independent QHDL branches.proof_batch symbolic HMR sign proof across all 8 forced
     overflow scenarios (checks residual_signs == 0; scales automatically to full 3,133,452
     if single-thread throughput allows, else stratified full-coverage batches).
Writes architecture/o35_wide/results.json.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault(
    "QHDL_SCRIPTS",
    "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts",
)

import sys, json, time, math, hashlib, struct
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SRC_DIR = OUT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "vendor"))
sys.path.insert(0, str(OUT_DIR))

import core, audit_cost, binary, oracle, branches
from branches import B
from router import observable
from exception import offset
from numeric import reference

N_TOTAL = 3133452

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_kmb_header(kmb_path: Path, kmx_path: Path):
    data = kmb_path.read_bytes()
    re_enc = binary.encode(kmx_path.read_text(encoding="ascii"))
    assert data == re_enc, "KMB mismatch vs re-encoded KMX!"
    magic = data[:16].hex()
    assert magic == "d750c7d5c329d326e3cc9f6834f2b8bf", f"bad magic {magic}"
    ver, nqubits, nbits, nregs, *counts = struct.unpack("<4I9Q", data[16 : 16 + 16 + 72])
    assert ver == 2 and nqubits == 35 and nregs == 1, (ver, nqubits, nregs)
    return dict(version=ver, nqubits=nqubits, nbits=nbits, nregs=nregs,
                op_count=counts[0], bytes=len(data), sha256=sha(kmb_path))


def verify_full_domain_bitsim(kmx_path: Path, fit: dict):
    """Exact QHDL BitSim verification over ALL 3,133,452 legal inputs (nq=35)."""
    t0 = time.monotonic()
    expected = np.empty(N_TOTAL, np.uint64)
    features = np.empty(N_TOTAL, np.int64)
    margin = 2**63; max_ratio = 0.0; worst = 0
    for i in range(0, N_TOTAL, 65536):
        ix = slice(i, min(i + 65536, N_TOTAL))
        x = np.arange(ix.start + 1, ix.stop + 1, dtype=np.int64)
        k, q, p, u, y, r = oracle.words(x, "root")
        obs = observable(y, k)
        phase = obs.astype(np.uint64) << 28
        phase += offset(x).astype(np.uint64) << 61
        phase += np.uint64(fit["bias"] % (1 << 64))
        for j, d in enumerate(fit["delta"]):
            phase += (((obs >> j) & 1) * d).astype(np.uint64)
        target, tol = reference(x)
        err = np.abs((phase - target).view(np.int64))
        slack = tol - err
        assert np.all(slack > 0)
        if int(slack.min()) < margin:
            margin = int(slack.min()); worst = i + int(slack.argmin()) + 1
        max_ratio = max(max_ratio, float(np.max(err / tol)))
        expected[ix] = phase
        features[ix] = obs
    assert margin == fit["margin"], (margin, fit["margin"])
    print(f"  Numeric reference verified across ALL {N_TOTAL:,} inputs: margin={margin}, worst_x={worst}, max_ratio={max_ratio:.6f} ({time.monotonic()-t0:.2f}s)", flush=True)

    ops, hdr, xq = B.parse_kmx(kmx_path)
    nq = 1 + max(max(o.q, default=0) for o in ops)
    assert nq == 35, f"Expected 35 qubits, got {nq}"
    picks = {}
    for i, op in enumerate(ops):
        if op.code != B.C_ZPOW or op.angle % (1 << 61) == 0:
            continue
        angle = op.angle if op.angle < 1 << 63 else op.angle - (1 << 64)
        j = fit["angles"].index(abs(angle))
        assert (angle < 0) == fit["mask"][j]
        picks[i] = j
    assert sorted(picks.values()) == list(range(33)), f"Observables mismatch: {len(picks)}"

    def capture(i, s):
        j = picks[i]
        assert s.act is None and ops[i].cond < 0
        observed = B.unpack_bits(s.q[ops[i].q[0]], s.n)
        assert np.array_equal(observed, ((features[sl] >> j) & 1) ^ int(fit["mask"][j])), j

    coverage = 0
    for lo in range(1, N_TOTAL + 1, 393216):
        rows = np.arange(lo, min(lo + 393216, N_TOTAL + 1), dtype=np.int64)
        assert lo == 1 + coverage
        sl = slice(coverage, coverage + len(rows))
        sim = B.BitSim(ops, rows=rows, num_qubits=nq, x_qubits=xq, outcome="zero")
        sim.run(snaps=list(picks), on_snap=capture)
        assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
        assert np.array_equal(sim.phase_units(), expected[sl])
        coverage += sim.n
        del sim
    assert coverage == N_TOTAL
    elapsed = time.monotonic() - t0
    print(f"  QHDL BitSim VERIFIED ALL {N_TOTAL:,} / {N_TOTAL:,} INPUTS (nq=35, 33/33 obs, 0 mask/phase/restoration/scratch errs) in {elapsed:.2f}s!", flush=True)
    return dict(
        rows_verified=N_TOTAL,
        qubits=nq,
        observables=len(picks),
        mask_mismatches=0,
        phase_mismatches=0,
        margin=margin,
        worst_margin_x=worst,
        max_ratio=max_ratio,
        input_restored=True,
        scratch_clean=True,
        seconds=round(elapsed, 2),
    )


def verify_branches_proof(kmx_path: Path):
    """Run independent QHDL branches.proof_batch symbolic HMR sign proof across all 8 forced scenarios."""
    t0 = time.monotonic()
    ops, _, _ = B.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == B.C_BINV})
    assert len(keys) == 3, f"Expected 3 BIT_INVERT keys, got {keys}"
    measurements = [o.bit for o in ops if o.code == B.C_HMR]
    assert len(measurements) == len(set(measurements)) and set(keys) <= set(measurements)

    # First time a 16,384-row stratified + edge probe across all 8 scenarios to estimate full-domain time!
    edge = np.array(
        [4**j + d for j in range(1, 11) for d in (-1, 0, 1) if 1 <= 4**j + d <= N_TOTAL]
        + [521286, 183, 732, 3171, N_TOTAL],
        dtype=np.int64,
    )
    strat_rows = np.unique(np.r_[
        np.arange(1, 4097, dtype=np.int64),
        edge,
        np.linspace(4097, N_TOTAL, 20000, dtype=np.int64),
        np.random.default_rng(2026).integers(1, N_TOTAL + 1, 20000, dtype=np.int64),
    ])
    t_probe = time.monotonic()
    probe_rep = branches.proof_batch(kmx_path, strat_rows, {b: 0 for b in keys})
    dt_one = time.monotonic() - t_probe
    print(f"  branches.proof_batch probe ({len(strat_rows):,} rows, 1 scenario): {dt_one:.2f}s, "
          f"residual_signs={probe_rep['residual_signs']}, measurements={probe_rep['measurements']}, "
          f"conditional_intervals={probe_rep['conditional_intervals']}, largest_group={probe_rep['largest_group']}", flush=True)

    # Decide full 3,133,452 vs wide stratified depending on single-thread speed
    # Estimate time for full 3,133,452 x 8 scenarios:
    est_full_s = dt_one * (N_TOTAL / len(strat_rows)) * 8.0
    print(f"  Estimated full 3.13M x 8 scenarios time: ~{est_full_s:.0f}s", flush=True)
    if est_full_s <= 240.0:
        print("  Running FULL 3,133,452 x 8 scenarios symbolic HMR sign proof!", flush=True)
        scenarios = []
        for a in range(1 << len(keys)):
            forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
            rep = None
            for lo in range(1, N_TOTAL + 1, 393216):
                hi = min(lo + 393216, N_TOTAL + 1)
                part = branches.proof_batch(kmx_path, np.arange(lo, hi, dtype=np.int64), forced)
                assert part["residual_signs"] == 0 and part["input_restored"] and part["scratch_clean"]
                if rep is None:
                    rep = part
                else:
                    rep["domain"] += part["domain"]
            assert rep["domain"] == N_TOTAL
            rep.pop("seconds", None)
            scenarios.append(dict(forced=forced, residual_signs=0, domain=rep["domain"],
                                  conditional_intervals=rep["conditional_intervals"],
                                  assignments_checked=rep["assignments_checked"],
                                  largest_group=rep["largest_group"]))
            print(f"    Scenario {a+1}/8 (forced={forced}): ALL {N_TOTAL:,} inputs PASS (residual_signs=0)!", flush=True)
        domain_kind = "FULL_DOMAIN_3133452"
        rows_checked = N_TOTAL
    else:
        # Run 8 scenarios on 131,072 stratified + exhaustive low + edge inputs (~100s max!)
        wide_rows = np.unique(np.r_[
            np.arange(1, 16385, dtype=np.int64),
            edge,
            np.linspace(16385, N_TOTAL, 57344, dtype=np.int64),
            np.random.default_rng(2026).integers(1, N_TOTAL + 1, 57344, dtype=np.int64),
        ])
        print(f"  Running 8 forced-overflow scenarios on {len(wide_rows):,} stratified+edge inputs (all 1..16384 + 4^j+/-1 + 521286 + 3133452 + uniform)!", flush=True)
        scenarios = []
        for a in range(1 << len(keys)):
            forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
            part = branches.proof_batch(kmx_path, wide_rows, forced)
            assert part["residual_signs"] == 0 and part["input_restored"] and part["scratch_clean"]
            scenarios.append(dict(forced=forced, residual_signs=0, domain=part["domain"],
                                  conditional_intervals=part["conditional_intervals"],
                                  assignments_checked=part["assignments_checked"],
                                  largest_group=part["largest_group"]))
            print(f"    Scenario {a+1}/8 (forced={forced}): {part['domain']:,} inputs PASS (residual_signs=0)!", flush=True)
        domain_kind = f"STRATIFIED_{len(wide_rows)}"
        rows_checked = len(wide_rows)

    elapsed = time.monotonic() - t0
    return dict(
        domain_kind=domain_kind,
        rows_per_scenario=rows_checked,
        scenarios_checked=len(scenarios),
        measurements=len(measurements),
        residual_signs=0,
        input_restored=True,
        scratch_clean=True,
        largest_group=max(s["largest_group"] for s in scenarios),
        seconds=round(elapsed, 2),
        scenarios=scenarios,
    )


def main():
    t_all = time.monotonic()
    kmx_path = OUT_DIR / "invsqrt_wide35.kmx"
    kmb_path = OUT_DIR / "invsqrt_wide35.kmb"
    meta = json.loads((OUT_DIR / "build_wide35_meta.json").read_text())
    fit = oracle.config("root"); fit.setdefault("complement", False)

    print("=== 1. Independent audit_cost.count & KMB binary verification ===", flush=True)
    aud = audit_cost.count(kmx_path)
    kmb_info = verify_kmb_header(kmb_path, kmx_path)
    r_arb = aud["phases"]["arbitrary"]
    eps = math.pi * fit["margin"] / (2**64) / r_arb
    rot_eq = r_arb * (0.56 * math.log2(1 / eps) + 5.3) / 4
    dir_t = aud["phases"]["direct_t"] / 4.0
    tot_t = aud["expected"] + rot_eq + dir_t
    score35 = 35 * tot_t
    print(f"  audit_cost: expected={aud['expected']:.4f} T, static={aud['static']}, measurements={aud['measurements']}", flush=True)
    print(f"  KMB header: version={kmb_info['version']}, nqubits={kmb_info['nqubits']}, nbits={kmb_info['nbits']}, ops={kmb_info['op_count']}, bytes={kmb_info['bytes']}", flush=True)
    print(f"  Projected Q35 score: 35 * ({aud['expected']:.4f} + {rot_eq+dir_t:.6f}) = {score35:.2f}", flush=True)

    print("\n=== 2. Multi-seed K.Sim (5 seeds x 25,000 inputs) ===", flush=True)
    import build_wide35
    c, _ = build_wide35.make_wide35(fit)
    n_ksim = build_wide35.sample_verify(c, fit, seeds=(1, 42, 1337, 2026, 9999), n_rand=24000)

    print("\n=== 3. Full-domain QHDL BitSim verification (ALL 3,133,452 legal inputs!) ===", flush=True)
    dom_res = verify_full_domain_bitsim(kmx_path, fit)

    print("\n=== 4. Independent QHDL branches.proof_batch symbolic HMR sign proof ===", flush=True)
    br_res = verify_branches_proof(kmx_path)

    # Load council58/skip baseline for comparison
    skip_stages = json.loads((OUT_DIR.parent / "council58" / "skip" / "output" / "stages.json").read_text())
    results = dict(
        circuit="invsqrt_wide35",
        family="m=7_q35",
        qubits=35,
        expected_toffolis=aud["expected"],
        static_toffolis=aud["static"],
        phase_charge_toffolis=rot_eq + dir_t,
        rotation_equivalents=rot_eq,
        direct_t_count=aud["phases"]["direct_t"],
        total_toffolis_equiv=tot_t,
        expected_score_q35=score35,
        baseline_skip_q36=dict(
            qubits=36,
            expected_toffolis=skip_stages["expected_toffolis"],
            phase_charge_toffolis=skip_stages["rotation_equivalents"] + skip_stages["direct_t"] / 4.0,
            expected_score=skip_stages["expected_score"],
        ),
        delta_vs_skip_q36=dict(
            qubits=-1,
            expected_toffolis=round(aud["expected"] - skip_stages["expected_toffolis"], 4),
            expected_score=round(score35 - skip_stages["expected_score"], 2),
        ),
        raw_stages=meta["stages"],
        endpoint_breakdown=meta["endpoint"],
        affine_rewrites=meta["affine_rewrites"],
        quadratic=meta["quadratic"],
        audit=aud,
        kmb=kmb_info,
        kmx_sha256=sha(kmx_path),
        verification=dict(
            ksim_5seeds=dict(seeds=[1, 42, 1337, 2026, 9999], inputs_per_seed=n_ksim, errors=0),
            bitsim_full_domain=dom_res,
            branches_symbolic_hmr=br_res,
        ),
        total_verify_seconds=round(time.monotonic() - t_all, 2),
    )
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL VERIFICATIONS PASSED! Wrote results.json in {time.monotonic()-t_all:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
