# SPDX-License-Identifier: Apache-2.0
"""Full verification & KMX emission for architecture/o35_curve/j61_front_opt.py.

Verifies:
  1. Standalone DIV1_j61_S5b (retire=True -> 345.75 T, retire=False -> 329.75 T):
     multi-seed K.Sim, audit_cost.count, and QHDL BitSim symbolic proof (branches.proof_batch).
  2. Full Q35 j6_1 U5 frontend (`j61_front_opt.kmx` -> 761.75 T, peak 35, 6 clean wires):
     - Independent audit_cost.count
     - Multi-seed random-HMR K.Sim round-trip (5 seeds x 16,384 inputs incl. all x=1..4096)
     - Exhaustive ALL 3,133,452 legal inputs via QHDL BitSim (exact P, v, min(k,7), 6 clean wires,
       exact restoration & small-x + high-T phase) + exhaustive 3,133,452-input symbolic HMR proof
       (`branches.proof_batch`, residual_signs == 0)!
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
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
for _p in (HERE, COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
import short_audit as SA
import explore_short as E
import full_domain_verify as FD
from audit_cost import count as audit_count
from branches import proof_batch, B
from screen_v3_comprehensive import div1_param
from j61_front_opt import (
    build_div1_j61,
    build_u5_front_j61,
    J61_SCALE_Q1,
    J61_SCALE_Q2_STUMP,
    J61_SCALE_LO_PAIR,
)

N = SA.N  # 3,133,452
SMALL_N = SA.SPECS[0]["small_n"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_bitsim(s, ws):
    y = np.zeros(s.n, dtype=np.int64)
    for i, w in enumerate(ws):
        y |= B.unpack_bits(s.q[w], s.n).astype(np.int64) << i
    return y


def signed_val(x, n):
    return (x ^ (1 << (n - 1))) - (1 << (n - 1))


def verify_standalone_div1():
    print("\n=== 1. Standalone DIV1_j61_S5b (retire=True & retire=False) ===", flush=True)
    rng = np.random.default_rng(2026)
    xs = np.unique(np.r_[np.arange(1, 2049), rng.integers(2049, N + 1, size=8192)])
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SMALL_N)
    s1, u_ref, w1 = div1_param(q, dr, "1", "s", "adapt")
    assert w1 == 0
    D_ref = E.div2_dividend_m(s1, 18)
    v_val = q - 64

    out = {}
    for retire in (True, False):
        c, d_w, left = build_div1_j61(retire=retire)
        rev = c.rev(c.ops)
        fwd_t = c.toffolis_exp()
        rev_t = c.toffolis_exp(rev)
        tot_t = fwd_t + rev_t
        assert c.peak == 35
        assert len(c.free) == (6 if retire else 4)
        assert len(left) == (0 if retire else 2)

        for seed in (11, 22, 33, 44, 55):
            sim = core.K.Sim(len(xs), 35, seed=seed)
            sim.set_word(range(16), dr)
            sim.set_word(range(16, 22), v_val)
            sim.set_word(range(22, 26), k)
            init = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(d_w, True), D_ref), f"D mismatch retire={retire}"
            if not retire:
                assert np.array_equal(sim.get_word(left), u_ref & 3), "u&3 mismatch!"
            assert not sim.q[c.free].any(), "dirty free wires!"
            sim.run(rev)
            assert np.array_equal(sim.q, init), "round-trip state mismatch!"
            assert not sim.ang.any() and not sim.sign.any(), f"phase/sign residual! sign={sim.sign.sum()}"

        # Emit temp KMX & run audit_cost + symbolic proof
        c_full = core.Tape(35)
        c_full.reclaim(range(22, 26))
        c_tmp, _, _ = build_div1_j61(c_full, retire=retire)
        c_tmp.ops.extend(c_tmp.rev(c_tmp.ops))
        tag = "retire" if retire else "keep"
        kmx_p = HERE / f"div1_j61_s5b_{tag}.kmx"
        in_wires = list(range(26))
        kmx_p.write_bytes(core.K.kmx_text(c_tmp, in_wires).encode("ascii"))
        aud = audit_count(kmx_p)
        assert abs(aud["expected"] - tot_t) < 1e-12, (aud["expected"], tot_t)

        rows26 = (dr & 0xFFFF) | (v_val << 16) | (k << 22)
        pr = proof_batch(kmx_p, rows26, {})
        pr.pop("seconds", None)
        assert pr["residual_signs"] == 0 and pr["input_restored"] and pr["scratch_clean"]
        print(
            f"  DIV1_j61_S5b (retire={str(retire):5s}): fwd={fwd_t:.2f} rev={rev_t:.2f} TOTAL={tot_t:.2f} T "
            f"(audit={aud['expected']:.2f} T, static={aud['static']}, HMRs={aud['measurements']}, "
            f"symbolic residual_signs=0, intervals={pr['conditional_intervals']})",
            flush=True,
        )
        out[tag] = dict(
            peak=c.peak, fwd=fwd_t, rev=rev_t, total=tot_t,
            clean_wires=len(c.free),
            kmx_path=str(kmx_p), kmx_sha256=sha256_file(kmx_p),
            gate_audit=aud, symbolic_hmr_proof=pr,
        )
    return out


def verify_full_u5_front(quick=False):
    print(f"\n=== 2. Full Q35 j6_1 Optimized Frontend ({'QUICK 65,536' if quick else 'EXHAUSTIVE 3,133,452'}) ===", flush=True)
    db = np.load(HERE / "p_j6_1.npy", mmap_mode="r")
    c, p, v, k_sat = build_u5_front_j61()
    rev = c.rev(c.ops)
    stages = c.summary()
    fwd_t = c.toffolis_exp()
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    split_op = len(core.K.kmx_text(c, list(range(22))).splitlines()) - 23
    free_at_split = list(c.free)
    assert c.peak == 35 and len(free_at_split) == 6 and set(free_at_split).isdisjoint(p + v + k_sat)
    print(f"  Built j61_front_opt: peak={c.peak}, fwd={fwd_t:.2f}, rev={rev_t:.2f}, TOTAL={tot_t:.2f} T "
          f"(vs council58 809.50 T -> {tot_t - 809.50:+.2f} T!)", flush=True)
    print(f"  Stages: {stages}", flush=True)
    print(f"  P={p}, v={v}, k={k_sat}, free={free_at_split}, split_op={split_op}", flush=True)

    # Emit KMX and audit
    c_ops_fwd = list(c.ops)
    c.ops = c_ops_fwd + list(rev)
    kmx_path = HERE / "j61_front_opt.kmx"
    kmx_path.write_bytes(core.K.kmx_text(c, list(range(22))).encode("ascii"))
    kmx_sha = sha256_file(kmx_path)
    aud = audit_count(kmx_path)
    assert abs(aud["expected"] - tot_t) < 1e-12, (aud["expected"], tot_t)
    print(f"  j61_front_opt.kmx: sha256={kmx_sha[:16]}..., audit={aud['expected']:.2f} T, "
          f"static={aud['static']}, HMRs={aud['measurements']}, direct_t={aud['phases'].get('direct_t', 0)}", flush=True)

    # Multi-seed K.Sim random-HMR verification (5 seeds x 16,384 inputs incl. all x=1..4096)
    rng = np.random.default_rng(7777)
    x_samp = np.unique(np.r_[np.arange(1, 4097), rng.integers(4097, N + 1, size=12288)])
    for seed in (101, 202, 303, 404, 505):
        sim = core.K.Sim(len(x_samp), 35, seed=seed)
        sim.set_word(range(22), x_samp)
        init = sim.q.copy()
        sim.run(c_ops_fwd)
        assert np.array_equal(sim.get_word(p, True), db["p"][x_samp - 1].astype(np.int64)), "P mismatch!"
        assert np.array_equal(sim.get_word(v), db["q"][x_samp - 1].astype(np.int64) - 64), "v mismatch!"
        assert np.array_equal(sim.get_word(k_sat), np.minimum(7, db["k"][x_samp - 1].astype(np.int64))), "k mismatch!"
        assert not sim.q[free_at_split].any(), "dirty free wires!"
        sim.run(rev)
        assert np.array_equal(sim.q, init), "x not restored!"
        actual = sim.ang + (sim.sign.astype(np.uint64) << 63)
        expect = (SA.offset(x_samp) + (((16 <= x_samp) & (x_samp <= 63)) | (x_samp <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(actual, expect), "Random-HMR phase mismatch!"
    print("  K.Sim multi-seed random-HMR check (5 seeds x 16,384 inputs incl. all x=1..4096): PASS!", flush=True)

    # QHDL BitSim + Exhaustive symbolic HMR proof (`branches.proof_batch`)
    ops, _, xq, nq = B.load(kmx_path)
    assert nq == 35 and xq == list(range(22))
    N_lim = 65536 if quick else N
    proof_front = None
    tested = 0
    t_sim = time.time()
    for start in range(0, N_lim, 262144):
        stop = min(start + 262144, N_lim)
        sl = slice(start, stop)
        x = np.arange(start + 1, stop + 1, dtype=np.int64)
        a = B.BitSim(ops, rows=x, num_qubits=nq, x_qubits=xq, outcome="zero")
        a.run(stop=split_op)
        p_obs = signed_val(extract_bitsim(a, p), 20)
        v_obs = extract_bitsim(a, v)
        k_obs = extract_bitsim(a, k_sat)
        assert np.array_equal(p_obs, db[sl]["p"].astype(np.int64)), f"P mismatch in {sl}"
        assert np.array_equal(v_obs, db[sl]["q"].astype(np.int64) - 64), f"v mismatch in {sl}"
        assert np.array_equal(k_obs, np.minimum(7, db[sl]["k"].astype(np.int64))), f"k mismatch in {sl}"
        assert not extract_bitsim(a, free_at_split).any(), f"dirty free wires at split_op in {sl}"
        a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        expect_ph = (SA.offset(x) + (((16 <= x) & (x <= 63)) | (x <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(a.phase_units(), expect_ph), f"BitSim phase mismatch in {sl}"

        pr = proof_batch(kmx_path, x, {})
        assert pr.pop("domain") == len(x)
        pr.pop("seconds", None)
        if proof_front is None:
            proof_front = pr
        else:
            assert pr == proof_front, (pr, proof_front)
        tested += len(x)

    assert tested == N_lim and proof_front["residual_signs"] == 0
    print(
        f"  QHDL BitSim + EXHAUSTIVE symbolic HMR proof ({tested:,} inputs) PASSED in {time.time()-t_sim:.1f}s!! "
        f"residual_signs=0, intervals={proof_front['conditional_intervals']}, assignments={proof_front['assignments_checked']}",
        flush=True,
    )
    return dict(
        domain=tested,
        peak=35,
        P=p, v=v, k=k_sat, free=free_at_split,
        split_op=split_op,
        stages=stages,
        fwd_products=fwd_t,
        rev_products=rev_t,
        total_products=tot_t,
        baseline_council58_products=809.50,
        saved_vs_council58=809.50 - tot_t,
        baseline_o35_p0_products=769.75,
        saved_vs_o35_p0=769.75 - tot_t,
        kmx_path=str(kmx_path),
        kmx_sha256=kmx_sha,
        scale_masks=dict(
            J61_SCALE_Q1=list(J61_SCALE_Q1),
            J61_SCALE_Q2_STUMP=list(J61_SCALE_Q2_STUMP),
            J61_SCALE_LO_PAIR=list(J61_SCALE_LO_PAIR),
        ),
        gate_audit=aud,
        symbolic_hmr_proof=proof_front,
    )


def main():
    t0 = time.time()
    quick = "--quick" in sys.argv
    div1_res = verify_standalone_div1()
    front_res = verify_full_u5_front(quick=quick)
    out = dict(
        scope="quick_65536" if quick else "exhaustive_3133452",
        div1_standalone=div1_res,
        u5_front=front_res,
        elapsed_seconds=round(time.time() - t0, 2),
    )
    out_p = HERE / ("j61_front_verify_quick.json" if quick else "j61_front_verify.json")
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_p} in {out['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
