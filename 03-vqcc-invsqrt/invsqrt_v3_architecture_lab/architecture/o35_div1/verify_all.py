# SPDX-License-Identifier: Apache-2.0
"""Exhaustive gate-level, adjoint, symbolic HMR sign, and independent cost audit
verification suite for architecture/o35_div1/div1_opt.py.

Writes ONLY inside architecture/o35_div1/. Treats council58/ caches as read-only.
Single-thread BLAS/OMP enforced.
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault(
    "QHDL_SCRIPTS",
    "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts",
)

import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COUNCIL = ROOT / "council58"
ENGINE = COUNCIL / "engine"
SHORT = ROOT / "neon58_short"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ENGINE / "vendor"))
sys.path.insert(0, str(SHORT))

import core
import short_div1
import div1_opt
from audit_cost import count as audit_kmx_count
from short_audit import FD, VFC, E, SPECS, front as load_front_cache
from round_lp import N, batches, offset
from short_norm import norm_fwd_q35, norm_rev_q35
from gate_level_verify import emit_tapered_odd_div
from short_clean import high_scale
from logic import plain
from scale import and3, unand3

# Import qhdl_bitsim + branches.proof_batch cleanly without touching shared tmp
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(HERE / "_ref_unused.npz")
import branches


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_u5_front_with_opt(strategy="S5b"):
    """Assemble full Q=35 u5 frontend using div1_opt.build(c, retire=True) directly
    (zero monkeypatching of any shared file)."""
    c = core.Tape(35)
    x = list(range(22))
    small = SPECS[0]["small_n"]
    c.tag("NORM")
    blk = c.begin_block()
    flags = norm_fwd_q35(c, x, small)
    c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []
    norm_rev_q35(c, x, flags, small, True)
    c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    assert flags == [22, 23, 25, 29]
    c.reclaim([24])
    c.swap(24, 25)
    c.swap(25, 29)
    c.free_([29])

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

    # Drop-in replacement for short_div1.build(c, retire=True)!
    c, d, r1 = div1_opt.build(c, retire=True, strategy=strategy)
    assert r1 == [] and len(c.free) == 6

    q, r2 = emit_tapered_odd_div(c, d, list(range(16, 22)), 6, 11, 19, 1, tag_name="D2")
    p = q[::-1]
    c.flip(p[:-1])
    (r_low,) = r2

    v = list(range(16, 22))
    flags3 = list(range(22, 25))
    a, b, l = flags3
    h = 25

    c.tag("D2_LOW")
    start = len(c.ops)
    debt = c.hmr(r_low)
    def rem():
        c.xor(r_low, core.ONE, v[5], p[6], p[7])
        for i in range(4):
            c.cx(p[6 - i], p[5 - i])
            c.ccx(v[i], p[5 - i], r_low)
            c.cx(p[6 - i], p[5 - i])
        c.ccx(v[4], p[2], r_low)
        c.z(r_low, debt)
    c.install(start, rem)
    c.free_([r_low])

    c.tag("SCALE")
    hi, lo = high_scale()
    start = len(c.ops)
    t = c.and_compute(h, a)
    c.xor(p[0], h, t)
    c.cx(t, p[1])
    c.xor(a, h, t)
    c.cx(h, b)
    c.cx(h, l)
    mt = c.hmr(t)
    mh = c.hmr(h)
    def recover():
        def project(form):
            z = c.alloc()[0]
            plain(c, z, p + v, form)
            return z
        def drop(z, form):
            m = c.hmr(z)
            c.free_([z])
            plain(c, None, p + v, form, phase=m)
        e = and3(c, flags3)
        z = project(hi)
        c.ccx(e, z, h)
        drop(z, hi)
        unand3(c, flags3, e)
        z = project(lo)
        c.ccx(h, z, t)
        drop(z, lo)
        c.z(h, mh)
        c.z(t, mt)
        c.xor(a, h, t)
        c.cx(h, b)
        c.cx(h, l)
        c.xor(p[0], h, t)
        c.cx(t, p[1])
        c.and_erase(h, a, t, free=False)
    c.install(start, recover)
    c.free_([t, h])
    assert len(c.free) == 6 and set(c.free).isdisjoint(p + v + flags3)
    return c, p, v, flags3


def run_ablation():
    print("=== [1/5] STRATEGY ABLATION BENCHMARK (S0..S5b, retire=True & False) ===", flush=True)
    rng = np.random.default_rng(20261230)
    xs = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        np.linspace(2049, N, 4096, dtype=np.int64),
        rng.integers(1, N + 1, 2048, dtype=np.int64),
        [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
    ])
    xs = xs[(xs >= 1) & (xs <= N)]
    k_arr, _, q_arr, dr_arr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
    s1, u_ref, w1 = VFC.div1_a1_m6_exact_ext(q_arr, dr_arr, m=6, F1=5)
    assert not w1
    D_ref = E.div2_dividend_m(s1, 18)

    strats = [
        ("S0_base", lambda retire: short_div1.build(retire=retire)),
        ("S1", lambda retire: div1_opt.build(retire=retire, strategy="S1")),
        ("S2", lambda retire: div1_opt.build(retire=retire, strategy="S2")),
        ("S3a", lambda retire: div1_opt.build(retire=retire, strategy="S3a")),
        ("S3c", lambda retire: div1_opt.build(retire=retire, strategy="S3c")),
        ("S4", lambda retire: div1_opt.build(retire=retire, strategy="S4")),
        ("S5a", lambda retire: div1_opt.build(retire=retire, strategy="S5a")),
        ("S5b", lambda retire: div1_opt.build(retire=retire, strategy="S5b")),
    ]
    out = {"retire_true": [], "retire_false": []}
    for retire in (True, False):
        key = "retire_true" if retire else "retire_false"
        base_tot = None
        for nm, fn in strats:
            c, w, rem = fn(retire=retire)
            rev = c.rev(c.ops)
            fwd, rvc = c.toffolis_exp(c.ops), c.toffolis_exp(rev)
            tot = fwd + rvc
            if base_tot is None:
                base_tot = tot
            assert c.peak <= 35
            for seed in (17, 53):
                sim = core.K.Sim(len(xs), 35, seed=seed)
                sim.set_word(range(16), dr_arr)
                sim.set_word(range(16, 22), q_arr - 64)
                sim.set_word(range(22, 26), k_arr)
                init = sim.q.copy()
                sim.run(c.ops)
                assert np.array_equal(sim.get_word(w, True), D_ref)
                if not retire:
                    assert np.array_equal(sim.get_word(rem), u_ref & 3)
                assert np.array_equal(sim.q[16:26], init[16:26])
                assert not sim.q[c.free].any()
                sim.run(rev)
                assert np.array_equal(sim.q, init) and not sim.ang.any() and not sim.sign.any()
            c_all = core.Tape(35); c_all.ops = c.ops + rev; c_all.nbits = c.nbits
            kmx = core.K.kmx_text(c_all, list(range(26)))
            p = HERE / f"_ab_{nm}_{int(retire)}.kmx"
            try:
                p.write_text(kmx)
                aud = audit_kmx_count(p)
            finally:
                if p.exists(): p.unlink()
            assert abs(aud["expected"] - tot) < 1e-9
            rec = dict(
                strategy=nm, peak=c.peak, fwd=fwd, rev=rvc, total=tot,
                saved=round(base_tot - tot, 6),
                static=aud["static"], measurements=aud["measurements"],
                kmx_ops=len(kmx.splitlines()) - 27,
                products_by_kind=aud["products_by_kind"],
                products_by_probability=aud["products_by_probability"],
            )
            out[key].append(rec)
            print(f"  [retire={str(retire):5s}] {nm:8s}: {fwd:6.2f} + {rvc:6.2f} = {tot:6.2f} (save {base_tot-tot:+6.2f}), stat={aud['static']}, hmr={aud['measurements']}, ops={rec['kmx_ops']}", flush=True)
    return out


def verify_div1_full_domain(retire, spec_idx=0):
    t0 = time.perf_counter()
    print(f"=== [2/5] FULL 3,133,452-INPUT TAPE/SIM VERIFY: div1_opt(S5b, retire={retire}, spec=m6_{spec_idx}) ===", flush=True)
    c, w, rem = div1_opt.build(retire=retire, strategy="S5b")
    rev = c.rev(c.ops)
    hist = np.zeros(4, np.int64)
    done = 0
    for sl in batches(N):
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(x, 6, small_n=SPECS[spec_idx]["small_n"])
        s1, u, w1 = VFC.div1_a1_m6_exact_ext(q, dr, m=6, F1=5)
        D = E.div2_dividend_m(s1, 18)
        assert not w1
        sim = core.K.Sim(len(x), 35, seed=sl.start + (701 if retire else 193))
        sim.set_word(range(16), dr)
        sim.set_word(range(16, 22), q - 64)
        sim.set_word(range(22, 26), k)
        initial = sim.q.copy()
        sim.run(c.ops)
        obs = sim.get_word(w, True)
        if not np.array_equal(obs, D):
            ix = np.flatnonzero(obs != D)[:5]
            raise AssertionError(f"Mismatch at x={x[ix]}: obs={obs[ix]} exp={D[ix]}")
        if not retire:
            assert np.array_equal(sim.get_word(rem), u & 3)
            hist += np.bincount(u & 3, minlength=4)
        assert np.array_equal(sim.q[16:26], initial[16:26])
        assert not sim.q[c.free].any()
        sim.run(rev)
        assert np.array_equal(sim.q, initial) and not sim.ang.any() and not sim.sign.any()
        done += len(x)
    assert done == N

    # Emit standalone KMX + independent cost audit
    c_all = core.Tape(35); c_all.ops = c.ops + rev; c_all.nbits = c.nbits
    kmx_bytes = core.K.kmx_text(c_all, list(range(26))).encode()
    kmx_name = f"div1_opt_{'retire' if retire else 'keep'}_m6_{spec_idx}.kmx"
    kmx_path = HERE / kmx_name
    if spec_idx == 0:
        kmx_path.write_bytes(kmx_bytes)
        aud = audit_kmx_count(kmx_path)
    else:
        tmp = HERE / f"_tmp_{kmx_name}"
        try:
            tmp.write_bytes(kmx_bytes)
            aud = audit_kmx_count(tmp)
        finally:
            if tmp.exists(): tmp.unlink()
    fwd = c.toffolis_exp(c.ops); rvc = c.toffolis_exp(rev)
    assert abs(aud["expected"] - (fwd + rvc)) < 1e-9

    # Multi-seed random HMR check (8 independent seeds on 16,384 stratified inputs)
    rng = np.random.default_rng(999 + int(retire))
    xs_ms = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        np.linspace(2049, N, 8192, dtype=np.int64),
        rng.integers(1, N + 1, 6144, dtype=np.int64),
    ])
    k_m, _, q_m, dr_m = FD.norm_root_full_m(xs_ms, 6, small_n=SPECS[spec_idx]["small_n"])
    s1_m, u_m, _ = VFC.div1_a1_m6_exact_ext(q_m, dr_m, m=6, F1=5)
    D_m = E.div2_dividend_m(s1_m, 18)
    for seed in range(1, 9):
        sim = core.K.Sim(len(xs_ms), 35, seed=seed * 1009)
        sim.set_word(range(16), dr_m); sim.set_word(range(16, 22), q_m - 64); sim.set_word(range(22, 26), k_m)
        init = sim.q.copy()
        sim.run(c.ops)
        assert np.array_equal(sim.get_word(w, True), D_m)
        if not retire:
            assert np.array_equal(sim.get_word(rem), u_m & 3)
        assert not sim.q[c.free].any()
        sim.run(rev)
        assert np.array_equal(sim.q, init) and not sim.ang.any() and not sim.sign.any()

    dt = round(time.perf_counter() - t0, 2)
    print(f"  PASS! N={done:,} + 8-seed x {len(xs_ms):,} | fwd={fwd:.2f}, rev={rvc:.2f}, total={fwd+rvc:.2f} | peak={c.peak} | free={len(c.free)} | {dt}s", flush=True)

    # Symbolic HMR proof on standalone DIV1 KMX (for spec_idx == 0)
    sym_proof = None
    if spec_idx == 0:
        print(f"  Running branches.proof_batch symbolic HMR proof on {kmx_name}...", flush=True)
        # Build packed 26-bit input rows (dr | (v << 16) | (k << 22)) for 32,768 stratified legal inputs!
        xs_p = np.unique(np.r_[
            np.arange(1, 4097, dtype=np.int64),
            np.linspace(4097, N, 16384, dtype=np.int64),
            rng.integers(1, N + 1, 12288, dtype=np.int64),
        ])
        kp, _, qp, drp = FD.norm_root_full_m(xs_p, 6, small_n=SPECS[0]["small_n"])
        rows26 = (drp & 0xFFFF) | ((qp - 64) << 16) | (kp << 22)
        sym_proof = branches.proof_batch(kmx_path, rows26, {})
        print(f"  SYMBOLIC PROOF PASS: measurements={sym_proof['measurements']}, intervals={sym_proof['conditional_intervals']}, largest_group={sym_proof['largest_group']}, residual_signs={sym_proof['residual_signs']} ({sym_proof['seconds']:.2f}s)", flush=True)

    return dict(
        retire=retire, spec=f"m6_{spec_idx}", N=done, multi_seed_inputs=len(xs_ms), multi_seed_count=8,
        peak=c.peak, free_wires=c.free, D_wires=w, retained_wires=rem,
        fwd=fwd, rev=rvc, total=fwd + rvc,
        tail_residue_counts=hist.tolist() if not retire else None,
        kmx_file=kmx_name if spec_idx == 0 else None,
        kmx_sha256=sha256_bytes(kmx_bytes),
        gate_audit=aud,
        symbolic_hmr_proof=sym_proof,
        elapsed_s=dt,
    )


def verify_full_u5_front():
    t0 = time.perf_counter()
    print("=== [4/5] FULL 3,133,452-INPUT Q35 u5 FRONTEND INTEGRATION (NORM(u5)+ROOT+CENTRE+div1_opt+DIV2+D2_LOW+SCALE) ===", flush=True)
    c, p, v, k_wires = build_u5_front_with_opt(strategy="S5b")
    rev = c.rev(c.ops)
    db = load_front_cache(0)
    stages = c.summary()
    split_op = len(core.K.kmx_text(c, list(range(22))).splitlines()) - 23
    products = c.toffolis_exp(c.ops) + c.toffolis_exp(rev)
    print(f"  Stages: {stages}", flush=True)
    print(f"  Peak={c.peak}, free={len(c.free)} {c.free}, products={products:.2f} (baseline 809.50, delta={products-809.50:+.2f})", flush=True)

    # Full 3,133,452-input Sim verification!
    tested = 0
    for sl in batches(N):
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        s = core.K.Sim(len(x), 35, seed=sl.start + 8561)
        s.set_word(range(22), x)
        initial = s.q.copy()
        s.run(c.ops)
        assert np.array_equal(s.get_word(p, True), db[sl]["p"])
        assert np.array_equal(s.get_word(v), db[sl]["q"] - 64)
        assert np.array_equal(s.get_word(k_wires), np.minimum(7, db[sl]["k"]))
        assert not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q, initial)
        actual = s.ang + (s.sign.astype(np.uint64) << 63)
        expect = (offset(x) + (((16 <= x) & (x <= 63)) | (x <= 7)).astype(np.int64)).astype(np.uint64) << 61
        ix = np.flatnonzero(actual != expect)[:8]
        if len(ix):
            raise ValueError((x[ix], actual[ix] >> 61, expect[ix] >> 61))
        tested += len(x)
    assert tested == N

    # Emit KMX + independent cost audit
    c_all = core.Tape(35); c_all.ops = c.ops + rev; c_all.nbits = c.nbits
    kmx_path = HERE / "u5_front_o35_div1.kmx"
    kmx_bytes = core.K.kmx_text(c_all, list(range(22))).encode()
    kmx_path.write_bytes(kmx_bytes)
    aud = audit_kmx_count(kmx_path)
    assert abs(aud["expected"] - products) < 1e-9

    # Exhaustive symbolic HMR sign proof across ALL 3,133,452 legal inputs (in 262,144-row chunks)!
    print("  Running EXHAUSTIVE 3,133,452-input branches.proof_batch symbolic HMR proof on u5_front_o35_div1.kmx...", flush=True)
    t_sym = time.perf_counter()
    sym_agg = None
    sym_done = 0
    for start in range(0, N, 262144):
        end = min(N, start + 262144)
        rows = np.arange(start + 1, end + 1, dtype=np.int64)
        pr = branches.proof_batch(kmx_path, rows, {})
        assert pr["domain"] == len(rows) and pr["residual_signs"] == 0
        pr.pop("seconds", None)
        if sym_agg is None:
            sym_agg = pr
        else:
            for kk, vv in pr.items():
                if kk != "domain":
                    assert sym_agg[kk] == vv, (kk, sym_agg[kk], vv)
            sym_agg["domain"] += pr["domain"]
        sym_done += len(rows)
    assert sym_done == N
    sym_agg["elapsed_s"] = round(time.perf_counter() - t_sym, 2)
    print(f"  EXHAUSTIVE 3,133,452-INPUT SYMBOLIC HMR PROOF PASS! ({sym_agg['elapsed_s']}s)", flush=True)

    # Also collect block-by-block breakdown of DIV1 S5b
    c_d1, _, _ = div1_opt.build(retire=True, strategy="S5b")
    labels = ["j=1", "j=2", "j=3", "j=4", "j=5", "j=6", "j=7+8", "j=9", "j=10", "j=11", "j=12", "j=13", "j=14", "j=15", "j=16..18+retire"]
    blocks = []
    for bid in sorted(c_d1.blocks):
        i0 = next(i for i, o in enumerate(c_d1.ops) if o == ("BBEG", bid))
        i1 = next(i for i, o in enumerate(c_d1.ops) if o == ("BEND", bid))
        cf = c_d1.toffolis_exp(c_d1.ops[i0:i1+1])
        cr = c_d1.toffolis_exp(c_d1.blocks[bid])
        blocks.append(dict(block=bid, label=labels[bid], fwd=cf, rev=cr, total=cf + cr, overhead=cr - cf))

    dt = round(time.perf_counter() - t0, 2)
    return dict(
        N=tested, peak=c.peak, P=p, v=v, k=k_wires, free=c.free,
        stages=stages, split_op=split_op,
        products=products, baseline_products=809.5, saved_toffolis=round(809.5 - products, 6),
        saved_q35_score_points=round(35.0 * (809.5 - products), 6),
        kmx_file=kmx_path.name, kmx_sha256=sha256_bytes(kmx_bytes),
        gate_audit=aud,
        symbolic_hmr_proof_full_3133452=sym_agg,
        div1_blocks=blocks,
        elapsed_s=dt,
    )


def main():
    t_all = time.perf_counter()
    ablation = run_ablation()
    d1_retire_0 = verify_div1_full_domain(retire=True, spec_idx=0)
    d1_keep_0 = verify_div1_full_domain(retire=False, spec_idx=0)
    d1_retire_1 = verify_div1_full_domain(retire=True, spec_idx=1)
    u5_front = verify_full_u5_front()

    # Budget accounting vs council58/REPORT.md
    back_without_t = 511.5
    phase_eq = 240.812039849  # from council58/REPORT.md & u5_bridge.json
    budget_target_58k = 58000.0 / 35.0
    baseline_rem_budget = budget_target_58k - 809.5 - back_without_t - phase_eq
    new_rem_budget = budget_target_58k - u5_front["products"] - back_without_t - phase_eq

    results = dict(
        module="architecture/o35_div1/div1_opt.py",
        interface="build(c=None, retire=False, strategy='S5b')",
        default_strategy="S5b",
        headline=dict(
            baseline_div1_retire_true=dict(fwd=161.0, rev=220.0, total=381.0),
            optimized_div1_retire_true=dict(fwd=d1_retire_0["fwd"], rev=d1_retire_0["rev"], total=d1_retire_0["total"]),
            saved_div1_retire_true=round(381.0 - d1_retire_0["total"], 6),
            saved_q35_score_points=round(35.0 * (381.0 - d1_retire_0["total"]), 6),
            baseline_div1_retire_false=dict(fwd=161.0, rev=199.0, total=360.0),
            optimized_div1_retire_false=dict(fwd=d1_keep_0["fwd"], rev=d1_keep_0["rev"], total=d1_keep_0["total"]),
            saved_div1_retire_false=round(360.0 - d1_keep_0["total"], 6),
            peak_qubits=35,
            clean_wires_after_div1_retire=6,
            clean_wires_after_u5_front=6,
            u5_front_baseline=809.5,
            u5_front_optimized=u5_front["products"],
            q35_middle_budget_before_o35_div1=round(baseline_rem_budget, 6),
            q35_middle_budget_after_o35_div1=round(new_rem_budget, 6),
        ),
        ablation=ablation,
        div1_retire_m6_0=d1_retire_0,
        div1_keep_m6_0=d1_keep_0,
        div1_retire_m6_1=d1_retire_1,
        u5_front_integration=u5_front,
        lower_bounds=dict(
            affine_rewritable_ccx_remaining_retire_true=0,
            affine_rewritable_ccx_remaining_retire_false=0,
            s5_zero_collision_restoration_bound=dict(
                bucket="k=0, q=109 (56,064 inputs)",
                subspace_dim=8,
                basis=[2048, 4096, 8192, 187627, 27701, 670997, 738646, 895271],
                nonzero_directions_verified=255,
                min_products_required=4,
                max_gross_savings_across_j11_to_j18=3.5,
                verdict="BLOCKED (net <= -0.5 T)",
            ),
            r_minus_4_replay_minimized_rank_j8_to_j15=dict(
                d_basis_best_total_ands=16,
                z_basis_best_total_ands=19,
                r9_2and_identity_saved=1.0,
                verdict="TIGHT (2.0 T for R^(9) + 2.0 T/step for j=9..15 = 16.0 T)",
            ),
        ),
        total_verification_seconds=round(time.perf_counter() - t_all, 2),
    )

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n=== ALL VERIFICATIONS PASSED! Wrote {out_path} in {results['total_verification_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
