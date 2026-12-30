# SPDX-License-Identifier: Apache-2.0
"""Benchmark and verify all DIV1 optimization strategies (S0..S5b) at Q=35
for both retire=True and retire=False using Tape/Sim + independent KMX audit_cost."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core
import short_div1
import div1_opt
from audit_cost import count as audit_kmx_count
from short_audit import FD, VFC, E, SPECS

def test_one(name, build_fn, retire, x_sample, k_arr, q_arr, dr_arr, D_ref, u_ref):
    t0 = time.perf_counter()
    c, w, rem = build_fn(retire=retire)
    rev = c.rev(c.ops)
    fwd_exp = c.toffolis_exp(c.ops)
    rev_exp = c.toffolis_exp(rev)
    tot_exp = fwd_exp + rev_exp

    # Check free wires & peak
    assert c.peak <= 35, f"{name}: peak {c.peak} > 35"
    if retire:
        assert rem == [] and len(c.free) == 6, f"{name}: expected 6 free, got {len(c.free)} rem={rem}"
    else:
        assert len(rem) == 2 and len(c.free) == 4, f"{name}: expected 4 free + 2 rem, got {len(c.free)} {rem}"
    assert set(w).isdisjoint(c.free) and set(w).isdisjoint(range(16, 26))

    # Gate-level Sim verification on 3 random HMR seeds!
    for seed in (101, 202, 303):
        sim = core.K.Sim(len(x_sample), 35, seed=seed)
        sim.set_word(range(16), dr_arr)
        sim.set_word(range(16, 22), q_arr - 64)
        sim.set_word(range(22, 26), k_arr)
        initial = sim.q.copy()
        sim.run(c.ops)
        obs = sim.get_word(w, True)
        if not np.array_equal(obs, D_ref):
            ix = np.flatnonzero(obs != D_ref)[:5]
            raise AssertionError(f"{name} (retire={retire}) D mismatch at x={x_sample[ix]}: got {obs[ix]} vs {D_ref[ix]}")
        if not retire:
            obs_rem = sim.get_word(rem)
            if not np.array_equal(obs_rem, u_ref & 3):
                ix = np.flatnonzero(obs_rem != (u_ref & 3))[:5]
                raise AssertionError(f"{name} rem mismatch at x={x_sample[ix]}: got {obs_rem[ix]} vs {(u_ref & 3)[ix]}")
        assert np.array_equal(sim.q[16:26], initial[16:26]), f"{name}: v/k modified!"
        assert not sim.q[c.free].any(), f"{name}: dirty free wires after forward!"
        sim.run(rev)
        assert np.array_equal(sim.q, initial), f"{name}: state not restored after adjoint!"
        assert not sim.ang.any(), f"{name}: nonzero angle after adjoint!"
        assert not sim.sign.any(), f"{name}: NONZERO HMR SIGN after adjoint (seed={seed})!"

    # Independent KMX cost audit
    c_full = core.Tape(35)
    c_full.ops = c.ops + rev
    c_full.nbits = c.nbits
    kmx_txt = core.K.kmx_text(c_full, list(range(26)))
    tmp_kmx = HERE / f"_tmp_{name}_{int(retire)}.kmx"
    try:
        tmp_kmx.write_text(kmx_txt)
        aud = audit_kmx_count(tmp_kmx)
    finally:
        if tmp_kmx.exists():
            tmp_kmx.unlink()
    assert abs(aud["expected"] - tot_exp) < 1e-9, f"{name}: audit {aud['expected']} != tape {tot_exp}"

    dt = time.perf_counter() - t0
    return dict(
        name=name, retire=retire, peak=c.peak,
        fwd=fwd_exp, rev=rev_exp, total=tot_exp,
        static=aud["static"], measurements=aud["measurements"],
        kmx_ops=len(kmx_txt.splitlines()) - 27,
        kinds=aud["products_by_kind"],
        probs=aud["products_by_probability"],
        elapsed_s=round(dt, 2),
    )

def main():
    # Rich legal sample: 1..2048 + 6000 spaced + 4096 random + power-of-4 boundaries (~12,200 inputs)
    N = 3133452
    rng = np.random.default_rng(20261230)
    xs = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        np.linspace(2049, N, 6000, dtype=np.int64),
        rng.integers(1, N + 1, 4096, dtype=np.int64),
        [4**j + d for j in range(1, 11) for d in (-3, -2, -1, 0, 1, 2, 3)],
    ])
    xs = xs[(xs >= 1) & (xs <= N)]
    k_arr, _, q_arr, dr_arr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
    s1, u_ref, w1 = VFC.div1_a1_m6_exact_ext(q_arr, dr_arr, m=6, F1=5)
    assert not w1
    D_ref = E.div2_dividend_m(s1, 18)

    strategies = [
        ("S0_base", lambda retire: short_div1.build(retire=retire)),
        ("S1",  lambda retire: div1_opt.build(retire=retire, strategy="S1")),
        ("S2",  lambda retire: div1_opt.build(retire=retire, strategy="S2")),
        ("S3a", lambda retire: div1_opt.build(retire=retire, strategy="S3a")),
        ("S3c", lambda retire: div1_opt.build(retire=retire, strategy="S3c")),
        ("S4",  lambda retire: div1_opt.build(retire=retire, strategy="S4")),
        ("S5a", lambda retire: div1_opt.build(retire=retire, strategy="S5a")),
        ("S5b", lambda retire: div1_opt.build(retire=retire, strategy="S5b")),
    ]

    for retire in (True, False):
        print(f"\n=== BENCHMARK (retire={retire}, n_legal={len(xs)}, 3 random HMR seeds each) ===")
        print(f"{'Strategy':10s} | {'Peak':>4s} | {'Fwd':>6s} | {'Rev':>6s} | {'Total':>7s} | {'Save':>7s} | {'Stat':>4s} | {'HMRs':>4s} | {'Ops':>5s} | {'CCX/CCZ':>14s}")
        print("-" * 92)
        base_tot = None
        for name, fn in strategies:
            r = test_one(name, fn, retire, xs, k_arr, q_arr, dr_arr, D_ref, u_ref)
            if base_tot is None:
                base_tot = r["total"]
            save = base_tot - r["total"]
            ccx = r["kinds"].get("CCX", 0.0)
            ccz = r["kinds"].get("CCZ", 0.0)
            print(f"{name:10s} | {r['peak']:4d} | {r['fwd']:6.2f} | {r['rev']:6.2f} | {r['total']:7.2f} | {save:+7.2f} | {r['static']:4d} | {r['measurements']:4d} | {r['kmx_ops']:5d} | {ccx:6.2f}/{ccz:6.2f}")

if __name__ == "__main__":
    main()
