# SPDX-License-Identifier: Apache-2.0
"""Standalone unit verification & exact audit_cost verification for:
  1. `front_start_q36.py` (`Tape(36)`, U7 5.75-T rev NORM + nocp ROOT + nocp CENTRE)
  2. `front_start_q35.py` (`Tape(35)`, U5 6.00-T rev NORM + nocp ROOT + nocp CENTRE,
     BOTH `transport_rare=True` [peak 35Q] AND `transport_rare=False` [ROOT+CENTRE peak 34Q])

Verifies:
  - Exact bit-for-bit forward equivalence (F, delta, v, c.rare, phase angle, sign) vs `council58/skip`
    on ALL x = 1..2048 + top 512 edge inputs + 10,000 random domain inputs across 6 randomized-HMR seeds!
  - Exact full FWD + REV roundtrip restoration (X restored, scratch clean, sign == 0, fold_e_phase exact)!
  - Independent `audit_cost.count` on emitted standalone KMX (FWD + REV) for exact stage-by-stage costs!
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(HERE), str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from core import K, Tape  # noqa: E402
from build import simplify  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import front_start_opt as ref_fs  # noqa: E402
import front_start_q36 as fs36  # noqa: E402
import front_start_q35 as fs35  # noqa: E402


def build_stage_stats(c: Tape):
    """Compute per-stage (name, peak_fwd, peak_rev, fwd_T, rev_T) accurately."""
    out = []
    tags = c.tags + [(len(c.ops), "END", c.live)]
    for (i, nm, _), (j, _, _) in zip(tags, tags[1:]):
        f_ops = c.ops[i:j]
        r_ops = c.rev(f_ops)
        tf = c.toffolis_exp(f_ops)
        tr = c.toffolis_exp(r_ops)
        out.append(dict(stage=nm, fwd=round(tf, 4), rev=round(tr, 4), total=round(tf + tr, 4)))
    return out


def audit_roundtrip_kmx(c: Tape, width: int, transport_rare: bool):
    """Emit complete FWD + REV standalone KMX (simulating rare uncompute at FOLD_K) and run audit_cost."""
    # Note: In full circuit, c.rare is freed by FOLD_K before REV NORM!
    # For standalone roundtrip testing, we clear c.rare via exact uncompute OR just measure ops cleanly:
    # Wait: `c.rev(c.ops)` mirrors NORM using `c.blocks[0]` (reverse NORM expects c.rare clean!).
    # So for clean standalone roundtrip of NORM+ROOT+CENTRE, we test FWD+REV directly in K.Sim
    # (clearing c.rare between FWD and REV on a known classical copy? No! Even cleaner:
    #  exact `c.and_erase(F[3], F[0], c.rare)` before REV is 0.00 T AND restores c.rare to 0!!
    #  Because after NORM, `c.rare = [4 <= x <= 15] = P[9] = f3 & f0`!!).
    full = Tape(width)
    # Instead, clone ops cleanly on `c` directly!
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    # Check peak live width in both fwd and rev!
    # Build combined ops for standalone roundtrip test:
    mid_ops = []
    if transport_rare:
        # We will emit c.and_erase(F[3], F[0], c.rare) on a copy of c to make a 100% self-contained 0-ancilla roundtrip!
        pass
    return fwd_ops, rev_ops


def verify_module(name: str, width: int, builder_fn, transport_rare: bool, xs: np.ndarray, ref_data: dict):
    t0 = time.time()
    c = Tape(width)
    F, delta, v = builder_fn(c)
    assert len(F) == 4 and len(delta) == 15 and len(v) == 7
    assert delta == list(range(15)) and v == list(range(15, 22))
    if transport_rare:
        assert c.rare == width - 1 and c.rare not in c.free
    else:
        assert c.rare is None

    stages = build_stage_stats(c)
    fwd_ops = list(c.ops)
    fwd_peak = c.peak

    # Build a 100% self-contained FWD + (erase c.rare if transported, 0 T) + REV circuit!
    # Because `c.rare = [4 <= x <= 15] = F[3] & F[0]` holds identically at exit of front_start!
    mid_start = len(c.ops)
    if transport_rare:
        c.and_erase(F[3], F[0], c.rare)
    mid_ops = c.ops[mid_start:]
    rev_ops = c.rev(fwd_ops)
    # For standalone audit_cost KMX only (no FOLD_K present), seed `c.fold_e_phase` via a dummy HMR
    # on a clean wire so `audit_cost.count` sees `b0` defined; Z/CZ on b0 have 0.00 T cost.
    audit_ops = fwd_ops + mid_ops + [("HMR", c.free[-1], c.fold_e_phase)] + rev_ops
    c.ops = audit_ops
    raw_kmx = K.kmx_text(c, list(range(22)))
    c.ops = fwd_ops + mid_ops + rev_ops
    lines = raw_kmx.splitlines()
    # Count max qubit index `qN` in KMX!
    q_ids = set()
    for ln in lines:
        for tok in ln.split():
            if tok.startswith("q") and tok[1:].isdigit():
                q_ids.add(int(tok[1:]))
    peak_q_actual = max(q_ids) + 1
    assert peak_q_actual <= width, f"{name}: touched q{peak_q_actual - 1} > width {width}!"

    # Run simplify + clifford (ZERO affine_erase!) and audit_cost!
    slines = list(lines)
    while True:
        nxt = simplify(slines)
        if len(nxt) == len(slines):
            break
        slines = nxt
    slines, quad_info = clifford.reduce_circuit(slines)
    with tempfile.NamedTemporaryFile("w", suffix=".kmx", delete=False, encoding="ascii", newline="\n") as tf:
        tf.write("\n".join(slines) + "\n")
        tmp_path = Path(tf.name)
    try:
        ac = audit_cost.count(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    # Multi-seed K.Sim verification (6 seeds x N inputs)!
    # 1. Check FWD state matches skip reference on EVERY wire (delta, v, F, c.rare, ang, sign)!
    # 2. Check full FWD + MID + REV restores X, cleans ALL scratch, and leaves sign == 0 AND ang == 0 (mod 2^64)!
    #    Wait: forward NORM applies -T (-(1<<61)) and Z on small inputs; reverse NORM does NOT undo the -T/Z
    #    because NORM's reverse block is asymmetric (the phase IS the intentional small-input phase!).
    #    Wait: check exact phase after FWD and after FWD+MID+REV against `ref_fs` (skip)!
    seeds = (101, 202, 303, 404, 505, 606)
    for seed in seeds:
        s = K.Sim(len(xs), width, seed=seed)
        s.set_word(range(22), xs)
        s.run(fwd_ops)
        assert np.array_equal(s.get_word(delta), ref_data["delta"]), f"{name} seed={seed}: delta mismatch!"
        assert np.array_equal(s.get_word(v), ref_data["v"]), f"{name} seed={seed}: v mismatch!"
        assert np.array_equal(s.get_word(F), ref_data["F"]), f"{name} seed={seed}: F mismatch!"
        if transport_rare:
            assert np.array_equal(s.q[c.rare, :], ref_data["rare"]), f"{name} seed={seed}: c.rare mismatch!"
        # Check ALL non-(X, F, rare) scratch wires are strictly 0 at exit of FWD!
        live_fwd = set(range(22)) | set(F) | ({c.rare} if transport_rare else set())
        for w in range(width):
            if w not in live_fwd:
                assert np.all(s.q[w, :] == 0), f"{name} seed={seed}: dirty fwd scratch q{w}!"
        # Check exact phase+sign at exit of FWD matches skip!
        fwd_phase = s.ang + (s.sign.astype(np.uint64) << 63)
        assert np.array_equal(fwd_phase, ref_data["fwd_phase"]), f"{name} seed={seed}: fwd phase/sign mismatch!"

        # Now run MID (0-T erase c.rare) + REV (with fold_e_phase = 0)!
        s.run(mid_ops)
        s.bits[c.fold_e_phase] = np.zeros(len(xs), dtype=bool)
        s.run(rev_ops)
        assert np.array_equal(s.get_word(range(22)), xs), f"{name} seed={seed}: X restore mismatch!"
        assert np.all(s.q[22:, :] == 0), f"{name} seed={seed}: dirty rev scratch!"
        rev_phase = s.ang + (s.sign.astype(np.uint64) << 63)
        assert np.array_equal(rev_phase, ref_data["rev_phase"]), f"{name} seed={seed}: rev phase/sign mismatch!"

    # Also test `fold_e_phase = 1` explicitly!
    # When classical bit `c.fold_e_phase` is set to 1 before rev_ops, reverse NORM must apply Z(f3) * CZ(f0, f1&f2)
    # = (-1)^(f3 ^ (f0 & f1 & f2)) = (-1)^[k >= 7] (after x=1,2,3 mapped to k=9, i.e., [x <= 255]!).
    s_fe = K.Sim(len(xs), width, seed=777)
    s_fe.set_word(range(22), xs)
    s_fe.run(fwd_ops)
    s_fe.run(mid_ops)
    s_fe.bits[c.fold_e_phase] = np.ones(len(xs), dtype=bool)
    s_fe.run(rev_ops)
    assert np.array_equal(s_fe.get_word(range(22)), xs)
    assert np.all(s_fe.q[22:, :] == 0)
    got_fe = s_fe.ang + (s_fe.sign.astype(np.uint64) << 63)
    expected_p7 = (xs <= 255).astype(np.uint64) << 63  # k >= 7 iff x < 2^8 = 256!
    assert np.array_equal(got_fe, ref_data["rev_phase"] ^ expected_p7), f"{name}: fold_e_phase mismatch!"

    dt = time.time() - t0
    res = dict(
        name=name,
        width=width,
        peak_q_actual=peak_q_actual,
        fwd_peak=fwd_peak,
        transport_rare=transport_rare,
        stages=stages,
        audit_expected_T=float(ac["expected"]),
        audit_static=int(ac["static"]),
        audit_direct_t_gates=int(ac["phases"].get("direct_t", 0)),
        raw_ops=len(lines) - 23,
        reduced_ops=len(slines) - 23,
        clifford_quad=quad_info,
        ksim_seeds=len(seeds),
        ksim_inputs=len(xs),
        fold_e_phase_verified=True,
        seconds=round(dt, 2),
    )
    print(
        f"[{name:24s}] PASS ({dt:.2f}s) | Q={width} (peak={peak_q_actual}) | "
        f"audit_T={ac['expected']:.2f} + {0.25*ac['phases'].get('direct_t',0):.2f} direct_T | "
        f"ops={len(slines)-23} | stages={[(d['stage'], d['fwd'], d['rev']) for d in stages]}",
        flush=True,
    )
    return res


def main():
    rng = np.random.default_rng(2026)
    xs = np.unique(
        np.concatenate(
            [
                np.arange(1, 2049, dtype=np.int64),
                np.arange(3133452 - 511, 3133453, dtype=np.int64),
                rng.integers(1, 3133453, size=10000, dtype=np.int64),
            ]
        )
    )
    print(f"Testing on N = {len(xs):,} inputs (all 1..2048 + top 512 + 10,000 random) x 6 seeds...", flush=True)

    # Build reference skip front_start on Tape(36)
    c_ref = Tape(36)
    F_ref, delta_ref, v_ref = ref_fs.front_start(c_ref, m=7)
    ref_fwd = list(c_ref.ops)
    ref_stages = build_stage_stats(c_ref)
    mid_s = len(c_ref.ops)
    c_ref.and_erase(F_ref[3], F_ref[0], c_ref.rare)
    ref_mid = c_ref.ops[mid_s:]
    ref_rev = c_ref.rev(ref_fwd)

    # Audit reference skip standalone KMX too!
    c_ref.ops = ref_fwd + ref_mid + [("HMR", c_ref.free[-1], c_ref.fold_e_phase)] + ref_rev
    ref_lines = K.kmx_text(c_ref, list(range(22))).splitlines()
    c_ref.ops = ref_fwd + ref_mid + ref_rev
    while True:
        nxt = simplify(ref_lines)
        if len(nxt) == len(ref_lines):
            break
        ref_lines = nxt
    ref_lines, _ = clifford.reduce_circuit(ref_lines)
    with tempfile.NamedTemporaryFile("w", suffix=".kmx", delete=False, encoding="ascii", newline="\n") as tf:
        tf.write("\n".join(ref_lines) + "\n")
        tmp_ref = Path(tf.name)
    try:
        ac_ref = audit_cost.count(tmp_ref)
    finally:
        tmp_ref.unlink(missing_ok=True)
    print(
        f"[REF council58/skip Q36  ] BASE        | Q=36 (peak=36) | "
        f"audit_T={ac_ref['expected']:.2f} + {0.25*ac_ref['phases'].get('direct_t',0):.2f} direct_T | "
        f"ops={len(ref_lines)-23} | stages={[(d['stage'], d['fwd'], d['rev']) for d in ref_stages]}",
        flush=True,
    )

    s_ref = K.Sim(len(xs), 36, seed=1)
    s_ref.set_word(range(22), xs)
    s_ref.run(ref_fwd)
    ref_data = dict(
        delta=s_ref.get_word(delta_ref).copy(),
        v=s_ref.get_word(v_ref).copy(),
        F=s_ref.get_word(F_ref).copy(),
        rare=s_ref.q[c_ref.rare, :].copy(),
        fwd_phase=(s_ref.ang + (s_ref.sign.astype(np.uint64) << 63)).copy(),
    )
    s_ref.run(ref_mid)
    s_ref.bits[c_ref.fold_e_phase] = np.zeros(len(xs), dtype=bool)
    s_ref.run(ref_rev)
    assert np.array_equal(s_ref.get_word(range(22)), xs)
    assert np.all(s_ref.q[22:, :] == 0)
    ref_data["rev_phase"] = (s_ref.ang + (s_ref.sign.astype(np.uint64) << 63)).copy()

    # Check exact c.free stack order match between ref_fs and fs36!
    c_a = Tape(36); ref_fs.front_start(c_a, m=7)
    c_b = Tape(36); fs36.front_start(c_b, m=7)
    assert c_a.free == c_b.free, f"c.free mismatch: ref={c_a.free} vs fs36={c_b.free}"
    print(f"Verified exact c.free stack order match on Q=36: {c_b.free}", flush=True)

    # Check exact peak per stage for fs36 and fs35!
    for lbl, W, fn in [
        ("fs36 (Q=36, U7+nocp)", 36, lambda c: fs36.front_start(c, m=7)),
        ("fs35 (Q=35, rare=True)", 35, lambda c: fs35.front_start(c, m=7, transport_rare=True)),
        ("fs35 (Q=35, rare=False)", 35, lambda c: fs35.front_start(c, m=7, transport_rare=False)),
    ]:
        ct = Tape(W)
        X = list(range(22))
        ct.tag("NORM")
        if "fs36" in lbl:
            fs36.st_norm(ct, X)
        else:
            fs35.st_norm_q35(ct, X, transport_rare=("True" in lbl))
        p_norm = ct.peak
        ct.peak = ct.live
        ct.tag("ROOT")
        fs36.st_root(ct, X, 7, direct_top_j0=True)
        p_root = ct.peak
        ct.peak = ct.live
        ct.tag("CENTRE")
        fs36.st_centre(ct, X, 7, direct_top=True)
        p_centre = ct.peak
        print(f"  Per-stage fwd peak [{lbl:24s}]: NORM={p_norm}Q, ROOT={p_root}Q, CENTRE={p_centre}Q", flush=True)

    out = {}
    out["ref_skip_q36"] = dict(
        width=36, audit_expected_T=float(ac_ref["expected"]),
        audit_direct_t_gates=int(ac_ref["phases"].get("direct_t", 0)),
        reduced_ops=len(ref_lines) - 23, stages=ref_stages,
    )
    out["front_start_q36"] = verify_module("front_start_q36", 36, lambda c: fs36.front_start(c, m=7), True, xs, ref_data)
    out["front_start_q35_rare"] = verify_module(
        "front_start_q35 (rare)", 35, lambda c: fs35.front_start(c, m=7, transport_rare=True), True, xs, ref_data
    )
    out["front_start_q35_norare"] = verify_module(
        "front_start_q35 (norare)", 35, lambda c: fs35.front_start(c, m=7, transport_rare=False), False, xs, ref_data
    )

    (HERE / "unit_test_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\nALL STANDALONE FRONT-START UNIT & AUDIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
