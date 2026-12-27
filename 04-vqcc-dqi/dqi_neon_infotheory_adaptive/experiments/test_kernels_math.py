#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact verification of sub-block MBU & low-Toffoli GF(2^6)/GF(2^12)/GF(2^24) inverse kernels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import kickmix as km

PRO_ROOT = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/acceleratorer-vqcc/src/dqi/pro_q2_897")
sys.modules["circ"] = km
sys.path[:0] = [str(PRO_ROOT), str(PRO_ROOT / "exp" / "arithmetic")]

from field import bits, field, linear_inplace, linear_xor, tower  # noqa: E402
import field as ar  # noqa: E402
from exp.noscratch.kernels import rankone_xor  # noqa: E402
from exp.inverse_search import inverse20 as ref  # noqa: E402
from exp.jet24 import pro_jet  # noqa: E402


def inverse6_joint17(b: km.CircuitBuilder, x):
    """17-Toffoli exact inv0(x) over GF(2^6) (11 extra qubits, preserves x).

    Derived from pro_jet.inverse6_joint18_12extra (Apache-2.0) by removing the
    dedicated zero-flag allocation ('g', 1) and its exclusive product ('p', 200, 474, 64),
    and checking whether bit 6 of out is ever referenced in any subsequent phase correction.
    """
    frm = pro_jet.FROM6
    linear_inplace(b, x, pro_jet.TO6)
    raw = b.alloc_qubits(6)
    for j, (l, r) in enumerate(pro_jet.RAW):
        with ref.expose_pair(b, x, l, r) as (p, q):
            b.init_and(p, q, raw[j])
    w = ref.inverse3_virtual(b, list(x) + list(raw), ref.norm_forms(1))
    raw = list(raw) + list(w)
    out = []
    # Check PLAN entries:
    # Step 16: ('g', 1, None, None) -> allocates out[6] (the zero flag F)
    # Step 17: ('p', 200, 474, 64)  -> writes ONLY to out[6] (mask 64 = 1<<6)
    # Check if any later 'r' step uses coeff bit 6 or live index of out[6]!
    for idx, (kind, a, c, d) in enumerate(pro_jet.PLAN):
        if kind == "g" and len(out) == 6:
            # Skip allocating out[6]!
            continue
        if kind == "p" and d == 64:
            # Skip writing to out[6]!
            continue
        if kind == "r":
            linear_inplace(b, raw, a)
            for j, action in enumerate(d, c):
                if action is None:
                    out.append(raw[j])
                    continue
                coeff, phase = action
                for k in bits(coeff & 63):  # only bits 0..5 (out[0..5])
                    b.cx(raw[j], out[k])
                m = b.alloc_bits(1)[0]
                b.hmr(raw[j], m)
                live = list(x) + raw[:c] + raw[j + 1:] + out
                for i, k in phase:
                    if i == 0:
                        b.z(m)
                    elif k == 0 or i == k:
                        assert i - 1 < len(live), f"step {idx}: index {i-1} >= {len(live)}"
                        b.cz(live[i - 1], m)
                    else:
                        assert max(i, k) - 1 < len(live), f"step {idx}: pair {(i,k)} >= {len(live)}"
                        b.ccz(live[i - 1], live[k - 1], m)
                b.free(m)
                b.free(raw[j])
            raw = list(raw[:c])
        elif kind == "g":
            out.extend(b.alloc_qubits(a))
        else:
            with ref.expose_pair(b, list(x) + raw, a, c) as (p, q):
                rankone_xor(b, p, q, out, d & 63)
    # OUTPUT[:6] only uses out[0..5]? Let's verify!
    linear_inplace(b, out, pro_jet.OUTPUT[:6])
    for j, form in enumerate(pro_jet.LINEAR[:6]):
        ref.form_xor(b, x, form, out[j])
    linear_inplace(b, x, frm)
    linear_inplace(b, out, frm)
    return out


def cached_inverse12_57(b: km.CircuitBuilder, x):
    """57-Toffoli exact inv0(x) over GF(2^12) (21 extra qubits, preserves x).

    Uses PLAN12 (15 raw_cache + 25 leaves) with inverse6_joint17 (17 T) = 57 T total.
    """
    plan = pro_jet.PLAN12
    n, h = 12, 6
    to, frm, K = tower(n)
    linear_inplace(b, x, to)
    terms = plan["terms"]
    raw = pro_jet.raw_cache(b, x, plan)
    D = raw[:h]
    linear_xor(b, x, D, plan["affine"])
    k = inverse6_joint17(b, D)
    linear_xor(b, x, D, plan["affine"])
    linear_inplace(b, raw, plan["reduce"])
    kept = plan["size"] - len(plan["retire"])
    for q, row in zip(raw[kept:], plan["retire"]):
        mask = b.alloc_bits(1)[0]
        b.hmr(q, mask)
        for j in bits(row):
            left, right, _ = terms[j]
            with ref.expose_pair(b, x, left << 1, right << 1) as (p, r):
                b.ccz(p, r, mask)
        b.free(mask)
        b.free(q)
    out = list(raw[:kept]) + list(b.alloc_qubits(n - kept))
    linear_inplace(b, out, plan["out"])
    source = list(x) + list(k)
    for forms, vectors, leaf in plan["leaves"]:
        outputs, gates, low, offset = leaf

        def remap(form):
            result = form & 1
            for j in bits(form >> 1):
                result ^= forms[j] << 1
            return result

        for e, v in zip(outputs, vectors):
            if e & 1:
                for j in bits(v):
                    b.x(out[j])
            for a_i in bits((e & (1 << low) - 1) >> 1):
                for i in bits(forms[a_i]):
                    for j in bits(v):
                        b.cx(source[i], out[j])
        for i, (left, right) in enumerate(gates):
            vec = 0
            for e, v in zip(outputs, vectors):
                if e >> offset + i & 1:
                    vec ^= v
            with ref.expose_pair(b, source, remap(left), remap(right)) as (p, q):
                rankone_xor(b, p, q, out, vec)
    ar._erase_norm(b, out, k, K)
    b.free(k)
    linear_inplace(b, x, frm)
    linear_inplace(b, out, frm)
    return out


def inspect_plan_bit6():
    print("=== Inspecting pro_jet.PLAN bit-6 usage ===")
    raw_len = 9
    out_len = 0
    for idx, (kind, a, c, d) in enumerate(pro_jet.PLAN):
        if kind == "g":
            print(f"  step {idx:2d}: alloc {a} -> out_len {out_len}->{out_len+a}")
            out_len += a
        elif kind == "p":
            print(f"  step {idx:2d}: prod d={d:#x} (bit6={bool(d&64)})")
        elif kind == "r":
            for j, act in enumerate(d, c):
                if act is None:
                    out_len += 1
                else:
                    coeff, phase = act
                    max_live = max((max(i, k) for i, k in phase), default=0)
                    out_start = 6 + (raw_len - 1)  # approx
                    b6 = bool(coeff & 64)
                    # exact live length: 6 + c + (raw_len - 1 - j) + out_len
                    live_len = 6 + c + (raw_len - 1 - j) + out_len
                    if b6 or (out_len == 7 and max_live == live_len):
                        print(f"  step {idx:2d} retire j={j}: coeff_bit6={b6}, max_live={max_live}, live_len={live_len} (USES out[6]!)")
            raw_len = c
    print(f"  OUTPUT = {pro_jet.OUTPUT} (bit6 in OUTPUT[:6]: {[bool(v&64) for v in pro_jet.OUTPUT[:6]]})")
    print(f"  LINEAR = {pro_jet.LINEAR}")


def test_inv6_17():
    print("\n=== Exhaustive 64-input test of inverse6_joint17 ===")
    b = km.CircuitBuilder()
    x = b.create_quantum_register(6, "x")
    out = inverse6_joint17(b, x)
    # Register out so we can read it
    c = b.finish_circuit()
    stats = c.operation_statistics()
    print(f"  num_qubits={c.num_qubits} (extra={c.num_qubits - 6}), T={stats.num_toffoli_like}, ops={len(c)}")

    f6 = km.GF2Field(6)
    xs = np.arange(64, dtype=np.int64)
    expected = np.array([0 if v == 0 else f6.invert(int(v)) for v in xs], dtype=np.int64)
    x_arr = km.array(x)
    out_arr = km.array(out)
    anc = km.array([km.q(i) for i in range(c.num_qubits) if km.q(i) not in set(x) | set(out)])

    for seed in [0, 1, 2, 42, 999]:
        sim = km.Simulator(batch_size=64, counting_operations=True, seed=seed)
        in_bits = ((xs[None, :] >> np.arange(6)[:, None]) & 1).astype(bool)
        sim.write_across_shots(x_arr, in_bits)
        sim.do(c)
        got_x = (sim.read_across_shots(x_arr).astype(np.int64) << np.arange(6)[:, None]).sum(axis=0)
        got_out = (sim.read_across_shots(out_arr).astype(np.int64) << np.arange(6)[:, None]).sum(axis=0)
        got_anc = sim.read_across_shots(anc) if len(anc) else np.zeros((0, 64), dtype=bool)
        phase = sim.read_phase_flipped_across_shots()
        x_err = int((got_x != xs).sum())
        o_err = int((got_out != expected).sum())
        a_err = int(got_anc.any(axis=0).sum())
        p_err = int(phase.sum())
        if x_err or o_err or a_err or p_err:
            print(f"  seed={seed}: FAIL x_err={x_err} o_err={o_err} anc_err={a_err} phase_err={p_err}")
            bad_p = np.flatnonzero(phase).tolist()
            bad_o = np.flatnonzero(got_out != expected).tolist()
            print(f"    bad_out={bad_o[:10]}, bad_phase={bad_p[:10]}")
            return False
    print("  ALL 64 INPUTS x 5 SEEDS: 0 value errors, 0 ancilla errors, 0 phase errors! EXACT PASS!")
    return True


def test_inv12_57():
    print("\n=== Exhaustive 4096-input test of cached_inverse12_57 ===")
    b = km.CircuitBuilder()
    x = b.create_quantum_register(12, "x")
    out = cached_inverse12_57(b, x)
    c = b.finish_circuit()
    stats = c.operation_statistics()
    print(f"  num_qubits={c.num_qubits} (extra={c.num_qubits - 12}), T={stats.num_toffoli_like}, ops={len(c)}")

    f12 = km.GF2Field(12)
    x_arr = km.array(x)
    out_arr = km.array(out)
    anc = km.array([km.q(i) for i in range(c.num_qubits) if km.q(i) not in set(x) | set(out)])
    tot_x = tot_o = tot_a = tot_p = 0
    for batch in range(16):
        xs = np.arange(batch * 256, (batch + 1) * 256, dtype=np.int64)
        expected = np.array([0 if v == 0 else f12.invert(int(v)) for v in xs], dtype=np.int64)
        sim = km.Simulator(batch_size=256, counting_operations=True, seed=1000 + batch)
        in_bits = ((xs[None, :] >> np.arange(12)[:, None]) & 1).astype(bool)
        sim.write_across_shots(x_arr, in_bits)
        sim.do(c)
        got_x = (sim.read_across_shots(x_arr).astype(np.int64) << np.arange(12)[:, None]).sum(axis=0)
        got_out = (sim.read_across_shots(out_arr).astype(np.int64) << np.arange(12)[:, None]).sum(axis=0)
        got_anc = sim.read_across_shots(anc) if len(anc) else np.zeros((0, 256), dtype=bool)
        phase = sim.read_phase_flipped_across_shots()
        tot_x += int((got_x != xs).sum())
        tot_o += int((got_out != expected).sum())
        tot_a += int(got_anc.any(axis=0).sum())
        tot_p += int(phase.sum())
    print(f"  ALL 4096 INPUTS: x_err={tot_x}, out_err={tot_o}, anc_err={tot_a}, phase_err={tot_p}")
    return (tot_x + tot_o + tot_a + tot_p) == 0


if __name__ == "__main__":
    inspect_plan_bit6()
    ok6 = test_inv6_17()
    if ok6:
        test_inv12_57()
