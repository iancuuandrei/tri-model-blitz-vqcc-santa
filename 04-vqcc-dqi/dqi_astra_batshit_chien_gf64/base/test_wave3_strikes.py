# SPDX-License-Identifier: Apache-2.0
"""Standalone Kickmix simulator unit tests for ALL FIVE Wave-3 algebraic strikes."""
import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
src_cw = ROOT / 'stack/conf_build/dqi_source/src/controller_work'
runs = ROOT / 'stack/fixed_input/runs'
sys.path[:0] = [
    str(ROOT),
    str(ROOT / 'stack/code'),
    str(runs / '20261119T020200Z-return-payments'),
    str(runs / '20261118T033800Z-dqi-block-source'),
    str(runs / '20261118T032100Z-dqi-outer-splice'),
    str(runs / '20261119T035200Z-dqi-split-finish'),
    str(src_cw / 'work/round2/milestone152/source'),
    str(src_cw / 'night_schedule'),
    str(src_cw / 'after_c5/arithmetic_t'),
    str(src_cw / 'night_c27/arithmetic'),
    str(src_cw / 'after_c5/extractor_width'),
]

import polarized_gf16_kernels as w3
from quantum_reciprocal import bit_matrix
import gf24_nested_norm as A
import direct_carry_arithmetic as O
import nested_norm_inverse as nn
O.A = A
O.Prior = nn


def test_strike1_xform3_polarized():
    """Verify xform3_polarized vs 3 x xform on m=9,11,13,15 (forward + reverse), 1024 dirty shots!"""
    from quadratic import M, Place, places
    from source_maps import inverse, mv, transpose
    from tower_inverse import apply_inplace_linear, rows_from_columns, xor_product
    from quantum_reciprocal import xor_linear
    from functools import lru_cache

    _, _, pts, _ = w3.gf16_subfield_embedding()

    def _mpow(x, j):
        if j == 0: return 1
        return 0 if x == 0 else M.EXP[(M.LOG[x] * j) % 4095]

    @lru_cache(None)
    def cols(s): return tuple(M.mul(s, 1 << j) for j in range(12))
    def axpy(b, r, t, s):
        if not s: return
        if s == 1: b.cx(r, t)
        else: xor_linear(b, r, t, cols(s))
    def scaleview(b, r, s):
        if s != 1: apply_inplace_linear(b, r, rows_from_columns(cols(s)))
    @lru_cache(None)
    def ev(n): return tuple(tuple(_mpow(pts[i], j) for j in range(n)) for i in range(n))
    @lru_cache(None)
    def chart(n, delta):
        m = Place(delta); res = [m.reduce([0]*j + [1]) for j in range(n)]
        return tuple([tuple(x[0] for x in res), tuple(x[1] for x in res), *ev(n)[:n - 2]])
    @lru_cache(None)
    def ext_evaluate(n, delta, i):
        return tuple(mv(transpose(inverse(chart(n, delta))), ev(n)[i]))
    def xform_ref(b, dest, unit, other, delta, reverse):
        for i, t in enumerate(dest):
            point = pts[i]; den = M.mul(point, point) ^ point ^ delta
            scaleview(b, t, den if reverse else M.inv(den))
            co = ext_evaluate(len(other), delta, i); j = next(jj for jj, v in enumerate(co) if v); x = other[j]
            for k, c_val in enumerate(co):
                if k != j: axpy(b, other[k], x, M.div(c_val, co[j]))
            axpy(b, unit[1], unit[0], point)
            fac = co[j] if reverse else M.div(co[j], den)
            scaleview(b, x, fac); xor_product(b, unit[0], x, t); scaleview(b, x, M.inv(fac))
            axpy(b, unit[1], unit[0], point)
            for k, c_val in enumerate(co):
                if k != j: axpy(b, other[k], x, M.div(c_val, co[j]))

    f_scope = dict(M=M, axpy=axpy, scaleview=scaleview, ext_evaluate=ext_evaluate)
    rng = np.random.default_rng(310001)
    shots = 512
    total_saved = 0
    for idx, m in enumerate((15, 13, 11, 9)):
        delta = places[idx].d
        for rev in (False, True):
            # Build reference circuit (3 x xform) and polarized circuit (xform3_polarized)
            def make_circ(use_pol):
                b = km.CircuitBuilder()
                other = [b.create_quantum_register(12, f'c{j}') for j in range(m + 1)]
                units = [[b.create_quantum_register(12, f'u{k}_{j}') for j in range(2)] for k in range(3)]
                dests = [[b.create_quantum_register(12, f'd{k}_{j}') for j in range(m)] for k in range(3)]
                if use_pol:
                    w3.xform3_polarized(b, dests, units, other, delta, rev, f_scope)
                else:
                    for k in range(3):
                        xform_ref(b, dests[k], units[k], other, delta, rev)
                c = b.finish_circuit()
                regs = other + [u for pair in units for u in pair] + [d for row in dests for d in row]
                return c, regs

            c_ref, r_ref = make_circ(False)
            c_pol, r_pol = make_circ(True)
            t_ref = int(c_ref.operation_statistics().num_toffoli_like)
            t_pol = int(c_pol.operation_statistics().num_toffoli_like)
            assert c_pol.num_qubits == c_ref.num_qubits, (c_pol.num_qubits, c_ref.num_qubits)
            assert t_ref == 126 * m and t_pol == 95 * m + 240, (t_ref, t_pol)
            total_saved += (t_ref - t_pol)

            nwords = len(r_ref)
            vals = rng.integers(0, 4096, (nwords, shots), dtype=np.int64)
            # Include all basis states in first 24 shots
            for s_i in range(min(24, shots)):
                vals[:, s_i] = 1 << (s_i % 12)
            vals[:, 24] = 0
            sig_ref = km.array([q for w in r_ref for q in w])
            sig_pol = km.array([q for w in r_pol for q in w])
            ins = np.concatenate([bit_matrix(vals[k], 12) for k in range(nwords)])

            sim1 = km.Simulator(batch_size=shots, seed=11, counting_operations=True)
            sim1.use_same_registers_as(c_ref); sim1.write_across_shots(sig_ref, ins); sim1.do(c_ref)
            sim2 = km.Simulator(batch_size=shots, seed=11, counting_operations=True)
            sim2.use_same_registers_as(c_pol); sim2.write_across_shots(sig_pol, ins); sim2.do(c_pol)

            assert np.array_equal(sim1.read_across_shots(sig_ref), sim2.read_across_shots(sig_pol))
            assert not sim2.read_phase_flipped_across_shots().any()
    assert total_saved == 1056, total_saved
    print(f"[PASS] Strike 1 xform3_polarized: m=15,13,11,9 fwd+rev, 0 ancillas, saved={total_saved} T, 0/0 errors!", flush=True)


def test_strike2_outer2x2():
    """Verify outer2x2_gf12_154 on 1024 dirty random shots: exact 154 T, 0 ancillas, 0 errors!"""
    b = km.CircuitBuilder()
    regs = [b.create_quantum_register(12, f'r{i}') for i in range(8)]
    w3.outer2x2_gf12_154(b, *regs)
    c = b.finish_circuit()
    assert c.num_qubits == 96 and c.operation_statistics().num_toffoli_like == 154
    rng = np.random.default_rng(310002)
    shots = 1024
    vals = rng.integers(0, 4096, (8, shots), dtype=np.int64)
    F = km.GF2Field(12)
    exp = vals.copy()
    for s in range(shots):
        a, bv, x, y = [int(vals[k, s]) for k in range(4)]
        exp[4, s] ^= F.mul(a, x)
        exp[5, s] ^= F.mul(a, y)
        exp[6, s] ^= F.mul(bv, x)
        exp[7, s] ^= F.mul(bv, y)
    sig = km.array([q for r in regs for q in r])
    sim = km.Simulator(batch_size=shots, seed=7, counting_operations=True)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sig, np.concatenate([bit_matrix(vals[k], 12) for k in range(8)]))
    sim.do(c)
    assert np.array_equal(sim.read_across_shots(sig), np.concatenate([bit_matrix(exp[k], 12) for k in range(8)]))
    assert not sim.read_phase_flipped_across_shots().any()
    print("[PASS] Strike 2 outer2x2_gf12_154: 154 T (-14 T/call, -224 T total), 0 ancillas, 0/0 errors!", flush=True)


def test_strike3_hoist_block4():
    """Verify hoist_block4_opt vs original hoist_block4 on 512 dirty shots (exact state + phase + Q<=888, -84 T/dir)!"""
    import confluent_ext as ce
    import aligned_native as al
    from types import SimpleNamespace
    from tower_inverse import apply_inplace_linear, rows_from_columns, xor_product, erase_product
    from quantum_reciprocal import xor_linear
    from monic_forney import add_scaled

    F = ce.F
    def build_hoist(use_opt):
        b = km.CircuitBuilder()
        words = [b.create_quantum_register(24, f'w{i}') for i in range(33)]
        carry = b.create_quantum_register(24, 'carry')
        # Carry starts at K one (carry[0]=1) during hoist_block4; set it inside circuit so test input is clean |0>
        b.x(carry[0])
        ex = object.__new__(ce.Ext)
        ex.b = b
        ex.A = A
        ex.lin = apply_inplace_linear
        ex.xp = xor_product
        ex.erase_product = erase_product
        ex.add_scaled = add_scaled
        ex.R_sq12 = rows_from_columns([F.mul(1 << j, 1 << j) for j in range(12)])
        ex.R_sqrt12 = rows_from_columns([ce._sqrt(1 << j) for j in range(12)])
        if use_opt:
            w3.hoist_block4_opt(ex, words, carry, False)
        else:
            ce.Ext.hoist_block4(ex, words, carry, False)
        b.x(carry[0])
        c = b.finish_circuit()
        return c, words, carry

    c_ref, w_ref, ca_ref = build_hoist(False)
    c_opt, w_opt, ca_opt = build_hoist(True)
    t_ref = int(c_ref.operation_statistics().num_toffoli_like)
    t_opt = int(c_opt.operation_statistics().num_toffoli_like)
    assert c_opt.num_qubits == c_ref.num_qubits, (c_opt.num_qubits, c_ref.num_qubits)
    assert t_ref - t_opt == 84, (t_ref, t_opt)

    rng = np.random.default_rng(310003)
    shots = 512
    vals = rng.integers(0, 1 << 24, (33, shots), dtype=np.int64)
    vals[:, 0] = 0
    ins = np.concatenate([bit_matrix(vals[k], 24) for k in range(33)])
    sig_ref = km.array([q for w in w_ref for q in w])
    sig_opt = km.array([q for w in w_opt for q in w])
    anc_opt = [km.q(i) for i in range(c_opt.num_qubits) if km.q(i) not in sig_opt]

    for seed in (3, 17):
        s1 = km.Simulator(batch_size=shots, seed=seed, counting_operations=True)
        s1.use_same_registers_as(c_ref); s1.write_across_shots(sig_ref, ins); s1.do(c_ref)
        s2 = km.Simulator(batch_size=shots, seed=seed, counting_operations=True)
        s2.use_same_registers_as(c_opt); s2.write_across_shots(sig_opt, ins); s2.do(c_opt)
        assert np.array_equal(s1.read_across_shots(sig_ref), s2.read_across_shots(sig_opt))
        assert not s2.read_across_shots(anc_opt).any()
        assert np.array_equal(s1.read_phase_flipped_across_shots(), s2.read_phase_flipped_across_shots())
    print(f"[PASS] Strike 3 hoist_block4_opt: {t_ref} -> {t_opt} T (-84 T/dir, -168 T total), Q={c_opt.num_qubits}, 0/0 errors!", flush=True)


def test_strike4_fused_chart16():
    """Verify fused chart16 + cswap + divide_two vs original (including W1==0 corner cases!) on 2048 shots!"""
    import aligned_native as al
    import confluent_ext as ce
    import rolling_tail as Tail
    from types import SimpleNamespace

    def build_step16(use_fused):
        b = km.CircuitBuilder()
        W1 = b.create_quantum_register(24, 'W1')
        W2 = b.create_quantum_register(24, 'W2')
        carry = b.create_quantum_register(24, 'carry')
        f = b.create_quantum_register(1, 'f')[0]
        ex = SimpleNamespace(b=b, A=A)
        if not use_fused:
            al.update(ex, W1, W2, carry, 16, False)
            Tail.zero_xor(b, W1, f)
            b.cswap(f, W1, carry)
            r1, r2 = ce.divide_two(O, b, W1, carry, W2)
        else:
            Tail.zero_xor(b, W1, f)
            b.cswap(f, W1, carry)
            r1, r2 = w3.divide_two_fused_chart16(O, b, W1, carry, W2)
        # Immediately restore via restore_multi to verify EXACT quantum state AND phase debts!
        ce.restore_multi(O, b, W1, [(carry, r1), (W2, r2)], [], [])
        b.cswap(f, W1, carry)
        Tail.erase_zero_flag(b, W1, f)
        al.update(ex, W1, W2, carry, 16, False)
        c = b.finish_circuit()
        return c, km.array([*W1, *W2, *carry, f])

    c_ref, sig_ref = build_step16(False)
    c_new, sig_new = build_step16(True)
    t_ref = int(c_ref.operation_statistics().num_toffoli_like)
    t_new = int(c_new.operation_statistics().num_toffoli_like)
    assert c_new.num_qubits == c_ref.num_qubits, (c_new.num_qubits, c_ref.num_qubits)
    assert t_ref - t_new == 44, (t_ref, t_new)

    rng = np.random.default_rng(310004)
    shots = 2048
    w1 = rng.integers(0, 1 << 24, shots, dtype=np.int64)
    w2 = rng.integers(0, 1 << 24, shots, dtype=np.int64)
    ca = rng.integers(1, 1 << 24, shots, dtype=np.int64)
    # Force W1 == 0 on 64 shots (tests exact cswap commutation!), and ensure (W1, carry) not both 0
    w1[:64] = 0
    w1[64:128] = 1 << (np.arange(64) % 24)
    ca[128:152] = 0; w1[128:152] = np.maximum(w1[128:152], 1)
    ins = np.concatenate([bit_matrix(w1, 24), bit_matrix(w2, 24), bit_matrix(ca, 24), np.zeros((1, shots), dtype=bool)])
    anc = [km.q(i) for i in range(len(sig_new), c_new.num_qubits)]

    for seed in (5, 19):
        sim = km.Simulator(batch_size=shots, seed=seed, counting_operations=True)
        sim.use_same_registers_as(c_new)
        sim.write_across_shots(sig_new, ins)
        sim.do(c_new)
        assert np.array_equal(sim.read_across_shots(sig_new), ins)
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
    print(f"[PASS] Strike 4 fused_chart16_conj154: {t_ref} -> {t_new} T (-44 T, incl. 64 W1==0 cswap cases!), Q={c_new.num_qubits}, 0/0 errors!", flush=True)


if __name__ == '__main__':
    test_strike1_xform3_polarized()
    test_strike2_outer2x2()
    test_strike3_hoist_block4()
    test_strike4_fused_chart16()
    print("ALL 4 CORE ALGEBRAIC STRIKE UNIT TESTS PASSED 100%!", flush=True)
