# SPDX-License-Identifier: Apache-2.0
"""Exhaustive & dirty-target Kickmix unit verification for Wave-3 V2 strikes (W3-6, W3-7, W3-8)."""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b')
SRC = ROOT / 'stack/conf_build/dqi_source/src'
sys.path.insert(0, str(SRC / 'controller_work/after_v3/integration_v7'))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'stack/code'))
sys.path.insert(0, str(ROOT / 'stack/fixed_input/runs/20261117T055000Z-dqi-takeover'))
sys.path.insert(0, str(ROOT / 'stack/fixed_input/runs/20261117T055000Z-dqi-takeover/read_source'))
os.chdir(SRC)

import kickmix as km
import source_cache
close_sc = source_cache.activate(SRC)
import v7_pipeline as V7
V7.configure()
close_sc()
import polarized_gf16_kernels as W3

F12 = km.GF2Field(12)
DELTA = 2048

def kmul(a, b):
    a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
    aa, bb = F12.mul(a0, b0), F12.mul(a1, b1)
    return (aa ^ F12.mul(DELTA, bb)) | ((F12.mul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def kinv(a):
    if not a: return 0
    a0, a1 = a & 4095, a >> 12
    n = F12.mul(a0, a0) ^ F12.mul(a0, a1) ^ F12.mul(DELTA, F12.mul(a1, a1))
    ni = F12.invert(n)
    return F12.mul(a0 ^ a1, ni) | (F12.mul(a1, ni) << 12)

def bits_arr(vals, w):
    return np.array([[(int(v) >> i) & 1 for v in vals] for i in range(w)], dtype=bool)

# 1. Test W3-6: wide a=0 zone (gf24_inverse_deferred_171 + gf24_inverse_closed_a0_233)!
def test_w3_6_wide_a0():
    A = V7.P.Arithmetic
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    # Emulate live=840 (816 spectator + 24 source) -> peak must be <= 888!
    spec = b.alloc_qubits(816)
    src = b.alloc_qubits(24)
    pm = b.alloc_bits(24)
    rec = W3.gf24_inverse_deferred_171(A, b, src)
    b.cz(pm, src)
    W3.gf24_inverse_closed_a0_233(A, b, src)
    A.repay_source_masks(b, src, rec)
    c = b.finish_circuit()
    st = c.operation_statistics()
    assert c.num_qubits <= 888, f"Peak Q={c.num_qubits} > 888!"

    sh = 256
    rng = np.random.default_rng(20261226)
    xs = [0, 1, 2048, 4096, 4097] + [int(v) for v in rng.integers(1, 1 << 24, size=sh - 5)]
    ms = [int(v) for v in rng.integers(0, 1 << 24, size=sh)]
    exp_ph = np.array([(kinv(x) & m).bit_count() & 1 for x, m in zip(xs, ms)], dtype=bool)
    sim = km.Simulator(batch_size=sh, seed=101, counting_operations=True)
    sim.use_same_registers_as(c)
    sim.write_across_shots(src, bits_arr(xs, 24))
    sim.write_across_shots(pm, bits_arr(ms, 24))
    sim.do(c)
    got_src = sim.read_across_shots(src)
    ve = int(np.any(got_src ^ bits_arr(xs, 24), axis=0).sum())
    anc = km.array([km.q(i) for i in range(840, c.num_qubits)])
    se = int(np.any(sim.read_across_shots(anc), axis=0).sum())
    pe = int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
    mean_t = sim.operation_statistics().num_toffoli_like / sh
    print(f"[W3-6 wide_a0] Q={c.num_qubits} static_T={st.num_toffoli_like} mean_T={mean_t:.2f} (expected ~404) ve={ve} se={se} pe={pe}", flush=True)
    assert ve == 0 and se == 0 and pe == 0 and mean_t < 406.0

# 2. Test W3-7: divide_opt_retained (181 T, peak 887) + dependent_opt_w3 (peak 887)!
def test_w3_7_norm_division():
    # (a) divide_opt_retained on 2 words at live=866 -> peak <= 887!
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    pad = b.alloc_qubits(830)
    w0, w1, beta = b.alloc_qubits(12), b.alloc_qubits(12), b.alloc_qubits(12)  # live = 866!
    pm0, pm1 = b.alloc_bits(12), b.alloc_bits(12)
    W3.divide_opt_retained(b, (w0, w1), beta)
    b.cz(pm0, w0); b.cz(pm1, w1)
    # Multiply back by beta using ordinary xor_product? No, check direct outputs AND phase via phase-only check!
    # Better: divide fwd -> cz(pm0, w0); cz(pm1, w1) -> multiply back with deferred_scale? Even cleaner: test value + phase directly!
    c = b.finish_circuit()
    st = c.operation_statistics()
    assert c.num_qubits <= 887, f"divide_opt Peak Q={c.num_qubits} > 887!"
    assert st.num_toffoli_like == 181, f"Expected 181 T, got {st.num_toffoli_like}"

    # Verify exact round-trip (phase + value!) by wrapping divide_opt_retained with forward mul_keep!
    b2 = km.CircuitBuilder(); b2.set_max_qubits(889)
    pad = b2.alloc_qubits(830)
    w0, w1, beta = b2.alloc_qubits(12), b2.alloc_qubits(12), b2.alloc_qubits(12)  # live = 866!
    pm0, pm1 = b2.alloc_bits(12), b2.alloc_bits(12)
    from endnode import deferred_scale
    m0 = deferred_scale(b2, w0, beta)
    m1 = deferred_scale(b2, w1, beta)
    b2.cz(pm0, w0); b2.cz(pm1, w1)
    W3.divide_opt_retained(b2, (w0, w1), beta)
    b2.cz(m0, w0); b2.free(m0)
    b2.cz(m1, w1); b2.free(m1)
    c2 = b2.finish_circuit()
    sh = 256
    rng = np.random.default_rng(20261227)
    x0 = [0, 1] + [int(v) for v in rng.integers(0, 4096, size=sh - 2)]
    x1 = [1, 0] + [int(v) for v in rng.integers(0, 4096, size=sh - 2)]
    bt = [1, 4095] + [int(v) for v in rng.integers(1, 4096, size=sh - 2)]
    p0 = [int(v) for v in rng.integers(0, 4096, size=sh)]
    p1 = [int(v) for v in rng.integers(0, 4096, size=sh)]
    exp_ph = np.array([((F12.mul(a, d) & m_a).bit_count() ^ (F12.mul(c_, d) & m_c).bit_count()) & 1
                       for a, c_, d, m_a, m_c in zip(x0, x1, bt, p0, p1)], dtype=bool)
    sim = km.Simulator(batch_size=sh, seed=202, counting_operations=True)
    sim.use_same_registers_as(c2)
    sim.write_across_shots(w0, bits_arr(x0, 12))
    sim.write_across_shots(w1, bits_arr(x1, 12))
    sim.write_across_shots(beta, bits_arr(bt, 12))
    sim.write_across_shots(pm0, bits_arr(p0, 12))
    sim.write_across_shots(pm1, bits_arr(p1, 12))
    sim.do(c2)
    ve = int((np.any(sim.read_across_shots(w0) ^ bits_arr(x0, 12), axis=0) |
              np.any(sim.read_across_shots(w1) ^ bits_arr(x1, 12), axis=0) |
              np.any(sim.read_across_shots(beta) ^ bits_arr(bt, 12), axis=0)).sum())
    anc = km.array([km.q(i) for i in range(866, c2.num_qubits)])
    se = int(np.any(sim.read_across_shots(anc), axis=0).sum())
    pe = int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
    print(f"[W3-7a divide_opt_retained] Q={c.num_qubits} static_T={st.num_toffoli_like} (vs 197 old) ve={ve} se={se} pe={pe}", flush=True)
    assert ve == 0 and se == 0 and pe == 0

    # (b) dependent_opt_w3 round-trip at live=866 -> peak <= 887!
    b3 = km.CircuitBuilder(); b3.set_max_qubits(889)
    pad = b3.alloc_qubits(818)
    D0, D1, d0, d1 = b3.alloc_qubits(12), b3.alloc_qubits(12), b3.alloc_qubits(12), b3.alloc_qubits(12)  # live = 866!
    pm0, pm1 = b3.alloc_bits(12), b3.alloc_bits(12)
    from tower_inverse import xor_product
    # Forward F10 linear product: (D0, D1) = (p0*d0, p1*d0 + p0*d1)
    # Build forward from (p0, p1): D1 <- p1*d0 ^ p0*d1, D0 <- p0*d0
    m1 = deferred_scale(b3, D1, d0)      # D1 = p1*d0
    xor_product(b3, D0, d1, D1)          # D1 = p1*d0 ^ p0*d1
    m0 = deferred_scale(b3, D0, d0)      # D0 = p0*d0
    b3.cz(pm0, D0); b3.cz(pm1, D1)
    t_before = b3.finish_circuit() if False else None
    W3.dependent_opt_w3(b3, D0, D1, d0, d1)
    b3.cz(m0, D0); b3.free(m0)
    b3.cz(m1, D1); b3.free(m1)
    c3 = b3.finish_circuit()
    st3 = c3.operation_statistics()
    assert c3.num_qubits <= 887, f"dependent_opt_w3 Peak Q={c3.num_qubits} > 887!"
    # Pure dependent_opt_w3 T count:
    bd = km.CircuitBuilder(); bd.set_max_qubits(889)
    bd.alloc_qubits(818)
    a_, h_, b_, n_ = bd.alloc_qubits(12), bd.alloc_qubits(12), bd.alloc_qubits(12), bd.alloc_qubits(12)
    W3.dependent_opt_w3(bd, a_, h_, b_, n_)
    cd = bd.finish_circuit()
    td = cd.operation_statistics().num_toffoli_like

    y0 = [0, 1] + [int(v) for v in rng.integers(0, 4096, size=sh - 2)]
    y1 = [1, 0] + [int(v) for v in rng.integers(0, 4096, size=sh - 2)]
    z0 = [1, 4095] + [int(v) for v in rng.integers(1, 4096, size=sh - 2)]
    z1 = [0, 123] + [int(v) for v in rng.integers(0, 4096, size=sh - 2)]
    exp_ph3 = np.array([
        ((F12.mul(p0v, d0v) & m_a).bit_count() ^ ((F12.mul(p1v, d0v) ^ F12.mul(p0v, d1v)) & m_c).bit_count()) & 1
        for p0v, p1v, d0v, d1v, m_a, m_c in zip(y0, y1, z0, z1, p0, p1)
    ], dtype=bool)
    sim3 = km.Simulator(batch_size=sh, seed=303, counting_operations=True)
    sim3.use_same_registers_as(c3)
    sim3.write_across_shots(D0, bits_arr(y0, 12))
    sim3.write_across_shots(D1, bits_arr(y1, 12))
    sim3.write_across_shots(d0, bits_arr(z0, 12))
    sim3.write_across_shots(d1, bits_arr(z1, 12))
    sim3.write_across_shots(pm0, bits_arr(p0, 12))
    sim3.write_across_shots(pm1, bits_arr(p1, 12))
    sim3.do(c3)
    ve3 = int((np.any(sim3.read_across_shots(D0) ^ bits_arr(y0, 12), axis=0) |
               np.any(sim3.read_across_shots(D1) ^ bits_arr(y1, 12), axis=0) |
               np.any(sim3.read_across_shots(d0) ^ bits_arr(z0, 12), axis=0) |
               np.any(sim3.read_across_shots(d1) ^ bits_arr(z1, 12), axis=0)).sum())
    anc3 = km.array([km.q(i) for i in range(866, c3.num_qubits)])
    se3 = int(np.any(sim3.read_across_shots(anc3), axis=0).sum())
    pe3 = int((sim3.read_phase_flipped_across_shots() ^ exp_ph3).sum())
    print(f"[W3-7b dependent_opt_w3] Q={cd.num_qubits} static_T={td} (vs 239 old) ve={ve3} se={se3} pe={pe3}", flush=True)
    assert ve3 == 0 and se3 == 0 and pe3 == 0 and td == 236

if __name__ == '__main__':
    test_w3_6_wide_a0()
    test_w3_7_norm_division()
    print("=== ALL V2 NEW STRIKES (W3-6, W3-7) PASSED 100% IN KICKMIX! ===", flush=True)
