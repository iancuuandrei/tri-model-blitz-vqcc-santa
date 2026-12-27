"""Pure-kickmix (ZERO scipy import!) unit verification of:
  1. 0-Ancilla 2-Toffoli/Bit Exact x -> 3*x Transducer + Inverse
  2. +3-Qubit Factored GF(2) HMR Phase Aligner (3-bit e in 0..7, 0 reverse Toffolis!)
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np
import kickmix as km


def inplace_mul3_exact(b: km.CircuitBuilder, x: km.array, carry2: km.array) -> None:
    n = len(x); cb, ca = carry2[0], carry2[1]
    if n == 0:
        return
    b.cx(x[0], cb)
    if n == 1:
        return
    b.cx(cb, x[1]); b.x(x[1]); b.init_and(x[1], cb, ca); b.x(x[1]); b.cx(x[1], cb); b.cx(ca, cb)
    for i in range(2, n):
        b.cx(cb, x[i]); b.cx(ca, cb); b.cx(x[i], cb)
        b.x(x[i]); b.ccx(x[i], cb, ca); b.ccx(x[i], ca, cb); b.x(x[i])


def uncompute_inplace_mul3_exact(b: km.CircuitBuilder, x: km.array, carry2: km.array) -> None:
    n = len(x); cb, ca = carry2[0], carry2[1]
    if n == 0:
        return
    for i in range(n - 1, 1, -1):
        b.x(x[i]); b.ccx(x[i], ca, cb); b.ccx(x[i], cb, ca); b.x(x[i])
        b.cx(x[i], cb); b.cx(ca, cb); b.cx(cb, x[i])
    if n >= 2:
        b.cx(ca, cb); b.cx(x[1], cb); b.x(x[1]); b.del_and(x[1], cb, ca); b.x(x[1]); b.cx(cb, x[1])
    b.cx(x[0], cb)


def _sym_diff(sets: list[set[int]]) -> list[int]:
    acc: set[int] = set()
    for s in sets:
        acc ^= s
    return sorted(acc)


def _anf4(word: list, idxs: list[int]) -> list[list[int]]:
    ws = [{k} if 0 <= k < len(word) else set() for k in idxs]
    return [
        sorted(ws[0]),
        _sym_diff([ws[0], ws[1]]),
        _sym_diff([ws[0], ws[2]]),
        _sym_diff([ws[0], ws[1], ws[2], ws[3]]),
    ]


def _xor_anf4(b: km.CircuitBuilder, word: list, ctrls: list, terms: list[list[int]], target) -> None:
    for idx in terms[0]:
        b.cx(word[idx], target)
    for c_q, idxs in zip(ctrls, terms[1:]):
        if not idxs:
            continue
        if len(idxs) == 1:
            b.ccx(c_q, word[idxs[0]], target)
        else:
            p = word[idxs[0]]
            for k in idxs[1:]:
                b.cx(word[k], p)
            b.ccx(c_q, p, target)
            for k in idxs[1:]:
                b.cx(word[k], p)


def _cz_anf4(b: km.CircuitBuilder, word: list, ctrls: list, terms: list[list[int]]) -> None:
    for idx in terms[0]:
        b.z(word[idx])
    for c_q, idxs in zip(ctrls, terms[1:]):
        for k in idxs:
            b.cz(c_q, word[k])


def emit_gf2_3q_phase_align(b: km.CircuitBuilder, word: list, e: list, angles_turns: list[Fraction]) -> None:
    """Theorem 7: +3-Qubit Factored GF(2) HMR Phase Aligner for 3-bit e in 0..7!
    Applies phase sum_{i=0}^{L+6} angles_turns[i] * word[i - e] (turns) using ONLY +3 temp qubits
    and ZERO reverse Toffolis!
    """
    assert len(e) == 3 and len(angles_turns) == len(word) + 7
    e0, e1, e2 = e[0], e[1], e[2]
    e01, tmp, out = list(b.alloc_qubits(3))
    m_out, m_tmp = list(b.alloc_bits(2))
    b.init_and(e0, e1, e01)
    ctrls = [e0, e1, e01]

    for i, ang in enumerate(angles_turns):
        if ang % 1 == 0:
            continue
        a = _anf4(word, [i, i - 1, i - 2, i - 3])
        f1 = _anf4(word, [i - 4, i - 5, i - 6, i - 7])
        has_a = any(a); has_f1 = any(f1)
        if not has_a and not has_f1:
            continue
        if not has_f1:
            _xor_anf4(b, word, ctrls, a, tmp)
            b.x(e2); b.init_and(e2, tmp, out); b.x(e2)
            b.z_pow(out, 2 * ang)
            b.x(e2); b.del_and(e2, tmp, out); b.x(e2)
            b.hmr(tmp, m_tmp)
            b.push_condition(m_tmp); _cz_anf4(b, word, ctrls, a); b.pop_condition()
        elif not has_a:
            _xor_anf4(b, word, ctrls, f1, tmp)
            b.init_and(e2, tmp, out)
            b.z_pow(out, 2 * ang)
            b.del_and(e2, tmp, out)
            b.hmr(tmp, m_tmp)
            b.push_condition(m_tmp); _cz_anf4(b, word, ctrls, f1); b.pop_condition()
        else:
            d = [sorted(set(x) ^ set(y)) for x, y in zip(a, f1)]
            _xor_anf4(b, word, ctrls, d, tmp)
            b.init_and(e2, tmp, out)
            _xor_anf4(b, word, ctrls, a, out)
            b.z_pow(out, 2 * ang)
            b.hmr(out, m_out)
            b.push_condition(m_out)
            b.cz(e2, tmp)
            _cz_anf4(b, word, ctrls, a)
            b.pop_condition()
            b.hmr(tmp, m_tmp)
            b.push_condition(m_tmp)
            _cz_anf4(b, word, ctrls, d)
            b.pop_condition()

    b.del_and(e0, e1, e01)
    b.free(km.array([m_out, m_tmp]))
    b.free(km.array([e01, tmp, out]))


def main() -> None:
    print("=== 1. Verify 0-Ancilla 2-Toffoli/Bit x -> 3*x Transducer ===", flush=True)
    for n in [6, 14, 15]:
        b = km.CircuitBuilder()
        b.set_max_qubits(n + 2)
        x = b.create_quantum_register(n, "x")
        c2 = b.create_quantum_register(2, "c2")
        inplace_mul3_exact(b, x, c2)
        c = b.finish_circuit()
        sim = km.Simulator(batch_size=256)
        rng = np.random.default_rng(13)
        xv = rng.integers(0, 1 << n, size=256, dtype=np.uint64)
        sim.clear_for_shot()
        sim.write_across_shots(x, ((xv[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        bits = np.vstack([sim.read_across_shots(x), sim.read_across_shots(c2)])
        xo = (bits.astype(np.uint64) << np.arange(n + 2, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(xo, 3 * xv)

        b2 = km.CircuitBuilder()
        b2.set_max_qubits(n + 2)
        x2 = b2.create_quantum_register(n, "x")
        c2b = b2.alloc_qubits(2)
        inplace_mul3_exact(b2, x2, c2b)
        uncompute_inplace_mul3_exact(b2, x2, c2b)
        b2.free(c2b)
        c_rt = b2.finish_circuit()
        sim.clear_for_shot()
        sim.write_across_shots(x2, ((xv[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c_rt)
        x2o = (sim.read_across_shots(x2).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(x2o, xv)
        print(f"  PASS 3*x n={n:2d}: Q={c.num_qubits} (extra=0!), fwd_Tof={c.operation_statistics().num_toffoli_like}, "
              f"rt_Tof={c_rt.operation_statistics().num_toffoli_like}", flush=True)

    print("\n=== 2. Verify Theorem 7: +3-Qubit Factored GF(2) HMR Phase Aligner ===", flush=True)
    for L in [10, 17]:
        b = km.CircuitBuilder()
        b.set_max_qubits(L + 3 + 3)
        w = list(b.create_quantum_register(L, "w"))
        e = list(b.create_quantum_register(3, "e"))
        angles = [Fraction(1, 1 << (L + 10 - i)) for i in range(L + 7)]
        emit_gf2_3q_phase_align(b, w, e, angles)
        c = b.finish_circuit()
        sim = km.Simulator(batch_size=512, counting_operations=True, seed=77)
        rng = np.random.default_rng(42)
        wv = rng.integers(0, 1 << L, size=512, dtype=np.uint64)
        ev = rng.integers(0, 8, size=512, dtype=np.uint64)
        sim.clear_for_shot()
        sim.write_across_shots(km.array(w), ((wv[None, :] >> np.arange(L, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(km.array(e), ((ev[None, :] >> np.arange(3, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        wo = (sim.read_across_shots(km.array(w)).astype(np.uint64) << np.arange(L, dtype=np.uint64)[:, None]).sum(axis=0)
        eo = (sim.read_across_shots(km.array(e)).astype(np.uint64) << np.arange(3, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(wo, wv), "w corrupted!"
        assert np.array_equal(eo, ev), "e corrupted!"
        io = set(w + e)
        anc = [km.q(i) for i in range(c.num_qubits) if km.q(i) not in io]
        assert not sim.read_across_shots(km.array(anc)).any(), "dirty ancilla!"
        for i in range(512):
            got = float((sim.read_shot_phase(i) / 2) % 1)
            exp = float(int(wv[i]) << int(ev[i])) / float(1 << (L + 10)) % 1.0
            diff = abs(((got - exp + 0.5) % 1.0) - 0.5)
            assert diff < 1e-13, f"Phase mismatch at {i}: got={got}, exp={exp}"
        mean_tof = sim.operation_statistics().num_toffoli_like / 512.0
        n_rot = sim.operation_statistics().num_z_pow(min_clifford_hierarchy_level=4) / 512.0
        print(f"  PASS +3q GF(2) Aligner L={L:2d}: 512/512 EXACT! Q={c.num_qubits} (extra={c.num_qubits-L-3}!), "
              f"mean_Tof={mean_tof:.1f}, n_rot={n_rot:.1f}", flush=True)


if __name__ == "__main__":
    main()
