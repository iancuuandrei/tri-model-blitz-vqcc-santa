"""Fast (<5s) diagnostic & Pareto probe for Moonshot-Quant-C, 3x transducer, and Moonshot-Omega."""
from __future__ import annotations

import math
import sys
from fractions import Fraction
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/moonshot_invsqrt")
import sweep_quant_c as sqc

REL_TOL = 2.0**-24


def inplace_mul3_exact(b: km.CircuitBuilder, x: km.array, carry2: km.array) -> None:
    """EXACT 0-ancilla in-place transducer: (x[0..n-1], carry2=0) -> (3*x)[0..n+1]!
    Uses ONLY 2*n - 3 Toffolis total for n>=2, ZERO extra ancillas!
    carry2 = [cb, ca] encodes carry s = 2*ca + cb in {0, 1, 2}.
    """
    n = len(x)
    assert len(carry2) == 2
    cb, ca = carry2[0], carry2[1]
    if n == 0:
        return
    b.cx(x[0], cb)
    if n == 1:
        return
    b.cx(cb, x[1])
    b.x(x[1])
    b.init_and(x[1], cb, ca)
    b.x(x[1])
    b.cx(x[1], cb)
    b.cx(ca, cb)
    for i in range(2, n):
        b.cx(cb, x[i])
        b.cx(ca, cb)
        b.cx(x[i], cb)
        b.x(x[i])
        b.ccx(x[i], cb, ca)
        b.ccx(x[i], ca, cb)
        b.x(x[i])


def uncompute_inplace_mul3_exact(b: km.CircuitBuilder, x: km.array, carry2: km.array) -> None:
    n = len(x)
    assert len(carry2) == 2
    cb, ca = carry2[0], carry2[1]
    if n == 0:
        return
    for i in range(n - 1, 1, -1):
        b.x(x[i])
        b.ccx(x[i], ca, cb)
        b.ccx(x[i], cb, ca)
        b.x(x[i])
        b.cx(x[i], cb)
        b.cx(ca, cb)
        b.cx(cb, x[i])
    if n >= 2:
        b.cx(ca, cb)
        b.cx(x[1], cb)
        b.x(x[1])
        b.del_and(x[1], cb, ca)
        b.x(x[1])
        b.cx(cb, x[1])
    b.cx(x[0], cb)


def verify_mul3() -> None:
    print("=" * 85, flush=True)
    print("1. VERIFY 0-ANCILLA 2-TOFFOLI/BIT EXACT x -> 3*x TRANSDUCER (+ UNCOMPUTE)", flush=True)
    print("=" * 85, flush=True)
    for n in [6, 14, 15, 16]:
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
        out_bits = np.vstack([sim.read_across_shots(x), sim.read_across_shots(c2)])
        xo = (out_bits.astype(np.uint64) << np.arange(n + 2, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(xo, 3 * xv), f"mul3 mismatch for n={n}"
        tof_fwd = c.operation_statistics().num_toffoli_like

        # Also test forward + inverse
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
        x2_out = (sim.read_across_shots(x2).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(x2_out, xv)
        print(f"  n={n:2d}: 256/256 EXACT! Q={c.num_qubits} (extra=0!), "
              f"Toff_fwd={tof_fwd} ({tof_fwd/n:.2f}/bit), Toff_roundtrip={c_rt.operation_statistics().num_toffoli_like}",
              flush=True)


def diagnose_omega() -> None:
    print("\n" + "=" * 85, flush=True)
    print("3. DIAGNOSE MOONSHOT-OMEGA (WHY 0 PASSING IN sweep_omega_pareto.py?)", flush=True)
    print("=" * 85, flush=True)
    import sweep_omega_pareto as sop
    for m in [5, 6, 7]:
        n_half = 1 << m
        delta_bits = 21 - m
        delta_half = 1 << (delta_bits - 1)
        du = 2.0**-21
        # Check segment (e0=1, idx=0) -> hardest segment [1, 1+2^-m]!
        a, b = 1.0, 1.0 + 1.0 / n_half
        p0, p1, q1 = sop.fit_minimax_11(a, b)
        y_lo = (p0 + p1 * (delta_half * du)) / (1.0 + q1 * (delta_half * du))
        y_hi = (p0 - p1 * (delta_half * du)) / (1.0 - q1 * (delta_half * du))
        dy = y_hi - y_lo
        Ks = int(math.floor(-math.log2(dy / 0.47)))
        K_phi = Ks + 1
        P_int = int(round(0.5 * (y_lo + y_hi) * (1 << K_phi)))
        P_hi = P_int * (2.0**-K_phi)
        alpha = p0 - P_hi
        beta = -(p1 - P_hi * q1)
        A_u = alpha / (beta * du)
        D0_u = (2.0**-Ks) / (beta * du)
        D1_u = q1 * du * D0_u
        print(f"  m={m}: dy={dy:.4e}, Ks={Ks}, K_phi={K_phi}, D0_u={D0_u:.1f} (2^{math.log2(D0_u):.2f}), "
              f"D1_u*dh={D1_u*delta_half:.1f}, A_u={A_u:.1f}", flush=True)
        for w_D in [16, 17, 18, 19, 20]:
            for g in [0, 1, 2, 3]:
                w_R = w_D + g
                if (D0_u + D1_u * delta_half) >= (1 << w_D) - 4:
                    continue
                sh = 0
                while (D0_u + D1_u * delta_half) * (1 << (sh + 1)) < (1 << w_D) - 8:
                    sh += 1
                D0 = D0_u * (1 << sh)
                D1 = D1_u * (1 << sh)
                if D0 - D1 * delta_half < (1 << (w_D - 1)):
                    continue
                L = w_R - 1
                A_g = int(round(A_u * (1 << (sh + g))))
                worst = 0.0
                for k in range(33):
                    delta = min((1 << delta_bits) - 1, (k * (1 << delta_bits)) // 32)
                    dc = delta - delta_half
                    N_g = A_g - (dc << (sh + g))
                    D_int = int(round(D0 + D1 * dc))
                    q_hat = sop.sim_tnrd_asym(N_g, D_int, w_D, w_R, L, rn=True)
                    u_val = a + delta * du
                    fu = 1.0 / math.sqrt(u_val)
                    y_hat = P_hi + q_hat * (2.0**-Ks)
                    worst = max(worst, abs(y_hat - fu) / fu)
                if worst < 2.0 * REL_TOL:
                    print(f"    wD={w_D} g={g} wR={w_R} L={L} sh={sh}: worst={worst/REL_TOL:.4f}x tol "
                          f"[{'PASS' if worst < REL_TOL else 'FAIL'}]", flush=True)


if __name__ == "__main__":
    verify_mul3()
    sqc.sweep_quant_c()
    diagnose_omega()
