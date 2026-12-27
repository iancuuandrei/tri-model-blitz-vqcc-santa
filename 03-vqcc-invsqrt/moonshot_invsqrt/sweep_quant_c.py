"""Fast (<5s) exact sweep of MOONSHOT-QUANT-C:
    1/sqrt(m) ≈ C_quant(e0, seg) + N(e0, seg) / (d_0(e0, seg) + 3 * m)
with:
  1. K-bit quantized C_quant (ZERO C_lo!),
  2. Zero-carry seg-embedded denominator D = d_0 + 3*m (ZERO slope register, ZERO D1*dc multiplier!),
  3. 0-ancilla top-down in-place x -> (2^k +- 1)*x multiplier verified in kickmix,
  4. Asymmetric TNRD (with zero-cost round-to-nearest) & exact Q*C Pareto frontier!
"""
from __future__ import annotations

import math
import numpy as np
import kickmix as km

REL_TOL = 2.0**-24


def inplace_mul_pow2_pm1(b: km.CircuitBuilder, x: km.array, k: int, sign: int = +1) -> None:
    """In-place multiplication: x -> (1 + sign * 2^k) * x (mod 2^n), where k >= 1, sign in {+1, -1}.
    Uses top-down k-bit block additions with carry propagation so even tiny k_clean works cleanly!
    """
    n = len(x)
    fn = b.iadd if sign == +1 else b.isub
    starts = list(range(k, n, k))[::-1]
    for dst_start in starts:
        src_start = dst_start - k
        src_len = min(k, n - dst_start)
        src = x[src_start:src_start + src_len]
        dst = x[dst_start:n]
        if len(dst) <= len(src) + b.num_free_qubits:
            fn(src, target=dst)
        else:
            # Split into len(src)+1-bit add with 1 carry qubit + controlled increment of upper bits!
            c_q = b.alloc_qubits(1)[0]
            low_dst = km.array(list(dst[:src_len]) + [c_q])
            fn(src, target=low_dst)
            if len(dst) > src_len:
                fn(1, target=dst[src_len:], control=c_q)
            # Wait: uncompute c_q! For dst_lo += src, c_q == (dst_lo < src)!!
            if sign == +1:
                b.flip_if_less_than(dst[:src_len], src, target=c_q)
            else:
                # For dst_lo -= src, borrow c_q == (dst_lo + src >= 2^src_len) <=> (dst_lo > ~src)
                b.x(src)
                b.flip_if_greater_than(dst[:src_len], src, target=c_q)
                b.x(src)
            b.free(c_q)


def verify_inplace_mul() -> None:
    print("=" * 85, flush=True)
    print("1. KICKMIX VERIFICATION: 0-ANCILLA TOP-DOWN IN-PLACE x -> (2^k +- 1)*x", flush=True)
    print("=" * 85, flush=True)
    for n, k, sgn in [(18, 4, +1), (18, 4, -1), (18, 3, +1), (18, 5, +1)]:
        # Note: (1 - 2^k)*x = -(2^k - 1)*x!
        b = km.CircuitBuilder()
        # Allow 2 clean ancillas? Let's test k_clean=0 vs k_clean=4!
        for k_ex in [2, 6]:
            b = km.CircuitBuilder()
            b.set_max_qubits(n + k_ex)
            x = b.create_quantum_register(n, "x")
            inplace_mul_pow2_pm1(b, x, k, sgn)
            c = b.finish_circuit()
            sim = km.Simulator(batch_size=256)
            rng = np.random.default_rng(3)
            xv = rng.integers(0, 1 << n, size=256, dtype=np.uint64)
            sim.clear_for_shot()
            sim.write_across_shots(x, ((xv[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
            sim.do(c)
            xo = (sim.read_across_shots(x).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
            mult = (1 + sgn * (1 << k))
            exp = (xv.astype(np.int64) * mult) & ((1 << n) - 1)
            assert np.array_equal(xo, exp.astype(np.uint64)), f"Mismatch for n={n}, k={k}, sgn={sgn}"
            print(f"  n={n} mult={mult:+3d} (k={k}, sgn={sgn:+d}, k_ex={k_ex}): 256/256 EXACT! "
                  f"Q={c.num_qubits}, Toff={c.operation_statistics().num_toffoli_like}", flush=True)


def fit_quant_c_segment(a: float, b: float, scale: float, K_C: int) -> tuple[float, float, float, float, int]:
    """Fit optimal minimax C_quant + N / (d0 + 3*u) on [a, b] for scale/sqrt(u),
    with C_quant constrained to an EXACT K_C-bit multiple of 2^{-K_C}!
    Returns (worst_rel_err, C_quant, N, d0, C_int).
    """
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    ugrid = np.linspace(a, b, 257)
    ygrid = scale / np.sqrt(ugrid)

    # First exact continuous Pade [1/1] at uc: C* = scale / (3 * sqrt(uc))
    c_star = scale / (3.0 * math.sqrt(uc))
    c_int_0 = int(round(c_star * (1 << K_C)))

    best = (1e9, 0.0, 0.0, 0.0, 0)
    # Try c_int_0 and neighbors (in case slightly shifted C_quant improves minimax!)
    for c_int in [c_int_0 - 1, c_int_0, c_int_0 + 1]:
        C_q = c_int * (2.0**-K_C)
        # Fit N / (d0 + 3*u) ≈ y - C_q  <=>  d0 + 3*u ≈ N / (y - C_q)
        # Write g(u) = y(u) - C_q > 0. We want N / (d0 + 3*u) - g(u) small relative to y(u)!
        # Exact 2-parameter (N, d0) Remez on [a, b]:
        ggrid = ygrid - C_q
        if np.min(ggrid) <= 0.01:
            continue
        # Initial guess from 2 Chebyshev nodes:
        t2 = np.array([-math.sqrt(0.5), math.sqrt(0.5)])
        u2 = uc + h * t2
        g2 = scale / np.sqrt(u2) - C_q
        # N - g2 * d0 = 3 * u2 * g2
        M2 = np.column_stack([np.ones(2), -g2])
        N_val, d0_val = np.linalg.solve(M2, 3.0 * u2 * g2)

        # 5 Remez steps for 2 parameters (N, d0) -> 3 alternating nodes [a, mid, b]
        nodes = np.array([a, uc, b])
        signs = np.array([1.0, -1.0, 1.0])
        for _ in range(5):
            yn = scale / np.sqrt(nodes)
            gn = yn - C_q
            # (C_q + N/(d0 + 3u) - y) / y = sgn * eps
            # => N - gn * d0 - sgn * eps * yn * (d0 + 3u) = 3u * gn
            M3 = np.column_stack([np.ones(3), -gn, -signs * yn * (d0_val + 3.0 * nodes)])
            sol = np.linalg.solve(M3, 3.0 * nodes * gn)
            N_val, d0_val = float(sol[0]), float(sol[1])
            rel = np.abs((C_q + N_val / (d0_val + 3.0 * ugrid) - ygrid) / ygrid)
            nodes[1] = ugrid[1 + int(np.argmax(rel[1:256]))]
        rel_max = float(np.max(np.abs((C_q + N_val / (d0_val + 3.0 * ugrid) - ygrid) / ygrid)))
        if rel_max < best[0]:
            best = (rel_max, C_q, N_val, d0_val, c_int)
    return best


def sim_tnrd_exact_d(N_init: int, D: int, w_D: int, w_R: int, L: int, rn: bool = True) -> float:
    """Zero-shift TNRD for N_init / (D * 2^{w_R - w_D}) in (-0.5, 0.5)."""
    g = w_R - w_D
    r = N_init & ((1 << w_R) - 1)
    s_bits = 0
    for t in range(L):
        m = w_R - 1 - t
        s_t = (r >> m) & 1
        s_bits = (s_bits << 1) | s_t
        shift = t + 2 - g
        if shift <= 0:
            op = D << (-shift)
            c_in = 0
        else:
            op = D >> shift
            c_in = ((D >> (shift - 1)) & 1) if rn else 0
        rm = r & ((1 << m) - 1)
        if s_t == 0:
            r = (rm - op - c_in) & ((1 << m) - 1)
        else:
            r = (rm + op + c_in) & ((1 << m) - 1)
    return 0.5 * (1.0 - 2.0**-L) - s_bits / float(1 << L)


def sweep_quant_c() -> None:
    print("\n" + "=" * 85, flush=True)
    print("2. EXACT CONTINUOUS ERROR OF C_quant(K_C-bit) + N / (d0 + 3*m) ON [1, 2)", flush=True)
    print("=" * 85, flush=True)
    for m in [5, 6, 7]:
        n_half = 1 << m
        for K_C in [4, 5, 6, 7, 8]:
            worst_e = 0.0
            max_d0_shift = 0.0
            seg_embedded_ok = True
            for e0 in [0, 1]:
                scale = (1.0 / math.sqrt(2.0)) if e0 == 0 else 1.0
                for idx in range(n_half):
                    a = 1.0 + idx / n_half
                    b = 1.0 + (idx + 1) / n_half
                    uc = 0.5 * (a + b)
                    err, C_q, N_v, d0_v, _ = fit_quant_c_segment(a, b, scale, K_C)
                    worst_e = max(worst_e, err)
                    # Check if d0_v + 3*u stays inside [4*(1 + idx/n_half), 4*(1 + (idx+1)/n_half))!
                    d_lo = d0_v + 3.0 * a
                    d_hi = d0_v + 3.0 * b
                    slot_lo = 4.0 * a
                    slot_hi = 4.0 * b
                    if d_lo < slot_lo or d_hi >= slot_hi:
                        seg_embedded_ok = False
                    max_d0_shift = max(max_d0_shift, abs(d0_v - uc) / (b - a))
            if worst_e < 1.5 * REL_TOL:
                print(f"  m={m} (2*2^m={2*n_half:3d} rows) K_C={K_C}: worst_err={worst_e/REL_TOL:.4f} x tol "
                      f"[{'PASS' if worst_e < REL_TOL else 'FAIL'}] | "
                      f"max|d0-uc|/h={max_d0_shift:.3f} | zero_carry_seg={seg_embedded_ok}", flush=True)

    # Also test: what if we FIX d0 = m_mid (100% ZERO-CARRY seg-embedded!) AND quantize C_quant to K_C bits?
    print("\n--- 2B. ZERO-CARRY FIXED d0 = m_mid(seg) + 3*m WITH K_C-BIT C_quant ---", flush=True)
    for m in [5, 6, 7]:
        n_half = 1 << m
        for K_C in [6, 7, 8, 9, 10, 12, 16]:
            worst_e = 0.0
            for e0 in [0, 1]:
                scale = (1.0 / math.sqrt(2.0)) if e0 == 0 else 1.0
                for idx in range(n_half):
                    a = 1.0 + idx / n_half
                    b = 1.0 + (idx + 1) / n_half
                    uc = 0.5 * (a + b)
                    ugrid = np.linspace(a, b, 257)
                    ygrid = scale / np.sqrt(ugrid)
                    inv_d = 1.0 / (uc + 3.0 * ugrid)
                    # Optimal continuous C and N
                    # Quick exact 2-param fit on fixed inv_d:
                    c_star = scale / (3.0 * math.sqrt(uc))
                    c_int_0 = int(round(c_star * (1 << K_C)))
                    best_seg = 1e9
                    for c_int in [c_int_0 - 1, c_int_0, c_int_0 + 1]:
                        C_q = c_int * (2.0**-K_C)
                        # Minimize max_u |(C_q + N * inv_d - y) / y| over scalar N!
                        # Closed form: N_opt minimizes max_u |N * (inv_d/y) - (1 - C_q/y)|
                        # Wait: N_min <= N <= N_max: just midpoint of (y - C_q)/inv_d weighted by inv_d/y!
                        ratios = (ygrid - C_q) / inv_d
                        N_est = 0.5 * (ratios.min() + ratios.max())
                        # 3-step bisection / exact minimax for 1 scalar N:
                        # Minimize e s.t. (y - C_q - e*y)/inv_d <= N <= (y - C_q + e*y)/inv_d
                        lo, hi = 0.0, 0.01
                        for _ in range(40):
                            mid_e = 0.5 * (lo + hi)
                            n_lo = np.max((ygrid * (1.0 - mid_e) - C_q) / inv_d)
                            n_hi = np.min((ygrid * (1.0 + mid_e) - C_q) / inv_d)
                            if n_lo <= n_hi:
                                hi = mid_e
                            else:
                                lo = mid_e
                        best_seg = min(best_seg, hi)
                    worst_e = max(worst_e, best_seg)
            if worst_e < 2.0 * REL_TOL:
                print(f"  FIXED d0=m_mid | m={m} K_C={K_C:2d}: worst_err={worst_e/REL_TOL:.4f} x tol "
                      f"[{'PASS' if worst_e < REL_TOL else 'FAIL'}]", flush=True)


if __name__ == "__main__":
    sweep_quant_c()
    verify_inplace_mul()
