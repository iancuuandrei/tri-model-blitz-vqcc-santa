"""Fast (<5s) comprehensive mathematical & kickmix-primitive exploration for VQCC Benchmark I (invsqrt)."""
from __future__ import annotations

import math
import numpy as np
import kickmix as km


def takahashi_iadd(b: km.CircuitBuilder, a: km.array, target: km.array) -> None:
    """Takahashi (arXiv:0910.2530) 0-ancilla in-place ripple-carry adder: target += a (mod 2^n)."""
    n = len(a)
    assert len(target) == n
    if n == 1:
        b.cx(a[0], target[0])
        return
    for i in range(1, n):
        b.cx(a[i], target[i])
    for i in range(n - 2, 0, -1):
        b.cx(a[i], a[i + 1])
    for i in range(0, n - 1):
        b.ccx(target[i], a[i], a[i + 1])
    for i in range(n - 1, 0, -1):
        b.cx(a[i], target[i])
        b.ccx(target[i - 1], a[i - 1], a[i])
    for i in range(1, n - 1):
        b.cx(a[i], a[i + 1])
    for i in range(0, n):
        b.cx(a[i], target[i])


def verify_takahashi(n: int = 6) -> None:
    b = km.CircuitBuilder()
    a = b.create_quantum_register(n, "a")
    t = b.create_quantum_register(n, "t")
    takahashi_iadd(b, a, t)
    c = b.finish_circuit()
    st = c.operation_statistics()
    # Exhaustive check for n=6 (4096 pairs)
    sim = km.Simulator(batch_size=256)
    xs = np.arange(1 << n, dtype=np.uint64)
    A = np.repeat(xs, 1 << n)
    T = np.tile(xs, 1 << n)
    for start in range(0, len(A), 256):
        aa = A[start:start + 256]
        tt = T[start:start + 256]
        sim.clear_for_shot()
        sim.write_across_shots(a, ((aa[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(t, ((tt[None, :] >> np.arange(n, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        a_out = (sim.read_across_shots(a).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        t_out = (sim.read_across_shots(t).astype(np.uint64) << np.arange(n, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(a_out, aa)
        assert np.array_equal(t_out, (aa + tt) & ((1 << n) - 1))
    print(f"Takahashi 0-ancilla adder verified (n={n}): Q={c.num_qubits} (extra={c.num_qubits-2*n}), "
          f"Toff={st.num_toffoli_like} (expected {2*n-2})", flush=True)


def inspect_kickmix_primitives() -> None:
    print("=" * 80, flush=True)
    print("1. KICKMIX API & PRIMITIVE COSTS", flush=True)
    print("=" * 80, flush=True)
    methods = [m for m in dir(km.CircuitBuilder) if not m.startswith("_")]
    print("CircuitBuilder methods:", methods, flush=True)

    verify_takahashi(6)
    for w in [8, 14, 16, 18, 20]:
        b = km.CircuitBuilder()
        x = b.create_quantum_register(w, "x")
        y = b.alloc_qubits(w)
        b.iadd(x, target=y)
        b.free(y)
        c = b.finish_circuit()
        st = c.operation_statistics()

        b2 = km.CircuitBuilder()
        x2 = b2.create_quantum_register(w, "x")
        b2.iadd((1 << w) // 3, target=x2)
        c2 = b2.finish_circuit()
        st2 = c2.operation_statistics()

        b3 = km.CircuitBuilder()
        x3 = b3.create_quantum_register(w, "x")
        y3 = b3.alloc_qubits(w)
        takahashi_iadd(b3, x3, y3)
        b3.free(y3)
        c3 = b3.finish_circuit()
        st3 = c3.operation_statistics()

        b4 = km.CircuitBuilder()
        x4 = b4.create_quantum_register(w, "x")
        y4 = b4.alloc_qubits(w)
        ctrl = b4.alloc_qubits(1)[0]
        b4.iadd(x4, target=y4, control=ctrl)
        b4.free(ctrl)
        b4.free(y4)
        c4 = b4.finish_circuit()
        st4 = c4.operation_statistics()

        print(f"w={w:2d} | km.iadd(Q,Q): extra_q={c.num_qubits-2*w:2d} tof={st.num_toffoli_like:2d} | "
              f"km.iadd(C,Q): extra_q={c2.num_qubits-w:2d} tof={st2.num_toffoli_like:2d} | "
              f"Takahashi(Q,Q): extra_q={c3.num_qubits-2*w:2d} tof={st3.num_toffoli_like:2d} | "
              f"km.iadd(Q,Q,ctrl): extra_q={c4.num_qubits-2*w-1:2d} tof={st4.num_toffoli_like:2d}", flush=True)

    # Check km.iadd(Q, Q) when extra clean ancillas are NOT unlimited (does km.CircuitBuilder have qubit cap?)
    b_sig = [m for m in dir(km.CircuitBuilder) if "lookup" in m or "cond" in m or "and" in m or "add" in m or "rot" in m or "hmr" in m]
    print("Key builder methods:", b_sig, flush=True)

    # Test HMR + push_condition(m) mean Toffoli skipping
    b = km.CircuitBuilder()
    q = b.create_quantum_register(4, "q")
    m = b.alloc_bits(1)[0]
    b.init_and(q[0], q[1], q[2])
    b.hmr(q[2], m)
    b.push_condition(m)
    b.ccz(q[0], q[1], q[3])
    b.pop_condition()
    b.free(m)
    c = b.finish_circuit()
    sim = km.Simulator(batch_size=1024, counting_operations=True, seed=42)
    sim.do(c)
    sst = sim.operation_statistics()
    print(f"HMR + push_condition(m) CCZ: static_tof={c.operation_statistics().num_toffoli_like}, "
          f"mean_tof={sst.num_toffoli_like/1024:.4f} (expected ~1.500)", flush=True)


def cheb_poly_rel_err_fast(a: float, b: float, deg: int) -> float:
    """Fast Chebyshev-node polynomial fit relative error (within ~1.1x of Remez minimax)."""
    n_nodes = deg + 1
    k = np.arange(n_nodes)
    t = np.cos((2 * k + 1) * np.pi / (2 * n_nodes))
    x = 0.5 * (a + b) + 0.5 * (b - a) * t
    y = 1.0 / np.sqrt(x)
    # Chebyshev interpolation on t in [-1, 1]
    coeffs = np.polynomial.chebyshev.chebfit(t, y, deg)
    td = np.linspace(-1.0, 1.0, 400)
    xd = 0.5 * (a + b) + 0.5 * (b - a) * td
    yd = 1.0 / np.sqrt(xd)
    pred = np.polynomial.chebyshev.chebval(td, coeffs)
    return float(np.max(np.abs(pred - yd) / yd))


def fit_minimax_11_fast(a: float, b: float) -> tuple[float, float, float, float]:
    """Fast 5-step Remez minimax [1/1] rational fit on [a, b]."""
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r])
    d = z - uc
    f = 1.0 / np.sqrt(z)
    M = np.column_stack([np.ones(3), d, -f * d])
    p0, p1, q1 = np.linalg.solve(M, f)
    nodes = np.array([a, uc - 0.5 * h, uc + 0.5 * h, b])
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    ugrid = np.linspace(a, b, 257)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(5):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:128]))]
        nodes[2] = ugrid[128 + int(np.argmax(rel[128:256]))]
    rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
    return float(np.max(rel)), float(p0), float(p1), float(q1)


def fit_minimax_21_fast(a: float, b: float) -> float:
    """Fast 5-step Remez minimax [2/1] rational fit on [a, b]."""
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    t4 = np.cos((2 * np.arange(4) + 1) * np.pi / 8)
    z = uc + h * t4
    d = z - uc
    f = 1.0 / np.sqrt(z)
    M = np.column_stack([np.ones(4), d, d**2, -f * d])
    p0, p1, p2, q1 = np.linalg.solve(M, f)
    nodes = uc + h * np.cos(np.arange(5) * np.pi / 4)[::-1]
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    ugrid = np.linspace(a, b, 257)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(6):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M5 = np.column_stack([np.ones(5), dn, dn**2, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, p2, q1, _ = np.linalg.solve(M5, fn)
        rel = np.abs(((p0 + p1 * dugrid + p2 * dugrid**2) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        # Find 3 interior peaks
        pts = [0, 64, 128, 192, 256]
        for idx in range(1, 4):
            lo = max(1, pts[idx] - 50)
            hi = min(255, pts[idx] + 50)
            nodes[idx] = ugrid[lo + int(np.argmax(rel[lo:hi]))]
    rel = np.abs(((p0 + p1 * dugrid + p2 * dugrid**2) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
    return float(np.max(rel))


def optimal_dyadic(a: float, b: float, target: float, fn) -> list[tuple[float, float, float]]:
    e = fn(a, b)
    if e <= target or (b - a) <= 2**-11:
        return [(a, b, e)]
    mid = 0.5 * (a + b)
    return optimal_dyadic(a, mid, target, fn) + optimal_dyadic(mid, b, target, fn)


def analyze_approximations() -> None:
    print("\n" + "=" * 80, flush=True)
    print("2. EXACT MINIMAX APPROXIMATION ANALYSIS ON [1, 2) AND [1, 4)", flush=True)
    print("=" * 80, flush=True)
    target = 2**-25.2

    print("\n--- Uniform Piecewise Polynomials on [1, 2) ---", flush=True)
    for deg in [1, 2, 3, 4]:
        for m in range(0, 12):
            h = 2**-m
            err = cheb_poly_rel_err_fast(1.0, 1.0 + h, deg)
            if err < 2**-21:
                print(f"  Poly deg={deg}, m={m:2d} (N={1<<m:4d}): worst_err = 2^{math.log2(err):.2f}", flush=True)
            if err < 2**-27:
                break

    print(f"\n--- Optimal Dyadic Piecewise Polynomials on [1, 2) (target 2^{math.log2(target):.1f}) ---", flush=True)
    for deg in [2, 3, 4]:
        parts = optimal_dyadic(1.0, 2.0, target, lambda a, b: cheb_poly_rel_err_fast(a, b, deg))
        max_e = max(p[2] for p in parts)
        widths = sorted(set(round(-math.log2(p[1] - p[0])) for p in parts))
        print(f"  Poly deg={deg}: {len(parts):3d} dyadic intervals on [1,2) (widths 2^-{widths}), max_err = 2^{math.log2(max_e):.2f}", flush=True)

    print("\n--- Uniform Piecewise Rational R[1/1] and R[2/1] on [1, 2) ---", flush=True)
    for m in range(0, 8):
        h = 2**-m
        e11 = fit_minimax_11_fast(1.0, 1.0 + h)[0]
        e21 = fit_minimax_21_fast(1.0, 1.0 + h)
        print(f"  m={m} (N={1<<m:3d}): R[1/1] err=2^{math.log2(e11):6.2f} | R[2/1] err=2^{math.log2(e21):6.2f}", flush=True)

    print(f"\n--- Optimal Dyadic R[1/1] on [1, 2) and [1, 4) (target 2^{math.log2(target):.1f}) ---", flush=True)
    for dom_hi in [2.0, 4.0]:
        parts = optimal_dyadic(1.0, dom_hi, target, lambda a, b: fit_minimax_11_fast(a, b)[0])
        max_e = max(p[2] for p in parts)
        widths = sorted(set(round(-math.log2(p[1] - p[0])) for p in parts))
        print(f"  R[1/1] on [1, {dom_hi:.0f}): {len(parts):3d} dyadic intervals (widths 2^-{widths}), max_err = 2^{math.log2(max_e):.2f}", flush=True)

    # Also test FIXED-DENOMINATOR partial fraction C(s) + N(s) / (m_mid(s) + 3*m) (exact Pade [1/1]!)
    print("\n--- Fixed-Denominator Partial Fraction C(s) + N(s) / (m_mid(s) + 3*m) on [1, 2) ---", flush=True)
    for m in [4, 5, 6, 7]:
        n_seg = 1 << m
        worst = 0.0
        for s in range(n_seg):
            a = 1.0 + s / n_seg
            b = 1.0 + (s + 1) / n_seg
            mid = 0.5 * (a + b)
            u = np.linspace(a, b, 257)
            y = 1.0 / np.sqrt(u)
            inv_d = 1.0 / (mid + 3.0 * u)
            # Fit optimal minimax (C, N) for y ~ C + N * inv_d on [a, b]!
            # Since inv_d is monotonic, minimax linear fit in z = inv_d is trivial via 3-point alternation!
            z = inv_d
            # Exact endpoints + midpoint estimate then 3-step Remez
            c_slope = (y[-1] - y[0]) / (z[-1] - z[0])
            # Better: quick weighted minimax on (1, z)
            # Peak of error for convex function y(z) is at endpoints and one interior point!
            res_line = y - c_slope * z
            c0 = 0.5 * (res_line.min() + res_line.max())
            pred = c0 + c_slope * z
            rel = np.max(np.abs(pred - y) / y)
            # Refine for relative error
            for _ in range(3):
                # Minimize max |(c0 + c1 z - y)/y|
                err_vec = (c0 + c_slope * z - y) / y
                # endpoints are equal when (c0 + c1 z0)/y0 = (c0 + c1 z1)/y1
                # Solve at 3 points: 0, peak, -1
                pk = 1 + int(np.argmin(err_vec[1:-1]))
                pts = [0, pk, len(z) - 1]
                sgn = [1.0, -1.0, 1.0]
                M3 = np.array([[1.0, z[p], -sgn[i] * y[p]] for i, p in enumerate(pts)])
                rhs = np.array([y[p] for p in pts])
                c0, c_slope, _ = np.linalg.solve(M3, rhs)
            rel = float(np.max(np.abs(c0 + c_slope * z - y) / y))
            worst = max(worst, rel)
        print(f"  m={m} (N={n_seg:3d} on [1,2)): C(s) + N(s)/(m_mid + 3m) worst_err = {worst:.3e} = 2^{math.log2(worst):.2f} "
              f"({worst / 2**-24:.4f} x tol)", flush=True)


def analyze_walsh_lower_bound() -> None:
    print("\n" + "=" * 80, flush=True)
    print("3. EXACT WALSH-HADAMARD SPARSITY ON TOP SUBCUBE [2^21, 2^21 + 2^16)", flush=True)
    print("=" * 80, flush=True)
    n = 16
    N = 1 << n
    xs = (1 << 21) + np.arange(N, dtype=np.float64)
    vals = 1.0 / np.sqrt(xs)
    tol = (2**-24) / np.sqrt(xs[-1])

    w = vals.copy()
    h = 1
    while h < N:
        w = w.reshape(-1, 2 * h)
        a = w[:, :h].copy()
        b = w[:, h:].copy()
        w[:, :h] = a + b
        w[:, h:] = a - b
        w = w.reshape(-1)
        h <<= 1
    w /= N

    abs_w = np.abs(w)
    idx = np.argsort(abs_w)[::-1]
    for k in [10, 20, 40, 80, 150, 300, 600]:
        w_trunc = np.zeros(N)
        w_trunc[idx[:k]] = w[idx[:k]]
        rec = w_trunc.copy()
        h = 1
        while h < N:
            rec = rec.reshape(-1, 2 * h)
            a = rec[:, :h].copy()
            b = rec[:, h:].copy()
            rec[:, :h] = a + b
            rec[:, h:] = a - b
            rec = rec.reshape(-1)
            h <<= 1
        err = np.max(np.abs(rec - vals))
        print(f"  k={k:3d} Walsh terms on [2^21, 2^21+2^16): max_err={err:.3e} ({err/tol:6.2f} x tol)", flush=True)


if __name__ == "__main__":
    inspect_kickmix_primitives()
    analyze_approximations()
    analyze_walsh_lower_bound()
