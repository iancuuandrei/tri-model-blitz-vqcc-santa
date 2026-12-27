# SPDX-License-Identifier: Apache-2.0
"""Gate-level checks of qlib primitives against the classical field model."""
from __future__ import annotations

import sys
import numpy as np
import kickmix as km

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from qlib import Ctx  # noqa: E402
from harness import run, ancilla_junk  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def test_mul_inv(deg, shots=256, seed=3):
    ctx = Ctx(deg)
    b = ctx.b
    a = b.create_quantum_register(deg, name="a")
    x = b.create_quantum_register(deg, name="x")
    t = b.create_quantum_register(deg, name="t")
    o = b.create_quantum_register(deg, name="o")
    ctx.mul(a, x, t)          # t = a*x
    ctx.inv(x, o)             # o = 1/x
    tmp = ctx.word()
    ctx.mul(a, x, tmp)
    ctx.unmul(a, x, tmp)
    ctx.free(tmp)
    c = b.finish_circuit()
    rng = np.random.default_rng(seed)
    av = rng.integers(0, 1 << deg, shots)
    xv = rng.integers(0, 1 << deg, shots)
    (aa, xx, tt, oo), sim = run(c, [(a, av), (x, xv)], [a, x, t, o], deg, shots)
    F = ctx.F
    check(f"deg{deg} mul", all(int(tt[s]) == F.mul(int(av[s]), int(xv[s])) for s in range(shots)))
    check(f"deg{deg} inv", all(int(oo[s]) == F.inv(int(xv[s])) for s in range(shots)))
    io = [q for r in (a, x, t, o) for q in r]
    check(f"deg{deg} clean", ancilla_junk(sim, c, io) == 0 and not sim.read_phase_flipped_across_shots().any())
    st = c.operation_statistics()
    print(f"   toffolis={st.num_toffoli_like} qubits={c.num_qubits}")


def test_poly(deg, la, lb, shots=128, seed=5):
    ctx = Ctx(deg)
    b = ctx.b
    A = [b.create_quantum_register(deg, name=f"A{i}") for i in range(la)]
    B = [b.create_quantum_register(deg, name=f"B{i}") for i in range(lb)]
    D = [b.create_quantum_register(deg, name=f"D{i}") for i in range(la + lb - 1)]
    ctx.poly_mul_acc(A, B, D)
    c = b.finish_circuit()
    rng = np.random.default_rng(seed)
    Av = rng.integers(0, 1 << deg, (la, shots))
    Bv = rng.integers(0, 1 << deg, (lb, shots))
    ins = [(A[i], Av[i]) for i in range(la)] + [(B[i], Bv[i]) for i in range(lb)]
    outs, sim = run(c, ins, D + A + B, deg, shots)
    F = ctx.F
    ok = True
    for s in range(shots):
        want = [0] * (la + lb - 1)
        for i in range(la):
            for j in range(lb):
                want[i + j] ^= F.mul(int(Av[i, s]), int(Bv[j, s]))
        got = [int(outs[k][s]) for k in range(la + lb - 1)]
        ok &= got == want
        ok &= [int(outs[la + lb - 1 + i][s]) for i in range(la)] == [int(Av[i, s]) for i in range(la)]
    io = [q for r in A + B + D for q in r]
    check(f"deg{deg} poly {la}x{lb}", ok and ancilla_junk(sim, c, io) == 0
          and not sim.read_phase_flipped_across_shots().any())
    st = c.operation_statistics()
    print(f"   toffolis={st.num_toffoli_like} (mults={st.num_toffoli_like / (42 if deg == 12 else deg * deg):.1f}) "
          f"qubits={c.num_qubits} ops={len(c)}")


def test_middle(deg, n, r, shots=128, seed=7):
    ctx = Ctx(deg)
    b = ctx.b
    U = [b.create_quantum_register(deg, name=f"U{i}") for i in range(n)]
    w = [b.create_quantum_register(deg, name=f"w{i}") for i in range(n + r - 1)]
    C = [b.create_quantum_register(deg, name=f"C{i}") for i in range(r)]
    ctx.middle_acc(U, w, C)
    c = b.finish_circuit()
    rng = np.random.default_rng(seed)
    Uv = rng.integers(0, 1 << deg, (n, shots))
    wv = rng.integers(0, 1 << deg, (n + r - 1, shots))
    ins = [(U[i], Uv[i]) for i in range(n)] + [(w[i], wv[i]) for i in range(n + r - 1)]
    outs, sim = run(c, ins, C + w, deg, shots)
    F = ctx.F
    ok = True
    for s in range(shots):
        for i in range(r):
            want = 0
            for l in range(n):
                want ^= F.mul(int(Uv[l, s]), int(wv[i + l, s]))
            ok &= int(outs[i][s]) == want
        ok &= all(int(outs[r + k][s]) == int(wv[k, s]) for k in range(n + r - 1))
    io = [q for rr in U + w + C for q in rr]
    check(f"deg{deg} middle n={n} r={r}", ok and ancilla_junk(sim, c, io) == 0
          and not sim.read_phase_flipped_across_shots().any())
    st = c.operation_statistics()
    print(f"   toffolis={st.num_toffoli_like} qubits={c.num_qubits} ops={len(c)}")


def test_scale(deg, shots=128, seed=9):
    ctx = Ctx(deg)
    b = ctx.b
    x = b.create_quantum_register(deg, name="x")
    cc = b.create_quantum_register(deg, name="c")
    ci = ctx.word()
    ctx.inv(cc, ci)
    ctx.scale_inplace(x, cc, ci)
    ctx.inv(cc, ci)
    ctx.free(ci)
    c = b.finish_circuit()
    rng = np.random.default_rng(seed)
    xv = rng.integers(0, 1 << deg, shots)
    cv = rng.integers(1, 1 << deg, shots)
    (xx,), sim = run(c, [(x, xv), (cc, cv)], [x], deg, shots)
    F = ctx.F
    ok = all(int(xx[s]) == F.mul(int(cv[s]), int(xv[s])) for s in range(shots))
    io = [q for rr in (x, cc) for q in rr]
    check(f"deg{deg} scale", ok and ancilla_junk(sim, c, io) == 0 and not sim.read_phase_flipped_across_shots().any())


if __name__ == "__main__":
    for deg in (12, 6):
        test_mul_inv(deg)
        test_scale(deg)
        test_poly(deg, 3, 5)
        test_poly(deg, 7, 9)
        test_middle(deg, 6, 3)
        test_middle(deg, 13, 3)
    test_poly(12, 3, 36)
    test_middle(12, 35, 3)
