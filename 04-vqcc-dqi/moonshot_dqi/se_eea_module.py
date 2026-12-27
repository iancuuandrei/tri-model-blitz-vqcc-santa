# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source Zero-History Reversible Monic EEA (`se_eea_forward`/`se_eea_reverse`) + Gate-Level Tests."""
from __future__ import annotations

import numpy as np
import kickmix as km
from moonshot_gf2 import MoonshotGF2


def se_eea_forward(builder: km.CircuitBuilder, arith: MoonshotGF2, R0: list, R1: list) -> dict:
    """Zero-History Monic In-Place EEA on `2*D + 1` word registers `(R0[0..D], R1[0..D-1])`."""
    deg = arith.deg
    D = len(R1)
    assert len(R0) == D + 1

    r0 = list(R0)
    r1 = list(R1)
    u0: list = []
    u1: list = []
    p0_reg = None

    def scale_list_inplace(poly: list, p_reg, inv_p_reg):
        if not poly:
            return
        tmp = builder.alloc_qubits(deg)
        for reg in poly:
            arith.ixor_mul(builder, p_reg, reg, tmp)
            builder.swap(reg, tmp)
            arith.del_mul(builder, inv_p_reg, reg, tmp)
        builder.free(tmp)

    for s in range(D):
        m = D - s - 1
        inv_r0_top = builder.alloc_qubits(deg)
        arith.init_inv_clean(builder, r0[m + 1], inv_r0_top)
        p_reg = builder.alloc_qubits(deg)
        arith.ixor_mul(builder, r1[m], inv_r0_top, p_reg)
        arith.init_inv_clean(builder, r0[m + 1], inv_r0_top)
        builder.free(inv_r0_top)

        inv_p = builder.alloc_qubits(deg)
        arith.init_inv_clean(builder, p_reg, inv_p)

        num_t = builder.alloc_qubits(deg)
        arith.ixor_mul(builder, p_reg, r0[m], num_t)
        if m >= 1:
            builder.cx(r1[m - 1], num_t)
        inv_r1_top = builder.alloc_qubits(deg)
        arith.init_inv_clean(builder, r1[m], inv_r1_top)
        t_reg = builder.alloc_qubits(deg)
        arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
        arith.init_inv_clean(builder, r1[m], inv_r1_top)
        builder.free(inv_r1_top)
        if m >= 1:
            builder.cx(r1[m - 1], num_t)
        arith.del_mul(builder, p_reg, r0[m], num_t)
        builder.free(num_t)

        scale_list_inplace(r0, p_reg, inv_p)
        builder.cx(r1[m], r0[m + 1])
        for i in range(m + 1):
            arith.ixor_mul(builder, t_reg, r1[i], r0[i])
            if i >= 1:
                builder.cx(r1[i - 1], r0[i])
        freed_top = r0.pop()
        freed_mid = r0.pop()

        if s == 0:
            builder.cx(t_reg, freed_mid)
            u_new = [freed_mid]
            builder.cx(u_new[0], t_reg)
            builder.free(t_reg)
            builder.swap(p_reg, freed_top)
            builder.free(p_reg)
            p0_reg = freed_top
            arith.init_inv_clean(builder, p0_reg, inv_p)
            builder.free(inv_p)
        else:
            scale_list_inplace(u0, p_reg, inv_p)
            builder.cx(p_reg, freed_top)
            u0.append(freed_top)
            u0.append(freed_mid)
            for i in range(s):
                arith.ixor_mul(builder, t_reg, u1[i], u0[i])
                if i >= 1:
                    builder.cx(u1[i - 1], u0[i])
            builder.cx(t_reg, u0[s])
            builder.cx(u1[s - 1], u0[s])
            u_new = u0

            arith.init_inv_clean(builder, p_reg, inv_p)
            builder.free(inv_p)
            builder.cx(u_new[s - 1], p_reg)
            if s >= 2:
                builder.cx(u1[s - 2], p_reg)
            arith.ixor_mul(builder, t_reg, u1[s - 1], p_reg)
            builder.free(p_reg)

            builder.cx(u_new[s], t_reg)
            builder.cx(u1[s - 1], t_reg)
            builder.free(t_reg)

        r0, r1 = r1, r0
        u0, u1 = u1, u_new

    assert len(r0) == 1 and len(r1) == 0 and len(u0) == D - 1 and len(u1) == D
    return {"c_scal": r0[0], "U_monic": u0, "R0_monic": u1, "p0_reg": p0_reg}


def se_eea_reverse(builder: km.CircuitBuilder, arith: MoonshotGF2, state: dict) -> tuple[list, list]:
    """Exact gate-for-gate inverse of `se_eea_forward`."""
    deg = arith.deg
    r0 = [state["c_scal"]]
    r1: list = []
    u0 = list(state["U_monic"])
    u1 = list(state["R0_monic"])
    p0_reg = state["p0_reg"]
    D = len(u1)

    def scale_list_inplace(poly: list, p_reg, inv_p_reg):
        if not poly:
            return
        tmp = builder.alloc_qubits(deg)
        for reg in poly:
            arith.ixor_mul(builder, p_reg, reg, tmp)
            builder.swap(reg, tmp)
            arith.del_mul(builder, inv_p_reg, reg, tmp)
        builder.free(tmp)

    for s in range(D - 1, -1, -1):
        m = D - s - 1
        r1_old, r_new = r0, r1
        u1_old, u_new = u0, u1

        if s == 0:
            t_reg = builder.alloc_qubits(deg)
            builder.cx(u_new[0], t_reg)
            builder.cx(t_reg, u_new[0])
            freed_mid = u_new[0]
            p_reg = p0_reg
            inv_p = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, p_reg, inv_p)
            u0_old = []
            freed_top = builder.alloc_qubits(deg)
            r_old = r_new + [freed_mid, freed_top]
            for i in range(m + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m], r_old[m + 1])
            scale_list_inplace(r_old, inv_p, p_reg)
            num_t = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, r_old[m], num_t)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            inv_r1_top = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, r1_old[m], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            arith.init_inv_clean(builder, r1_old[m], inv_r1_top)
            builder.free(inv_r1_top)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m], num_t)
            builder.free(num_t)
            builder.free(t_reg)
            arith.init_inv_clean(builder, p_reg, inv_p)
            builder.free(inv_p)
            inv_r0_top = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, r_old[m + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m], inv_r0_top, p_reg)
            arith.init_inv_clean(builder, r_old[m + 1], inv_r0_top)
            builder.free(inv_r0_top)
            builder.swap(p_reg, r_old[m + 1])
            builder.free(r_old[m + 1])
            r_old[m + 1] = p_reg
            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old
        else:
            t_reg = builder.alloc_qubits(deg)
            builder.cx(u_new[s], t_reg)
            builder.cx(u1_old[s - 1], t_reg)
            p_reg = builder.alloc_qubits(deg)
            builder.cx(u_new[s - 1], p_reg)
            if s >= 2:
                builder.cx(u1_old[s - 2], p_reg)
            arith.ixor_mul(builder, t_reg, u1_old[s - 1], p_reg)
            inv_p = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, p_reg, inv_p)

            builder.cx(u1_old[s - 1], u_new[s])
            builder.cx(t_reg, u_new[s])
            for i in range(s):
                if i >= 1:
                    builder.cx(u1_old[i - 1], u_new[i])
                arith.ixor_mul(builder, t_reg, u1_old[i], u_new[i])
            freed_mid = u_new.pop()
            freed_top = u_new.pop()
            builder.cx(p_reg, freed_top)
            scale_list_inplace(u_new, inv_p, p_reg)
            u0_old = u_new

            r_old = r_new + [freed_mid, freed_top]
            for i in range(m + 1):
                if i >= 1:
                    builder.cx(r1_old[i - 1], r_old[i])
                arith.ixor_mul(builder, t_reg, r1_old[i], r_old[i])
            builder.cx(r1_old[m], r_old[m + 1])
            scale_list_inplace(r_old, inv_p, p_reg)

            num_t = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, r_old[m], num_t)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            inv_r1_top = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, r1_old[m], inv_r1_top)
            arith.ixor_mul(builder, num_t, inv_r1_top, t_reg)
            arith.init_inv_clean(builder, r1_old[m], inv_r1_top)
            builder.free(inv_r1_top)
            if m >= 1:
                builder.cx(r1_old[m - 1], num_t)
            arith.del_mul(builder, p_reg, r_old[m], num_t)
            builder.free(num_t)
            builder.free(t_reg)

            arith.init_inv_clean(builder, p_reg, inv_p)
            builder.free(inv_p)
            inv_r0_top = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, r_old[m + 1], inv_r0_top)
            arith.ixor_mul(builder, r1_old[m], inv_r0_top, p_reg)
            arith.init_inv_clean(builder, r_old[m + 1], inv_r0_top)
            builder.free(inv_r0_top)
            builder.free(p_reg)

            r0, r1 = r_old, r1_old
            u0, u1 = u0_old, u1_old

    return r0, r1


def _has_zero_pivot(r0, r1, gf):
    a, b = list(r0), list(r1)
    while len(b) > 0:
        while b and b[-1] == 0:
            b.pop()
        if not b:
            return True
        if len(a) - len(b) > 1:
            return True
        ilc = int(gf.invert(b[-1]))
        db = len(b) - 1
        for i in range(len(a) - 1, db - 1, -1):
            if a[i]:
                c = int(gf.mul(a[i], ilc))
                for j in range(db + 1):
                    a[i - db + j] ^= int(gf.mul(c, b[j]))
        while a and a[-1] == 0:
            a.pop()
        if len(a) == 0:
            return len(b) != 1
        a, b = b, a
    return False


def run_component_tests():
    print("=== COMPONENT 1: EXHAUSTIVE 4,096/4,096 TEST OF 66-TOF GF(2^12) TOWER INVERTER ===")
    arith12 = MoonshotGF2(12)
    b = km.CircuitBuilder()
    x_reg = b.create_quantum_register(12, name="x")
    y_reg = b.create_quantum_register(12, name="y")
    arith12.init_inv_clean(b, x_reg, y_reg)
    circ_inv = b.finish_circuit()
    st_inv = circ_inv.operation_statistics()
    print(f"  GF(2^12) Tower Inverter: Q={circ_inv.num_qubits} (24 IO + {circ_inv.num_qubits-24} anc), Tof={st_inv.num_toffoli_like}")
    assert st_inv.num_toffoli_like <= 66 and circ_inv.num_qubits == 42

    sim = km.Simulator(batch_size=4096, seed=1)
    sim.use_same_registers_as(circ_inv)
    vals = np.arange(4096, dtype=np.int64)
    x_bits = ((vals[None, :] >> np.arange(12)[:, None]) & 1) == 1
    sim.write_across_shots(x_reg, x_bits)
    sim.do(circ_inv)
    y_out = np.sum(sim.read_across_shots(y_reg).astype(np.int64) << np.arange(12)[:, None], axis=0)
    assert np.array_equal(sim.read_across_shots(x_reg), x_bits)
    anc = km.array([km.q(k) for k in range(24, circ_inv.num_qubits)])
    assert not sim.read_across_shots(anc).any() and not sim.read_phase_flipped_across_shots().any()
    for v in range(4096):
        assert int(y_out[v]) == (0 if v == 0 else int(arith12.field.invert(v)))
    print("  4,096 / 4,096 EXACT PASS!")

    print("\n=== COMPONENT 2: TRANSPOSED-FILTER TOOM TRIANGULAR MONIC (N=35, GF(2^12)) ===")
    b2 = km.CircuitBuilder()
    c_regs = [b2.create_quantum_register(12, name=f"C{i}") for i in range(35)]
    w_regs = [b2.create_quantum_register(12, name=f"W{i}") for i in range(35)]
    arith12.toom_triangular_monic(b2, c_regs, w_regs, undo=False)
    circ_tri = b2.finish_circuit()
    st_tri = circ_tri.operation_statistics()
    print(f"  Toom triangular(N=35): Q={circ_tri.num_qubits} (840 IO + {circ_tri.num_qubits-840} anc), "
          f"Tof={st_tri.num_toffoli_like} ({st_tri.num_toffoli_like/42:.1f} mults vs 595 schoolbook!)")
    rng = np.random.default_rng(123)
    B_sz = 64
    C_vals = rng.integers(0, 4096, size=(B_sz, 35), dtype=np.int64)
    W_vals = rng.integers(0, 4096, size=(B_sz, 35), dtype=np.int64)
    sim2 = km.Simulator(batch_size=B_sz, seed=2)
    sim2.use_same_registers_as(circ_tri)
    for i in range(35):
        sim2.write_across_shots(c_regs[i], ((C_vals[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
        sim2.write_across_shots(w_regs[i], ((W_vals[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim2.do(circ_tri)
    for s in range(B_sz):
        for i in range(35):
            want = int(W_vals[s, i])
            for j in range(1, i + 1):
                want ^= int(arith12.field.mul(int(C_vals[s, j - 1]), int(W_vals[s, i - j])))
            got_bits = sim2.read_across_shots(w_regs[i])[:, s]
            got = sum(int(got_bits[bit]) << bit for bit in range(12))
            assert got == want
    print("  64 / 64 random N=35 polynomial tests EXACT PASS!")

    print("\n=== COMPONENT 3: ZERO-HISTORY MONIC SE-EEA (D=17, GF(2^12)) GATE-LEVEL TEST ===")
    D = 17
    b3 = km.CircuitBuilder()
    R0_regs = [b3.create_quantum_register(12, name=f"R0_{i}") for i in range(D + 1)]
    R1_regs = [b3.create_quantum_register(12, name=f"R1_{i}") for i in range(D)]
    OUT_regs = [b3.create_quantum_register(12, name=f"OUT_{i}") for i in range(D)]

    st_eea = se_eea_forward(b3, arith12, R0_regs, R1_regs)
    inv_c = b3.alloc_qubits(12)
    arith12.init_inv_clean(b3, st_eea["c_scal"], inv_c)
    for i in range(D - 1):
        arith12.ixor_mul(b3, inv_c, st_eea["U_monic"][i], OUT_regs[i])
    b3.cx(inv_c, OUT_regs[D - 1])
    arith12.init_inv_clean(b3, st_eea["c_scal"], inv_c)
    b3.free(inv_c)

    r0_back, r1_back = se_eea_reverse(b3, arith12, st_eea)
    circ_eea = b3.finish_circuit()
    st_c3 = circ_eea.operation_statistics()
    io_q = (D + 1 + D + D) * 12
    print(f"  SE-EEA (D=17, fwd+extract+rev): Q={circ_eea.num_qubits} ({io_q} IO + {circ_eea.num_qubits-io_q} anc), "
          f"Tof={st_c3.num_toffoli_like} (~{st_c3.num_toffoli_like/2:,.0f} Tof one-way!)")

    B3 = 64
    R0_list, R1_list = [], []
    while len(R0_list) < B3:
        r0 = [int(x) for x in rng.integers(0, 4096, size=D + 1)]
        r0[D] = int(rng.integers(1, 4096))
        r1 = [int(x) for x in rng.integers(0, 4096, size=D)]
        r1[D - 1] = int(rng.integers(1, 4096))
        if not _has_zero_pivot(r0, r1, arith12.field):
            R0_list.append(r0)
            R1_list.append(r1)
    R0_in = np.array(R0_list, dtype=np.int64)
    R1_in = np.array(R1_list, dtype=np.int64)

    sim3 = km.Simulator(batch_size=B3, seed=3)
    sim3.use_same_registers_as(circ_eea)
    for i in range(D + 1):
        sim3.write_across_shots(R0_regs[i], ((R0_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    for i in range(D):
        sim3.write_across_shots(R1_regs[i], ((R1_in[:, i][None, :] >> np.arange(12)[:, None]) & 1) == 1)
    sim3.do(circ_eea)

    assert not sim3.read_phase_flipped_across_shots().any(), "SE-EEA phase flip!"
    anc3 = km.array([km.q(k) for k in range(io_q, circ_eea.num_qubits)])
    assert not sim3.read_across_shots(anc3).any(), "SE-EEA ancilla not |0>!"

    def read_poly(regs, shot):
        return [sum(int(sim3.read_across_shots(r)[k, shot]) << k for k in range(12)) for r in regs]

    for s in range(B3):
        p_r0 = read_poly(r0_back, s)
        p_r1 = read_poly(r1_back, s)
        p_out = read_poly(OUT_regs, s)
        assert p_r0 == R0_in[s].tolist() and p_r1 == R1_in[s].tolist()
        prod = [0] * (2 * D)
        for i in range(D):
            for j in range(D):
                prod[i + j] ^= int(arith12.field.mul(p_out[i], p_r1[j]))
        ilc = int(arith12.field.invert(p_r0[D]))
        for i in range(2 * D - 1, D - 1, -1):
            if prod[i]:
                c = int(arith12.field.mul(prod[i], ilc))
                for j in range(D + 1):
                    prod[i - D + j] ^= int(arith12.field.mul(c, p_r0[j]))
        assert prod[0] == 1 and all(v == 0 for v in prod[1:])
    print(f"  {B3}/{B3} random D=17 GF(2^12) inversions EXACT PASS (0 junk, 0 phase err)!")


if __name__ == "__main__":
    run_component_tests()
