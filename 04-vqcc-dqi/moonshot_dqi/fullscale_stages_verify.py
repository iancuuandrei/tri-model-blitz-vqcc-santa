# SPDX-License-Identifier: Apache-2.0
"""Full-Scale [4095, 4025, 71] GF(2^12) Gate-Level Stage Verification Suite in Kickmix!

Compiles, exports `.kmb` + SHA-256, and verifies via `km.Simulator` on real DQI [4095, 4025, 71] shots:
  1. Stage 6a: Full 4,095-pt 11-Toffoli/pos Zero-Forney Streaming Chien (Q=851, T=45,045!)
  2. Stage 6b: Full 4,095-pt 23-Toffoli/pos Zero-Forney `gf2_phase_by_product` Chien (Q=1,283, T=94,185!)
  3. Stage 1 : Full 18-step Orthogonal-Polynomial Continued Fraction (`cf_advance` + Delayed-HMR + `cf_retreat`)!
"""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
import numpy as np
import kickmix as km

from dqi.verify_submission_dqi import (
    FieldTables,
    ProblemSpecDQI,
    sample_shots,
    to_bits,
)
from moonshot_gf2 import (
    MoonshotGF2,
    emit_zero_forney_chien,
    emit_zero_forney_23tof_chien,
)
from verify_omega_pipeline import (
    TAB,
    ORD,
    monic_bm,
    pmul,
    pmul_trunc,
    padd,
    pdivmod,
    poly_inv_mod,
    trim,
    mul,
    inv,
)


def _zvec_bits(builder: km.CircuitBuilder, qreg, mask_bits) -> None:
    """0-Toffoli delayed HMR Z sign fixup: apply Z(qreg[k]) conditioned on mask_bits[k]."""
    for k in range(len(qreg)):
        builder.push_condition(mask_bits[k])
        builder.z(qreg[k])
        builder.pop_condition()


def cf_advance_linear(builder: km.CircuitBuilder, arith: MoonshotGF2, h: list, ell: int) -> dict:
    """Clean-from-source Orthogonal-Polynomial Continued Fraction (`j = 0 .. ell - 1`) with Delayed-HMR!

    Overwrites/measures `h[0 .. ell - 1]` via 0-Toffoli HMR (`masks[j]`) and returns `(U[0..ell], V[0..ell-1])`
    satisfying exact unimodular determinant `U*Q + V*P == 1`!
    """
    deg = arith.deg
    u0 = builder.alloc_qubits(deg)
    builder.x(u0[0])
    U = [u0]
    V: list = []
    masks: list = []

    for j in range(ell):
        if j == 0:
            # U = [1], V = [], d = h[0], e = h[1]
            top = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, h[0], top)
            t_sq = builder.alloc_qubits(deg)
            arith._xor_pow2(builder, top, t_sq, 1)
            low = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, t_sq, h[1], low)
            arith._xor_pow2(builder, top, t_sq, 1)
            builder.free(t_sq)

            m0 = builder.alloc_bits(deg)
            for k in range(deg):
                builder.hmr(h[0][k], m0[k])
            builder.free(h[0])
            h[0] = None
            masks.append(m0)

            U_new = [low, top]
            V = U
            U = U_new
        else:
            # d = sum_{r=0}^j U[r]*h[j+r], e = sum_{r=0}^j U[r]*h[j+1+r]
            d_reg = builder.alloc_qubits(deg)
            e_reg = builder.alloc_qubits(deg)
            for r in range(j + 1):
                arith.ixor_mul(builder, U[r], h[j + r], d_reg)
                arith.ixor_mul(builder, U[r], h[j + 1 + r], e_reg)

            t_reg = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, d_reg, t_reg)
            # 0-Tof del_dot for d_reg immediately!
            arith.del_dot(builder, U, [h[j + r] for r in range(j + 1)], d_reg)
            builder.free(d_reg)

            t_sq = builder.alloc_qubits(deg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            sp_reg = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, t_sq, e_reg, sp_reg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            builder.free(t_sq)
            # 0-Tof del_dot for e_reg immediately!
            arith.del_dot(builder, U, [h[j + 1 + r] for r in range(j + 1)], e_reg)
            builder.free(e_reg)

            inv_a = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, U[j], inv_a)
            p_reg = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, t_reg, inv_a, p_reg)

            num_q = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, U[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            q_reg = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, num_q, inv_a, q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U[j - 1], num_q)
            builder.free(num_q)

            # Update V in-place: V[r] ^= q*U[r] ^ (p*U[r-1] if r>=1)
            for r in range(j):
                arith.ixor_mul(builder, q_reg, U[r], V[r])
                if r >= 1:
                    arith.ixor_mul(builder, p_reg, U[r - 1], V[r])
            U_new = V + [sp_reg, t_reg]

            # Uncompute q_reg, p_reg, inv_a (0 Tof for q_reg & p_reg via del_mul!)
            num_q = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, U[j - 1], num_q)
            builder.cx(U_new[j], num_q)
            arith.del_mul(builder, num_q, inv_a, q_reg)
            builder.free(q_reg)
            builder.cx(U_new[j], num_q)
            arith.del_mul(builder, p_reg, U[j - 1], num_q)
            builder.free(num_q)

            arith.del_mul(builder, U_new[j + 1], inv_a, p_reg)
            builder.free(p_reg)

            arith.init_inv_clean(builder, U[j], inv_a)
            builder.free(inv_a)

            # Delayed-HMR on h[j] (0 Toffolis!)
            mj = builder.alloc_bits(deg)
            for k in range(deg):
                builder.hmr(h[j][k], mj[k])
            builder.free(h[j])
            h[j] = None
            masks.append(mj)

            V = U
            U = U_new

    return {"U": U, "V": V, "masks": masks, "ell": ell}


def cf_retreat_linear(builder: km.CircuitBuilder, arith: MoonshotGF2, h: list, state: dict) -> None:
    """Exact inverse of `cf_advance_linear`, restoring `h[0 .. ell - 1]` and freeing all workspace!"""
    deg = arith.deg
    U = list(state["U"])
    V = list(state["V"])
    masks = state["masks"]
    ell = state["ell"]

    for j in range(ell - 1, -1, -1):
        if j == 0:
            low, top = U
            U_old = V
            t_sq = builder.alloc_qubits(deg)
            arith._xor_pow2(builder, top, t_sq, 1)
            arith.del_mul(builder, t_sq, h[1], low)
            builder.free(low)
            arith._xor_pow2(builder, top, t_sq, 1)
            builder.free(t_sq)

            h[0] = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, top, h[0])
            _zvec_bits(builder, h[0], masks[0])
            arith.init_inv_clean(builder, h[0], top)
            builder.free(top)

            builder.x(U_old[0][0])
            builder.free(U_old[0])
            U, V = [], []
        else:
            U_new = U
            U_old = V
            t_reg = U_new.pop()
            sp_reg = U_new.pop()
            V_old = U_new

            inv_a = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, U_old[j], inv_a)
            p_reg = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, t_reg, inv_a, p_reg)

            num_q = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            q_reg = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, num_q, inv_a, q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.free(num_q)

            for r in range(j):
                if r >= 1:
                    arith.ixor_mul(builder, p_reg, U_old[r - 1], V_old[r])
                arith.ixor_mul(builder, q_reg, U_old[r], V_old[r])

            num_q = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, num_q, inv_a, q_reg)
            builder.free(q_reg)
            builder.cx(sp_reg, num_q)
            arith.del_mul(builder, p_reg, U_old[j - 1], num_q)
            builder.free(num_q)

            arith.del_mul(builder, t_reg, inv_a, p_reg)
            builder.free(p_reg)
            arith.init_inv_clean(builder, U_old[j], inv_a)
            builder.free(inv_a)

            # Reconstruct h[j] from d = inv(t_reg) and U_old[0]*h[j] = d ^ sum_{r=1}^j U_old[r]*h[j+r]
            d_reg = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, t_reg, d_reg)
            for r in range(1, j + 1):
                arith.ixor_mul(builder, U_old[r], h[j + r], d_reg)
            inv_u0 = builder.alloc_qubits(deg)
            arith.init_inv_clean(builder, U_old[0], inv_u0)
            h[j] = builder.alloc_qubits(deg)
            arith.ixor_mul(builder, d_reg, inv_u0, h[j])
            arith.init_inv_clean(builder, U_old[0], inv_u0)
            builder.free(inv_u0)
            # d_reg == U_old[0] * h[j] -> 0-Tof del_mul!
            arith.del_mul(builder, U_old[0], h[j], d_reg)
            builder.free(d_reg)

            # Apply delayed HMR Z sign fixup on h[j]!
            _zvec_bits(builder, h[j], masks[j])

            # Uncompute sp_reg via e_reg (0 Tof del_mul + del_dot!)
            e_reg = builder.alloc_qubits(deg)
            for r in range(j + 1):
                arith.ixor_mul(builder, U_old[r], h[j + 1 + r], e_reg)
            t_sq = builder.alloc_qubits(deg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            arith.del_mul(builder, t_sq, e_reg, sp_reg)
            builder.free(sp_reg)
            arith._xor_pow2(builder, t_reg, t_sq, 1)
            builder.free(t_sq)
            arith.del_dot(builder, U_old, [h[j + 1 + r] for r in range(j + 1)], e_reg)
            builder.free(e_reg)

            # Uncompute t_reg via d_reg (66 Tof + 0 Tof del_dot!)
            d_reg = builder.alloc_qubits(deg)
            for r in range(j + 1):
                arith.ixor_mul(builder, U_old[r], h[j + r], d_reg)
            arith.init_inv_clean(builder, d_reg, t_reg)
            builder.free(t_reg)
            arith.del_dot(builder, U_old, [h[j + r] for r in range(j + 1)], d_reg)
            builder.free(d_reg)

            U, V = U_old, V_old


def main():
    out_dir = Path(__file__).resolve().parent
    arith12 = MoonshotGF2(12)
    rng = np.random.default_rng(2026)
    spec = ProblemSpecDQI.benchmark_instance(num_shots=64)
    synds, mbucs, phases = sample_shots(spec, TAB, rng, 64)

    # Precompute exact (Lam, Om, I, E) for the 64 real full-scale [4095, 4025, 71] DQI shots!
    lam_arr = np.zeros((64, 35), dtype=np.int64)
    om_arr = np.zeros((64, 35), dtype=np.int64)
    i_arr = np.zeros((64, 35), dtype=np.int64)
    e_arr = np.zeros((64, 35), dtype=np.int64)
    for s in range(64):
        S = [int(x) for x in synds[s]]
        Lam, _, _, _, _, _ = monic_bm(S)
        Om = trim(pmul_trunc(Lam, S, 35))
        A = [Lam[2 * r] for r in range((len(Lam) + 1) // 2)]
        B_odd = [Lam[2 * r + 1] for r in range(len(Lam) // 2)]
        U17, _ = poly_inv_mod(B_odd, A)
        V17, _ = pdivmod(padd([1], pmul(U17, B_odd)), A)
        I_p = [0] * 35
        for r, c in enumerate(U17):
            if 2 * r < 35:
                I_p[2 * r] = c
        for r, c in enumerate(V17):
            if 2 * r + 1 < 35:
                I_p[2 * r + 1] = c
        _, E_p = pdivmod(pmul(Om, trim(I_p)), Lam)
        for r in range(1, len(Lam)):
            lam_arr[s, r - 1] = Lam[r]
        for r in range(len(Om)):
            om_arr[s, r] = Om[r]
        for r in range(35):
            i_arr[s, r] = I_p[r]
        for r in range(len(E_p)):
            e_arr[s, r] = E_p[r]

    results = {}

    # -------------------------------------------------------------------------
    # STAGE 6a: FULL 4,095-PT 11-TOFFOLI/POS ZERO-FORNEY CHIEN (.kmb + SIM!)
    # -------------------------------------------------------------------------
    print("=== FULL-SCALE STAGE 6a: 4,095-PT 11-TOF ZERO-FORNEY CHIEN (m=4095, b=12) ===")
    t0 = time.time()
    b6a = km.CircuitBuilder()
    L_regs = [b6a.create_quantum_register(12, name=f"L{i}") for i in range(35)]
    E_regs = [b6a.create_quantum_register(12, name=f"V{i}") for i in range(35)]
    M_regs = [b6a.create_classical_register(12, name=f"E{j}") for j in range(4095)]
    emit_zero_forney_chien(b6a, arith12.field, L_regs, E_regs, M_regs, e_shift=0)
    c6a = b6a.finish_circuit()
    st6a = c6a.operation_statistics()
    buf = io.BytesIO()
    c6a.to_file(buf, format="kmb")
    sha6a = hashlib.sha256(buf.getvalue()).hexdigest()
    (out_dir / "fullscale_stage6a_11tof_chien.kmb").write_bytes(buf.getvalue())
    print(f"  Built in {time.time()-t0:.2f}s | Q={c6a.num_qubits} (840 IO + {c6a.num_qubits-840} anc), "
          f"Tof={st6a.num_toffoli_like} (expected 45,045!), bytes={len(buf.getvalue()):,}, sha256={sha6a[:16]}...")
    assert c6a.num_qubits == 851 and st6a.num_toffoli_like == 45045

    sim6a = km.Simulator(batch_size=64, counting_operations=True, seed=11)
    sim6a.use_same_registers_as(c6a)
    L_arr_q = km.array([q for r in L_regs for q in r])
    E_arr_q = km.array([q for r in E_regs for q in r])
    M_arr_b = km.array([bit for r in M_regs for bit in r])
    L_in_b = to_bits(lam_arr, 12)
    E_in_b = to_bits(e_arr, 12)
    sim6a.write_across_shots(L_arr_q, L_in_b)
    sim6a.write_across_shots(E_arr_q, E_in_b)
    sim6a.write_across_shots(M_arr_b, to_bits(mbucs, 12))
    sim6a.do(c6a)
    assert np.array_equal(sim6a.read_across_shots(L_arr_q), L_in_b), "Lam corrupted!"
    assert np.array_equal(sim6a.read_across_shots(E_arr_q), E_in_b), "E corrupted!"
    anc6a = km.array([km.q(k) for k in range(840, c6a.num_qubits)])
    assert not sim6a.read_across_shots(anc6a).any(), "Stage 6a ancilla junk!"
    assert np.array_equal(sim6a.read_phase_flipped_across_shots(), phases), "Stage 6a phase mismatch!"
    mean_t6a = sim6a.operation_statistics().num_toffoli_like / 64.0
    print(f"  64/64 REAL FULL-SCALE [4095, 4025, 71] DQI SHOTS EXACT PASS! mean_T={mean_t6a:.1f}")
    results["stage6a_11tof_chien"] = {
        "Q": int(c6a.num_qubits), "T": int(st6a.num_toffoli_like), "mean_T": mean_t6a,
        "bytes": len(buf.getvalue()), "sha256": sha6a, "verified_shots": 64, "errors": 0,
    }

    # -------------------------------------------------------------------------
    # STAGE 6b: FULL 4,095-PT 23-TOFFOLI/POS ZERO-FORNEY `gf2_phase_by_product`
    # -------------------------------------------------------------------------
    print("\n=== FULL-SCALE STAGE 6b: 4,095-PT 23-TOF ZERO-FORNEY CHIEN (m=4095, b=12) ===")
    t0 = time.time()
    b6b = km.CircuitBuilder()
    L2 = [b6b.create_quantum_register(12, name=f"L{i}") for i in range(35)]
    O2 = [b6b.create_quantum_register(12, name=f"O{i}") for i in range(35)]
    I2 = [b6b.create_quantum_register(12, name=f"I{i}") for i in range(35)]
    M2 = [b6b.create_classical_register(12, name=f"E{j}") for j in range(4095)]
    emit_zero_forney_23tof_chien(b6b, arith12.field, L2, O2, I2, M2, om_shift=0)
    c6b = b6b.finish_circuit()
    st6b = c6b.operation_statistics()
    buf2 = io.BytesIO()
    c6b.to_file(buf2, format="kmb")
    sha6b = hashlib.sha256(buf2.getvalue()).hexdigest()
    (out_dir / "fullscale_stage6b_23tof_chien.kmb").write_bytes(buf2.getvalue())
    print(f"  Built in {time.time()-t0:.2f}s | Q={c6b.num_qubits} (1260 IO + {c6b.num_qubits-1260} anc), "
          f"Tof={st6b.num_toffoli_like} (expected 94,185!), bytes={len(buf2.getvalue()):,}, sha256={sha6b[:16]}...")
    assert c6b.num_qubits == 1283 and st6b.num_toffoli_like == 94185

    sim6b = km.Simulator(batch_size=64, counting_operations=True, seed=23)
    sim6b.use_same_registers_as(c6b)
    L2_q = km.array([q for r in L2 for q in r])
    O2_q = km.array([q for r in O2 for q in r])
    I2_q = km.array([q for r in I2 for q in r])
    M2_b = km.array([bit for r in M2 for bit in r])
    sim6b.write_across_shots(L2_q, L_in_b)
    sim6b.write_across_shots(O2_q, to_bits(om_arr, 12))
    sim6b.write_across_shots(I2_q, to_bits(i_arr, 12))
    sim6b.write_across_shots(M2_b, to_bits(mbucs, 12))
    sim6b.do(c6b)
    anc6b = km.array([km.q(k) for k in range(1260, c6b.num_qubits)])
    assert not sim6b.read_across_shots(anc6b).any(), "Stage 6b ancilla junk!"
    assert np.array_equal(sim6b.read_phase_flipped_across_shots(), phases), "Stage 6b phase mismatch!"
    mean_t6b = sim6b.operation_statistics().num_toffoli_like / 64.0
    print(f"  64/64 REAL FULL-SCALE [4095, 4025, 71] DQI SHOTS EXACT PASS! mean_T={mean_t6b:.1f}")
    results["stage6b_23tof_chien"] = {
        "Q": int(c6b.num_qubits), "T": int(st6b.num_toffoli_like), "mean_T": mean_t6b,
        "bytes": len(buf2.getvalue()), "sha256": sha6b, "verified_shots": 64, "errors": 0,
    }

    # -------------------------------------------------------------------------
    # STAGE 1: FULL 18-STEP ORTHOGONAL-POLYNOMIAL CF (FWD + DELAYED-HMR + REV!)
    # -------------------------------------------------------------------------
    print("\n=== FULL-SCALE STAGE 1: 18-STEP DELAYED-HMR CF SOLVER ON S[0..35] ===")
    t0 = time.time()
    b1 = km.CircuitBuilder()
    S36 = [b1.create_quantum_register(12, name=f"S{i}") for i in range(36)]
    OUT_U1 = [b1.create_quantum_register(12, name=f"U{i}") for i in range(19)]
    h_work = list(S36)
    cf_st = cf_advance_linear(b1, arith12, h_work, ell=18)
    for r in range(19):
        b1.cx(cf_st["U"][r], OUT_U1[r])
    cf_retreat_linear(b1, arith12, h_work, cf_st)
    c1 = b1.finish_circuit()
    st1 = c1.operation_statistics()
    real_s1_q = int(c1.num_qubits) - 19 * 12
    print(f"  Built in {time.time()-t0:.2f}s | Stage-1 Solver Q(on 36 synds)={real_s1_q} "
          f"(+34 untouched S[36..69] = {real_s1_q + 408} Q total!!), "
          f"Tof(fwd+rev)={st1.num_toffoli_like:,} (~{st1.num_toffoli_like/2:,.0f} one-way!)")

    clean_synds = []
    rng2 = np.random.default_rng(999)
    while len(clean_synds) < 64:
        ss, _, _ = sample_shots(ProblemSpecDQI.benchmark_instance(num_shots=128), TAB, rng2, 128)
        for row in ss:
            S_l = [int(x) for x in row[:36]]
            U_c, V_c, ok = [1], [], True
            for j in range(18):
                d = 0
                for r, c_u in enumerate(U_c):
                    d ^= mul(c_u, S_l[j + r])
                if d == 0 or U_c[0] == 0:
                    ok = False
                    break
                if j == 0:
                    t_c = inv(d)
                    sp_c = mul(mul(t_c, t_c), S_l[1])
                    V_c, U_c = U_c, [sp_c, t_c]
                else:
                    e = 0
                    for r, c_u in enumerate(U_c):
                        e ^= mul(c_u, S_l[j + 1 + r])
                    t_c = inv(d)
                    sp_c = mul(mul(t_c, t_c), e)
                    ia = inv(U_c[j])
                    p_c = mul(t_c, ia)
                    q_c = mul(sp_c ^ mul(p_c, U_c[j - 1]), ia)
                    Un = list(V_c) + [sp_c, t_c]
                    for r in range(j):
                        Un[r] ^= mul(q_c, U_c[r])
                        if r >= 1:
                            Un[r] ^= mul(p_c, U_c[r - 1])
                    V_c, U_c = U_c, Un
            if ok:
                clean_synds.append((S_l, U_c))
                if len(clean_synds) == 64:
                    break

    S36_mat = np.array([x[0] for x in clean_synds], dtype=np.int64)
    U1_want = np.array([x[1] for x in clean_synds], dtype=np.int64)
    sim1 = km.Simulator(batch_size=64, counting_operations=True, seed=18)
    sim1.use_same_registers_as(c1)
    S36_q = km.array([q for r in S36 for q in r])
    U1_q = km.array([q for r in OUT_U1 for q in r])
    S36_in_b = to_bits(S36_mat, 12)
    sim1.write_across_shots(S36_q, S36_in_b)
    sim1.do(c1)
    assert np.array_equal(sim1.read_across_shots(S36_q), S36_in_b), "S[0..35] restore failed!"
    assert np.array_equal(sim1.read_across_shots(U1_q), to_bits(U1_want, 12)), "U1 mismatch!"
    anc1 = km.array([km.q(k) for k in range((36 + 19) * 12, c1.num_qubits)])
    assert not sim1.read_across_shots(anc1).any(), "Stage 1 ancilla junk!"
    assert not sim1.read_phase_flipped_across_shots().any(), "Stage 1 phase flip!"
    print(f"  64/64 REAL FULL-SCALE [4095, 4025, 71] STAGE-1 CF SHOTS EXACT PASS (0 junk, 0 phase err)!")
    results["stage1_cf18_delayed_hmr"] = {
        "Q_on_36_synds": real_s1_q, "Q_with_untouched_S36_69": real_s1_q + 408,
        "T_fwd_plus_rev": int(st1.num_toffoli_like), "verified_shots": 64, "errors": 0,
    }

    (out_dir / "fullscale_stages_receipts.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved full-scale stage receipts to fullscale_stages_receipts.json!")


if __name__ == "__main__":
    main()
