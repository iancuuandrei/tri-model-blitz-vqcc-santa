"""92-Toffoli Streamed 1/(A*B) Position-Phase Gadget for (U, V) Orthogonal-Polynomial DQI Decoders
(e.g. direct drop-in beating Island 3's 95-Toffoli/point Chien point block!).

Computes:
  |A, B, X> |0>^39  -->  (-1)^{[X == 0] * (c . bin(1 / (A * B)))} |A, B, X> |0>^39
where A = x_i U'(x_i), B = V(x_i), X = U(x_i), c = 12-bit classical mask.

Improvements over Island 3's 95-Toffoli block:
  1. Replaces 45-Toffoli GF(4096) mult with our 42-Toffoli CNOT-optimized P^1(GF(4))-CRT mult (-3 Tof/pt = -12,285 Tof!).
  2. Streams U = conj(P) * It rank-1 term by rank-1 term into 1 single qubit `t`, applying CZ(t, conj(D)) directly
     and erasing `t` with HMR + 1 CZ (-5 qubits at ZERO extra Toffolis!).
  3. Zero-Toffoli HMR + conditional Z/CZ erasure of ALL intermediates including D = A * B (bilinear degree 2 in A, B!).
Total: 11 (z=[X=0]) + 42 (D=A*B) + 15 (norm12) + 6 (norm6) + 3 (inv8) + 3 (z*I) + 12 (streamed U) = 92 Toffolis, 39 ancillas!
"""
import numpy as np
import kickmix as km
from collections import Counter
from verify_inverter_and_phase import (
    MOD12, TOWER_BASIS, TOWER_INV, MASK64_15, MASK8_6,
    gf_mul, gf_pow, gf2_mat_inv, mat_T_vec, mat_vec, bits, row, cx, lmap, linplace, tog, prod_asym, erase_deg2,
    m8, m64, inv8_fn, batch_bits,
)


def load_terms(path):
    terms = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                terms.append(tuple(int(x, 16) for x in p))
    return terms


def build_inv_prod_phase_92():
    """Inputs: A = q0..11, B = q12..23, X = q24..35.
    Ancillas (39): F(11) = q36..46 (z=46), D(12) = q47..58, P(6) = q59..64, H(3) = q65..67,
                   I(3) = q68..70, It(3) = q71..73, t = q74.
    Total qubits = 75 (36 input + 39 ancilla). Classical bits: b0..b11 = mask, b12 = scratch meas bit."""
    A = list(range(0, 12))
    B = list(range(12, 24))
    X = list(range(24, 36))
    F = list(range(36, 47))
    z_wire = F[-1]
    D = list(range(47, 59))
    P = list(range(59, 65))
    H = list(range(65, 68))
    I = list(range(68, 71))
    It = list(range(71, 74))
    t_wire = 74
    mb = 12

    # Load our 42-Toffoli P^1(GF(4))-CRT multiplier and map output masks DIRECTLY into TOWER_BASIS!
    # That way D = A * B is computed ALREADY IN TOWER BASIS (saving both entry & exit basis transforms on D!!)!
    raw_terms = load_terms("seed_gf12_42_gf4.txt")
    assert len(raw_terms) == 42
    tower_terms = [(u, v, mat_vec(TOWER_INV, w, 12)) for u, v, w in raw_terms]

    # Precompute bilinear multiplication in tower coords for exact 0-Toffoli erase_deg2 of D!
    def mul_to_tower(t24):
        a = t24 & 0xFFF
        b = t24 >> 12
        return mat_vec(TOWER_INV, gf_mul(a, b), 12)

    def norm12(t):
        a, b = t & 63, t >> 6
        return m64(a, a) ^ m64(a, b) ^ m64(8, m64(b, b))

    def norm6(t):
        a, b = t & 7, t >> 3
        return m8(a, a) ^ m8(a, b) ^ m8(b, b)

    conj6 = lambda x: (x ^ (x >> 3)) & 7

    g = []
    flip_X = [f"X q{q}" for q in X]

    # 1. z = [X == 0] (11 Toffolis)
    g += flip_X
    undo_F = []
    for a, b, q in zip(X[:1] + F[:-1], X[1:], F):
        g.append(f"CCX q{a} q{b} q{q}")
        undo_F[:0] = [f"HMR q{q} b{mb}", f"CZ q{a} q{b} if b{mb}"]

    # 2. D = A * B directly in TOWER_BASIS (42 Toffolis, 0 extra ancillas!)
    for u, v, w in tower_terms:
        g += tog(row(A, u), row(B, v), row(D, w))

    # 3. P = norm12(D) (15 Toffolis)
    g += lmap(D, P, norm12) + prod_asym(D[:6], D[6:], P, MASK64_15)

    # 4. H = norm6(P) (6 Toffolis)
    g += lmap(P, H, norm6) + prod_asym(P[:3], P[3:], H, MASK8_6)

    # 5. I = H^{-1} (3 Toffolis)
    g += lmap(H, I, inv8_fn)
    for i in range(3):
        for j in range(i):
            z = inv8_fn((1 << i) | (1 << j)) ^ inv8_fn(1 << i) ^ inv8_fn(1 << j)
            if z:
                g += tog([H[i]], [H[j]], row(I, z))

    # 6. It = z * I (3 Toffolis)
    for k in range(3):
        g.append(f"CCX q{z_wire} q{I[k]} q{It[k]}")

    # 7. STREAMED U = conj(P) * It into 1 single qubit `t_wire` (12 Toffolis, saves 5 qubits at 0 Tof!)
    # Recall: in tower basis, D = d0 + d1*w (d0, d1 in F_64), conj(D) = (d0 + d1) + d1*w.
    # For each bit j of D (0..11), let elem_conj_D(j) be the field element added to conj(D) when D[j] = 1:
    #   j in 0..5: conj(D) gets TOWER_BASIS[j] (since d0 contributes to d0+d1)
    #   j in 6..11: conj(D) gets TOWER_BASIS[j-6] ^ TOWER_BASIS[j] (since d1 contributes to both d0+d1 and d1*w!)
    conj_D_elems = [
        TOWER_BASIS[j] if j < 6 else (TOWER_BASIS[j - 6] ^ TOWER_BASIS[j])
        for j in range(12)
    ]
    for half in (0, 1):
        for u, v, w in MASK8_6:
            if half == 0:
                u_eff = sum((((conj6(1 << j) & u).bit_count() & 1) << j) for j in range(6))
                A_wires = row(P, u_eff)
                w_f64 = w  # in F_8 subset of F_64 (bits 0..2)
            else:
                A_wires = row(P[3:], u)
                w_f64 = w << 3  # v * F_8 part of F_64 (bits 3..5)
            B_wires = row(It, v)
            fold = [cx(q, A_wires[0]) for q in A_wires[1:]] + [cx(q, B_wires[0]) for q in B_wires[1:]]
            g += fold
            g.append(f"CCX q{A_wires[0]} q{B_wires[0]} q{t_wire}")
            u_elem = mat_vec(TOWER_BASIS[:6], w_f64, 6)
            for j, dq in enumerate(D):
                prod_val = gf_mul(conj_D_elems[j], u_elem)
                for k in bits(prod_val):
                    g.append(f"CZ q{t_wire} q{dq} if b{k}")
            g.append(f"HMR q{t_wire} b{mb}")
            g.append(f"CZ q{A_wires[0]} q{B_wires[0]} if b{mb}")
            g += fold[::-1]

    # 8. Zero-Toffoli reverse cleanup of It, I, H, P, D, F!
    for k in range(3):
        g += [f"HMR q{It[k]} b{mb}", f"CZ q{z_wire} q{I[k]} if b{mb}"]
    g += erase_deg2(H, I, inv8_fn, meas_bit=mb)
    g += erase_deg2(P, H, norm6, meas_bit=mb)
    g += erase_deg2(D, P, norm12, meas_bit=mb)
    # Erase D = A * B (purely bilinear between A and B -> ZERO Z gates, only CZ(A[i], B[j])!)
    for k, q in enumerate(D):
        g.append(f"HMR q{q} b{mb}")
        for i in range(12):
            for j in range(12):
                if (mul_to_tower((1 << i) | (1 << (12 + j))) >> k) & 1:
                    g.append(f"CZ q{A[i]} q{B[j]} if b{mb}")
    g += undo_F
    g += flip_X
    return g


def main():
    ops = build_inv_prod_phase_92()
    kmx = "\n".join(ops) + "\n"
    circ = km.Circuit(kmx)
    st = circ.operation_statistics()
    print(f"[INV_PROD_PHASE_92] Q={circ.num_qubits} (anc={circ.num_qubits-36}), bits={circ.num_bits}, "
          f"Tof={st.num_toffoli_like}, ops={st.num_instructions}, counts={dict(Counter(x.split()[0] for x in ops))}", flush=True)
    assert st.num_toffoli_like == 92 and circ.num_qubits == 75

    # Verify across 64 x 4,096 = 262,144 cases (all 4,096 A values incl. 0, random B incl. 0, X=0 and random X, unit+random masks!)
    inv_truth = np.array([gf_pow(x, 4094) for x in range(4096)], dtype=np.int32)
    rng = np.random.default_rng(20261225)
    sim = km.Simulator(batch_size=4096, seed=9292)
    q_in = [km.q(i) for i in range(36)]
    q_anc = [km.q(i) for i in range(36, circ.num_qubits)]
    cb = [km.b(i) for i in range(12)]
    A_arr = np.arange(4096, dtype=np.int32)
    for k in range(64):
        mask = rng.integers(0, 4096, 4096) if k >= 12 else np.full(4096, 1 << k)
        b_arr = rng.integers(0, 4096, 4096)
        b_arr[0] = 0
        b_arr[1] = 1
        x_arr = np.zeros(4096, dtype=np.int32) if k < 32 else rng.integers(0, 4096, 4096)
        expect = np.array([
            (int(xv) == 0) and ((int(inv_truth[gf_mul(int(av), int(bv))]) & int(mv)).bit_count() & 1) == 1
            for av, bv, xv, mv in zip(A_arr, b_arr, x_arr, mask)
        ], dtype=bool)
        data = np.vstack([batch_bits(A_arr), batch_bits(b_arr), batch_bits(x_arr)])
        sim.clear_for_shot()
        sim.write_across_shots(q_in, data)
        sim.write_across_shots(cb, batch_bits(mask))
        sim.do(circ)
        assert np.array_equal(data, sim.read_across_shots(q_in))
        assert not sim.read_across_shots(q_anc).any()
        assert np.array_equal(sim.read_phase_flipped_across_shots(), expect), f"Mismatch at batch {k}"

    circ.to_file("dqi_inv_prod_phase_92tof_39anc.kmb")
    print("  PASSED 262,144 cases (0 state errors, 0 ancilla errors, 0 phase errors)! Saved dqi_inv_prod_phase_92tof_39anc.kmb", flush=True)


if __name__ == "__main__":
    main()
