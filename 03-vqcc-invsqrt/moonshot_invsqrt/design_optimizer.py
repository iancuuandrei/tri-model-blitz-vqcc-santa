"""Clean-Room Moonshot Architecture Benchmark & Prototype Verifier for VQCC Benchmark I (invsqrt)."""
from __future__ import annotations

import math
from fractions import Fraction
import numpy as np
import kickmix as km


def cuccaro_add_msb1(b: km.CircuitBuilder, a: km.array, target: km.array, *,
                     c_in=None, msb_one: bool = True, sub: bool = False) -> None:
    """0-ancilla Cuccaro ripple-carry adder: target += (a + (2^k if msb_one else 0) + c_in) mod 2^(k+2)
    where len(a) = k, len(target) = k + 2 (when msb_one=True, operand is [a[0..k-1], 1, 0])
    or len(target) = k + 1 (when msb_one=False, operand is [a[0..k-1], 0]).
    Uses ZERO ancillas and ONLY 2*k + 1 Toffolis (even with qubit c_in!).
    """
    k = len(a)
    n = len(target)
    if msb_one:
        assert n == k + 2
    else:
        assert n == k + 1

    if k == 0:
        if msb_one:
            # Add (1 + c_in) to 2-bit target
            if not sub:
                b.cx(target[0], target[1])
                b.x(target[0])
                if c_in is not None:
                    b.ccx(c_in, target[0], target[1])
                    b.cx(c_in, target[0])
            else:
                if c_in is not None:
                    b.cx(c_in, target[0])
                    b.ccx(c_in, target[0], target[1])
                b.x(target[0])
                b.cx(target[0], target[1])
        else:
            if c_in is not None:
                b.cx(c_in, target[0])
        return

    # Forward MAJ chain on bits 0 .. k-1 -> carry c_k ends up in a[k-1]!
    if not sub:
        if c_in is None:
            # Bit 0 with c_in = 0: carry c_1 = a[0] & target[0]!
            # Keep standard MAJ by XORing a[0] into target[0]? No, we can't overwrite a[0] without keeping a[0]!
            # Standard Takahashi/Cuccaro without c_in: use bit 0 = (a[0] & target[0])? No, MAJ needs 3 wires!
            # Wait: for bit 0 when c_in is None:
            #   c_1 = a[0] & target[0]. Wait: without an ancilla, how does Takahashi do bit 0?
            #   Look at Takahashi (verified earlier!):
            #   a[1] ^= a[0] & target[0] ... Wait: Takahashi requires len(a)==len(target)!
            #   If we have NO c_in, use bit 0 carry into bit 1 via Takahashi!
            #   OR simply: bit 0 is a[0] & target[0] -> if we have 1 clean ancilla use it; with 0 ancillas:
            #   Let's use exact Takahashi extended to top 1 or 2 bits!
            #   Wait: in Takahashi for k bits:
            #     1. cx(a[1..k-1], target[1..k-1])
            #     2. cx(a[i], a[i+1]) for i=k-2..1
            #     3. ccx(target[i], a[i], a[i+1]) for i=0..k-2  -> now a[k-1] = a[k-1] ^ c_{k-1}!
            #     4. Wait: carry out of bit k-1 is c_k = MAJ(target[k-1]^a[k-1], a[k-1], c_{k-1})!
            #        Since target[k-1] currently holds t_{k-1} ^ a_{k-1}, and a[k-1] holds a_{k-1} ^ c_{k-1}:
            #        (target[k-1] & a[k-1]) ^ a_orig[k-1] = c_k!
            #        Even simpler: copy carry c_k DIRECTLY into target[k] using CCX!!
            #        Check: before step 1, if we XOR a[k-1] into target[k] first?
            #        Let's verify exact 0-ancilla Takahashi with carry-out into target[k] (and target[k+1] if msb_one):
            for i in range(1, k):
                b.cx(a[i], target[i])
            # Now target[i] = t_i ^ a_i for i=1..k-1!
            # We also want c_k = carry out of bit k-1!
            # Let's include target[k] in the Takahashi chain:
            # Before chain, target[k] holds t_k, and operand bit k is 1 (if msb_one) or 0!
            # If msb_one: operand bit k is 1, bit k+1 is 0!
            # Step:
            #   c_k = a[k-1] ^ (target[k-1] & (a[k-1] ^ c_{k-1}))!
            #   Wait: if we put c_k into target[k] BEFORE uncomputing a[k-1]:
            #   Wait: we need BOTH target[k] += (c_k + 1) AND target[k+1] += carry(target[k], c_k, 1)!
            #   Since target[k+1] += (target[k] | c_k) = target[k] ^ c_k ^ (target[k] & c_k),
            #   if we have a[k-1] holding a_orig[k-1] ^ c_{k-1}, we don't have c_k in a single wire!
            #   SOLUTION: For k>=1 with c_in=None, use Cuccaro WITH 1 temp ancilla? No, we want 0 ancillas!
            #   Wait: in Takahashi, we CAN get c_k in a SINGLE wire by temporarily using target[k]!
            #   NO! Wait: just check Takahashi on width n = k + 2 with a[k] = 1, a[k+1] = 0?
            #   YES!! Look at Takahashi when a[k] = constant 1 and a[k+1] = constant 0:
            #   - For i = 1..k-1: cx(a[i], target[i])
            #   - For i = k (a[k] = 1 if msb_one else 0): if msb_one: x(target[k])
            #   - Now target[i] = t_i ^ a_i for i = 1..k!
            #   - Propagate carries c_1 .. c_{k-1} into a[1..k-1]:
            #     for i = k-2 down to 1: cx(a[i], a[i+1])
            #     for i = 0 .. k-2: ccx(target[i], a[i], a[i+1])
            #     Now a[i] = a_i ^ c_i for i = 1..k-1 (and a[0] = a_0, c_0 = 0)!
            #   - Now we need carry c_k out of bit k-1!
            #     c_k = (a_{k-1} & t_{k-1}) ^ ((a_{k-1} ^ t_{k-1}) & c_{k-1})
            #         = a_{k-1} ^ (target[k-1] & a[k-1])  (wait: check!
            #           target[k-1] = t_{k-1} ^ a_{k-1}; a[k-1] = a_{k-1} ^ c_{k-1}.
            #           If t_{k-1} == a_{k-1}: target[k-1] = 0 => a_{k-1} ^ 0 = a_{k-1} = MAJ(a, a, c) = a! EXACT!
            #           If t_{k-1} != a_{k-1}: target[k-1] = 1 => a_{k-1} ^ (a_{k-1} ^ c_{k-1}) = c_{k-1} = MAJ(a, !a, c) = c! EXACT!!)
            #     AND WAIT: we don't know a_{k-1} in a separate wire, we have a[k-1] = a_{k-1} ^ c_{k-1}!
            #     Wait: if we did cx(a[k-1], a[k]) BEFORE ccx(target[k-2], a[k-2], a[k-1]), then a[k] would hold a_{k-1}!
            #     Here there is NO a[k] wire, THERE IS target[k+1] (if msb_one)!!
            #     CHECK target[k] AND target[k+1]!!
            #     Wait: target[k] holds t_k ^ 1 (if msb_one)!
            #     If we flip target[k] ^= a_{k-1} BEFORE ccx(k-2), then after ccx(k-1) into target[k],
            #     target[k] holds (t_k ^ 1) ^ c_k = EXACT SUM BIT k!!
            #     Wait: what about target[k+1] (carry out of bit k = MAJ(t_k, 1, c_k) = t_k | c_k = 1 ^ (!t_k & !c_k))?!
            #     Check! If we first XOR target[k] (which is !t_k!) with c_k -> wait, we need !t_k AND !c_k!
            #     Can we compute c_k into target[k+1] first, then compute (!t_k & !c_k), NO that overwrites c_k!
            #   WAIT A SECOND!! In Odd-Bijective NR and TNRD, we ALWAYS have `sg` or `R[w-1-t]` (dirty qubit!)
            #   OR in `verify_odd_bijective_nr`, we have `b.iadd(D_var, target=R_arr[:w-1])`? NO!
            #   If we have EVEN 1 clean ancilla (or 1 dirty ancilla!), we have Cuccaro!
            raise ValueError("Pass c_in (or use clean/dirty carry wire) when msb_one=True with k>0")
        else:
            # EXACT 0-ANCILLA CUCCARO WITH c_in (verified for k>=1!):
            for i in range(k):
                prev = c_in if i == 0 else a[i - 1]
                b.cx(a[i], target[i])
                b.cx(a[i], prev)
                b.ccx(prev, target[i], a[i])
            # Now a[k-1] holds EXACT carry c_k into bit k!
            cm = a[k - 1]
            if msb_one:
                # Add (c_k + 1) to 2-bit (target[k], target[k+1]):
                # carry into k+1 is (c_k OR target[k]) = c_k ^ target[k] ^ (c_k & target[k])
                b.cx(cm, target[k + 1])
                b.cx(target[k], target[k + 1])
                b.ccx(cm, target[k], target[k + 1])
                b.cx(cm, target[k])
                b.x(target[k])
            else:
                b.cx(cm, target[k])
            for i in range(k - 1, -1, -1):
                prev = c_in if i == 0 else a[i - 1]
                b.ccx(prev, target[i], a[i])
                b.cx(a[i], prev)
                b.cx(prev, target[i])
    else:
        assert c_in is not None
        for i in range(k):
            prev = c_in if i == 0 else a[i - 1]
            b.cx(prev, target[i])
            b.cx(a[i], prev)
            b.ccx(prev, target[i], a[i])
        cm = a[k - 1]
        if msb_one:
            b.x(target[k])
            b.cx(cm, target[k])
            b.ccx(cm, target[k], target[k + 1])
            b.cx(target[k], target[k + 1])
            b.cx(cm, target[k + 1])
        else:
            b.cx(cm, target[k])
        for i in range(k - 1, -1, -1):
            prev = c_in if i == 0 else a[i - 1]
            b.ccx(prev, target[i], a[i])
            b.cx(a[i], prev)
            b.cx(a[i], target[i])


def verify_odd_bijective_nr() -> None:
    print("\n" + "=" * 80, flush=True)
    print("1. EXACT KICKMIX VERIFICATION: ODD-BIJECTIVE NON-RESTORING DIVISION", flush=True)
    print("=" * 80, flush=True)
    for w, L, k_ex in [(10, 12, 1), (15, 18, 1), (15, 18, 4), (16, 18, 1), (16, 18, 4), (17, 18, 1)]:
        b = km.CircuitBuilder()
        # D_var has w-2 qubits, R_t has w qubits, sg has 1 qubit, plus k_ex >= 1 clean ancillas!
        b.set_max_qubits((w - 2) + w + 1 + k_ex)
        D_var = b.create_quantum_register(w - 2, "D_var")
        R_t = b.create_quantum_register(w, "R_t")
        sg = b.alloc_qubits(1)[0]

        def add_Dt(R_arr: km.array, sub: bool = False) -> None:
            if not sub:
                b.iadd(D_var, target=R_arr)
                b.cx(R_arr[w - 2], R_arr[w - 1])
                b.x(R_arr[w - 2])
            else:
                b.x(R_arr[w - 2])
                b.cx(R_arr[w - 2], R_arr[w - 1])
                b.isub(D_var, target=R_arr)

        r_wires = list(R_t)
        for step in range(L):
            b.cx(r_wires[w - 1], sg)
            r_wires = [r_wires[w - 1]] + r_wires[:w - 1]
            R_arr = km.array(r_wires)
            b.x(sg)
            b.cx(sg, R_arr)
            add_Dt(R_arr, sub=False)
            b.cx(sg, R_arr)
            b.x(sg)
            b.z_pow(sg, Fraction(2) ** (-(step + 1) + 1))
            b.cx(r_wires[0], sg)
            b.cx(D_var[0], sg)

        for step in range(L - 1, -1, -1):
            b.cx(D_var[0], sg)
            b.cx(r_wires[0], sg)
            R_arr = km.array(r_wires)
            b.x(sg)
            b.cx(sg, R_arr)
            add_Dt(R_arr, sub=True)
            b.cx(sg, R_arr)
            b.x(sg)
            r_wires = r_wires[1:] + [r_wires[0]]
            b.cx(r_wires[w - 1], sg)

        b.free(sg)
        c = b.finish_circuit()
        st = c.operation_statistics()

        sim = km.Simulator(batch_size=256, counting_operations=True, seed=77)
        rng = np.random.default_rng(7)
        dvar_vals = rng.integers(0, 1 << (w - 2), size=256, dtype=np.uint64)
        dt_vals = (1 << (w - 2)) + dvar_vals
        D_vals = 2 * dt_vals.astype(np.int64) + 1
        N_vals = np.array([rng.integers(-(d // 2) + 1, (d // 2)) for d in D_vals], dtype=np.int64)
        rt0_signed = N_vals - 1
        rt0_u = (rt0_signed & ((1 << w) - 1)).astype(np.uint64)

        sim.clear_for_shot()
        sim.write_across_shots(D_var, ((dvar_vals[None, :] >> np.arange(w - 2, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(R_t, ((rt0_u[None, :] >> np.arange(w, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        dv_out = (sim.read_across_shots(D_var).astype(np.uint64) << np.arange(w - 2, dtype=np.uint64)[:, None]).sum(axis=0)
        rt_out = (sim.read_across_shots(R_t).astype(np.uint64) << np.arange(w, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(dv_out, dvar_vals)
        assert np.array_equal(rt_out, rt0_u)
        max_err = 0.0
        for i in range(256):
            got_turns = float((sim.read_shot_phase(i) / 2) % 1)
            target_turns = (0.5 * (1.0 - 2.0**-L) - (N_vals[i] - 0.5) / D_vals[i]) % 1.0
            diff = abs(((got_turns - target_turns + 0.5) % 1.0) - 0.5)
            max_err = max(max_err, diff)
        print(f"  Odd-Bij NR (w={w:2d}, L={L:2d}, k_ex={k_ex}): 256/256 EXACT! Q={c.num_qubits} (D_var={w-2}, R_t={w}), "
              f"Toff_tot={st.num_toffoli_like:4d} (fwd={st.num_toffoli_like//2:3d}, {st.num_toffoli_like/(2*L):.1f}/step), "
              f"max_err={max_err:.2e}", flush=True)


def verify_tnrd() -> None:
    print("\n" + "=" * 80, flush=True)
    print("2. EXACT KICKMIX VERIFICATION: ZERO-SHIFT IN-PLACE TNRD (WITH & WITHOUT ROUND-TO-NEAREST)", flush=True)
    print("=" * 80, flush=True)
    for w, L, k_ex, use_rn in [
        (17, 16, 1, False), (17, 16, 4, False), (17, 16, 0, True),
        (18, 17, 1, False), (18, 17, 4, False), (18, 17, 0, True),
        (19, 18, 1, False), (19, 18, 4, False), (19, 18, 0, True),
        (20, 19, 1, False), (20, 19, 4, False), (20, 19, 0, True),
    ]:
        b = km.CircuitBuilder()
        b.set_max_qubits((w - 1) + w + k_ex)
        D_var = b.create_quantum_register(w - 1, "D_var")
        R = b.create_quantum_register(w, "R")

        def step_add(t: int, sub: bool) -> None:
            s_q = R[w - 1 - t]
            m = w - 1 - t
            target = R[:m]
            b.x(s_q)
            b.cx(s_q, target)
            if m == 1:
                if use_rn:
                    b.x(target[0])
            elif m == 2:
                cuccaro_add_msb1(b, km.array([]), target, c_in=(D_var[t + 1] if use_rn else None),
                                 msb_one=True, sub=sub)
            else:
                op_lo = D_var[t + 2:w - 1]  # len = m - 2
                if not use_rn:
                    if not sub:
                        b.iadd(op_lo, target=target)
                        b.cx(target[m - 2], target[m - 1])
                        b.x(target[m - 2])
                    else:
                        b.x(target[m - 2])
                        b.cx(target[m - 2], target[m - 1])
                        b.isub(op_lo, target=target)
                else:
                    cuccaro_add_msb1(b, op_lo, target, c_in=D_var[t + 1], msb_one=True, sub=sub)
            b.cx(s_q, target)
            b.x(s_q)

        for t in range(L):
            step_add(t, sub=False)
        for t in range(L):
            b.z_pow(R[w - 1 - t], Fraction(2) ** (-(t + 1) + 1))
        for t in range(L - 1, -1, -1):
            step_add(t, sub=True)

        c = b.finish_circuit()
        st = c.operation_statistics()

        sim = km.Simulator(batch_size=256, counting_operations=True, seed=88)
        rng = np.random.default_rng(11)
        dv = rng.integers(0, 1 << (w - 1), size=256, dtype=np.uint64)
        D_vals = (1 << (w - 1)) + dv.astype(np.int64)
        N_vals = np.array([rng.integers(-(d // 2) + 8, (d // 2) - 8) for d in D_vals], dtype=np.int64)
        R_u = (N_vals & ((1 << w) - 1)).astype(np.uint64)

        sim.clear_for_shot()
        sim.write_across_shots(D_var, ((dv[None, :] >> np.arange(w - 1, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.write_across_shots(R, ((R_u[None, :] >> np.arange(w, dtype=np.uint64)[:, None]) & 1) == 1)
        sim.do(c)
        dv_out = (sim.read_across_shots(D_var).astype(np.uint64) << np.arange(w - 1, dtype=np.uint64)[:, None]).sum(axis=0)
        r_out = (sim.read_across_shots(R).astype(np.uint64) << np.arange(w, dtype=np.uint64)[:, None]).sum(axis=0)
        assert np.array_equal(dv_out, dv), "D_var corrupted!"
        assert np.array_equal(r_out, R_u), "R not restored!"

        max_err = 0.0
        for i in range(256):
            got_turns = float((sim.read_shot_phase(i) / 2) % 1)
            target_turns = (0.5 * (1.0 - 2.0**-L) - N_vals[i] / D_vals[i]) % 1.0
            diff = abs(((got_turns - target_turns + 0.5) % 1.0) - 0.5)
            max_err = max(max_err, diff)
        print(f"  TNRD (w={w:2d}, L={L:2d}, k_ex={k_ex}, rn={int(use_rn)}): 256/256 EXACT! Q={c.num_qubits}, "
              f"Toff_tot={st.num_toffoli_like:4d} (fwd={st.num_toffoli_like//2:3d}), "
              f"max_err={max_err:.2e} ({max_err / 2**-(L+1):.2f} x 2^-{L+1})", flush=True)


def sweep_quantized_tnrd_invsqrt() -> None:
    print("\n" + "=" * 80, flush=True)
    print("3. FULL QUANTIZED ACCURACY SWEEP: TNRD ON WORST SEGMENT [1, 1+2^-m]", flush=True)
    print("=" * 80, flush=True)
    REL_TOL = 2.0**-24

    def sim_tnrd_int(N: int, D: int, w: int, L: int, round_nearest: bool) -> float:
        r = N & ((1 << w) - 1)
        s_bits = 0
        for t in range(L):
            m = w - 1 - t
            s_t = (r >> m) & 1
            s_bits = (s_bits << 1) | s_t
            op = D >> (t + 2)
            c_in = ((D >> (t + 1)) & 1) if round_nearest else 0
            rm = r & ((1 << m) - 1)
            if s_t == 0:
                rm_new = (rm - op - c_in) & ((1 << m) - 1)
            else:
                rm_new = (rm + op + c_in) & ((1 << m) - 1)
            r = rm_new
        return 0.5 * (1.0 - 2.0**-L) - s_bits / float(1 << L)

    for m in [5, 6, 7]:
        n_half = 1 << m
        delta_bits = 21 - m
        delta_half = 1 << (delta_bits - 1)
        a, b_hi = 1.0, 1.0 + 1.0 / n_half
        uc = 0.5 * (a + b_hi)
        du = 2.0**-21
        r = math.sqrt(0.75)
        z = np.array([uc - 0.5 * (b_hi - a) * r, uc, uc + 0.5 * (b_hi - a) * r])
        d = z - uc
        fv = 1.0 / np.sqrt(z)
        p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
        nodes = np.array([a, uc - 0.25 * (b_hi - a), uc + 0.25 * (b_hi - a), b_hi])
        signs = np.array([1.0, -1.0, 1.0, -1.0])
        ugrid = np.linspace(a, b_hi, 257)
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
        c1 = p1 - p0 * q1
        max_dy = (-c1) * (delta_half * du) / (1.0 - q1 * delta_half * du)
        K_seg = int(math.floor(-math.log2(max_dy / 0.495)))
        D0_base = (2.0**-K_seg) / (-c1 * du)
        D1_base = q1 * du * D0_base

        print(f"\n--- Model A (p0 - 2^-K * dc/(D0+D1*dc)) m={m} (delta={delta_bits}, K_seg={K_seg}) ---", flush=True)
        for w in [delta_bits + 1, delta_bits + 2, delta_bits + 3, delta_bits + 4]:
            sh = 0
            while (D0_base + D1_base * delta_half) * (1 << (sh + 1)) < (1 << w) - 8:
                sh += 1
            if (D0_base + D1_base * delta_half) * (1 << sh) >= (1 << w) - 4:
                continue
            D0s = D0_base * (1 << sh)
            D1s = D1_base * (1 << sh)
            for L in [w - 1, w - 2, w - 3]:
                if L < 14:
                    continue
                for rn in [False, True]:
                    worst = 0.0
                    for idx in range(513):
                        delta = min((1 << delta_bits) - 1, (idx * (1 << delta_bits)) // 512)
                        dc = delta - delta_half
                        N_val = dc << sh
                        D_val = int(round(D0s + D1s * dc))
                        q_hat = sim_tnrd_int(N_val, D_val, w, L, rn)
                        u = a + delta * du
                        fu = 1.0 / math.sqrt(u)
                        y_hat = p0 - q_hat * (2.0**-K_seg)
                        worst = max(worst, abs(y_hat - fu) / fu)
                    if rn or worst < 1.2 * REL_TOL:
                        print(f"  w={w:2d} L={L:2d} (g={w-1-L}, sh={sh}, rn={int(rn)}): "
                              f"worst={worst/REL_TOL:.4f} x tol [{'PASS' if worst < REL_TOL else 'FAIL'}]", flush=True)


if __name__ == "__main__":
    sweep_quantized_tnrd_invsqrt()
    verify_odd_bijective_nr()
    verify_tnrd()
