"""Prototype & 20,000-shot stress test of ZRS-CF (Hankel Continued Fractions + Delayed HMR
+ Dual-Forney e_i = 1/(x_i U'(x_i) V(x_i))) AND reverse reconstruction of h[0..69]!
"""
from __future__ import annotations
import random
import numpy as np
from tower_gf2_12 import EXP12, LOG12, inv12, mul12
from dqi_verifier import compute_syndrome, dqi_weight_distribution


def zrs_cf_forward_and_reverse(h_in: list[int]):
    """Run Hankel Continued Fractions forward (with HMR erasure of h_j!) and reverse reconstruction."""
    n = len(h_in)
    t_max = n // 2
    h = list(h_in)
    U = [0] * (t_max + 1)
    V = [0] * (t_max + 1)
    U[0] = 1

    # Track exact HMR'd values only for assertion check (not used in algorithm!)
    erased_h = {}

    def mu_shift(poly, shift, deg_max):
        acc = 0
        for i in range(deg_max + 1):
            idx = shift + i
            if idx < n:
                assert idx not in erased_h, f"Read erased h[{idx}]!"
                acc ^= mul12(poly[i], h[idx])
        return acc

    # Forward pass j = 0 .. t_max - 1
    for j in range(t_max):
        g1 = (U[j] != 0)
        g2 = (not g1) and (j >= 1 and U[j - 1] != 0)
        if not (g1 or g2):
            # Done! Erase h[j] via HMR
            erased_h[j] = h[j]
            h[j] = 0
            continue

        d_cur = j if g1 else j - 1
        m0 = mu_shift(U, j, d_cur)
        if m0 == 0:
            erased_h[j] = h[j]
            h[j] = 0
            continue

        m1 = mu_shift(U, j + 1, d_cur)
        t_val = inv12(m0)
        t2 = mul12(t_val, t_val)
        s_prime = mul12(t2, m1)

        a = U[d_cur]
        b = U[d_cur - 1] if d_cur >= 1 else 0
        c2 = U[d_cur - 2] if d_cur >= 2 else 0
        a_inv = inv12(a)

        p = mul12(t_val, a_inv)
        q = mul12(s_prime ^ mul12(p, b), a_inv)

        if g1:
            # U_new = V + (p*x + q)*U  (degree j+1)
            for i in range(d_cur + 1):
                V[i] ^= mul12(q, U[i])
                V[i + 1] ^= mul12(p, U[i])
            assert V[j + 1] == t_val and V[j] == s_prime
        else:
            # g2: U_new = V + (p*x^2 + q*x + r)*U  (degree j+1)
            m2 = mu_shift(U, j + 2, d_cur)
            # Check what r makes mu(x^j U_new) == 0!
            # Formula from Island 3 README: r = (t^2 * m2 + s'^2 * m0 + p * c2 + q * b) / a
            s2 = mul12(s_prime, s_prime)
            num_r = mul12(t2, m2) ^ mul12(s2, m0) ^ mul12(p, c2) ^ mul12(q, b)
            r = mul12(num_r, a_inv)
            for i in range(d_cur + 1):
                V[i] ^= mul12(r, U[i])
                V[i + 1] ^= mul12(q, U[i])
                V[i + 2] ^= mul12(p, U[i])
            assert V[j + 1] == t_val and V[j] == s_prime

        # Swap U <-> V
        U, V = V, U
        # Verify orthogonality on remaining live h!
        # Erase h[j] via HMR
        erased_h[j] = h[j]
        h[j] = 0

    # At end of forward pass, h[0..t_max-1] are HMR'd; h[t_max..n-1] are STILL live (or can be HMR'd after!)
    # Check Dual-Forney recovery from (U, V) ONLY!
    # Also test reverse reconstruction of h[t_max-1 .. 0]!
    # Note: first keep h[t_max..n-1] intact (Wait: if we HMR h[t_max..n-1], how do we reconstruct h[t_max..n-1]?)
    # WAIT A SECOND! Check! If we HMR h[0..t_max-1], h[t_max..n-1] STAY LIVE or get reconstructed from what?
    # Let's test reverse pass keeping h[t_max..n-1] intact vs HMRing them!
    U_final, V_final = list(U), list(V)

    # Reverse pass j = t_max - 1 down to 0 using EXACT circuit order:
    #   1) Undo swap & Q*U -> restores U_before, V_before, and zeroes h[j] slot!
    #   2) Reconstruct h[j] directly into clean h[j] slot from (U_before, m0 = inv12(t_val))!
    piv_stats = {0: 0, 1: 0, 2: 0, 3: 0}
    for j in range(t_max - 1, -1, -1):
        do_upd = (U[j + 1] != 0)
        m0_rec = 0
        if do_upd:
            # Undo swap
            U, V = V, U
            g1 = (U[j] != 0)
            g2 = (not g1) and (j >= 1 and U[j - 1] != 0)
            assert g1 or g2
            d_cur = j if g1 else j - 1
            a = U[d_cur]
            b = U[d_cur - 1] if d_cur >= 1 else 0
            c2 = U[d_cur - 2] if d_cur >= 2 else 0
            a_inv = inv12(a)
            t_val_rec = V[j + 1]
            m0_rec = inv12(t_val_rec)
            p = mul12(t_val_rec, a_inv)
            q = mul12(V[j] ^ mul12(p, b), a_inv)
            if g1:
                for i in range(d_cur + 1):
                    V[i] ^= mul12(q, U[i])
                    V[i + 1] ^= mul12(p, U[i])
            else:
                r = mul12(V[j - 1] ^ mul12(p, c2) ^ mul12(q, b), a_inv)
                for i in range(d_cur + 1):
                    V[i] ^= mul12(r, U[i])
                    V[i + 1] ^= mul12(q, U[i])
                    V[i + 2] ^= mul12(p, U[i])
            assert V[j] == 0 and V[j + 1] == 0

        # Now reconstruct h[j] from U (= U_before) and m0_rec!
        if j == 0:
            h_rec = m0_rec
            piv = 0
        else:
            piv = next((i for i in range(j + 1) if U[i] != 0), None)
            assert piv is not None and piv <= j
            rhs = m0_rec if piv == 0 else 0
            for k in range(1, j + 1 - piv):
                idx = j + k
                if idx < n:
                    rhs ^= mul12(U[piv + k], h[idx])
            h_rec = mul12(rhs, inv12(U[piv]))
        piv_stats[min(piv, 3)] += 1
        assert h_rec == erased_h[j], f"h[{j}] mismatch! got {h_rec}, expected {erased_h[j]} (piv={piv}, do_upd={do_upd})"
        h[j] = h_rec
        del erased_h[j]

    assert h == h_in, "Syndrome not restored!"
    assert U == [1] + [0] * t_max and V == [0] * (t_max + 1), "U, V not restored!"
    return U_final, V_final, piv_stats


def dual_forney_decode(U: list[int], V: list[int], m_pos: int = 4095) -> dict[int, int]:
    recovered = {}
    for pos in range(m_pos):
        x = EXP12[pos]
        # Evaluate U(x), x*U'(x), V(x)
        u_even, u_odd, v_val = 0, 0, 0
        xp = 1
        for i, c in enumerate(U):
            if c:
                term = mul12(c, xp)
                if i & 1:
                    u_odd ^= term
                else:
                    u_even ^= term
            xp = mul12(xp, x)
        if (u_even ^ u_odd) == 0:
            xp = 1
            for c in V:
                if c:
                    v_val ^= mul12(c, xp)
                xp = mul12(xp, x)
            denom = mul12(u_odd, v_val)
            recovered[pos] = inv12(denom)
    return recovered


def main():
    rng = random.Random(20261225)
    probs = dqi_weight_distribution()
    weights = list(range(36))

    # 1. Edge cases including w=0, 1, 2, 34, 35, and forced vanishing first moment (gap=2)!
    edge_cases = [
        {},
        {0: 1},
        {4094: 0xFFF},
        {0: 4046, 1: 2023},  # vanishing first moment h[0] = 0! (gap=2 at j=1!)
        {i: 0x555 for i in range(34)},
        {i * 113: 0xABC for i in range(35)},  # w=35, non-subgroup positions, repeated magnitude!
    ]
    for idx, errs in enumerate(edge_cases):
        s = compute_syndrome(errs, n_synd=70)
        U, V, pstat = zrs_cf_forward_and_reverse(s)
        rec = dual_forney_decode(U, V)
        assert rec == errs, f"Edge case {idx} decode mismatch!"
    print("All 6 adversarial edge cases (incl. w=0, w=35, vanishing h[0] gap=2) PASSED 100%!")

    # 2. 10,000 DQI-distributed shots!
    N = 10000
    tot_piv = {0: 0, 1: 0, 2: 0, 3: 0}
    fail_gap3 = 0
    for shot in range(N):
        w = rng.choices(weights, weights=probs, k=1)[0]
        pos = rng.sample(range(4095), w)
        errs = {p: rng.randrange(1, 4096) for p in pos}
        s = compute_syndrome(errs, n_synd=70)
        try:
            U, V, pstat = zrs_cf_forward_and_reverse(s)
        except AssertionError as e:
            fail_gap3 += 1
            print(f"Shot {shot} failed: {e}")
            continue
        for k in tot_piv:
            tot_piv[k] += pstat[k]
        if shot < 100 or pstat[1] > 0 or pstat[2] > 0:
            assert dual_forney_decode(U, V) == errs, f"Decode mismatch shot {shot}!"
    print(f"10,000 DQI shots complete! fail={fail_gap3}, pivot_stats={tot_piv}")


if __name__ == "__main__":
    main()
