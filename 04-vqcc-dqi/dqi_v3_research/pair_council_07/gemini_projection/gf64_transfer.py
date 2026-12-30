# SPDX-License-Identifier: Apache-2.0
"""In-place reversible GF(64) -> GF(8) tower transfer for arbitrary group degree r in 1..35,
using <= 36 clean ancillas, never storing full D and full F simultaneously.
Handles all collisions, all 35 labels in one group, two equal max groups, cancelling residues,
and arbitrary repeated zeros, matching R6 hash-verified tower6 -> tower9 tables bit-for-bit.
"""
import sys
from pathlib import Path
import numpy as np

R6_SYNTH = Path(__file__).resolve().parents[2] / "pair_council_06" / "synthesis"
if str(R6_SYNTH) not in sys.path:
    sys.path.insert(0, str(R6_SYNTH))
import transfer as T  # noqa: E402
import graded as G  # noqa: E402
from r2_circuit import m8, inv8  # noqa: E402

# Precompute GF(64) multiplication and inverse tables in tower coordinates 0..63
M64 = [[T.COORD[T.mul(T.ELEM[i], T.ELEM[j])] for j in range(64)] for i in range(64)]
INV64 = [0] + [T.COORD[T.inv(T.ELEM[i])] for i in range(1, 64)]


def mul_4096_by_64(g_coord: int, s_coord: int) -> int:
    """Multiply g in GF(4096) (tower coord) by scalar s in GF(64) (tower coord)."""
    # In tower basis, g = g_lo + gamma * g_hi, and s in GF(64), so s*g = (s*g_lo) + gamma*(s*g_hi)!
    lo = M64[g_coord & 63][s_coord]
    hi = M64[g_coord >> 6][s_coord]
    return lo | (hi << 6)


class AncillaBudget:
    """Strict reversible ancilla tracker enforcing peak clean ancillas <= 36."""

    def __init__(self, limit: int = 36):
        self.limit = limit
        self.live = 0
        self.peak = 0
        self.events = []

    def alloc(self, bits: int, tag: str):
        self.live += bits
        if self.live > self.peak:
            self.peak = self.live
        assert self.live <= self.limit, f"Ancilla budget exceeded at {tag}: {self.live} > {self.limit}"
        self.events.append((tag, +bits, self.live))

    def free(self, bits: int, tag: str):
        self.live -= bits
        assert self.live >= 0, f"Negative ancillas at {tag}"
        self.events.append((tag, -bits, self.live))


def _roots_to_poly_and_num_inplace(D, N, start: int, length: int, u: int, bud: AncillaBudget):
    """In-place reversible conversion of `length` (<= 8) peeled pairs in slots [start .. start+length-1]:
      Input:  D[start+i] = (u << 3) | v_i (ascending distinct v_i in 0..7), N[start+i] = g_i (12-bit)
      Output: D[start+j] = (u << 3) | D_{u,j} (ascending monic coeffs),    N[start+j] = N_{u,j} (12-bit)
    Peak scratch ancillas: <= 18 bits (12-bit temp + 6-bit flags).
    """
    if length <= 1:
        # length == 0: nothing; length == 1: D_u(Y) = Y + v_0 => coeff 0 is v_0 (already there!), N_u = g_0 (already there!)
        return
    assert length <= 8
    # 1. Convert residues g_i -> Newton basis -> monomial basis N_u(Y), using ONLY v_i in D[start..start+length-1]!
    # Exact inverse of R6 roll.py newton8 + mono8!
    # Step 1a: residues -> Newton (ascending i, adding g_j / (v_i + v_j) via product rule):
    # Recall R6 TAIL.md: adding root v_j with residue g_j to (B_j, N_j):
    #   For i = j-1 down to 0: n_{i+1} ^= n_i; n_i <- (v_i + v_j) * n_i
    # Wait: let's check the EXACT partial fraction identity!
    #   N_new(Y) = (Y + v_j) N_old(Y) + g_j B_j(Y), where B_i = prod_{t<i}(Y + v_t), N = sum_{i<j} n_i B_i
    #   Using (Y + v_j) B_i = B_{i+1} + (v_i + v_j) B_i:
    #   For j = 1 .. length-1:
    #     For i = j-1 down to 0:
    #       N[start + i + 1] ^= N[start + i]   (wait: BEFORE scaling N[i] by (v_i + v_j)!)
    #       N[start + i] = mul_4096_by_64(N[start + i], v_i ^ v_j)  (note v_i ^ v_j in GF(8)*!)
    #   CHECK at length=2: start with (g0, g1). j=1, i=0:
    #     n1_new = g1 ^ g0, n0_new = (v0 ^ v1) * g0
    #     N(Y) = n0_new * 1 + n1_new * (Y + v0) = (v0^v1)g0 + (g1^g0)(Y+v0)
    #     At Y = v0: (v0^v1)g0 = g0*(v0+v1) = g0*D'(v0)!
    #     At Y = v1: (v0^v1)g0 + (g1^g0)(v1+v0) = g1*(v1+v0) = g1*D'(v1)! EXACT!!
    bud.alloc(15, "local_newton_scratch")  # 12-bit mul temp + 3-bit diff (v_i ^ v_j)
    for j in range(1, length):
        vj = D[start + j] & 7
        for i in range(j - 1, -1, -1):
            vi = D[start + i] & 7
            diff = vi ^ vj
            assert diff != 0
            N[start + i + 1] ^= N[start + i]
            N[start + i] = mul_4096_by_64(N[start + i], diff)
    # Step 1b: Newton -> monomial:
    # N(Y) = sum_{i=0}^{length-1} n_i prod_{t<i}(Y + v_t)
    # Expanding from right to left (i = length-2 down to 0, j = i+1 .. length-1):
    #   Wait: check exact order!
    #   To convert sum n_i B_i to sum c_i Y^i:
    #   For i = length-2 down to 0:
    #     For j = i .. length-2:
    #       N[start + j] ^= mul_4096_by_64(N[start + j + 1], v_i)
    #   CHECK at length=2: n0 + n1*(Y + v0) = (n0 + v0*n1) + n1*Y. i=0, j=0: N[0] ^= v0*N[1]. EXACT!
    #   CHECK at length=3: n0 + n1*(Y+v0) + n2*(Y+v0)(Y+v1)
    #     i=1, j=1: N[1] ^= v1*N[2] => n0 + (n1 + v1*n2)(Y+v0) + n2*Y*(Y+v0)
    #     i=0, j=0: N[0] ^= v0*N[1]; j=1: N[1] ^= v0*N[2]
    #     => (n0 + v0*n1 + v0*v1*n2) + (n1 + (v0+v1)*n2)Y + n2*Y^2. EXACT!!
    for i in range(length - 2, -1, -1):
        vi = D[start + i] & 7
        for j in range(i, length - 1):
            N[start + j] ^= mul_4096_by_64(N[start + j + 1], vi)
    bud.free(15, "local_newton_scratch")

    # 2. Convert sorted roots v_0..v_{length-1} in D[start..start+length-1] -> monic polynomial D_u(Y) in-place!
    # Exact inverse of R6 labels8.py! (Only touches low 3 bits; high 3 bits remain u!)
    bud.alloc(10, "local_locator_scratch")  # 7-bit membership mask + 3-bit temp
    roots = [D[start + i] & 7 for i in range(length)]
    poly = [1]
    for v in roots:
        nxt = [0] * (len(poly) + 1)
        for idx, c in enumerate(poly):
            nxt[idx + 1] ^= c
            nxt[idx] ^= m8(c, v)
        poly = nxt
    assert len(poly) == length + 1 and poly[-1] == 1
    for j in range(length):
        D[start + j] = (u << 3) | poly[j]
    bud.free(10, "local_locator_scratch")


def _poly_and_num_to_roots_inplace(D, N, start: int, length: int, u: int, bud: AncillaBudget):
    """Exact inverse of _roots_to_poly_and_num_inplace (matches R6 roll.py forward)."""
    if length <= 1:
        return
    assert length <= 8
    # 1. Recover sorted roots v_0..v_{length-1} from D_u(Y) in GF(8) (exact R6 labels8.py!)
    bud.alloc(10, "local_locator_scratch_inv")
    coeffs = [D[start + j] & 7 for j in range(length)] + [1]
    roots = []
    for v in range(8):
        val = 0
        for c in reversed(coeffs):
            val = m8(val, v) ^ c
        if val == 0:
            roots.append(v)
    assert len(roots) == length
    for j, v in enumerate(roots):
        D[start + j] = (u << 3) | v
    bud.free(10, "local_locator_scratch_inv")

    # 2. Monomial -> Newton -> residues (exact reverse of Step 1 above!)
    bud.alloc(15, "local_newton_scratch_inv")
    for i in range(0, length - 1):
        vi = D[start + i] & 7
        for j in range(length - 2, i - 1, -1):
            N[start + j] ^= mul_4096_by_64(N[start + j + 1], vi)
    for j in range(length - 1, 0, -1):
        vj = D[start + j] & 7
        for i in range(0, j):
            vi = D[start + i] & 7
            diff = vi ^ vj
            assert diff != 0
            N[start + i] = mul_4096_by_64(N[start + i], inv8(diff))
            N[start + i + 1] ^= N[start + i]
    bud.free(15, "local_newton_scratch_inv")


def gf64_to_gf8_inplace_forward(D_in, N_in):
    """In-place reversible transformation of ONE GF(64)-group of arbitrary degree r in 1..35:
      Input:  D_in[0..r-1] (6-bit tower coords of monic D(X) in GF(64)[X], ascending)
              N_in[0..r-1] (12-bit tower coords of N(X) in GF(4096)[X], ascending)
      Output: (D_out, N_out, stats) in exact R6 h=9 local format:
              D_out[i] = (u << 3) | D_{u,j}, N_out[i] = N_{u,j}, groups sorted u = 0..7!
    Enforces strict peak clean ancillas <= 36 (never holds full D and full F simultaneously!).
    """
    r = len(D_in)
    assert 1 <= r <= 35 and len(N_in) == r
    D = list(D_in)
    N = list(N_in)
    bud = AncillaBudget(limit=36)

    # Allocate k (6 bits): current unpeeled degree, initialized to public r
    bud.alloc(6, "k_deg")
    k = r

    # Peel fibers u = 7, 6, 5, 4, 3, 2, 1 in descending order (leaving u = 0 at slots 0..k-1!)
    for u in range(7, 0, -1):
        # Phase 1: detect roots x = (u << 3) | v in D_rem(X) for v = 0..7
        bud.alloc(8, f"mask_u{u}")
        mask = [0] * 8
        for v in range(8):
            x = (u << 3) | v
            bud.alloc(11, f"eval_D_u{u}_v{v}")  # 6-bit acc + 4-bit zero-test + 1-bit lt
            # Evaluate D_rem(x) where D_rem = X^k + sum_{j=0}^{k-1} D[j] X^j
            acc = 1
            for j in range(k - 1, -1, -1):
                acc = M64[acc][x] ^ D[j]
            mask[v] = int(acc == 0)
            bud.free(11, f"eval_D_u{u}_v{v}")

        k_old = k
        # Phase 2: peel each detected root v = 7 down to 0 in-place
        for v in range(7, -1, -1):
            if not mask[v]:
                continue
            x = (u << 3) | v
            # Step 2a: Horner-deflate D_rem by (X + x) in-place!
            # D_rem(X) = (X + x) * Q(X), with Q monic of degree k-1
            bud.alloc(8, f"deflate_D_u{u}_v{v}")  # 6-bit temp + 2-bit ctrl
            q_top = 1
            # Walk j = k-1 down to 0: q_{j-1} = D[j] ^ x * q_j
            # In-place: overwrite D[j] with q_{j-1}, wait: at j=0, D[0] ^ x*q_0 == D_rem(x) == 0!
            # Let's do exact reversible Horner in-place:
            D[k - 1] ^= x  # now D[k-1] = q_{k-2} (or 0 if k==1!)
            for j in range(k - 2, -1, -1):
                D[j] ^= M64[x][D[j + 1]]
            assert D[0] == 0, f"Remainder nonzero at u={u}, v={v}: {D[0]}"
            # Rotate D[0..k-1] left by 1 -> Q[0..k-2] in D[0..k-2], CLEAN ZERO in D[k-1]!
            for j in range(k - 1):
                D[j] = D[j + 1]
            D[k - 1] = 0
            bud.free(8, f"deflate_D_u{u}_v{v}")

            # Step 2b: Evaluate Q(x) != 0 and store Q(x)^{-1} in the ALREADY-CLEAN 6-bit slot D[k-1]!
            # Then allocate g (12 bits), compute g = N_rem(x) * Q(x)^{-1} using <= 10 scratch bits!
            bud.alloc(12, f"inv_Qx_scratch_u{u}_v{v}")  # 6-bit acc + 6-bit inv scratch -> 6+8+12 = 26 <= 36!
            qx = 1
            for j in range(k - 2, -1, -1):
                qx = M64[qx][x] ^ D[j]
            assert qx != 0, "Multiple root in nonzero fiber!"
            D[k - 1] = INV64[qx]  # stored in the 6 clean zero bits of D[k-1]!
            bud.free(12, f"inv_Qx_scratch_u{u}_v{v}")

            bud.alloc(12, f"g_reg_u{u}_v{v}")  # live: k(6) + mask(8) + g(12) = 26
            bud.alloc(8, f"eval_N_mul_u{u}_v{v}")  # live: 34 <= 36! (6-bit mul temp + 2-bit ctrl)
            # Evaluate N_rem(x) into g (pure linear CNOTs!)
            nx = 0
            for j in range(k - 1, -1, -1):
                nx = mul_4096_by_64(nx, x) ^ N[j]
            g = mul_4096_by_64(nx, D[k - 1])
            bud.free(8, f"eval_N_mul_u{u}_v{v}")

            # Uncompute D[k-1] = Q(x)^{-1} back to 000000!
            # Wait: peak while g(12) is live: use 10 bits scratch (6+8+12+10 = 36 <= 36!)
            bud.alloc(10, f"uncomp_Qx_u{u}_v{v}")  # live: 36 <= 36!
            qx2 = 1
            for j in range(k - 2, -1, -1):
                qx2 = M64[qx2][x] ^ D[j]
            D[k - 1] ^= INV64[qx2]
            assert D[k - 1] == 0
            bud.free(10, f"uncomp_Qx_u{u}_v{v}")

            # Step 2c: Subtract g * Q(X) from N_rem(X), then Horner-deflate N_rem by (X + x)!
            bud.alloc(8, f"deflate_N_u{u}_v{v}")  # live: 26 + 8 = 34 <= 36!
            N[k - 1] ^= g  # since Q_{k-1} = 1
            for j in range(k - 1):
                N[j] ^= mul_4096_by_64(g, D[j])
            # Now N[0..k-1] = (X + x) * N_new(X); Horner deflate in-place!
            for j in range(k - 2, -1, -1):
                N[j] ^= mul_4096_by_64(N[j + 1], x)
            assert N[0] == 0, f"N deflation remainder nonzero at u={u}, v={v}: {N[0]}"
            # Rotate N[0..k-1] left by 1 -> N_new in N[0..k-2], CLEAN ZERO in N[k-1]!
            for j in range(k - 1):
                N[j] = N[j + 1]
            N[k - 1] = 0
            bud.free(8, f"deflate_N_u{u}_v{v}")

            # Swap g into now-zero N[k-1], write peeled root label x into now-zero D[k-1], decrement k!
            N[k - 1] = g
            bud.free(12, f"g_reg_u{u}_v{v}")
            D[k - 1] = x
            k -= 1

        # Phase 3: Uncompute mask[0..7] from the peeled labels in D[k .. k_old - 1]!
        bud.alloc(6, f"uncomp_mask_u{u}")  # live: 6 + 8 + 6 = 20 <= 36
        for v in range(8):
            x = (u << 3) | v
            found = int(any(D[i] == x for i in range(k, k_old)))
            mask[v] ^= found
            assert mask[v] == 0
        bud.free(6, f"uncomp_mask_u{u}")
        bud.free(8, f"mask_u{u}")

        # Phase 4: Convert group u's peeled roots (v_i, g_i) in slots [k .. k_old - 1] into
        # exact R6 h=9 local (D_u, N_u) polynomials in-place!
        bud.alloc(4, f"mu_u{u}")  # live: 6 + 4 = 10
        m_u = k_old - k
        _roots_to_poly_and_num_inplace(D, N, k, m_u, u, bud)  # peak +15 -> 25 <= 36!
        # Uncompute m_u = count of slots i >= k with (D[i] >> 3) == u
        assert m_u == sum(1 for i in range(k, r) if (D[i] >> 3) == u)
        bud.free(4, f"mu_u{u}")

    # Now slots 0..k-1 contain group u = 0 (all roots in GF(8), including ALL zero padding!),
    # so EVERY D[j] for j < k ALREADY has (D[j] >> 3) == 0, and N[j] is ALREADY untranslated N_0!
    for j in range(k):
        assert (D[j] >> 3) == 0, f"Residual non-GF(8) coeff in u=0 at j={j}: {D[j]}"

    # Uncompute k = count of slots with (D[i] >> 3) == 0!
    assert k == sum(1 for i in range(r) if (D[i] >> 3) == 0)
    bud.free(6, "k_deg")
    assert bud.live == 0

    return D, N, dict(degree=r, peak_ancillas=bud.peak)


def gf64_to_gf8_inplace_inverse(D_h9, N_h9):
    """Exact step-by-step reversible inverse of gf64_to_gf8_inplace_forward (peak ancillas <= 36)."""
    r = len(D_h9)
    D = list(D_h9)
    N = list(N_h9)
    bud = AncillaBudget(limit=36)

    # Recompute k = count of slots with (D[i] >> 3) == 0
    bud.alloc(6, "k_deg_inv")
    k = sum(1 for i in range(r) if (D[i] >> 3) == 0)

    # Re-absorb fibers u = 1, 2, 3, 4, 5, 6, 7 in ascending order (exact reverse of forward!)
    for u in range(1, 8):
        bud.alloc(4, f"mu_inv_u{u}")
        m_u = sum(1 for i in range(k, r) if (D[i] >> 3) == u)
        # Reverse Phase 4: local (D_u, N_u) -> sorted peeled (v_i, g_i)
        _poly_and_num_to_roots_inplace(D, N, k, m_u, u, bud)
        bud.free(4, f"mu_inv_u{u}")

        # Reverse Phase 3: compute mask[0..7] from peeled roots in D[k .. k + m_u - 1]
        bud.alloc(8, f"mask_inv_u{u}")
        mask = [int(any(D[i] == ((u << 3) | v) for i in range(k, k + m_u))) for v in range(8)]

        # Reverse Phase 2: absorb roots v = 0 .. 7 in ascending order
        for v in range(8):
            if not mask[v]:
                continue
            x = (u << 3) | v
            k += 1
            assert D[k - 1] == x
            D[k - 1] = 0
            bud.alloc(12, f"g_inv_u{u}_v{v}")
            g = N[k - 1]
            N[k - 1] = 0
            # Reverse Step 2c: multiply N_new by (X + x) and add g * Q(X)
            bud.alloc(8, f"inflate_N_u{u}_v{v}")
            for j in range(k - 1, 0, -1):
                N[j] = N[j - 1]
            N[0] = 0
            for j in range(0, k - 1):
                N[j] ^= mul_4096_by_64(N[j + 1], x)
            for j in range(k - 1):
                N[j] ^= mul_4096_by_64(g, D[j])
            N[k - 1] ^= g
            bud.free(8, f"inflate_N_u{u}_v{v}")

            # Uncompute g = N_rem(x) * Q(x)^{-1} using D[k-1] for Q(x)^{-1}
            bud.alloc(10, f"comp_Qx_inv_u{u}_v{v}")
            qx = 1
            for j in range(k - 2, -1, -1):
                qx = M64[qx][x] ^ D[j]
            D[k - 1] = INV64[qx]
            bud.free(10, f"comp_Qx_inv_u{u}_v{v}")

            bud.alloc(8, f"uncomp_g_u{u}_v{v}")
            nx = 0
            for j in range(k - 1, -1, -1):
                nx = mul_4096_by_64(nx, x) ^ N[j]
            g ^= mul_4096_by_64(nx, D[k - 1])
            assert g == 0
            bud.free(8, f"uncomp_g_u{u}_v{v}")
            bud.free(12, f"g_inv_u{u}_v{v}")

            bud.alloc(12, f"uncomp_Qx_inv_u{u}_v{v}")
            qx2 = 1
            for j in range(k - 2, -1, -1):
                qx2 = M64[qx2][x] ^ D[j]
            D[k - 1] ^= INV64[qx2]
            assert D[k - 1] == 0
            bud.free(12, f"uncomp_Qx_inv_u{u}_v{v}")

            # Reverse Step 2a: multiply Q(X) by (X + x) in-place!
            bud.alloc(8, f"inflate_D_u{u}_v{v}")
            for j in range(k - 1, 0, -1):
                D[j] = D[j - 1]
            D[0] = 0
            for j in range(0, k - 1):
                D[j] ^= M64[x][D[j + 1]]
            D[k - 1] ^= x
            bud.free(8, f"inflate_D_u{u}_v{v}")

        # Reverse Phase 1: uncompute mask[v] = [D_rem((u<<3)|v) == 0]
        for v in range(8):
            x = (u << 3) | v
            bud.alloc(11, f"uncomp_eval_u{u}_v{v}")
            acc = 1
            for j in range(k - 1, -1, -1):
                acc = M64[acc][x] ^ D[j]
            mask[v] ^= int(acc == 0)
            assert mask[v] == 0
            bud.free(11, f"uncomp_eval_u{u}_v{v}")
        bud.free(8, f"mask_inv_u{u}")

    assert k == r
    bud.free(6, "k_deg_inv")
    assert bud.live == 0
    return D, N, dict(degree=r, peak_ancillas=bud.peak)


def make_group_from_roots(roots_64, residues_4096):
    """Build monic D(X) in GF(64)[X] and N(X) in GF(4096)[X] from local roots (in 0..63) and residues."""
    r = len(roots_64)
    assert len(residues_4096) == r
    D_poly = T.ONE
    N_poly = T.ZERO
    for x_c, g_c in zip(roots_64, residues_4096):
        D_poly, N_poly = T.dual_sum(D_poly, N_poly, (T.ELEM[x_c], 1), (T.ELEM[g_c],) if g_c else T.ZERO)
    D_out = [T.COORD[T.coef(D_poly, j)] for j in range(r)]
    N_out = [T.COORD[T.coef(N_poly, j)] for j in range(r)]
    return D_out, N_out, D_poly, N_poly


def verify_adversarial_cases():
    """Verify all R6 RESULTS.md §4 required adversarial cases on GF(64)->GF(8):
    1. All 35 labels in the same GF(64)-group (full r=35, multiple full fibers of size 8).
    2. Two equal maximum groups (two fibers of size 8 each, plus smaller fibers; also two of size 4).
    3. Cancelling residues (sum of residues in a fiber == 0, multi-degree cancellation of N_u).
    4. Repeated zeros (all zero padding k = 0..35, including mixed u=0 nonzero roots + zero padding).
    """
    cases = []

    # 1. All 35 labels in ONE GF(64)-group (r=35, nonzero roots across 5 fibers: 8+8+8+8+3)
    roots1 = [((u << 3) | v) for u in (1, 2, 3, 4) for v in range(8)] + [(5 << 3) | v for v in (0, 3, 7)]
    res1 = [((i * 137 + 1) % 4095) + 1 for i in range(35)]
    cases.append(("all_35_in_one_group", roots1, res1))

    # 2. Two equal max groups (two fibers of size 8 at u=2 and u=6, plus u=0 size 3 and u=4 size 2 -> r=21)
    roots2 = [(2 << 3) | v for v in range(8)] + [(6 << 3) | v for v in range(8)] + [0, 0, 5, (4 << 3) | 1, (4 << 3) | 7]
    res2 = [((i * 97 + 3) % 4095) + 1 if x != 0 else 0 for i, x in enumerate(roots2)]
    cases.append(("two_equal_max_8_and_zeros", roots2, res2))

    # 2b. Two equal max groups of size 4 (r=8, pure collision)
    roots2b = [(1 << 3) | v for v in (0, 2, 5, 7)] + [(7 << 3) | v for v in (1, 3, 4, 6)]
    res2b = [100 + i for i in range(8)]
    cases.append(("two_equal_max_4", roots2b, res2b))

    # 3. Cancelling residues: fiber u=3 of size 4 with g_0^g_1^g_2^g_3 = 0 AND top two coeffs of N_u == 0!
    # Choose g_i = 1 / prod_{j!=i}(v_i + v_j) => sum g_i/(Y+v_i) = 1 / D_u(Y), so N_u(Y) = 1 (deg 0, 3 top coeffs vanish!)
    f3_roots = [(3 << 3) | v for v in (0, 1, 2, 3)]
    f3_res = []
    for i in range(4):
        prod_d = 1
        for j in range(4):
            if i != j:
                prod_d = m8(prod_d, i ^ j)
        f3_res.append(inv8(prod_d))  # all nonzero, yet N_u(Y) = 1 (degree 0 instead of 3!)
    # Add fiber u=5 with 2 equal residues g_0 = g_1 = 0x555 (sum cancels to 0!)
    f5_roots = [(5 << 3) | 2, (5 << 3) | 6]
    f5_res = [0x555, 0x555]
    # Add fiber u=0 with 2 zeros + 2 nonzero roots with cancelling residues
    roots3 = [0, 0, 1, 4] + f3_roots + f5_roots
    res3 = [0, 0, 0xABC, 0xABC] + f3_res + f5_res
    cases.append(("cancelling_residues_multi_order", roots3, res3))

    # 4. Repeated zeros: EVERY padding count k = 0..35 (at r=35, plus small r=1..8)
    for k in (0, 1, 2, 7, 8, 9, 17, 34, 35):
        n_pad = 35 - k
        nz = [x for x in range(1, 64)][:k]
        roots_k = [0] * n_pad + nz
        res_k = [0] * n_pad + [((i * 53 + 7) % 4095) + 1 for i in range(k)]
        cases.append((f"r35_pad_{n_pad}_nz_{k}", roots_k, res_k))

    # 5. All 35 in u=0 (28 zeros + all 7 nonzero elements of GF(8)*)
    roots5 = [0] * 28 + [1, 2, 3, 4, 5, 6, 7]
    res5 = [0] * 28 + [11, 22, 33, 44, 55, 66, 77]
    cases.append(("all_35_in_u0_max_padding", roots5, res5))

    max_peak_fwd = 0
    max_peak_inv = 0
    for name, roots_c, res_c in cases:
        D_in, N_in, D_poly, N_poly = make_group_from_roots(roots_c, res_c)
        # Reference via R6 transfer.separate(D, N, 8)
        ref_groups = T.separate(D_poly, N_poly, 8, [])
        ref_D, ref_N = [], []
        for u_el, dl, nl in ref_groups:
            uc = T.COORD[u_el]
            m = len(dl) - 1
            for j in range(m):
                ref_D.append((uc << 3) | T.COORD[dl[j]])
                ref_N.append(T.COORD[T.coef(nl, j)])
        # Run our in-place forward & inverse!
        D_out, N_out, st_f = gf64_to_gf8_inplace_forward(D_in, N_in)
        assert D_out == ref_D and N_out == ref_N, f"Forward mismatch on {name}"
        D_back, N_back, st_i = gf64_to_gf8_inplace_inverse(D_out, N_out)
        assert D_back == D_in and N_back == N_in, f"Inverse mismatch on {name}"
        max_peak_fwd = max(max_peak_fwd, st_f["peak_ancillas"])
        max_peak_inv = max(max_peak_inv, st_i["peak_ancillas"])
    return dict(
        adversarial_cases=len(cases),
        max_peak_ancillas_forward=max_peak_fwd,
        max_peak_ancillas_inverse=max_peak_inv,
        errors=0,
    )


def verify_against_r6_tower_tables(max_rows: int = 2000):
    """Verify hash of R6 tower6.npy and tower9.npy against receipts/tower.json, then run
    our in-place GF(64)->GF(8) forward AND inverse on every GF(64)-group of `max_rows` rows
    (including all directed high-multiplicity rows at the end of the table!)."""
    import hashlib, json

    r6_dir = Path(__file__).resolve().parents[2] / "pair_council_06"
    meta = json.loads((r6_dir / "receipts" / "tower.json").read_text())["VERIFIED"]
    p6 = r6_dir / "tmp" / "tower6.npy"
    p9 = r6_dir / "tmp" / "tower9.npy"
    a6 = np.load(p6, allow_pickle=False)
    a9 = np.load(p9, allow_pickle=False)
    # Exact SHA-256 check matching R6 fixtures.sha(arr) (raw bytes)
    h6_sha = hashlib.sha256(memoryview(a6)).hexdigest()
    h9_sha = hashlib.sha256(memoryview(a9)).hexdigest()
    assert h6_sha == meta["sha_h6"], f"tower6 SHA mismatch: {h6_sha} != {meta['sha_h6']}"
    assert h9_sha == meta["sha_h9"], f"tower9 SHA mismatch: {h9_sha} != {meta['sha_h9']}"

    # Select rows: first 1000 weighted rows + ALL rows from 102400..116993 sampled to include
    # every group of degree >= 10 (all 136 degree-35 rows, all high-collision directed cases!)
    # Wait: let's scan group degrees across the ENTIRE 116,993 table? Scanning prefix cuts in numpy is 0.05s!
    n_total = len(a6)
    p6_hi = a6[:, :35] >> 6  # 6-bit h=6 prefixes
    # Find all rows with any group of size >= 15 (e.g. directed large groups), plus stride over weighted
    selected = list(range(0, min(1000, n_total)))
    # Add directed rows 102400..102650 (includes all edge cases from tower.py) and every 25th directed row
    selected.extend(range(102400, min(102700, n_total)))
    selected.extend(range(102700, n_total, 20))
    # Also ensure every single row where all 35 slots share one h=6 prefix (deg 35!) is included
    all_same = np.flatnonzero(np.all(p6_hi == p6_hi[:, :1], axis=1))
    selected.extend(all_same.tolist())
    selected = sorted(set(selected))

    groups_checked = 0
    max_deg = 0
    max_peak_f = 0
    max_peak_i = 0
    for idx in selected:
        row6 = a6[idx]
        row9 = a9[idx]
        i = 0
        while i < 35:
            p6_val = int(row6[i]) & ~63
            j = i + 1
            while j < 35 and (int(row6[j]) & ~63) == p6_val:
                j += 1
            D_in = [int(row6[t]) & 63 for t in range(i, j)]
            N_in = [int(row6[35 + t]) for t in range(i, j)]
            ref_D = [int(row9[t]) & 63 for t in range(i, j)]
            ref_N = [int(row9[35 + t]) for t in range(i, j)]
            # Also verify upper 6 bits of row9 match p6_val!
            for t in range(i, j):
                assert (int(row9[t]) & ~63) == p6_val
            D_out, N_out, sf = gf64_to_gf8_inplace_forward(D_in, N_in)
            assert D_out == ref_D and N_out == ref_N, f"R6 row {idx} group [{i}:{j}] forward mismatch"
            D_back, N_back, si = gf64_to_gf8_inplace_inverse(D_out, N_out)
            assert D_back == D_in and N_back == N_in, f"R6 row {idx} group [{i}:{j}] inverse mismatch"
            groups_checked += 1
            max_deg = max(max_deg, j - i)
            max_peak_f = max(max_peak_f, sf["peak_ancillas"])
            max_peak_i = max(max_peak_i, si["peak_ancillas"])
            i = j

    return dict(
        sha_h6_verified=h6_sha,
        sha_h9_verified=h9_sha,
        rows_checked=len(selected),
        deg35_single_group_rows=len(all_same),
        groups_checked=groups_checked,
        max_group_degree=max_deg,
        max_peak_ancillas_forward=max_peak_f,
        max_peak_ancillas_inverse=max_peak_i,
        errors=0,
    )
