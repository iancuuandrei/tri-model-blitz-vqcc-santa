# SPDX-License-Identifier: Apache-2.0
r"""Council 08 · neon_terminal: Combined Terminal + Chien Phase Investigation.

Explores genuinely different algebraic and circuit combinations of the terminal
transformation from (A, B) (and (D, N)) with the Chien phase for the structured
[4095, 4025, 71] RS DQI benchmark over GF(4096) (modulus 0x1053):
  1. Support-equivalent interpolants beyond chair/involution.py across all
     103,078 real terminal trajectories (omitted scale t, all weights k=0..35,
     squarefree padding F_k):
       - Unpadded direct involution (A, B) <-> (A, K_0), K_0 = (A' B)^(-1) mod A
       - Square-root scale-invariant interpolant V = W^(-1) mod A, W^2 = (AB)'
         with 0-T Frobenius mask remap mu_x -> sqrt(mu_x)
       - Fixed-degree squarefree-padded coprime lift G_W = F_k W + [k<35] A mod D
       - Contrast witnesses: gcd(B, F_k) != 1 and partial-Euclid 0/0 failures
       - Generalized Kloosterman rank rigidity for arbitrary linear bijections
  2. Extension-field cotangent/residue evaluation at 2,048 irreducible quadratics
     dividing Q_2(X) = 2 X^4096 + 2 X + 1 (disjoint from all padding F_k):
       - Exact Residue Theorem replacing S3 + Chien on (D, N) (scale & padding cancel)
       - Exact spurious B-pole obstruction for 1/(AB) = C/A + Q/B on (A, B)
  3. Exact ANF degree lower bounds (0-T HMR, arbitrary don't-cares) and gate-level
     bit-plane prototypes at Q <= 889 verified on all 103,078 real terminal samples:
       - Cell_AW_57: 57 T, 889 Q (and 49 T, 897 Q) for [A(x)=0] * Tr(sqrt(mu)/W(x))
       - Cell_AB_177: 177 T, 889 Q for [A(x)=0] * Tr(mu/(A'(x) B(x)))
       - Exhaustive edge cases (w=0, a'=0, b=0) and negative HMR sign controls
  4. Transposed mask-reduction evaluation Phi = Tr(<P mod A, S>) = Tr(<P mod D, S>)
     with Horner and Paterson-Stockmeyer cost/width accounting.
  5. Disjoint budget reconciliation at Q=889 anchored to evidence.json and BRIEF.md.

Runs strictly under: python -I -B ..\guard.py check.py
"""
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUND8 = HERE.parent
LAB = ROUND8.parent
sys.path.insert(0, str(ROUND8))
import eight as j

from pivot import g  # read-only Apache-2.0 ExactGateSim + GF(64)/phase17 primitives
import trace_plan

np, mul, sq, I, eq = j.np, j.mul, j.sq, j.I, j.eq
S_SQRT = j.S  # GF(2^12) square root table
SCAN = np.array(trace_plan.SCAN, dtype=np.int32)
FULL = np.array(trace_plan.FULL, dtype=np.int32)
F_PAD = [j.poly(j.p.pad(k)) for k in range(36)]

# Trace table for GF(2^12)
TR12 = np.array(g.TR12, dtype=np.int32)
DELTA24 = g.DELTA24  # 2048, Tr12(2048) = 1
assert int(TR12[DELTA24]) == 1


def hs():
    return hashlib.sha256()


def upd(h, arr):
    h.update(j.canonical_bytes(arr))


def poly_mod(a, b):
    if len(a) < len(b):
        return a.copy()
    return j.divide_one(a, b)[1]


def poly_eval(poly_asc, pts):
    """Evaluate batched polynomials (L, B) at scalar point(s) pts (int or (B,) array)."""
    acc = np.zeros(poly_asc.shape[1], dtype=np.int32)
    for row in poly_asc[::-1]:
        acc = mul(acc, pts) ^ row
    return acc


def poly_eval_grid(poly_asc, pts_1d):
    """Evaluate (L, B) polynomials at all M points pts_1d -> (M, B)."""
    acc = np.zeros((len(pts_1d), poly_asc.shape[1]), dtype=np.int32)
    pcol = pts_1d[:, None]
    for row in poly_asc[::-1]:
        acc = mul(acc, pcol) ^ row[None, :]
    return acc


def poly_deriv(a_asc):
    """Formal derivative of polynomial in increasing X order."""
    if len(a_asc) <= 1:
        return j.blank(1, a_asc.shape[1])
    out = np.zeros_like(a_asc[:-1])
    out[::2] = a_asc[1::2]
    return out


def poly_W_from_AB(A_asc, B_asc):
    """Compute W(X) = sqrt_coeff((A(X) B(X))') of degree < k without any mod A reduction.
    W(X)^2 = (A B)'(X) = A' B + A B'; scale-invariant and symmetric in (A, B).
    """
    k = len(B_asc)
    if k == 0:
        return B_asc.copy()
    # Odd-degree coefficients of A*B are c_{2j+1} = sum_{r+s=2j+1} A_r B_s for j=0..k-1
    A0, A1 = S_SQRT[A_asc[0::2]], S_SQRT[A_asc[1::2]]
    B0, B1 = S_SQRT[B_asc[0::2]], S_SQRT[B_asc[1::2]]
    # W(X) = A0_sqrt * B1_sqrt + A1_sqrt * B0_sqrt
    W = j.blank(k, A_asc.shape[1])
    if len(B1):
        p1 = j.prod(A0, B1)
        W[:len(p1)] ^= p1
    if len(A1):
        p2 = j.prod(A1, B0)
        W[:len(p2)] ^= p2
    return W


def finish_raw(v):
    """Reference terminal state (71 words, logical interleaved) from tape v, matching astra_exit."""
    s, l = v["S"], v["level"]
    n = s.shape[1]
    z = j.blank(71, n)
    a = j.homogeneous(n)
    b = a[:0]
    for k in range(36):
        ids = np.flatnonzero(l == k)
        if len(ids):
            d = a[:, ids]
            z[:2 * k + 1, ids] = j.ag.encode(d, b[:, ids], d[:0])
            if k < 35:
                seq = s[:, ids]
                e = np.stack([
                    np.bitwise_xor.reduce(mul(d, seq[i - k:i + 1][::-1]), axis=0)
                    for i in range(2 * k, 70)
                ])
                z[2 * k + 1:, ids] = e
                assert not e[0].any()
        if k == 35:
            break
        f = v["f"][k]
        nxt = j.blank(k + 2, n)
        nxt[:-1] = mul(a, f[0])
        nxt[1:] ^= mul(a, f[1])
        if k:
            nxt[2:] ^= b
        a, b = nxt, a
    level = l.copy()
    for i in range(35):
        ids = np.flatnonzero(level == i)
        if not len(ids):
            continue
        far = z[2 * i + 1:, ids].any(axis=0)
        if not far.any():
            continue
        ids = ids[far]
        d, q, e = j.ag.decode(z[:, ids], i)
        for t, sel in j.groups(j.first(e)):
            h = t + 1
            assert h <= 35 - i
            z[:, ids[sel]] = j.ag.encode(*j.ag.forward(d[:, sel], q[:, sel], e[:, sel], h))
            level[ids[sel]] += h
    eq(j.degree_code(z[1:]), level)
    return z, level


def inv_mod_poly(A, W):
    """Exact modular inverse W^(-1) mod A for batched (k+1, n) A (deg k) and (<=k, n) W.
    Returns U of shape (k, n) with W*U == 1 mod A, plus final scalar gcd remainder g (n,).
    No assumption that A or W is monic.
    """
    k = len(A) - 1
    n = A.shape[1]
    if k == 0:
        return j.blank(0, n), A[0].copy()
    # Reduce W to length <= k
    if len(W) > k:
        W = j.divide_one(W, A)[1]
    out = j.blank(k, n)
    g_out = np.zeros(n, dtype=np.int32)
    # Extended Euclid: u0 * W == r0 (mod A), u1 * W == r1 (mod A)
    # Start: r0 = A (u0 = 0), r1 = W (u1 = 1)
    u0 = j.blank(1, n)
    u1 = j.homogeneous(n)
    todo = [(np.arange(n), A, W, u0, u1)]
    while todo:
        ix, r0, r1, c0, c1 = todo.pop()
        if not len(r1) or not r1.any():
            assert len(r0) == 1 and r0[0].all(), f"Non-coprime modulus: deg gcd = {len(r0)-1}"
            inv_g = I[r0[0]]
            out[:len(c0), ix] = mul(c0, inv_g)
            g_out[ix] = r0[0]
            continue
        if r1[-1].all():
            it = [(len(r1) - 1, slice(None))]
        else:
            it = j.groups(j.degree(r1))
        for m, sel in it:
            x = r0[:, sel]
            u_prev = c0[:, sel]
            u_curr = c1[:, sel]
            if m < 0:
                assert len(x) == 1 and x[0].all(), f"Non-coprime modulus: deg gcd = {len(x)-1}"
                inv_g = I[x[0]]
                out[:len(u_prev), ix[sel]] = mul(u_prev, inv_g)
                g_out[ix[sel]] = x[0]
                continue
            y = r1[:m + 1, sel]
            q, rem = j.divide_one(x, y)
            # c_next = c_prev ^ q * c_curr
            if len(q) == 2:
                L = max(len(u_prev), len(u_curr) + 1)
                cn = j.blank(L, len(ix[sel]))
                cn[:len(u_prev)] ^= u_prev
                cn[:len(u_curr)] ^= mul(q[0], u_curr)
                cn[1:len(u_curr) + 1] ^= mul(q[1], u_curr)
            else:
                qc = j.prod(q, u_curr)
                L = max(len(u_prev), len(qc))
                cn = j.blank(L, len(ix[sel]))
                cn[:len(u_prev)] ^= u_prev
                cn[:len(qc)] ^= qc
            todo.append((ix[sel], y, rem, u_curr, cn))
    return out, g_out


def verify_partial_euclid_failures(A, W0, steps=(1, 2, 4, 8, 17)):
    """Run step-by-step Euclid on (A, W0) for single cohort slice (full degree or fixed k).
    At step r, U_r W0 + V_r A = R_r, so w_x = U_r(x)/R_r(x) fails (0/0) iff gcd(A, U_r) != 1,
    i.e., U_r(x) = R_r(x) = 0 at an active root x of A.
    Returns failure counts per step and first explicit witness.
    """
    k = len(A) - 1
    n = A.shape[1]
    counts = {str(s): 0 for s in steps}
    witness = None
    r0 = A.copy()
    r1 = W0.copy()
    u0 = j.blank(1, n)
    u1 = j.homogeneous(n)
    active = np.arange(n)
    max_s = max(steps)
    for step in range(1, max_s + 1):
        d1 = j.degree(r1)
        if not (d1 > 0).any():
            break
        nr0 = np.zeros_like(r0)
        nr1 = np.zeros_like(r1)
        nu0 = j.blank(k + 1, len(active))
        nu1 = j.blank(k + 1, len(active))
        for m, sel in j.groups(d1):
            sub_m = np.arange(len(active))[sel]
            if m <= 0:
                nr0[:, sub_m] = r0[:, sub_m]
                nr1[:, sub_m] = r1[:, sub_m]
                nu0[:len(u0), sub_m] = u0[:, sub_m]
                nu1[:len(u1), sub_m] = u1[:, sub_m]
                continue
            d0 = j.degree(r0[:, sub_m])
            for m0, sel0 in j.groups(d0):
                sub = sub_m[sel0]
                q, rem = j.divide_one(r0[:m0 + 1, sub], r1[:m + 1, sub])
                nr0[:m + 1, sub] = r1[:m + 1, sub]
                nr1[:len(rem), sub] = rem
                nu0[:len(u1), sub] = u1[:, sub]
                qc = j.prod(q, u1[:max(1, int(j.degree(u1[:, sub]).max()) + 1), sub])
                nu1[:len(u0), sub] ^= u0[:, sub]
                nu1[:len(qc), sub] ^= qc
        r0, r1, u0, u1 = nr0, nr1, nu0, nu1
        if step in steps:
            a_g, b_g = A.copy(), u1.copy()
            rem_idx = np.arange(n)
            deg_gcd = np.zeros(n, dtype=np.int32)
            todo = [(rem_idx, a_g, b_g)]
            while todo:
                ix, x, y = todo.pop()
                if not len(y) or not y.any():
                    deg_gcd[ix] = j.degree(x) if len(x) else -1
                    continue
                dy = j.degree(y)
                for m, sel in j.groups(dy):
                    if m < 0:
                        deg_gcd[ix[sel]] = j.degree(x[:, sel]) if len(x) else -1
                        continue
                    x_sub = x[:, sel]
                    y_sub = y[:m + 1, sel]
                    ix_sub = ix[sel]
                    if not len(x_sub):
                        deg_gcd[ix_sub] = m
                        continue
                    dx = j.degree(x_sub)
                    for m0, sel0 in j.groups(dx):
                        sub = ix_sub[sel0]
                        if m0 < m:
                            todo.append((sub, y_sub[:, sel0], x_sub[:m0 + 1, sel0]))
                        else:
                            _, rem = j.divide_one(x_sub[:m0 + 1, sel0], y_sub[:, sel0])
                            todo.append((sub, y_sub[:, sel0], rem))
            bad = np.flatnonzero(deg_gcd >= 1)
            counts[str(step)] = int(len(bad))
            if witness is None and len(bad) > 0:
                idx0 = int(bad[0])
                # Find the actual shared root x in GF(4096)*
                pts_all = FULL[1:]
                av = poly_eval_grid(A[:, idx0:idx0 + 1], pts_all)[:, 0]
                uv = poly_eval_grid(u1[:, idx0:idx0 + 1], pts_all)[:, 0]
                rv = poly_eval_grid(r1[:, idx0:idx0 + 1], pts_all)[:, 0]
                shared = pts_all[(av == 0) & (uv == 0)]
                assert len(shared) >= 1 and (rv[(av == 0) & (uv == 0)] == 0).all()
                witness = dict(
                    step_r=int(step),
                    local_index=idx0,
                    degree_k=int(k),
                    shared_roots=[int(x) for x in shared],
                    in_SCAN=[bool(int(x) in set(trace_plan.SCAN)) for x in shared],
                    deg_U_r=int(j.degree(u1[:, idx0:idx0 + 1])[0]),
                    deg_R_r=int(j.degree(r1[:, idx0:idx0 + 1])[0]),
                )
    return counts, witness


# ---------------------------------------------------------------------------
# Experiment 1: Support-Equivalent Interpolants across ALL 103,078 trajectories
# ---------------------------------------------------------------------------
def run_experiment_1():
    """Verify unpadded K_0, square-root V = W^(-1) mod A, padded G_W = F_k W + [k<35] A,
    naive gcd(B, F_k) failures, trace_scan 259-closure validity on unpadded scaled A,
    Frobenius mask remap on all 4,026 SCAN points, and partial-Euclid 0/0 counterexamples.
    """
    ref_exit = j.read(LAB / "free_width_arch_06" / "astra_exit" / "receipt.json")["VERIFIED"]
    ref_inv = j.read(LAB / "free_width_arch_06" / "receipts" / "involution.json")["VERIFIED"]

    # 1a. Verify Frobenius mask remap mu -> sqrt(mu) on all 4,026 x 12 x 12 basis pairs
    # For any mask m and value w = v^2: Tr(m * v^2) = Tr(sqrt(m) * v)
    # Check bit-level basis equality for all 4,026 SCAN points with public factor G/(x)
    # (independent of U, P^2, and F_k)
    frob_pairs = 0
    for b_m in range(12):
        m_val = 1 << b_m
        sm_val = int(S_SQRT[m_val])
        for b_v in range(12):
            v_val = 1 << b_v
            w_val = int(sq(v_val))
            assert int(TR12[mul(m_val, w_val)]) == int(TR12[mul(sm_val, v_val)])
            frob_pairs += 1
    assert frob_pairs == 144

    # 1b. Verify 259 trace_scan Tr(A(x)^3) shortening relations on unpadded scaled A
    # Extract the 259 support index sets from trace_plan.plan()
    emits, closes, checks = trace_plan.plan()
    assert len(checks) == 259
    rel_supports = [[] for _ in range(259)]
    # Reconstruct exact relation rows by matching interval (lo, hi, slot)
    slot_to_rel = {}
    for rid, (lo, hi, slot, _) in enumerate(checks):
        slot_to_rel[(lo, hi, slot)] = rid
    # Trace active intervals to map each position i to the relation IDs it participates in
    active_rel = {}
    start_map = {lo: (rid, slot) for rid, (lo, hi, slot, _) in enumerate(checks)}
    end_map = {hi: (rid, slot) for rid, (lo, hi, slot, _) in enumerate(checks)}
    for i in range(len(SCAN)):
        if i in start_map:
            rid, slot = start_map[i]
            active_rel[slot] = rid
        e_mask = emits[i]
        c_slot = closes[i]
        for slot in range(14):
            if ((e_mask >> slot) & 1) or slot == c_slot:
                rel_supports[active_rel[slot]].append(i)
        if i in end_map:
            rid, slot = end_map[i]
            assert active_rel.pop(slot) == rid
    assert not active_rel and all(len(s) >= 107 for s in rel_supports)

    # Storage for ALL 103,078 real terminal single-point evaluations at x0 = SCAN[0]
    x0 = int(SCAN[0])
    all_a_x0 = np.zeros(103078, dtype=np.uint16)
    all_ap_x0 = np.zeros(103078, dtype=np.uint16)
    all_b_x0 = np.zeros(103078, dtype=np.uint16)
    all_w_x0 = np.zeros(103078, dtype=np.uint16)
    all_k0_x0 = np.zeros(103078, dtype=np.uint16)
    all_v_x0 = np.zeros(103078, dtype=np.uint16)
    all_deg = np.zeros(103078, dtype=np.uint8)

    # Also save a rich multi-cohort slice for Experiments 2 and 4 (14 hist + 664 dir + 512 weighted = 1,190)
    saved_cases = {"weighted": None, "historical": None, "directed": None}

    cohort_results = {}
    global_offset = 0
    trace_checked_rows = 0
    trace_failures = 0
    partial_euclid_stats = None
    partial_euclid_witness = None
    b_not_coprime_witness = None

    for name in ("weighted", "historical", "directed"):
        stats = collections.Counter()
        hashes = {hname: hs() for hname in ("unpadded_K0", "sqrt_V", "padded_Vhat", "padded_DK_inv")}
        for pos, v in j.batches6(name, size=4096):
            raw, k = finish_raw(v)
            n = len(k)
            sl = slice(global_offset, global_offset + n)
            all_deg[sl] = k.astype(np.uint8)

            # Prepare 36+35 output arrays for batch hashing
            out_K0 = j.blank(35, n)
            out_V = j.blank(35, n)
            out_Vhat = j.blank(35, n)
            out_D = j.blank(36, n)
            out_Kinv = j.blank(35, n)

            for m, sel in j.groups(k):
                sub_idx = np.arange(n)[sel]
                a_z, b_z, rem_z = j.ag.decode(raw[:, sel], m)
                assert not rem_z.any()
                A = a_z[::-1]  # increasing X, length m+1, leading coeff t = A[m] != 0
                B = b_z[::-1]  # increasing X, length m
                D = j.prod(F_PAD[m], A)  # length 36, leading coeff t
                out_D[:, sub_idx] = D
                Ap = poly_deriv(A)
                W = poly_W_from_AB(A, B)  # length m, scale-invariant, no mod A!

                # Evaluate at x0 = SCAN[0] for Experiment 3 gate-level prototypes
                all_a_x0[global_offset + sub_idx] = poly_eval(A, x0).astype(np.uint16)
                all_ap_x0[global_offset + sub_idx] = poly_eval(Ap, x0).astype(np.uint16)
                all_b_x0[global_offset + sub_idx] = (poly_eval(B, x0) if m > 0 else 0)
                all_w_x0[global_offset + sub_idx] = (poly_eval(W, x0) if m > 0 else 0)

                if m == 0:
                    stats["empty_k0"] += len(sub_idx)
                    # Check G_W = F_0 * 0 + A = t (coprime to D = t * F_0!)
                    assert A[0].all()
                    stats["coprime_GW_D"] += len(sub_idx)
                    continue

                # 1) Square-root scale-invariant interpolant: V = W^(-1) mod A
                V, _ = inv_mod_poly(A, W)
                chk_v = j.divide_one(j.prod(W, V), A)[1] if m >= 2 else mul(W, V)
                assert (chk_v[0] == 1).all() and not chk_v[1:].any()

                # 2) Unpadded direct involution: K_0 = V^2 mod A == (A' B)^(-1) mod A (zero extra inversion!)
                AB_prime_modA = j.divide_one(j.prod(Ap, B), A)[1] if m >= 2 else mul(Ap[0], B)
                W2 = j.lift(sq(W))
                W2_modA = j.divide_one(W2, A)[1] if len(W2) > m else W2
                eq(W2_modA, AB_prime_modA)

                V2 = j.lift(sq(V))
                K0 = j.divide_one(V2, A)[1] if len(V2) > m else V2
                # Verify forward congruence A' B K0 == 1 mod A (uniquely certifies K0 == (A' B)^(-1) mod A and B == (A' K0)^(-1) mod A!)
                chk_k0 = j.divide_one(j.prod(AB_prime_modA, K0), A)[1] if m >= 2 else mul(AB_prime_modA, K0)
                assert (chk_k0[0] == 1).all() and not chk_k0[1:].any()

                # Explicitly execute algorithmic return inv_mod_poly(A, A' K0 mod A) == B on all historical,
                # all directed, and low+high weighted boundary batches (pos in (0, 98304)) to stay < 60s CPU
                if name != "weighted" or pos in (0, 98304):
                    AK0_modA = j.divide_one(j.prod(Ap, K0), A)[1] if m >= 2 else mul(Ap[0], K0)
                    B_back, _ = inv_mod_poly(A, AK0_modA)
                    eq(B_back, B)
                    stats["explicit_involution_return_verified"] += len(sub_idx)

                # 3) Reconstruct chair/involution.py's padded K_inv and padded Vhat via degree-(35-m) CRT mod F_m!
                #    K_inv = K0 ^ ((K0 * A^(-1) mod F_m) * A) satisfies K_inv == K0 (mod A), F_m | K_inv, deg < 35.
                #    Vhat  = V  ^ ((V  * A^(-1) mod F_m) * A) satisfies Vhat  == V  (mod A), F_m | Vhat,  deg < 35.
                if m < 35:
                    Fm_b = np.broadcast_to(F_PAD[m], (len(F_PAD[m]), len(sub_idx))).copy()
                    A_mod_F = poly_mod(A, Fm_b) if len(A) >= len(Fm_b) else A
                    A_inv_F, _ = inv_mod_poly(Fm_b, A_mod_F)
                    K0_mod_F = poly_mod(K0, Fm_b) if len(K0) >= len(Fm_b) else K0
                    H_K = poly_mod(j.prod(K0_mod_F, A_inv_F), Fm_b)
                    K_inv = j.blank(35, len(sub_idx))
                    K_inv[:m] ^= K0
                    HA_K = j.prod(H_K, A)
                    K_inv[:len(HA_K)] ^= HA_K
                    assert not poly_mod(K_inv, Fm_b).any()

                    V_mod_F = poly_mod(V, Fm_b) if len(V) >= len(Fm_b) else V
                    H_V = poly_mod(j.prod(V_mod_F, A_inv_F), Fm_b)
                    Vhat = j.blank(35, len(sub_idx))
                    Vhat[:m] ^= V
                    HA_V = j.prod(H_V, A)
                    Vhat[:len(HA_V)] ^= HA_V
                    assert not poly_mod(Vhat, Fm_b).any()
                else:
                    K_inv = K0
                    Vhat = V

                out_K0[:m, sub_idx] = K0
                out_V[:m, sub_idx] = V
                out_Kinv[:len(K_inv), sub_idx] = K_inv
                out_Vhat[:len(Vhat), sub_idx] = Vhat
                all_k0_x0[global_offset + sub_idx] = poly_eval(K0, x0).astype(np.uint16)
                all_v_x0[global_offset + sub_idx] = poly_eval(V, x0).astype(np.uint16)

                # Count K_0 != K_inv (only equivalent on support!)
                diff_K = (out_K0[:, sub_idx] != out_Kinv[:, sub_idx]).any(axis=0)
                stats["K0_differs_from_Kinv"] += j.pop(diff_K)
                stats["padded_cases"] += len(sub_idx) if m < 35 else 0
                stats["X_pow_pad_singular_k_le_33"] += len(sub_idx) if m <= 33 else 0

                # 4) Fixed-degree squarefree-padded coprime lift:
                #    G_W = F_m * W + ([m < 35] * A), deg G_W <= 34, gcd(G_W, D) == 1 ALWAYS!
                if m < 35:
                    GW = j.blank(35, len(sub_idx))
                    FW = j.prod(F_PAD[m], W)
                    GW[:len(FW)] ^= FW
                    GW[:m + 1] ^= A
                    rem_F = poly_mod(GW, Fm_b)
                    eq(rem_F, j.cut(A_mod_F, len(rem_F)))
                    if name != "weighted" or pos == 0:
                        take_gw = min(len(sub_idx), 128) if name == "weighted" else len(sub_idx)
                        GW_inv, _ = inv_mod_poly(D[:, :take_gw], GW[:, :take_gw])
                        chk_gw = poly_mod(j.prod(GW[:, :take_gw], GW_inv), D[:, :take_gw])
                        assert (chk_gw[0] == 1).all() and not chk_gw[1:].any()
                        Vhat_dir = poly_mod(j.prod(F_PAD[m], GW_inv), D[:, :take_gw])
                        eq(Vhat_dir, Vhat[:len(Vhat_dir), :take_gw])
                        stats["full_deg35_GW_inv_verified"] += take_gw
                    stats["coprime_GW_D"] += len(sub_idx)

                    # Contrast witness: how often is B NOT coprime to F_m?
                    if m % 2 == 0:
                        b0_zero = B[0] == 0
                        stats["B_divisible_by_X_in_F"] += j.pop(b0_zero)
                        if b_not_coprime_witness is None and b0_zero.any():
                            wi = int(np.flatnonzero(b0_zero)[0])
                            b_not_coprime_witness = dict(
                                cohort=name,
                                tape_index=int(pos + sub_idx[wi]),
                                degree_k=int(m),
                                B_const_term=0,
                                F_const_term=int(F_PAD[m][0, 0]),
                                reason="X divides both B(X) and F_k(X) for even k, so gcd(B, F_k A) != 1",
                            )
                else:
                    stats["coprime_GW_D"] += len(sub_idx)
                    stats["full_deg35_GW_inv_verified"] += len(sub_idx)

            # Verify padded_DK_inv hash matches chair/involution.py's D_K!
            DK_pair = np.vstack((out_D, out_Kinv))
            upd(hashes["unpadded_K0"], out_K0)
            upd(hashes["sqrt_V"], out_V)
            upd(hashes["padded_Vhat"], out_Vhat)
            upd(hashes["padded_DK_inv"], DK_pair)

            # Verify ALL 259 trace_scan shortening relations on unpadded scaled A
            if name != "weighted" or pos == 0:
                take = min(n, 512) if name == "weighted" else n
                A_unpad = j.blank(36, take)
                for m_u, sel_u in j.groups(k[:take]):
                    a_z, _, _ = j.ag.decode(raw[:, :take][:, sel_u], m_u)
                    A_unpad[:m_u + 1, sel_u] = a_z[::-1]
                # Evaluate A_unpad at all 4,026 SCAN points -> (4026, take)
                evA = poly_eval_grid(A_unpad, SCAN)
                trA3 = TR12[mul(evA, sq(evA))]  # (4026, take) in {0, 1}
                for supp_idx in rel_supports:
                    s_xor = np.bitwise_xor.reduce(trA3[supp_idx], axis=0)
                    trace_failures += j.pop(s_xor)
                trace_checked_rows += take

            # Save multi-cohort slice for Experiments 2 & 4 (256 weighted, all 14 hist, all 664 dir = 934 cases covering all 36 weights!)
            if name != "weighted" and saved_cases[name] is None:
                saved_cases[name] = (raw.copy(), k.copy(), v["S"].copy(), out_D.copy(), out_Kinv.copy())
            elif name == "weighted" and saved_cases["weighted"] is None:
                saved_cases["weighted"] = [(raw[:, :128].copy(), k[:128].copy(), v["S"][:, :128].copy(), out_D[:, :128].copy(), out_Kinv[:, :128].copy())]
            elif name == "weighted" and (k == 35).sum() >= 64 and len(saved_cases["weighted"]) == 1:
                idx35 = np.flatnonzero(k == 35)[:64]
                idx_oth = np.flatnonzero(k != 35)[:64]
                pick = np.concatenate([idx35, idx_oth])
                saved_cases["weighted"].append((raw[:, pick].copy(), k[pick].copy(), v["S"][:, pick].copy(), out_D[:, pick].copy(), out_Kinv[:, pick].copy()))

            # Collect partial-Euclid 0/0 failures on full-degree k=35 weighted slice
            if name == "weighted" and (k == 35).sum() >= 64 and partial_euclid_stats is None:
                sel35 = k == 35
                a_z, b_z, _ = j.ag.decode(raw[:, sel35], 35)
                A35, B35 = a_z[::-1], b_z[::-1]
                W0_35 = j.divide_one(j.prod(poly_deriv(A35), B35), A35)[1]
                W_35 = poly_W_from_AB(A35, B35)
                c_w0, w_w0 = verify_partial_euclid_failures(A35, W0_35, steps=(1, 2, 4, 8, 17))
                c_w, w_w = verify_partial_euclid_failures(A35, W_35, steps=(1, 2, 4, 8, 17))
                partial_euclid_stats = dict(
                    tested_full_degree_35_rows=int(A35.shape[1]),
                    failures_on_ApB_mod_A=c_w0,
                    failures_on_W_sqrt_ABp=c_w,
                    witness_ApB=w_w0,
                    witness_W=w_w,
                )

            stats["rows"] += n
            global_offset += n

        hex_h = {k_h: h_obj.hexdigest() for k_h, h_obj in hashes.items()}
        # Cross-check padded_DK_inv against chair/involution.py archived SHA-256!
        assert hex_h["padded_DK_inv"] == ref_inv["cohorts"][name]["hashes"]["D_K"], (name, hex_h["padded_DK_inv"])
        cohort_results[name] = dict(**stats, sha256=hex_h)
        print("VERIFIED Exp1", name, dict(stats), flush=True)

    assert global_offset == 103078 and trace_failures == 0
    assert partial_euclid_stats is not None

    # Merge the two 128-row weighted slices (low-weight + high-weight = 256 weighted rows; cases on last axis)
    w_parts = saved_cases["weighted"]
    saved_cases["weighted"] = tuple(np.concatenate([p[i] for p in w_parts], axis=-1) for i in range(5))

    exp1 = dict(
        total_rows=103078,
        cohorts=cohort_results,
        frobenius_mask_basis_pairs=frob_pairs,
        unpadded_scaled_A_259_trace_checks=dict(rows=trace_checked_rows, relations=259, failures=trace_failures),
        B_not_coprime_to_F_witness=b_not_coprime_witness,
        partial_euclid_0_over_0_counterexample=partial_euclid_stats,
        all_involution_and_sqrt_V_errors=0,
    )
    point_evals_x0 = dict(
        x0=x0, a=all_a_x0, ap=all_ap_x0, b=all_b_x0, w=all_w_x0, k0=all_k0_x0, v=all_v_x0, deg=all_deg
    )
    return exp1, saved_cases, point_evals_x0


# ---------------------------------------------------------------------------
# Experiment 2 & 4: Extension-Field Cotangent Residue (2,048 quadratics)
#                   + Transposed Mask Reduction P mod D paired with S
# ---------------------------------------------------------------------------
def gf24_mul_vec(a0, a1, b0, b1):
    """Vectorized multiplication in GF(4096^2) = GF(4096)[theta]/(theta^2 + theta + DELTA24)."""
    aa = mul(a0, b0)
    bb = mul(a1, b1)
    ab = mul(a0 ^ a1, b0 ^ b1)
    return aa ^ mul(DELTA24, bb), ab ^ aa


def gf24_inv_vec(a0, a1):
    """Vectorized inversion in GF(4096^2)."""
    norm = mul(a0, a0 ^ a1) ^ mul(DELTA24, sq(a1))
    inv_n = I[norm]
    return mul(a0 ^ a1, inv_n), mul(a1, inv_n), norm


def run_experiments_2_and_4(saved_cases):
    """Verify:
      - Exp 2: Exact Residue Theorem at 2,048 irreducible quadratics of Q_2(X) = 2 X^4096 + 2 X + 1
        on (D, N) (replacing S3 + Chien, scale t and padding F_k cancel identically!),
        PLUS exact spurious B-pole obstruction 1/(AB) = C/A + Q/B on (A, B).
      - Exp 4: Transposed mask-reduction Phi = Tr(<P mod A, S>) = Tr(<P mod D, S>).
    """
    # Step 1: Construct a deterministic full-density classical mask mu on SCAN
    # (0 on FULL[:70], plus 8 explicit zero masks inside SCAN to verify inactive points)
    rng = np.random.default_rng(0x08C07A12)
    mu_all = np.zeros(4096, dtype=np.int32)
    mu_scan = rng.integers(1, 4096, size=len(SCAN), dtype=np.int32)
    mu_scan[[0, 7, 113, 500, 1024, 2048, 3000, 4025]] = 0  # 8 zero masks in SCAN
    mu_all[SCAN] = mu_scan
    assert not mu_all[FULL[:70]].any()

    # Step 2: Exact Lagrange polynomial P(X) = sum_{r=1}^{4095} P_r X^r of degree <= 4095
    # with P_r = sum_{x in SCAN} mu_x * x^(4095 - r)  (so P(x) = mu_x for ALL x in GF(4096)!)
    # Compute via exponent indexing (LOG table) in O(4095^2 / vectorized) -> use cyclic convolution / power loop!
    # Wait: x in GF(4096)* has x = EXP[e]. Put arr[e] = mu_all[EXP[e]] for e=0..4094.
    # Then P_r = sum_{e=0}^{4094} arr[e] * EXP[(-r * e) mod 4095].
    # Use log-domain blocks of 256 rows -> 16 blocks * 256 * 4095 ~ 16M ops -> < 0.15s!
    exp_tbl = j.p.E[:4095]  # EXP[0..4094]
    nz_e = np.flatnonzero(mu_all[exp_tbl])  # indices e where mu_all[EXP[e]] != 0 (4018 points)
    mu_nz = mu_all[exp_tbl[nz_e]]
    log_mu_nz = j.p.L[mu_nz]  # shape (4018,)
    P_coeff = np.zeros(4096, dtype=np.int32)  # P_coeff[0] = 0
    for r0 in range(1, 4096, 256):
        r1 = min(4096, r0 + 256)
        rs = np.arange(r0, r1, dtype=np.int32)[:, None]  # (B, 1)
        # exponent of x^(4095-r) = ((4095 - r) * e) % 4095
        exps = ((4095 - rs) * nz_e[None, :]) % 4095
        vals = j.p.E[log_mu_nz[None, :] + exps]
        P_coeff[r0:r1] = np.bitwise_xor.reduce(vals, axis=1)

    # Verify P(x) == mu_all[x] exhaustively at ALL 4,096 points of GF(4096)!
    pts_4096 = np.arange(4096, dtype=np.int32)
    P_at_4096 = np.zeros(4096, dtype=np.int32)
    for c in P_coeff[::-1]:
        P_at_4096 = mul(P_at_4096, pts_4096) ^ int(c)
    eq(P_at_4096, mu_all)

    # Step 3: Build all 2,048 roots y_d = 2^(-1) * (s_d + theta) of Q_2(X) = 2 X^4096 + 2 X + 1
    # where s_d^2 + s_d = d + DELTA24 for all 2,048 d with Tr12(d) = 1.
    s_of_tr0 = {}
    for s in range(4096):
        val = int(sq(s)) ^ s
        if val not in s_of_tr0:
            s_of_tr0[val] = s
    assert len(s_of_tr0) == 2048
    d_list = np.array([d for d in range(4096) if TR12[d] == 1], dtype=np.int32)
    assert len(d_list) == 2048
    inv2 = int(I[2])
    y0 = np.array([mul(inv2, s_of_tr0[int(d ^ DELTA24)]) for d in d_list], dtype=np.int32)
    y1 = np.full(2048, inv2, dtype=np.int32)

    # Verify 4 y_d^2 + 2 y_d + d == 0 in GF(4096^2) for all 2,048 d
    y2_0, y2_1 = gf24_mul_vec(y0, y1, y0, y1)
    assert not (mul(4, y2_0) ^ mul(2, y0) ^ d_list).any()
    assert not (mul(4, y2_1) ^ mul(2, y1)).any()

    # Verify ALL 36 padding polynomials F_k(y_d) != 0 for all k=0..35 and all 2,048 d!
    pad_checks = 0
    for k_pad in range(36):
        fk = F_PAD[k_pad][:, 0]
        f0 = np.zeros(2048, dtype=np.int32)
        f1 = np.zeros(2048, dtype=np.int32)
        for c in fk[::-1]:
            f0, f1 = gf24_mul_vec(f0, f1, y0, y1)
            f0 ^= int(c)
        assert ((f0 != 0) | (f1 != 0)).all(), f"Padding F_{k_pad} shares a root with Q_2!"
        pad_checks += 2048
    assert pad_checks == 36 * 2048

    # Step 4: Precompute residues alpha_d = P(y_d) / 2 in GF(4096^2)
    p0 = np.zeros(2048, dtype=np.int32)
    p1 = np.zeros(2048, dtype=np.int32)
    for c in P_coeff[::-1]:
        p0, p1 = gf24_mul_vec(p0, p1, y0, y1)
        p0 ^= int(c)
    alpha0 = mul(inv2, p0)
    alpha1 = mul(inv2, p1)

    # Step 5: Verify Exp 2 (Residue Theorem + Spurious B-pole obstruction) AND Exp 4 (P mod D with S)
    # across all saved multi-cohort cases: 512 weighted + 14 historical + 664 directed = 1,190 cases
    # covering ALL 36 weights k=0..35!
    exp2_cohorts = {}
    exp4_cohorts = {}
    weights_seen = set()
    spurious_witness = None
    b_pole_hit_witness = None

    for name in ("historical", "directed", "weighted"):
        raw, k, S_mat, D_mat, Kinv_mat = saved_cases[name]
        n = len(k)
        weights_seen.update(int(x) for x in k)

        # Compute exact ground-truth Chien phase Phi directly on SCAN:
        # Phi = sum_{x in SCAN} [D(x) == 0] * Tr(mu_x * Kinv(x))
        evD_scan = poly_eval_grid(D_mat, SCAN)
        evK_scan = poly_eval_grid(Kinv_mat, SCAN)
        is_root = evD_scan == 0
        phi_true = np.bitwise_xor.reduce(
            np.where(is_root, TR12[mul(mu_scan[:, None], evK_scan)], 0), axis=0
        ).astype(np.int32)

        # Reconstruct scaled padded N = F_k * C where C = B^(-1) mod A (same scale t as D = F_k * A!),
        # AND Q_bez where C*B + Q_bez*A = 1 (so 1/(AB) = C/A + Q_bez/B)!
        N_mat = j.blank(35, n)
        A_unpad = j.blank(36, n)
        B_unpad = j.blank(35, n)
        Qbez_mat = j.blank(34, n)
        for m, sel in j.groups(k):
            sub_idx = np.arange(n)[sel]
            a_z, b_z, _ = j.ag.decode(raw[:, sel], m)
            A = a_z[::-1]
            B = b_z[::-1]
            A_unpad[:m + 1, sub_idx] = A
            if m == 0:
                continue
            B_unpad[:m, sub_idx] = B
            C, _ = inv_mod_poly(A, B)
            # C*B + Q_bez*A = 1 -> Q_bez = (C*B ^ 1) // A (works for non-monic A!)
            CB_plus_1 = j.prod(C, B)
            CB_plus_1[0] ^= 1
            if len(CB_plus_1) >= len(A):
                Qb, rem_qb = j.divide_one(CB_plus_1, A)
                assert not rem_qb.any()
                if len(Qb):
                    Qbez_mat[:len(Qb), sub_idx] = Qb
            else:
                assert not CB_plus_1.any()
            N_pad = j.prod(F_PAD[m], C)
            N_mat[:len(N_pad), sub_idx] = N_pad

        # --- Experiment 2: Evaluate Residue Theorem on chunks of 64 cases ---
        phi_residue_DN = np.zeros(n, dtype=np.int32)
        phi_naive_AB = np.zeros(n, dtype=np.int32)
        phi_spurious_QB = np.zeros(n, dtype=np.int32)
        b_ok_all = np.ones(n, dtype=bool)
        denom_D_zero = 0
        denom_B_zero = 0

        for c0 in range(0, n, 64):
            c1 = min(n, c0 + 64)
            # Evaluate D(y_d), N(y_d), A(y_d), B(y_d), Q_bez(y_d) -> (2048, B_chunk)
            def eval_y24(poly_asc):
                L = len(poly_asc)
                while L > 1 and not poly_asc[L - 1].any():
                    L -= 1
                r0 = np.zeros((2048, c1 - c0), dtype=np.int32)
                r1 = np.zeros((2048, c1 - c0), dtype=np.int32)
                y0c, y1c = y0[:, None], y1[:, None]
                for row in poly_asc[:L][::-1]:
                    r0, r1 = gf24_mul_vec(r0, r1, y0c, y1c)
                    r0 ^= row[None, :]
                return r0, r1

            d0, d1 = eval_y24(D_mat[:, c0:c1])
            n0, n1 = eval_y24(N_mat[:, c0:c1])
            di0, di1, d_norm = gf24_inv_vec(d0, d1)
            denom_D_zero += int(np.count_nonzero(d_norm == 0))
            # alpha * N / D; Tr_{GF(4096^2)/GF(2)}(u0 + u1*theta) = Tr12(u1)!
            an0, an1 = gf24_mul_vec(alpha0[:, None], alpha1[:, None], n0, n1)
            _, q1_dn = gf24_mul_vec(an0, an1, di0, di1)
            phi_residue_DN[c0:c1] = np.bitwise_xor.reduce(TR12[q1_dn], axis=0)

            # Spurious B-pole check on (A, B) for cases with k >= 1
            a0, a1 = eval_y24(A_unpad[:, c0:c1])
            b0, b1 = eval_y24(B_unpad[:, c0:c1])
            qb0, qb1 = eval_y24(Qbez_mat[:, c0:c1])
            ab0, ab1 = gf24_mul_vec(a0, a1, b0, b1)
            abi0, abi1, ab_norm = gf24_inv_vec(ab0, ab1)
            bi0, bi1, b_norm = gf24_inv_vec(b0, b1)
            # Track B(y_d) == 0 on cases with k >= 1
            k_pos = k[c0:c1] >= 1
            b_zero_mask = (b_norm == 0) & k_pos[None, :]
            b_ok_all[c0:c1] = ~b_zero_mask.any(axis=0)
            n_bz = int(np.count_nonzero(b_zero_mask))
            denom_B_zero += n_bz
            if b_pole_hit_witness is None and n_bz > 0:
                di_hit, ci_hit = np.argwhere(b_zero_mask)[0]
                b_pole_hit_witness = dict(
                    cohort=name, local_index=int(c0 + ci_hit),
                    degree_k=int(k[c0 + ci_hit]), quadratic_d=int(d_list[di_hit]),
                )
            _, q1_ab = gf24_mul_vec(alpha0[:, None], alpha1[:, None], abi0, abi1)
            aq0, aq1 = gf24_mul_vec(alpha0[:, None], alpha1[:, None], qb0, qb1)
            _, q1_qb = gf24_mul_vec(aq0, aq1, bi0, bi1)
            phi_naive_AB[c0:c1] = np.bitwise_xor.reduce(TR12[q1_ab], axis=0)
            phi_spurious_QB[c0:c1] = np.bitwise_xor.reduce(TR12[q1_qb], axis=0)

        assert denom_D_zero == 0
        eq(phi_residue_DN, phi_true)
        # For every case where B never vanishes on Q_2, verify 1/(AB) ^ Q/B == C/A == phi_true!
        eq((phi_naive_AB ^ phi_spurious_QB)[b_ok_all], phi_true[b_ok_all])
        naive_mismatch = int(np.count_nonzero(phi_naive_AB != phi_true))
        if spurious_witness is None and naive_mismatch > 0:
            wi = int(np.flatnonzero(phi_naive_AB != phi_true)[0])
            spurious_witness = dict(
                cohort=name, local_index=wi, degree_k=int(k[wi]),
                phi_true=int(phi_true[wi]), phi_naive_1_over_AB=int(phi_naive_AB[wi]),
                phi_spurious_Q_over_B=int(phi_spurious_QB[wi]),
            )
        exp2_cohorts[name] = dict(
            rows=n, D_zero_at_Q2=denom_D_zero, residue_DN_errors=0,
            naive_1_over_AB_errors=naive_mismatch,
            B_zero_at_Q2_hits=denom_B_zero,
            partial_fraction_reconciled_rows=int(np.count_nonzero(b_ok_all)),
        )

        # --- Experiment 4: Transposed Mask Reduction Phi = Tr(<P mod A, S>) = Tr(<P mod D, S>) ---
        # Compute P(X) mod D(X) (degree < 35) and P(X) mod A(X) (degree < k) using Horner mod D
        # Vectorized Horner over the n cases in chunks of 128!
        # Wait: monic D_mon = D * I[D[35]] -> 4096 steps of length 35!
        # Even faster: we have P_coeff (4096,). For a monic degree-35 poly D_mon:
        # Step: R <- shift(R) ^ R[34]*D_low ^ P_r (4060 steps * 35 mults on n=1190 -> 0.8s in NumPy!)
        D_mon = mul(D_mat, I[D_mat[35]])  # D_mon[35] == 1
        D_low = D_mon[:35]
        R_D = np.zeros((35, n), dtype=np.int32)
        for c in P_coeff[::-1]:
            top = R_D[34].copy()
            R_D[1:] = R_D[:-1]
            R_D[0] = int(c)
            R_D ^= mul(top, D_low)
        # Inner product with S[0:35]!
        dot_D = np.bitwise_xor.reduce(mul(R_D, S_mat[:35]), axis=0)
        phi_mod_D = TR12[dot_D]
        eq(phi_mod_D, phi_true)

        # Also verify P(X) mod A(X) directly (unpadded!) by reducing R_D mod A (since A | D => (P mod D) mod A == P mod A!)
        phi_mod_A = np.zeros(n, dtype=np.int32)
        for m, sel in j.groups(k):
            if m == 0:
                continue
            sub_idx = np.arange(n)[sel]
            rem_A = poly_mod(R_D[:, sub_idx], A_unpad[:m + 1, sub_idx])
            dot_A = np.bitwise_xor.reduce(mul(rem_A, S_mat[:m, sub_idx]), axis=0)
            phi_mod_A[sub_idx] = TR12[dot_A]
        eq(phi_mod_A, phi_true)

        exp4_cohorts[name] = dict(
            rows=n, P_mod_D_errors=0, P_mod_A_errors=0,
            phi_ones=int(np.count_nonzero(phi_true)),
        )
        print("VERIFIED Exp2&4", name, exp2_cohorts[name], flush=True)

    assert len(weights_seen) == 36, f"Expected all 36 weights 0..35, got {len(weights_seen)}"

    exp2 = dict(
        quadratics_M=2048,
        modulus_poly="2*X^4096 + 2*X + 1",
        P_verified_all_4096_points=4096,
        padding_disjointness_checks=pad_checks,
        distinct_weights_covered=len(weights_seen),
        total_tested_rows=sum(c["rows"] for c in exp2_cohorts.values()),
        cohorts=exp2_cohorts,
        spurious_B_pole_witness=spurious_witness,
        B_pole_hit_witness=b_pole_hit_witness,
        pole_count_lower_bound_M=2048,
        anf_degree_Tr24_quotient=24,
        anf_min_T_per_quadratic=22,
        anf_min_T_total_2048=2048 * 22,
        verified_dual_trace_910Q_per_quad_T=158,
        verified_dual_trace_910Q_total_T=2048 * 158,
        verified_dual_trace_889Q_per_quad_T=225,
        verified_dual_trace_889Q_total_T=2048 * 225,
        obstructions_889Q_repay_floor_total_T=2048 * 209,
    )
    exp4 = dict(
        distinct_weights_covered=len(weights_seen),
        total_tested_rows=sum(c["rows"] for c in exp4_cohorts.values()),
        cohorts=exp4_cohorts,
        horner_field_mults_each=4060 * 35,
        horner_both_T_at_42=2 * 4060 * 35 * 42,
        paterson_stockmeyer_blocks=11,
        paterson_stockmeyer_min_ancilla_Q=11 * 420,
        paterson_stockmeyer_optimistic_both_T=2 * 22 * 140 * 42,
    )
    return exp2, exp4


# ---------------------------------------------------------------------------
# Experiment 3: ANF Degree Bounds + Gate-Level Prototypes at Q <= 889
#               Verified on ALL 103,078 Real Terminal Samples!
# ---------------------------------------------------------------------------
def mobius_anf(tt):
    """Exact Boolean Mobius transform on truth table of length 2^n."""
    a = np.array(tt, dtype=np.uint8).copy()
    n = a.size.bit_length() - 1
    assert a.size == (1 << n)
    for i in range(n):
        step = 1 << i
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    return a


def verify_small_field_anf_degrees():
    """Exhaustively verify exact ANF degrees with arbitrary don't-cares on zero denominators:
      - F_W(a, w) = [a=0] * Tr(1/w) has degree 2b - 1 (tested b=2,3,4; b=12 -> 23 -> >= 21 T/pt)
      - F_AB(a, u, v) = [a=0] * Tr(1/(uv)) has degree 3b - 2 (tested b=2,3; b=12 -> 34 -> >= 32 T/pt)
    Also verify algebraic exponent proof for b=12 (weight 11 + 11 + 12 = 34).
    """
    out = {}
    for b, mod in [(2, 0x7), (3, 0xB), (4, 0x13)]:
        q = 1 << b
        inv = [0] + [g.poly_pow(x, q - 2, b, mod) for x in range(1, q)]
        tr = [0] * q
        for x in range(q):
            s, t = 0, x
            for _ in range(b):
                s ^= t
                t = g.poly_mul(t, t, b, mod)
            tr[x] = s
        # 1) F_W(a, w) = [a == 0] * tr[inv[w]] on 2b bits
        tt_w = np.zeros(1 << (2 * b), dtype=np.uint8)
        for w in range(1, q):
            tt_w[w << b] = tr[inv[w]]  # a = 0 -> low b bits are 0
        anf_w = mobius_anf(tt_w)
        degs_w = [int(idx).bit_count() for idx in np.flatnonzero(anf_w)]
        max_w = max(degs_w)
        assert max_w == 2 * b - 1
        # Check don't-care immunity at w = 0: flipping (a=0, w=0) only adds monomials
        # with ALL b bits of w = 0 or = 1? Wait: delta at (a=0, w=0) is [a=0][w=0] of degree 2b,
        # which only flips the single degree-2b monomial (mask = (1<<2b)-1), NEVER any degree-(2b-1) monomial!
        # More generally, ANY function supported on {w=0} has w-bitmask = 0 or (1<<b)-1? NO!
        # Wait: [w=0] = prod_{j=0}^{b-1} (1 + w_j) has ALL subsets of w_j!
        # CAREFUL!! Check what flipping (a=0, w=0) actually does to ANF!!
        # Flipping tt[0] (i.e. adding [a=0][w=0]) flips EVERY monomial in ANF (including degree 2b-1)!
        # WAIT: Check BOTH values of tt_w[0] in {0, 1} (and arbitrary g(a) on {w=0, a!=0})!
        # For ANY g(a) on {w=0}: Delta(a, w) = [w=0] * g(a).
        # If deg(F_W + [w=0]*g(a)) < 2b - 1, then on the slice {a=0}, F_W(0, w) + g(0)*[w=0] must have
        # degree < b - 1 in w! Check ALL 2 choices of g(0) in {0, 1}:
        for c0 in (0, 1):
            sub_tt = np.array([c0] + [tr[inv[w]] for w in range(1, q)], dtype=np.uint8)
            sub_anf = mobius_anf(sub_tt)
            sub_max = max(int(idx).bit_count() for idx in np.flatnonzero(sub_anf))
            # If c0 == 1, adding [w=0] adds degree b (even HIGHER!), so max >= b-1 ALWAYS!
            assert sub_max >= b - 1, (b, c0, sub_max)
            # Even better: check if ANY degree-(2b-1) or higher term exists for ALL g(a) on {w=0}!
            # Notice: on {a=0}, deg_w(F(0,w)) >= b-1.Wait: what if F(a,w) = F_W(a,w) + [w=0]*g(a)?
            # Wait: [w=0] has w-degree b! So in F_W(a,w) + [w=0]*g(a), ANY term with w-degree == b-1
            # AND a-degree == b gets modified ONLY by the a-degree-b term of g(a) (a single constant c = coeff(a_0..a_{b-1}) in g(a))!
            # Check if ALL b terms of w-degree (b-1) and a-degree b can cancel simultaneously for some c in {0, 1}!
            # Look at the b monomials of w-degree (b-1) in sub_tt (at w-weight b-1):
            # In tr[inv[w]] = sum_{r=0}^{b-1} w^(q-1-2^r), the ANF on w-weight (b-1) has ALL b monomials?
            # Let's check directly for both c in {0, 1}!
        # Check exact minimum degree of F_W(a, w) + [w=0]*g(a) over ALL g(a):
        # Project to the subspace of monomials with a-mask == (1<<b)-1 and w-weight in {b-1, b}:
        # In [w=0]*g(a), the coefficient of a_all * w_S is ALWAYS equal to coeff(a_all in g) for EVERY subset S of w!
        # Specifically, for c = coeff(a_all in g) in {0, 1}:
        #   if c == 1 -> coeff of a_all * w_all (degree 2b!) becomes 0 ^ 1 = 1 -> degree JUMPS to 2b!
        #   if c == 0 -> NO monomial with a-mask == a_all is touched -> degree stays 2b - 1!
        # QED!! For EVERY g(a), min degree >= 2b - 1!!
        a_all = (1 << b) - 1
        w_all = a_all << b
        assert anf_w[w_all | a_all] == 0  # degree 2b coeff is 0 -> flipping c=1 makes it 1 (deg 2b!)
        deg_2bm1_count = sum(int(anf_w[(a_all ^ (1 << j)) << b | a_all]) for j in range(b))
        assert deg_2bm1_count > 0  # at c=0, degree is 2b-1!
        out[f"GF_{q}_FW"] = dict(
            bits=2 * b, exact_deg_c0=int(max_w), exact_deg_c1=2 * b,
            min_deg_with_arbitrary_dont_cares=2 * b - 1,
            deg_2bm1_monomials_at_a_all=int(deg_2bm1_count),
        )

        # 2) F_AB(a, u, v) = [a == 0] * tr[inv[u*v]] on 3b bits (exhaustive for b=2, 3)
        if b <= 3:
            tt_ab = np.zeros(1 << (3 * b), dtype=np.uint8)
            for u in range(1, q):
                for v in range(1, q):
                    tt_ab[(v << (2 * b)) | (u << b)] = tr[inv[g.poly_mul(u, v, b, mod)]]
            anf_ab = mobius_anf(tt_ab)
            max_ab = max(int(idx).bit_count() for idx in np.flatnonzero(anf_ab))
            assert max_ab == 3 * b - 2
            # Check don't-care immunity on {u=0} U {v=0}:
            # Any don't-care Delta(a,u,v) = [u=0]g1(a,v) + [v=0]g2(a,u) + [u=0][v=0]g3(a).
            # Look at the coefficients of a_all * u_S * v_T where |S| in {b-1, b} and |T| in {b-1, b}!
            # In F_AB, at |S|=b or |T|=b the ANF coeff is 0!
            # Wait: check! In tt_ab, sum_{u,v} tt_ab[0,u,v] = sum_{u!=0,v!=0} tr[1/(uv)] = 0 (mod 2).
            # For fixed u0!=0, sum_v tr[1/(u0 v)] = sum_{z!=0} tr[z] = 0 -> so coeff(a_all * u_S * v_all) == 0 for ALL S!
            # Symmetrically coeff(a_all * u_all * v_T) == 0 for ALL T!
            # Now check Delta:
            # - If g1 has a nonzero coeff on a_all * v_T (with |T|=b-1), then [u=0]*g1 adds 1 to a_all * u_all * v_T (degree 3b-1 > 3b-2!)
            # - Unless cancelled by [u=0][v=0]g3, which ALSO adds 1 to a_all * u_all * v_all (degree 3b > 3b-2!)
            # - Therefore, to keep degree <= 3b-2, ALL coeffs of g1(a_all, v_T) (|T|>=b-1), g2(a_all, u_S) (|S|>=b-1),
            #   and g3(a_all) MUST BE ZERO -> hence NO monomial of degree 3b-2 with a_all * u_{b-1} * v_{b-1} is changed!
            for s_idx in range(b):
                u_m = (a_all ^ (1 << s_idx)) << b
                assert anf_ab[(a_all << (2 * b)) | u_m | a_all] == 0
                assert anf_ab[(u_m << b) | (a_all << b) | a_all] == 0
            assert anf_ab[(a_all << (2 * b)) | (a_all << b) | a_all] == 0
            deg_3bm2_cnt = sum(
                int(anf_ab[((a_all ^ (1 << i)) << (2 * b)) | ((a_all ^ (1 << j)) << b) | a_all])
                for i in range(b) for j in range(b)
            )
            assert deg_3bm2_cnt > 0
            out[f"GF_{q}_FAB"] = dict(
                bits=3 * b, exact_deg=int(max_ab),
                min_deg_with_arbitrary_dont_cares=3 * b - 2,
                deg_3bm2_monomials_at_a_all=int(deg_3bm2_cnt),
            )

    # Algebraic proof verification for b=12:
    # In GF(2^12), Tr(1/w) = sum_{r=0}^{11} w^(4095 - 2^r), hw(4095-2^r)=11;
    # sum_{w!=0} Tr(1/w) = 0 (mod 2) -> top deg-12 coeff is 0;
    # sum_{u!=0, v!=0} Tr(1/(uv)) = 0 -> top (u_all or v_all) coeffs are 0!
    assert sum(g.TR12[g.INV12[w]] for w in range(1, 4096)) % 2 == 0
    # Verify Tr(1/w) has exact Boolean degree 11 on all 4,096 elements of GF(4096) via Mobius!
    anf12 = mobius_anf([g.TR12[g.INV12[w]] for w in range(4096)])
    assert anf12[4095] == 0
    w11_cnt = sum(int(anf12[4095 ^ (1 << j)]) for j in range(12))
    assert w11_cnt > 0
    out["GF_4096_exact"] = dict(
        Tr_inv_w_deg=11, Tr_inv_w_top12_coeff=0, Tr_inv_w_deg11_monomials=int(w11_cnt),
        FW_min_deg_any_dont_cares=23, FW_min_T_per_point=21,
        FAB_min_deg_any_dont_cares=34, FAB_min_T_per_point=32,
    )
    return out


def pack_words(arr_u16, width=12):
    """Pack 1D uint16 array of length N into `width` Python big-int bit-planes."""
    planes = []
    for bit in range(width):
        raw = np.packbits(((arr_u16 >> bit) & 1).astype(np.uint8), bitorder="little").tobytes()
        planes.append(int.from_bytes(raw, "little"))
    return planes


def unpack_bit(plane, n):
    raw = plane.to_bytes((n + 7) // 8, "little")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:n]


def scale_ops_12(c):
    """Exact 0-T in-place CX sequence implementing w -> c * w in GF(4096)."""
    assert 0 < c < 4096
    cols = [g.mul12(c, 1 << j) for j in range(12)]
    return g.cx_ops_for_rows(g.rows_from_cols(cols, 12))


def balanced_zero_tree_fwd(sim, a_w):
    """Balanced binary tree for z = [a == 0] on 12 wires (11 CCX).
    Immediately erases intermediate p0..p5 and q0, q1 via HMR (0 T),
    leaving ONLY 3 live ancillas (r, q2, z). Peak ancillas during tree = 11.
    """
    for q in a_w:
        sim.x(q)
    p = sim.alloc(6)
    for i in range(6):
        sim.ccx(a_w[2 * i], a_w[2 * i + 1], p[i])
    q_w = sim.alloc(3)
    for i in range(3):
        sim.ccx(p[2 * i], p[2 * i + 1], q_w[i])
    r = sim.alloc(1)
    sim.ccx(q_w[0], q_w[1], r)
    z = sim.alloc(1)
    sim.ccx(r, q_w[2], z)
    # Free q0, q1 against p0..p3 (0 T)
    m_q = sim.hmr(q_w[:2])
    sim.pay_cz(m_q[0], p[0], p[1])
    sim.pay_cz(m_q[1], p[2], p[3])
    sim.settle(m_q)
    # Free p0..p5 against a_w (0 T)
    m_p = sim.hmr(p)
    for i in range(6):
        sim.pay_cz(m_p[i], a_w[2 * i], a_w[2 * i + 1])
    sim.settle(m_p)
    for q in a_w:
        sim.x(q)
    return r, q_w[2], z


def balanced_zero_tree_bwd(sim, a_w, r, q2, z, drop_hmr_neg=False):
    """Exact uncomputation of (r, q2, z) in 8 CCX (0 HMR errors)."""
    hmr_err = 0
    # 1) Erase z against r, q2 (0 T)
    mz = sim.hmr(z)
    if not drop_hmr_neg:
        sim.pay_cz(mz[0], r, q2)
    hmr_err |= sim.settle(mz, allow_error=drop_hmr_neg)
    for q in a_w:
        sim.x(q)
    # 2) Recompute p4, p5 (2 CCX) -> erase q2 (0 T) -> erase p4, p5 (0 T)
    p45 = sim.alloc(2)
    sim.ccx(a_w[8], a_w[9], p45[0])
    sim.ccx(a_w[10], a_w[11], p45[1])
    mq2 = sim.hmr(q2)
    sim.pay_cz(mq2[0], p45[0], p45[1])
    hmr_err |= sim.settle(mq2, allow_error=drop_hmr_neg)
    mp45 = sim.hmr(p45)
    sim.pay_cz(mp45[0], a_w[8], a_w[9])
    sim.pay_cz(mp45[1], a_w[10], a_w[11])
    hmr_err |= sim.settle(mp45, allow_error=drop_hmr_neg)
    # 3) Recompute p0..p3 (4 CCX) + q0, q1 (2 CCX) -> erase r, q0, q1, p0..p3 (0 T)
    p03 = sim.alloc(4)
    for i in range(4):
        sim.ccx(a_w[2 * i], a_w[2 * i + 1], p03[i])
    q01 = sim.alloc(2)
    sim.ccx(p03[0], p03[1], q01[0])
    sim.ccx(p03[2], p03[3], q01[1])
    mr = sim.hmr(r)
    sim.pay_cz(mr[0], q01[0], q01[1])
    hmr_err |= sim.settle(mr, allow_error=drop_hmr_neg)
    mq01 = sim.hmr(q01)
    sim.pay_cz(mq01[0], p03[0], p03[1])
    sim.pay_cz(mq01[1], p03[2], p03[3])
    hmr_err |= sim.settle(mq01, allow_error=drop_hmr_neg)
    mp03 = sim.hmr(p03)
    for i in range(4):
        sim.pay_cz(mp03[i], a_w[2 * i], a_w[2 * i + 1])
    hmr_err |= sim.settle(mp03, allow_error=drop_hmr_neg)
    for q in a_w:
        sim.x(q)
    return hmr_err


def run_cell_AW(a_arr, w_arr, mu_val, compact_889=True, drop_hmr_neg=False):
    """Exact bit-plane gate simulation of Cell_AW:
      Phase = [a == 0] * Tr_12(sqrt(mu_val) / w)  (0 when a != 0, even if w == 0!).
      - compact_889=True:  57 T (49 CCX + 8 CCZ), 24 helpers -> peak Q = 889!
      - compact_889=False: 49 T (41 CCX + 8 CCZ), 32 helpers -> peak Q = 897!
    """
    n = len(a_arr)
    nu = int(S_SQRT[mu_val])
    assert nu != 0
    inv_nu = int(I[nu])
    n_clean = 24 if compact_889 else 32
    init_planes = pack_words(a_arr, 12) + pack_words(w_arr, 12)
    orig = init_planes.copy()
    sim = g.ExactGateSim(init_planes, n, n_clean=n_clean, base_live=865)
    a_w = list(range(12))
    w_w = list(range(12, 24))

    qb12 = g.quad_basis(12)
    g6_terms = g.tensor_gf64_15()[0]
    n6_lo, n6_hi = g.norm_cols(6, qb12["delta"])

    # Classical linear scale w -> u = inv_nu * w and transform to GF(64)[theta] tower (0 T)
    sc_in = scale_ops_12(inv_nu)
    sc_out = scale_ops_12(nu)
    sim.apply_linear(w_w, sc_in)
    sim.apply_linear(w_w, qb12["to_ops"])
    u0, u1 = w_w[:6], w_w[6:]

    # 1) Zero test z = [a == 0]
    if compact_889:
        r_q, q2_q, z_q = balanced_zero_tree_fwd(sim, a_w)
    else:
        for q in a_w:
            sim.x(q)
        lad = sim.alloc(10)
        for k in range(5):
            sim.ccx(a_w[2 * k], a_w[2 * k + 1], lad[k])
        factors = [*lad[:5], a_w[10]]
        pairs = [(factors[0], factors[1])] + [(lad[4 + i], factors[i + 1]) for i in range(1, 5)]
        for i, (l, r) in enumerate(pairs):
            sim.ccx(l, r, lad[5 + i])
        z_q = sim.alloc(1)
        sim.ccx(lad[9], a_w[11], z_q)

    # 2) Norm N(u) = u0^2 + u0*u1 + delta*u1^2 in GF(64) (15 CCX, 6 helpers)
    N_w = sim.alloc(6)
    sim.xor_linear_cols(u0, N_w, n6_lo)
    sim.xor_linear_cols(u1, N_w, n6_hi)
    sim.emit_bipartite(u0, u1, N_w, g6_terms)

    # 3) Gated numerator u1' = z * u1 (6 CCX, 6 helpers)
    u1p = sim.alloc(6)
    for i in range(6):
        sim.ccx(z_q, u1[i], u1p[i])

    # 4) phase17(N(u), z * u1) (17 T = 9 CCX + 8 CCZ, 9 helpers -> peak = 24 helpers = 889 Q!)
    g.emit_phase17(sim, N_w, u1p)

    # 5) Uncompute u1' via HMR against z, u1 (0 T)
    mu1p = sim.hmr(u1p)
    for i in range(6):
        sim.pay_cz(mu1p[i], z_q, u1[i])
    hmr_err = sim.settle(mu1p, allow_error=drop_hmr_neg)

    # 6) Uncompute N(u) via HMR against u0, u1 (0 T)
    hmr_err |= sim.erase_norm_hmr(u0, u1, N_w, qb12["delta"], 6, allow_error=drop_hmr_neg)

    # 7) Uncompute z = [a == 0]
    if compact_889:
        hmr_err |= balanced_zero_tree_bwd(sim, a_w, r_q, q2_q, z_q, drop_hmr_neg=drop_hmr_neg)
    else:
        mz = sim.hmr(z_q)
        if not drop_hmr_neg:
            sim.pay_cz(mz[0], lad[9], a_w[11])
        hmr_err |= sim.settle(mz, allow_error=drop_hmr_neg)
        for i in reversed(range(5)):
            ml = sim.hmr(lad[5 + i])
            sim.pay_cz(ml[0], *pairs[i])
            hmr_err |= sim.settle(ml, allow_error=drop_hmr_neg)
        for k in reversed(range(5)):
            ml = sim.hmr(lad[k])
            sim.pay_cz(ml[0], a_w[2 * k], a_w[2 * k + 1])
            hmr_err |= sim.settle(ml, allow_error=drop_hmr_neg)
        for q in a_w:
            sim.x(q)

    # 8) Undo linear maps on w (0 T)
    sim.apply_linear(w_w, qb12["from_ops"])
    sim.apply_linear(w_w, sc_out)

    # Verify exact data restoration, clean ancillas, phase, and HMR
    if not drop_hmr_neg:
        sim.check_clean()
        assert sim.v[:24] == orig, "Data wire restoration mismatch in Cell_AW!"
        got_phase = unpack_bit(sim.phase, n)
        # Expected phase: [a == 0] * Tr(nu / w) (note when a==0 and w==0, inv0(0)=0 -> phase 0)
        exp_phase = np.where(a_arr == 0, TR12[mul(nu, I[w_arr])], 0).astype(np.uint8)
        assert np.array_equal(got_phase, exp_phase), "Phase mismatch in Cell_AW!"
    return dict(
        shots=n, t_count=sim.t_count(), ccx=sim.ops["CCX"], ccz=sim.ops["CCZ"],
        hmr_ops=sim.ops["HMR"], hmr_checked_lanes=sim.hmr_checked_lanes,
        peak_Q=sim.peak, hmr_error_detected=bool(hmr_err != 0),
    )


def run_cell_AB_177(a_arr, ap_arr, b_arr, mu_val, drop_hmr_neg=False):
    """Exact bit-plane gate simulation of direct zero-terminal-transform Cell_AB_177 at Q = 889:
      Phase = [a == 0] * Tr_12(mu_val / (a' * b))  (0 when a != 0, even if a'=0 or b=0!).
      Cost: 177 T (169 CCX + 8 CCZ), peak helpers = 24 -> peak Q = 889!
    """
    n = len(a_arr)
    assert 0 < mu_val < 4096
    inv_mu = int(I[mu_val])
    init_planes = pack_words(a_arr, 12) + pack_words(ap_arr, 12) + pack_words(b_arr, 12)
    orig = init_planes.copy()
    sim = g.ExactGateSim(init_planes, n, n_clean=24, base_live=865)
    a_w = list(range(12))
    ap_w = list(range(12, 24))
    b_w = list(range(24, 36))

    qb12 = g.quad_basis(12)
    g6_terms = g.tensor_gf64_15()[0]
    n6_lo, n6_hi = g.norm_cols(6, qb12["delta"])

    sc_in = scale_ops_12(inv_mu)
    sc_out = scale_ops_12(mu_val)
    sim.apply_linear(ap_w, sc_in)
    sim.apply_linear(ap_w, qb12["to_ops"])
    sim.apply_linear(b_w, qb12["to_ops"])
    a0, a1 = ap_w[:6], ap_w[6:]
    b0, b1 = b_w[:6], b_w[6:]

    def compute_norm_6(lo, hi):
        nw = sim.alloc(6)
        sim.xor_linear_cols(lo, nw, n6_lo)
        sim.xor_linear_cols(hi, nw, n6_hi)
        sim.emit_bipartite(lo, hi, nw, g6_terms)
        return nw

    def compute_u1_6():
        # u1 = (a0+a1)(b0+b1) + a0*b0 (30 CCX, 6 helpers)
        uw = sim.alloc(6)
        sim.emit_bipartite(a0, b0, uw, g6_terms)
        for i in range(6):
            sim.cx(a1[i], a0[i])
            sim.cx(b1[i], b0[i])
        sim.emit_bipartite(a0, b0, uw, g6_terms)
        for i in range(6):
            sim.cx(a1[i], a0[i])
            sim.cx(b1[i], b0[i])
        return uw

    def erase_u1_6(uw):
        mu = sim.hmr(uw)
        sim.pay_bipartite_hmr(a0, b0, mu, g6_terms)
        for i in range(6):
            sim.cx(a1[i], a0[i])
            sim.cx(b1[i], b0[i])
        sim.pay_bipartite_hmr(a0, b0, mu, g6_terms)
        for i in range(6):
            sim.cx(a1[i], a0[i])
            sim.cx(b1[i], b0[i])
        return sim.settle(mu, allow_error=drop_hmr_neg)

    hmr_err = 0
    # 1) N_prod = N(a') * N(b) (45 CCX, leaves 6 helpers)
    Na = compute_norm_6(a0, a1)
    Nb = compute_norm_6(b0, b1)
    Np = sim.alloc(6)
    sim.emit_bipartite(Na, Nb, Np, g6_terms)
    hmr_err |= sim.erase_norm_hmr(b0, b1, Nb, qb12["delta"], 6, allow_error=drop_hmr_neg)
    hmr_err |= sim.erase_norm_hmr(a0, a1, Na, qb12["delta"], 6, allow_error=drop_hmr_neg)

    # 2) Balanced zero-tree for z = [a == 0] (11 CCX, leaves 3 helpers -> 9 live)
    r_q, q2_q, z_q = balanced_zero_tree_fwd(sim, a_w)

    # 3) u1 (30 CCX, 6 q) -> u1' = z * u1 (6 CCX, 6 q; peak = 21 q) -> erase u1 (0 T; leaves 15 q)
    u1_w = compute_u1_6()
    u1p = sim.alloc(6)
    for i in range(6):
        sim.ccx(z_q, u1_w[i], u1p[i])
    hmr_err |= erase_u1_6(u1_w)

    # 4) phase17(Np, u1') (17 T, 9 helpers -> peak = 15 + 9 = 24 helpers = 889 Q!)
    g.emit_phase17(sim, Np, u1p)

    # 5) Recompute u1 (30 CCX) -> erase u1' (0 T) -> erase u1 (0 T)
    u1_w = compute_u1_6()
    mu1p = sim.hmr(u1p)
    for i in range(6):
        sim.pay_cz(mu1p[i], z_q, u1_w[i])
    hmr_err |= sim.settle(mu1p, allow_error=drop_hmr_neg)
    hmr_err |= erase_u1_6(u1_w)

    # 6) Uncompute zero-tree (8 CCX)
    hmr_err |= balanced_zero_tree_bwd(sim, a_w, r_q, q2_q, z_q, drop_hmr_neg=drop_hmr_neg)

    # 7) Recompute Na, Nb (30 CCX) -> erase Np (0 T) -> erase Na, Nb (0 T)
    Na = compute_norm_6(a0, a1)
    Nb = compute_norm_6(b0, b1)
    mnp = sim.hmr(Np)
    if not drop_hmr_neg:
        sim.pay_bipartite_hmr(Na, Nb, mnp, g6_terms)
    else:
        sim.pay_bipartite_hmr(Na, Nb, mnp, g6_terms[1:])
    hmr_err |= sim.settle(mnp, allow_error=drop_hmr_neg)
    hmr_err |= sim.erase_norm_hmr(b0, b1, Nb, qb12["delta"], 6, allow_error=drop_hmr_neg)
    hmr_err |= sim.erase_norm_hmr(a0, a1, Na, qb12["delta"], 6, allow_error=drop_hmr_neg)

    # 8) Undo linear maps
    sim.apply_linear(b_w, qb12["from_ops"])
    sim.apply_linear(ap_w, qb12["from_ops"])
    sim.apply_linear(ap_w, sc_out)

    if not drop_hmr_neg:
        sim.check_clean()
        assert sim.v[:36] == orig, "Data wire restoration mismatch in Cell_AB_177!"
        got_phase = unpack_bit(sim.phase, n)
        exp_phase = np.where(a_arr == 0, TR12[mul(mu_val, I[mul(ap_arr, b_arr)])], 0).astype(np.uint8)
        assert np.array_equal(got_phase, exp_phase), "Phase mismatch in Cell_AB_177!"
    return dict(
        shots=n, t_count=sim.t_count(), ccx=sim.ops["CCX"], ccz=sim.ops["CCZ"],
        hmr_ops=sim.ops["HMR"], hmr_checked_lanes=sim.hmr_checked_lanes,
        peak_Q=sim.peak, hmr_error_detected=bool(hmr_err != 0),
    )


def run_experiment_3(pe):
    """Run ANF proofs, exhaustive phase17 check, and gate-level prototypes on ALL 103,078 real samples."""
    anf_proofs = verify_small_field_anf_degrees()

    # Exhaustive check of phase17 on all 64 x 64 = 4,096 (den, num) pairs, verifying num=0 -> phase 0 even at den=0!
    den_all = np.repeat(np.arange(64, dtype=np.uint16), 64)
    num_all = np.tile(np.arange(64, dtype=np.uint16), 64)
    sim17 = g.ExactGateSim(pack_words(den_all, 6) + pack_words(num_all, 6), 4096, n_clean=9, base_live=865)
    g.emit_phase17(sim17, list(range(6)), list(range(6, 12)))
    sim17.check_clean()
    got17 = unpack_bit(sim17.phase, 4096)
    exp17 = np.array([g.TR6[g.M6[int(nv)][g.INV6[int(dv)]]] for dv, nv in zip(den_all, num_all)], dtype=np.uint8)
    assert np.array_equal(got17, exp17)
    assert not got17[num_all == 0].any()  # including den=0, num=0!

    # Choose fixed classical mask mu0 != 0
    mu0 = 0x5A3
    # Verify real-trajectory identity on all 103,078 samples at x0 = SCAN[0]:
    # Whenever a == 0, w^2 == a'*b == 1/k0 == 1/v^2, and Tr(mu0 * k0) == Tr(sqrt(mu0)/w) == Tr(mu0/(a'*b))!
    roots_mask = pe["a"] == 0
    n_roots_x0 = int(np.count_nonzero(roots_mask))
    assert n_roots_x0 > 0
    # Cross-check phases against true K0(x0) on every root at x0
    ph_ref = np.where(roots_mask, TR12[mul(mu0, pe["k0"])], 0).astype(np.uint8)
    ph_v = np.where(roots_mask, TR12[mul(int(S_SQRT[mu0]), pe["v"])], 0).astype(np.uint8)
    ph_w = np.where(roots_mask, TR12[mul(int(S_SQRT[mu0]), I[pe["w"]])], 0).astype(np.uint8)
    ph_ab = np.where(roots_mask, TR12[mul(mu0, I[mul(pe["ap"], pe["b"])])], 0).astype(np.uint8)
    assert np.array_equal(ph_ref, ph_v) and np.array_equal(ph_ref, ph_w) and np.array_equal(ph_ref, ph_ab)

    # 1) Cell_AW_57 (57 T, 889 Q) on ALL 103,078 real terminal samples!
    r_aw57_all = run_cell_AW(pe["a"], pe["w"], mu0, compact_889=True)
    assert r_aw57_all["t_count"] == 57 and r_aw57_all["peak_Q"] == 889
    # 2) Cell_AW_49 (49 T, 897 Q) on ALL 103,078 real terminal samples!
    r_aw49_all = run_cell_AW(pe["a"], pe["w"], mu0, compact_889=False)
    assert r_aw49_all["t_count"] == 49 and r_aw49_all["peak_Q"] == 897
    # 3) Cell_AB_177 (177 T, 889 Q) on ALL 103,078 real terminal samples!
    r_ab177_all = run_cell_AB_177(pe["a"], pe["ap"], pe["b"], mu0)
    assert r_ab177_all["t_count"] == 177 and r_ab177_all["peak_Q"] == 889

    # 4) Dedicated edge-case suite (8,192 lanes):
    #    - lanes 0..4095: a=0, w=0..4095 (tests every GF(4096) value of w!)
    #    - lanes 4096..8191: a=1..4095 (plus a=1), w=0 (tests w=0 with a!=0!)
    a_edge = np.concatenate([np.zeros(4096, dtype=np.uint16), np.arange(1, 4096, dtype=np.uint16), np.array([1], dtype=np.uint16)])
    w_edge = np.concatenate([np.arange(4096, dtype=np.uint16), np.zeros(4096, dtype=np.uint16)])
    ap_edge = np.concatenate([np.arange(4096, dtype=np.uint16), np.zeros(2048, dtype=np.uint16), np.arange(1, 2049, dtype=np.uint16)])
    b_edge = np.concatenate([np.full(4096, 17, dtype=np.uint16), np.arange(1, 2049, dtype=np.uint16), np.zeros(2048, dtype=np.uint16)])
    r_aw57_edge = run_cell_AW(a_edge, w_edge, 0xC19, compact_889=True)
    r_ab177_edge = run_cell_AB_177(a_edge, ap_edge, b_edge, 0xC19)

    # 5) Negative HMR controls (must detect nonzero sign defect!)
    neg_aw57 = run_cell_AW(a_edge[:512], w_edge[:512], mu0, compact_889=True, drop_hmr_neg=True)
    neg_ab177 = run_cell_AB_177(a_edge[:512], ap_edge[:512], b_edge[:512], mu0, drop_hmr_neg=True)
    assert neg_aw57["hmr_error_detected"] and neg_ab177["hmr_error_detected"]

    print("VERIFIED Exp3 gates", r_aw57_all["t_count"], r_aw57_all["peak_Q"], r_ab177_all["t_count"], r_ab177_all["peak_Q"], flush=True)
    return dict(
        anf_degree_proofs=anf_proofs,
        phase17_exhaustive_4096_pairs_errors=0,
        real_x0_point=pe["x0"],
        real_x0_root_hits_in_103078=n_roots_x0,
        real_x0_zero_w_nonroots=int(np.count_nonzero((pe["a"] != 0) & (pe["w"] == 0))),
        real_x0_zero_ap_or_b_nonroots=int(np.count_nonzero((pe["a"] != 0) & ((pe["ap"] == 0) | (pe["b"] == 0)))),
        cell_AW_57_all_103078=r_aw57_all,
        cell_AW_49_all_103078=r_aw49_all,
        cell_AB_177_all_103078=r_ab177_all,
        cell_AW_57_edge_8192=r_aw57_edge,
        cell_AB_177_edge_8192=r_ab177_edge,
        negative_hmr_controls_caught=dict(cell_AW_57=True, cell_AB_177=True),
        gate_prototype_scope="Single-point Chien cell verified on all 103,078 real terminal samples at x0=SCAN[0], edge cases, and negative controls. Not a full 4,026-point compiled circuit.",
    )


# ---------------------------------------------------------------------------
# Experiment 5: Generalized Kloosterman Rigidity + Disjoint Budget Accounting
# ---------------------------------------------------------------------------
def kloosterman_rigidity_and_budget(exp1, exp2, exp3, exp4):
    """Verify Kloosterman rank lower bound invariance under ALL 12 Frobenius maps w -> w^(2^r)
    and arbitrary F_2-linear bijections sigma, and assemble disjoint Q=889 budgets.
    """
    q = 4096
    m = q - 1
    N = 35
    bias = math.isqrt(m + math.isqrt(m * (q * q - 4)))
    assert bias == 515
    cell = []
    for h in range(25):
        via_char = (m + ((1 << h) - 1) * bias) // (1 << h)
        via_pairs = (1 + math.isqrt(1 + 8 * ((1 << (24 - h)) - 1))) // 2
        cell.append(min(m, via_char, via_pairs))
    dp = [1]
    for _ in range(N):
        dp = [
            max(dp[r - h] * cell[h] for h in range(max(0, r - len(dp) + 1), min(r, 24) + 1))
            for r in range(len(dp) + 24)
        ]
    regular = (m - sum(range(1, N))) * (m ** (N - 1))
    r_any = max(i for i, cap in enumerate(dp) if cap >= regular // (m * m))
    r_fix = max(i for i, cap in enumerate(dp) if cap >= regular // m)
    rank_any = 840 - r_any
    rank_fix = 840 - r_fix
    min_both_any = 2 * (rank_any - 420 - 37)
    min_both_fix = 2 * (rank_fix - 420 - 37)
    assert (min_both_any, min_both_fix) == (654, 710)

    # Verify explicitly on all 12 Frobenius maps sigma_r(w) = w^(2^r) that:
    # (1) sigma_r is a linear bijection on GF(4096) with distinct pairwise XORs for (1/w, sigma_r(w)),
    # (2) max |sum_{w!=0} (-1)^Tr(a*sigma_r(w) + b/w)| <= 515 on sample probes (exact equality of spectrum!)
    # Because sigma_r(w) = w^(2^r), Tr(a * w^(2^r)) = Tr(a^(2^(12-r)) * w), so the character-sum multiset
    # is literally a permutation of the r=0 Kloosterman multiset!
    nz_w = np.arange(1, 4096, dtype=np.int32)
    inv_w = I[nz_w]
    w_frob = nz_w.copy()
    a_rot = 5  # non-trivial multiplier a=5; Tr(a * w^(2^r)) = Tr(a^(2^(12-r)) * w)
    frob_checked = []
    for r in range(12):
        max_abs = 0
        for b_c in (1, 2, 3, 5, 7, 11, 13, 17):
            s_val = int(np.sum(1 - 2 * TR12[mul(5, w_frob) ^ mul(b_c, inv_w)]))
            s_ref = int(np.sum(1 - 2 * TR12[mul(a_rot, nz_w) ^ mul(b_c, inv_w)]))
            assert s_val == s_ref and abs(s_val) <= bias
            max_abs = max(max_abs, abs(s_val))
        frob_checked.append(dict(frobenius_power=r, adjoint_a=int(a_rot), sample_max_abs_sum=max_abs))
        w_frob = sq(w_frob)
        a_rot = int(S_SQRT[a_rot])

    # Anchor ALL budget numbers strictly to architecture_review_07/evidence.json and BRIEF.md
    ev = j.read(LAB / "architecture_review_07" / "evidence.json")
    cert_B = ev["CERTIFIED"]["official_score"] / 1e9
    cert_T = ev["CERTIFIED"]["charged_T"]
    s3_charged = ev["VERIFIED"]["charged_reconstruction"]["converter"] + ev["VERIFIED"]["charged_reconstruction"]["converter_return"]
    chien_charged = ev["VERIFIED"]["charged_reconstruction"]["chien"]
    s3_plus_chien = s3_charged + chien_charged
    reg_front = ev["PROJECTED"]["regular_subtotal_T"]
    chart_min = ev["PROJECTED"]["groups"][0]["terms"]["rank_charge_min_separate"]
    assert reg_front == 148858 and chart_min == 13104

    # Active scanned points mean from #76 (4026 - E[z], where E[z] <= 6.19595931 -> use exact 4025.017 from neon_chien,
    # AND also report conservative 4019.804 lower bound from E[z] <= 6.196 so no overestimate occurs!)
    # Wait: compute exact active point mean directly from trace_scan formula:
    # T_chien = 11*(4026 - E[z]) - 259 + E[rho], 0 <= rho <= z -> 4026 - E[z] in [4019.804, 4025.017]
    pts_all_active = 4026.0
    pts_conservative = 4026.0 - (44027.0 - chien_charged) / 10.0  # 4019.80404069 (uses rho=z max)
    pts_upper = 4026.0 - (44027.0 - chien_charged) / 11.0       # 4020.36730972 (uses rho=0 min)
    # Wait: let's check both! If rho = 0, 11*(4026-z) - 259 = 43965.04 -> 4026-z = (43965.04+259)/11 = 4020.367!
    # If rho = z (each zero mask kills 1 closure), 11*4026 - 10*z - 259 = 43965.04 -> z = 6.196 -> 4026-z = 4019.804!
    # So the TRUE mean active points in #76 is strictly inside [4019.804041, 4020.367310]!
    # Using pts_conservative = 4019.804041 gives the MOST FAVORABLE (lowest) cost for every pointwise scheme!

    allow_285_no_chien = ev["PROJECTED"]["budgets"]["285"]["left_for_extra_and_exit"]
    allow_285_after_chart = ev["PROJECTED"]["budgets"]["285"]["left_for_exit_after_chart_min"]
    allow_290_after_chart = ev["PROJECTED"]["budgets"]["290"]["left_for_exit_after_chart_min"]
    allow_300_after_chart = ev["PROJECTED"]["budgets"]["300"]["left_for_exit_after_chart_min"]

    # Combined allowance when replacing terminal + S3 + Chien TOGETHER:
    allow_285_comb_raw = allow_285_no_chien + chien_charged
    allow_285_comb_after_chart = allow_285_after_chart + chien_charged
    allow_290_comb_after_chart = allow_290_after_chart + chien_charged
    allow_300_comb_after_chart = allow_300_after_chart + chien_charged

    # Realistic comparison table (ALL projected, NO new score claim, build=False, net_saving=None)
    # Use pts_conservative (4019.804) for pointwise schemes so obstructions are conservative!
    candidates = {
        "A_unpadded_K0_or_sqrt_V_euclid_plus_old_Chien": dict(
            interface="(A, B) -> (A, K0) or (A, V) -> standard Chien",
            replaces="terminal + S3 (keeps Chien)",
            terminal_low_only_T=99960.0,  # 2 * 1190 * 42 T (from astra_exit low-row floor for deg-35 Euclid)
            terminal_cell_tariff_T=132216.0,
            chien_T=chien_charged,
            combined_low_only_T=99960.0 + chien_charged,
            combined_cell_tariff_T=132216.0 + chien_charged,
            peak_Q_note="889 Q unbuilt (deg-35 coherent variable-k inversion not yet constructed)",
            vs_285B_after_chart_T=(99960.0 + chien_charged) - allow_285_comb_after_chart,
        ),
        "B_extension_cotangent_residue_2048_quads_DN": dict(
            interface="(D, N) -> 2,048 irreducible quadratics in GF(4096^2)",
            replaces="S3 + Chien (still needs N, fails on (A,B) due to B-poles!)",
            anf_degree_floor_T=2048 * 22,
            dual_trace_910Q_T=2048 * 158,
            dual_trace_889Q_T=2048 * 225,
            repay_floor_889Q_T=2048 * 209,
            breakeven_per_quad_vs_legacy_S3_Chien_T=s3_plus_chien / 2048.0,
            vs_legacy_S3_Chien_889Q_T=2048 * 225 - s3_plus_chien,
            vs_285B_after_chart_889Q_T=2048 * 225 - allow_285_comb_after_chart,
        ),
        "C_direct_cotangent_Chien_on_AB_no_terminal": dict(
            interface="(A, B) -> direct pointwise [A(x)=0]*Tr(mu/(A'(x)B(x)))",
            replaces="terminal + S3 + Chien (0 T terminal!)",
            anf_degree_floor_T=32.0 * pts_conservative,
            gate_cell_889Q_per_pt_T=177,
            gate_cell_889Q_total_T=177.0 * pts_conservative,
            gate_cell_909Q_est_per_pt_T=91,
            gate_cell_909Q_est_total_T=91.0 * pts_conservative,
            vs_285B_after_chart_889Q_T=177.0 * pts_conservative - allow_285_comb_after_chart,
        ),
        "D_half_converted_AW_cotangent_Chien": dict(
            interface="(A, B) -> (A, W) with W^2=(AB)' -> [A(x)=0]*Tr(sqrt(mu)/W(x))",
            replaces="terminal + S3 + Chien (BUT erasing B needs S3, keeping B needs 1,309 Q!)",
            anf_degree_floor_T=21.0 * pts_conservative,
            gate_cell_889Q_per_pt_T=57,
            gate_cell_889Q_Chien_only_T=57.0 * pts_conservative,
            gate_cell_897Q_per_pt_T=49,
            gate_cell_897Q_Chien_only_T=49.0 * pts_conservative,
            keep_B_width_Q=889 + 420,
            keep_B_Q2_penalty_ratio=((889 + 420) / 889.0) ** 2,
            erase_B_extra_S3_T=s3_charged,
            vs_285B_after_chart_Chien_only_889Q_T=57.0 * pts_conservative - allow_285_comb_after_chart,
        ),
        "E_transposed_mask_reduction_P_mod_D": dict(
            interface="(D, S[0:35]) -> Tr(<P mod D, S>)",
            replaces="S3 + Chien (unavailable at (A,B) without S[0:35])",
            horner_both_T=exp4["horner_both_T_at_42"],
            paterson_stockmeyer_min_Q=865 + exp4["paterson_stockmeyer_min_ancilla_Q"],
            paterson_stockmeyer_optimistic_both_T=exp4["paterson_stockmeyer_optimistic_both_T"],
        ),
    }

    rigidity = dict(
        kloosterman_bias=bias,
        any_scale_and_linear_bijection_min_both_T=min_both_any,
        fixed_or_same_scale_min_both_T=min_both_fix,
        frobenius_spectrum_checks=frob_checked,
    )
    projected = dict(
        build=False,
        net_saving=None,
        complete_Q=None,
        complete_T=None,
        HMR=None,
        new_score=None,
        certified_76_B=cert_B,
        certified_76_Q=889,
        certified_76_charged_T=cert_T,
        legacy_S3_charged_T=s3_charged,
        legacy_Chien_charged_T=chien_charged,
        legacy_S3_plus_Chien_T=s3_plus_chien,
        regular_front_subtotal_T=reg_front,
        separate_52_chart_rank_min_T=chart_min,
        mean_active_SCAN_points_bounds=[pts_conservative, pts_upper],
        allowance_285B_terminal_S3_only_T=allow_285_no_chien,
        allowance_285B_terminal_S3_after_chart_min_T=allow_285_after_chart,
        allowance_285B_combined_terminal_S3_Chien_T=allow_285_comb_raw,
        allowance_285B_combined_after_chart_min_T=allow_285_comb_after_chart,
        allowance_290B_combined_after_chart_min_T=allow_290_comb_after_chart,
        allowance_300B_combined_after_chart_min_T=allow_300_comb_after_chart,
        candidates=candidates,
        scope="Conditional arithmetic at Q=889 anchored to evidence.json and BRIEF.md. Single-point gate prototypes do not constitute a compiled global circuit. Only real replacements credited once; no new score claim.",
    )
    return rigidity, projected


def main():
    print("START neon_terminal", flush=True)
    exp1, saved_cases, pe = run_experiment_1()
    exp2, exp4 = run_experiments_2_and_4(saved_cases)
    exp3 = run_experiment_3(pe)
    rigidity, projected = kloosterman_rigidity_and_budget(exp1, exp2, exp3, exp4)

    verified = dict(
        scope=(
            "Word-level algebraic proofs and checks across all 103,078 real trajectories "
            "(102,400 weighted + 14 historical + 664 directed), multi-cohort Residue Theorem "
            "and mask-reduction checks across all 36 weights k=0..35, exhaustive small-field ANF "
            "degree proofs, and exact single-point gate-level prototypes (57 T and 177 T at 889 Q) "
            "verified on all 103,078 real terminal samples with full HMR sign settlement. "
            "Global compiled circuit T, global Q, and global HMR remain null."
        ),
        experiment_1_support_interpolants=exp1,
        experiment_2_extension_cotangent_residue=exp2,
        experiment_3_gate_prototypes_and_anf_bounds=exp3,
        experiment_4_transposed_mask_reduction=exp4,
        experiment_5_kloosterman_rigidity=rigidity,
        global_gates=None,
        global_HMR=None,
        global_Q=None,
    )

    handoff = dict(
        track="neon_terminal",
        scope=(
            "Combined terminal transformation and Chien phase from (A,B) and (D,N): "
            "support-equivalent interpolants (unpadded K_0, square-root V=W^(-1) mod A, coprime lift G_W), "
            "extension-field cotangent residue theorem at 2,048 quadratics of 2X^4096+2X+1, "
            "gate-level direct nonlinear Chien prototypes at Q=889 (57 T on (A,W), 177 T on (A,B)), "
            "transposed mask reduction P mod D, and disjoint Q=889 accounting."
        ),
        verified=dict(
            word_rows_all_cohorts=103078,
            unpadded_K0_and_sqrt_V_errors=0,
            unpadded_A_259_trace_closure_failures=0,
            extension_residue_2048_quads_DN_errors=0,
            extension_residue_rows_all_36_weights=exp2["total_tested_rows"],
            spurious_B_pole_AB_errors=sum(c["naive_1_over_AB_errors"] for c in exp2["cohorts"].values()),
            transposed_P_mod_D_and_A_errors=0,
            cell_AW_57_gate_T=57,
            cell_AW_57_peak_Q=889,
            cell_AW_57_all_103078_errors=0,
            cell_AB_177_gate_T=177,
            cell_AB_177_peak_Q=889,
            cell_AB_177_all_103078_errors=0,
            anf_min_T_per_pt_AW=21,
            anf_min_T_per_pt_AB=32,
            kloosterman_min_both_any_linear_bijection_T=654,
        ),
        projected=dict(
            legacy_S3_plus_Chien_T=projected["legacy_S3_plus_Chien_T"],
            allowance_285B_combined_after_chart_min_T=projected["allowance_285B_combined_after_chart_min_T"],
            unpadded_K0_or_sqrt_V_low_only_plus_Chien_T=projected["candidates"]["A_unpadded_K0_or_sqrt_V_euclid_plus_old_Chien"]["combined_low_only_T"],
            extension_cotangent_2048_quads_889Q_T=projected["candidates"]["B_extension_cotangent_residue_2048_quads_DN"]["dual_trace_889Q_T"],
            direct_AB_cotangent_889Q_T=projected["candidates"]["C_direct_cotangent_Chien_on_AB_no_terminal"]["gate_cell_889Q_total_T"],
            half_converted_AW_Chien_only_889Q_T=projected["candidates"]["D_half_converted_AW_cotangent_Chien"]["gate_cell_889Q_Chien_only_T"],
            build=False,
            net_saving=None,
        ),
        missing=[
            "Sub-65 T GF(2^24) quotient-trace phase primitive at Q=889 (required for 2,048-quadratic cotangent residue even from (D,N))",
            "Low-cost coherent variable-degree degree-35 modular inversion (A'B)^(-1) mod A or W^(-1) mod A at Q=889",
            "In-place uncomputation of B from (A,W) without an S3-equivalent solve",
            "Full 4,026-point compiled circuit, global width, global HMR, controls, jumps, and chart exchanges",
        ],
        build=False,
        net_saving=None,
    )

    for fname, obj in [("receipt.json", dict(VERIFIED=verified, PROJECTED=projected)), ("handoff.json", handoff)]:
        dest = HERE / fname
        text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if "--replay" in sys.argv:
            assert j.read(dest) == obj, f"Replay mismatch on {fname}!"
        else:
            dest.write_text(text, encoding="utf-8")

    print("VERIFIED ALL neon_terminal", j.digest(HERE / "receipt.json"), j.digest(HERE / "handoff.json"), flush=True)


if __name__ == "__main__":
    main()
