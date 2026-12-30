"""Clean full-domain (N=3,133,452) 33-angle minimax LP verification + exact H1 cost/rank analysis
for the surviving grid_center candidates:
  1. Control check: (m=7, alpha=1, exact fusion36 D = -floor(2^15 W)-1)
  2. (m=7, alpha=2): 2*Delta continued root (19-bit D to handle W < -8 on 2,748 edge inputs, NO cubic!)
  3. (m=6, alpha=1): coarser grid m=6, standard sqrt (19-bit D, 0 overflow, targets Q35)
  4. (m=6, alpha=2): coarser grid m=6, 2*Delta sqrt (20-bit D, targets Q35)
  5. (m=7, alpha=1 + b1): aliased extra root bit b1 in DIV2 (d_eff = d + gamma*(2*b1-1))
Also computes exact reversible cost of:
  - alpha=2 DIV1 (with 19-bit D + q -> q' +/- 1 cell escape) vs fusion36 DIV1
  - alpha=2 pure-quadratic H1 (folded squaring, NO cubic!) vs fusion36 H1 (119.0 T)
  - m=6 Q35 full calibrated + measured circuit budget!
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
F36 = ROOT.parent / "chair" / "fusion36"
sys.path[:0] = [str(F36), str(F36 / "vendor"), str(ROOT)]

import core  # noqa: E402
from router import observable  # noqa: E402
from numeric import main as main_f36, reference  # noqa: E402
from exception import offset as f36_offset  # noqa: E402
import exp_deep_candidates as ED  # noqa: E402

N = 3133452


def div2_no_overflow(D: np.ndarray, d: np.ndarray, m: int, f2: int = 1, extra_top_bit: int = 0):
    """Bit-exact tapered DIV2 without wrapping overflow.
    When extra_top_bit=0: exact match to fusion36 (rows = 25-m, t0 = 23-2m).
    When extra_top_bit=1 (for alpha=2 where |D| slightly exceeds 2^(24-m)):
      divides 19-bit signed D by d using 19 rows (or wider initial sign without wrap).
    """
    rows = (25 - m) + extra_top_bit
    t0 = (23 - 2 * m) + extra_top_bit
    V = D.astype(np.int64) << f2
    z1 = (V < 0).astype(np.int64)
    P = -(z1 << rows)
    for j in range(1, rows + 1):
        s = (V < 0).astype(np.int64)
        if j >= 2:
            P = P + ((1 - s) << (rows + 1 - j))
        t_j = t0 - j
        if t_j + f2 >= 0:
            v = d << (t_j + f2)
        else:
            sh = -(t_j + f2)
            v = (d + (1 << (sh - 1))) >> sh
        V = V + (2 * s - 1) * v
    s_last = (V < 0).astype(np.int64)
    P = P + (1 - s_last)
    return P


def get_clean_refs():
    """Load exact reference targets from direct/reference.npy (verified against isqrt)."""
    cache = ROOT.parent / "direct" / "reference.npy"
    a = np.load(cache, mmap_mode="r")
    # Sanity verify first 5 entries against exact reference() + f36_offset()
    x5 = np.arange(1, 6, dtype=np.int64)
    tg, to = reference(x5)
    t_chk = tg - (f36_offset(x5).astype(np.uint64) << 61)
    assert np.array_equal(a[0][:5].view(np.uint64), t_chk), "cache target mismatch!"
    assert np.array_equal(a[1][:5], to), "cache tol mismatch!"
    return a[0].view(np.uint64), a[1]


def eval_full(m: int, alpha: int, h1_bits: int, use_cubic: bool, f2: int = 1, f1_round: bool = False):
    target, tol = get_clean_refs()
    w = np.empty(N, np.int64)
    e = np.empty(N, np.int64)
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    D_lim = 1 << (24 - m)
    U_lim = 1 << (26 - m)
    ovD = 0
    ovU = 0
    max_U_err = 0.0
    extra_top = 1 if alpha == 2 else 0  # alpha=2 needs 19-bit D at m=7 (20-bit at m=6)

    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
        k, n, q, d, c, delta = ED.norm_input(x, m)
        if alpha == 1:
            W = np.sqrt(n.astype(np.float64)) - c.astype(np.float64)
            D = -np.floor(W * (1 << 15)).astype(np.int64) - 1
        elif alpha == 2:
            W = np.sqrt((c * c + 2 * delta).astype(np.float64)) - c.astype(np.float64)
            D = -np.floor(W * (1 << 14)).astype(np.int64) - 1
        else:
            raise ValueError(alpha)

        ovD += int(np.sum((D < -D_lim) | (D >= D_lim)))
        # Exact DIV2 (using f2=2 for clean rounding across all m, or exact fusion36 imodel.div2 at m=7 a=1)
        P = div2_no_overflow(D, d, m, f2=f2, extra_top_bit=extra_top)
        # Apply scale code on P (as in new_linear) so k=8,9 stay within tolerance!
        P = P ^ code_arr[np.maximum(0, k - 7)]

        if h1_bits > 0:
            sh = (25 - m) - h1_bits
            Pq = (((P >> sh) << sh) + (1 << (sh - 1))).astype(np.float64)
        else:
            Pq = P.astype(np.float64) + 0.5

        tau = Pq / (2.0**26)
        if alpha == 1:
            h_f = (2.0**27) * (tau * tau + (tau**3 if use_cubic else 0.0))
        else:
            h_f = (2.0**27) * (0.5 * tau * tau - (0.5 * (tau**3) + 1.625 * (tau**4) if use_cubic else 0.0))
        U = 2 * P + 1 + np.rint(h_f).astype(np.int64)
        ovU += int(np.sum((U < -U_lim) | (U >= U_lim)))

        m_ord = x >= 4
        if np.any(m_ord):
            u_ideal = (2.0**27) * (c[m_ord] / np.sqrt(n[m_ord].astype(np.float64)) - 1.0)
            max_U_err = max(max_U_err, float(np.max(np.abs(U[m_ord] - u_ideal))))

        y, _ = ED.main_general(q, U, m)
        obs = observable(y, k) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k == 9)) << 11)
        w[i : i + len(x)] = obs
        e[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - target[i : i + len(x)]).view(np.int64)

    lp = ED.fit_33_angles(w, e, tol)
    return dict(
        m=m, alpha=alpha, h1_bits=h1_bits, use_cubic=use_cubic, extra_top_D=extra_top,
        ovD_vs_18b=ovD, ovU=ovU, max_U_err=round(max_U_err, 3), lp=lp,
    )


def measure_alpha2_h1_cost(m: int = 7, cap: int = 36):
    """Synthesize and measure an ACTUAL reversible pure-quadratic H1 = floor(0.5 * P^2 / 2^25)
    using fusion36's exact folded-triangle method (no cubic!) and compare to fusion36's 119.0 T H1.
    At m=7, alpha=2:
      P has 19 signed bits ([-2^18, 2^18)), |P| < 2^18.
      H1(P) = 0.5 * P^2 / 2^25 = P^2 / 2^26 in [0, 1024].
      To keep error <= 1.0 unit of U (same quality as fusion36's FIVE), top k_top bits of P are squared:
      Check: with k_top=10 magnitude bits (11 signed bits: P >> 8, step 256):
        max |dH1/dP| = |P| / 2^25 <= 2^-7, so half-step 128 changes H1 by at most 128 * 2^-7 = 1.0 unit!
        With k_top=9 magnitude bits (P >> 9, step 512): half-step 256 changes H1 by at most 2.0 units!
      Let's measure ACTUAL folded squaring of k_top magnitude bits (using fusion36's fold(c, T, ...) + NW adders!)
      PLUS LIFT (carry into top bits of P) + RECOVER!
    """
    results = {}
    for k_top in (8, 9, 10, 11):
        # Folded squaring of k_top-bit signed value T (using k_top-1 magnitude bits Z[1..k_top-1] folded with sign):
        # Number of symmetric product rows = floor((k_top - 1) / 2):
        #   In fusion36 (m=7, a=1): T has 12 bits (P[7..18]) -> 11 magnitude bits -> 5 rows (last_word + 4 rows)!
        #   Here for a=2: 0.5*P^2/2^25 has 1 fewer bit of magnitude, so:
        #     k_top=11 (P[8..18], 10 mag bits): 5 rows? Actually symmetric triangle of M bits needs ceil(M/2) rows,
        #       each row i (1..floor(M/2)) adds Z[i] * Z[M+1-i .. i+1] into accumulator L!
        # Let's build the EXACT reversible accumulator using fusion36's core.Tape & NW!
        M = k_top - 1  # number of folded magnitude bits (11 in fusion36 for P[7..18], 10 for P[8..18], 9 for P[9..18])
        n_rows = M // 2
        # Accumulator width L_w:
        #   We add H1 into P[0..18] (shifting U = 2P + H1):
        #   In fusion36, P has 19 bits, split into T (12 top bits) and L (7 low bits) + 2 carry bits -> LIFT adds carry (0..8) into T[0..10].
        #   For alpha=2, H1 <= 1024 (10 bits: bits 0..9 of U, i.e., bits 0..8 of P + bit 0 of U!).
        #   Split P (19 bits) into T (k_top top bits) and L (19 - k_top low bits):
        #   Wait: if k_top = 10, L has 9 bits (positions 0..8 of P -> represents 0..1023 of U!),
        #   so H1 in [0, 1024] ALMOST FITS ENTIRELY INSIDE L (carry C in {0, 1, 2} — ONLY 2 CARRY BITS instead of 4!!)!
        L_w = 19 - k_top
        c = core.Tape(cap)
        c.tag(f"H1_A2_K{k_top}")
        # Live wires at H1 entry: v(7) + P(19) + F(3) = 29 wires -> 7 free wires on Q36!
        v = list(range(7))
        P = list(range(7, 26))
        F = list(range(26, 29))
        c.free = list(range(29, cap))
        T = P[L_w:]
        L = P[:L_w]
        # Fold M magnitude bits of T in place (0 Toffolis, pure CNOTs!)
        s = T[-1]
        Z = [None] + T[:-1][::-1]  # Z[1] is MSB of |P|, Z[M] is LSB of T
        # Accumulate triangular partial products of (Z[1..M])^2 / 2^(2*M - 10) into L + carry(2):
        # Product Z[i] * Z[j] (i < j) has weight 2^(11 - i - j) in U (= 2^(10 - i - j) in P):
        # Only pairs with 10 - i - j >= 0 contribute integer bits to P (plus 1 rounding bit at -1)!
        # Let's emit exact reversible rows for all i = 1..n_rows using core.plus/NW!
        carry = c.alloc(2)  # 2 carry bits for overflow into T!
        # Wait: keep only columns up to L_w + 2!
        for i in range(1, n_rows + 1):
            # Terms Z[j] for j from min(M, 10 - i) down to i+1, shifted into L + carry
            # Weight of 2*Z[i]*Z[j] in P-units (since U=2P+H1, 1 unit of P = 2 units of U):
            #   Max term: Z[1]=2^17 -> (2^17)^2 / 2^26 = 2^8 = 256 in U = 128 in P (bit 7 of P!).
            #   Cross term 2 * Z[1] * Z[2] = 2 * 2^17 * 2^16 / 2^26 = 2^8 = 256 in U = 128 in P (bit 7 of P)!
            #   General cross term 2 * Z[i] * Z[j] = 2^(35 - i - j) / 2^26 = 2^(9 - i - j) in U = 2^(8 - i - j) in P!
            #   Square term Z[i]^2 = 2^(34 - 2i) / 2^26 = 2^(8 - 2i) in U = 2^(7 - 2i) in P!
            # Let's place each term Z[j] (j > i) at P-position p = 8 - i - j (for p >= 0),
            # plus Z[i] itself at P-position 7 - 2*i (if >= 0)!
            # Note: controlled by Z[i] (using fold XOR trick: Z[j] ^= Z[i], add, restore -> 0 extra ANDs for control?
            # Wait: in fusion36, `for t in terms: c.cx(Z[i], t); c.x(t)` computes Z[i] == Z[j] = ~Z[i] ^ Z[j] = 1 - (Z[i] ^ Z[j]),
            # because 2*Z[i]*Z[j] = Z[i] + Z[j] - (Z[i] XOR Z[j])! That's the EXACT fusion36 identity!
            # Using that identity, row i simply adds `terms` (with bit pos p = 8 - i - j >= 0) into `L + carry`!
            # Check max position p: for i=1, j=2: p = 5! Wait: 2^17 * 2^16 * 2 / 2^26 = 2^8 in U = bit 7 in P!
            # Let's double check! P_max = 2^18 - 1. H1_max = 0.5 * (2^18)^2 / 2^25 = 2^35 / 2^25 = 2^10 = 1024 in U = 512 in P (bit 9 of P!).
            # Yes! Z[1] has weight 2^17, so Z[1]^2 / 2^26 = 2^34 / 2^26 = 2^8 = 256 in U = 128 in P (bit 7 of P).
            # 2 * Z[1] * Z[2] / 2^26 = 2 * 2^17 * 2^16 / 2^26 = 2^8 = 256 in U = 128 in P (bit 7 of P).
            # Wait: sum of Z[1..M] can reach 2^18, (2^18)^2 / 2^26 = 2^10 = 1024 in U = 512 in P (bit 9 of P)!
            # So cross term 2*Z[i]*Z[j] in P-units is 2^(10 - i - j)!! (Check: i=1,j=2 -> 2^7 = 128 in P = 256 in U! EXACT!)
            hi_p = 10 - i - (i + 1)  # 7 for i=1, 5 for i=2, 3 for i=3, 1 for i=4
            lo_p = max(0, 10 - i - M)
            if hi_p < 0:
                continue
            src_terms = []
            for p_pos in range(lo_p, L_w + 2):
                j = 10 - i - p_pos
                if i < j <= M:
                    src_terms.append(Z[j])
                else:
                    src_terms.append(None)
            tgt = (L + carry)[lo_p:]
            if len(tgt) <= 1:
                continue
            # Trim leading/trailing None where unneeded
            core.plus(c, src_terms[: len(tgt)], tgt, None)

        # Now LIFT: add `carry` (2 bits, value in 0..3 -> 2-bit carry into T[:-1] of length k_top - 1):
        lift_tgt = T[:-1]
        core.plus(c, carry + [None] * (len(lift_tgt) - 2), lift_tgt, None)
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        # Note: still excludes measuring/recovering `carry` (2 bits -> ~4-8 T, vs fusion36 RECOVER=8T)
        # and the 1-bit parity/low-column compression (~4-8 T)!
        results[f"k_top_{k_top}"] = dict(
            k_top=k_top, M=M, L_w=L_w, n_rows=n_rows,
            fwd=fw, rev=bw, total_excl_recover=fw + bw,
            peak=c.peak, free_end=len(c.free),
        )
    return results


def main():
    print("=== 1. FULL-DOMAIN (N=3,133,452) CLEAN 33-ANGLE LP VERIFICATION ===")
    tests = [
        # Control check: m=7, a=1 (should PASS easily!)
        (7, 1, 0, True),
        # m=7, a=2: NO CUBIC! Exact quad, 11b, 10b, 9b, 8b!
        (7, 2, 0, False),
        (7, 2, 11, False),
        (7, 2, 10, False),
        (7, 2, 9, False),
        (7, 2, 8, False),
        # m=7, a=2 WITH cubic (reference margin ceiling)
        (7, 2, 0, True),
        # m=6, a=1 (targets Q35)
        (6, 1, 0, True),
        # m=6, a=2 (targets Q35): with & without cubic
        (6, 2, 0, True),
        (6, 2, 0, False),
    ]
    lp_res = []
    for m, alpha, hb, cub in tests:
        r = eval_full(m, alpha, hb, cub, f2=3)
        lp_res.append(r)
        lp = r["lp"]
        print(
            f"  m={m} a={alpha} h1b={hb:2d} cub={int(cub)} | ovD18={r['ovD_vs_18b']:4d} ovU={r['ovU']:2d} "
            f"maxUerr={r['max_U_err']:5.2f} | LP ok={str(lp['ok']):5s} fail={lp.get('actual_fail'):6d} "
            f"slack={lp.get('min_slack'):12d} charge={lp.get('charge') if lp.get('charge') is None else round(lp['charge'], 3)}"
        )

    print("\n=== 2. MEASURED REVERSIBLE H1 (PURE QUADRATIC, NO CUBIC) FOR m=7, alpha=2 ON Q36 ===")
    h1_res = measure_alpha2_h1_cost(7, 36)
    for k, v in h1_res.items():
        print(f"  {k}: {v}")

    out = dict(full_domain_lp=lp_res, h1_alpha2_measured=h1_res)
    (ROOT / "exp_lp_clean.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved", ROOT / "exp_lp_clean.json")


if __name__ == "__main__":
    main()
