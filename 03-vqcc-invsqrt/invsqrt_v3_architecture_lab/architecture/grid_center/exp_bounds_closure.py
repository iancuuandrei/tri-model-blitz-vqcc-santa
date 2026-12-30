"""Closure tests for the remaining two corners of the grid_center space:
  1. m=6, alpha=0 (linear DIV1_lin on Q35): exact D overflow count, peak live wire wall on Q35, and H1 size.
  2. m=7, alpha=1 + k=1 aliased extra root digit b1 (d_eff = d + gamma*(2*b1-1)):
     - Exact sensitivity |dH/dd| showing 2D (P, q) dependence
     - Exact GF(2) rank of quantized H_new output bits vs input affine space (P, q)
  3. m=7, alpha=2 with optimal Chebyshev slope tweak (testing if linear slope + pure quad can pass without cubic).
  4. m=6, alpha=1, F1=5 at b=6 (n_top=14) quick precision confirmation (confirming b<=6 is needed!).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
F36 = ROOT.parent / "chair" / "fusion36"
sys.path[:0] = [str(F36), str(F36 / "vendor"), str(ROOT)]

import exp_deep_candidates as ED  # noqa: E402
import exp_m6_q35_and_bounds as EM  # noqa: E402
import core  # noqa: E402


def gf2_rank(cols: list[int]) -> int:
    basis = {}
    for w in cols:
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w
                break
            w ^= basis[p]
    return len(basis)


def pack_bits(arr: np.ndarray) -> int:
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little"), "little")


def test_m6_alpha0():
    """Check m=6, alpha=0 (linear DIV1_lin) D range & overflow count across all 3,133,452 inputs."""
    ov19 = 0
    min_D = 0
    max_D = 0
    lim19 = 1 << 18
    for i in range(0, 3133452, 65536):
        x = np.arange(i + 1, min(i + 65536, 3133452) + 1, dtype=np.int64)
        k, n, q, d, c, delta = ED.norm_input(x, 6)
        # Ideal first dividend for linear DIV1: D = -floor(2^15 * delta / (2*c)) - 1 = -floor(2^11 * delta / d) - 1
        D0 = -((delta << 11) // d) - 1
        ov19 += int(np.sum((D0 < -lim19) | (D0 >= lim19)))
        min_D = min(min_D, int(D0.min()))
        max_D = max(max_D, int(D0.max()))
    # Check Q35 live wires for m=6, alpha=0 with 20-bit D (19-bit overflows on ov19 inputs!):
    # Live wires in DIV1_lin(m=6, F1=5):
    #   v(6) + Delta(16) + top_copy(1) + F(4) + rare(1) + F1(5) = 33 live wires -> C = 35 - 33 = 2 on Q35!
    #   Wait: let's measure ACTUAL DIV1_lin(m=6, F1=5) on Q=35 using core.py (matching new_linear/divider.py)!
    c = core.Tape(35)
    c.tag("DIV1_LIN_M6_Q35")
    c.alloc(4)   # F(4)
    c.alloc(1)   # rare(1)
    top = c.alloc(1)[0]
    r = dict(enumerate(range(16)))
    r[16] = top
    # v is 16..21 -> live so far: 16 + 6 + 4 + 1 + 1 = 28 -> 7 free on Q35!
    c.free = [w for w in range(35) if w >= 28]
    div = [core.ONE] + list(range(16, 22)) + [core.ONE]  # 8-bit d!
    # Shifts: top = 19 - 2*6 = 7, bot = -5 - 6 = -11 (19 rows -> 20-bit D!)
    for i in range(7, -12, -1):
        if -5 <= i < 0:
            r[i] = c.alloc()[0]
        lo = max(i, -5)
        j = lo - i
        win = [r[t] for t in range(lo, i + 9)]
        core.row(c, r[i + 9], div[j:], win, div[j - 1] if j else None)
    fw = c.toffolis_exp()
    rw = c.toffolis_exp(c.rev(c.ops))
    return dict(
        min_D=min_D, max_D=max_D, lim19=lim19, overflow_19b=ov19,
        div1_lin_m6_f1_5_q35=dict(Q=35, peak=c.peak, fwd=fw, rev=rw, total_excl_rem=fw + rw, total_with_7T_rem=fw + rw + 7.0),
    )


def test_k1_b1_2d_dependence():
    """For m=7, alpha=1 with k=1 aliased extra root digit b1 (d_eff = d + gamma*(2*b1-1)),
    measure 2D (P, q) dependence and GF(2) rank of H_new = round(U_exact - 2*P_new).
    """
    rng = np.random.default_rng(42)
    x = rng.integers(256, 3133453, size=65536, dtype=np.int64)
    k, n, q, d, c, delta = ED.norm_input(x, 7)
    s_n = np.sqrt(n.astype(np.float64))
    u_exact = (2.0**27) * (c / s_n - 1.0)
    b1 = (s_n >= c).astype(np.float64)
    sigma = 2.0 * b1 - 1.0
    out = {}
    for gamma in (0.5, 1.0):
        d_eff = d + gamma * sigma
        p_new = np.floor((2.0**26) * (c - s_n) / (4.0 * d_eff)).astype(np.int64)
        h_new = np.rint(u_exact - (2 * p_new + 1)).astype(np.int64)
        # Quantize h_new in units of 4 (tolerance is +-8, so 2-bit rounding preserves accuracy)
        hq = h_new >> 2
        # Check how much h_new varies for inputs with the EXACT SAME top 12 bits of P (different q)!
        p_bin = p_new >> 7
        # Group by p_bin and measure max(h_new) - min(h_new) across different q in same p_bin!
        order = np.argsort(p_bin)
        pb_s = p_bin[order]
        hn_s = h_new[order]
        splits = np.flatnonzero(np.diff(pb_s)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(pb_s)]
        max_spread_same_P = 0
        for st, en in zip(starts, ends):
            if en - st >= 2:
                sp = int(hn_s[st:en].max() - hn_s[st:en].min())
                if sp > max_spread_same_P:
                    max_spread_same_P = sp
        # GF(2) rank of inputs (1 + 19 bits of P + 7 bits of q) vs outputs (bits 0..6 of hq)
        in_cols = [(1 << len(x)) - 1]
        for b in range(19):
            in_cols.append(pack_bits((p_new >> b) & 1))
        for b in range(7):
            in_cols.append(pack_bits(((q - 128) >> b) & 1))
        out_cols = [pack_bits((hq >> b) & 1) for b in range(7)]
        r_in = gf2_rank(in_cols)
        r_all = gf2_rank(in_cols + out_cols)
        out[f"gamma_{gamma}"] = dict(
            h_min=int(h_new.min()), h_max=int(h_new.max()),
            max_spread_same_12b_P_diff_q=max_spread_same_P,
            spread_vs_tol16=round(max_spread_same_P / 16.0, 2),
            gf2_input_rank=r_in, gf2_union_rank=r_all, extra_nonlinear_bits=r_all - r_in,
        )
    return out


def test_m7_alpha2_chebyshev_slope():
    """Check if m=7, alpha=2 with optimal linear slope tweak (1 - c1)*2*P + 0.5*tau^2 (NO cubic!)
    passes precision on 100k sample + exact worst corners!
    """
    x = np.concatenate([
        np.arange(1, 20000, dtype=np.int64),
        np.random.default_rng(77).integers(20000, 3133453, size=100000, dtype=np.int64),
    ])
    k, n, q, d, c, delta = ED.norm_input(x, 7)
    W = np.sqrt((c * c + 2 * delta).astype(np.float64)) - c.astype(np.float64)
    D = -np.floor(W * (1 << 14)).astype(np.int64) - 1
    P = EL_div2(D, d, 7)
    tau = (P + 0.5) / (2.0**26)
    u_ideal = (2.0**27) * (c / np.sqrt(n.astype(np.float64)) - 1.0)
    # Optimal slope c1 to absorb -0.5*tau^3 on |tau| <= 2^-8:
    # c1_opt = 0.75 * 0.5 * (2^-8)^2 = 3/8 * 2^-16 = 5.72e-6 -> in U: -c1_opt * 2*P ~ -P >> 17 (just +/- 1.5!)
    # Check exact residual of 2*P + 1 + 0.5*2^27*tau^2 - c1*2*P for c1 in {0, 2^-17, 3*2^-18, 2^-16}:
    res = {}
    m_ord = x >= 4
    for name, c1 in [("no_slope", 0.0), ("c1_2e-17", 2.0**-17), ("c1_3e-18", 3.0 * (2.0**-18)), ("c1_2e-16", 2.0**-16)]:
        U = 2 * P + 1 + np.rint((2.0**27) * (0.5 * tau * tau - c1 * tau)).astype(np.int64)
        err = np.abs(U[m_ord] - u_ideal[m_ord])
        y, _ = ED.main_general(q, U, 7)
        y_err = np.abs(y[m_ord] - (2.0**36) / np.sqrt(n[m_ord].astype(np.float64)))
        tol_y = (2.0**12) / np.sqrt(n[m_ord].astype(np.float64))
        res[name] = dict(
            max_U_err=round(float(err.max()), 3),
            max_Y_ratio=round(float((y_err / tol_y).max()), 4),
            bad_Y_count=int(np.sum(y_err > tol_y)),
        )
    return res


def EL_div2(D, d, m):
    import exp_lp_clean as EL
    return EL.div2_no_overflow(D, d, m, f2=3, extra_top_bit=1)


def test_m6_b6_sample():
    """Verify bit-exact m=6, F1=5, F2=1 with bits=6 (n_top=14) on 100k sample + corners."""
    x = np.concatenate([
        np.arange(1, 30000, dtype=np.int64),
        np.random.default_rng(99).integers(30000, 3133453, size=100000, dtype=np.int64),
    ])
    k, n, q, d, c, delta = ED.norm_input(x, 6)
    s, _ = EM.div1_m6(q, delta, rows=18)
    D = EM.div2_dividend_m6(s)
    P, _ = EM.div2_m6(q, D, rows=19)
    P_c = P ^ np.array([0, 1, 2])[np.maximum(0, k - 7)]
    out = {}
    for bits in (6, 7, 8):
        htab = EM.h1_m6_table(bits=bits, depth=15, clock=6, shift=-3)
        U = 2 * P_c + htab[(P_c >> bits) + (1 << (19 - bits))]
        m_ord = x >= 4
        u_ideal = (2.0**27) * (c[m_ord] / np.sqrt(n[m_ord].astype(np.float64)) - 1.0)
        y, _ = ED.main_general(q, U, 6)
        y_err = np.abs(y[m_ord] - (2.0**36) / np.sqrt(n[m_ord].astype(np.float64)))
        tol_y = (2.0**12) / np.sqrt(n[m_ord].astype(np.float64))
        out[f"b{bits}"] = dict(
            max_U_err=round(float(np.abs(U[m_ord] - u_ideal).max()), 3),
            max_Y_ratio=round(float((y_err / tol_y).max()), 4),
            bad_Y_count=int(np.sum(y_err > tol_y)),
            ovU=int(np.sum((U < -(1 << 20)) | (U >= (1 << 20)))),
        )
    return out


def main():
    r1 = test_m6_alpha0()
    print("1. m=6 alpha=0:", json.dumps(r1, indent=2))
    r2 = test_k1_b1_2d_dependence()
    print("2. k=1 b1 2D dependence:", json.dumps(r2, indent=2))
    r3 = test_m7_alpha2_chebyshev_slope()
    print("3. m=7 alpha=2 Chebyshev slope (NO cubic):", json.dumps(r3, indent=2))
    r4 = test_m6_b6_sample()
    print("4. m=6 F1=5 b=6,7,8 check:", json.dumps(r4, indent=2))
    out = dict(m6_alpha0=r1, k1_b1_2d=r2, m7_alpha2_cheb=r3, m6_b6_check=r4)
    (ROOT / "exp_bounds_closure.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved", ROOT / "exp_bounds_closure.json")


if __name__ == "__main__":
    main()
