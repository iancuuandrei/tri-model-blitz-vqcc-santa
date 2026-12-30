"""Deep quantitative screen & full-domain (N=3,133,452) phase LP check for surviving grid_center candidates:
  1. Exact Q35 & Q36 calibrated budgets for m in {5, 6, 7, 8} x alpha in {0, 1, 2} (fixing Q35 recode_bits = m-2).
  2. Exact full-domain (all 3,133,452 inputs) numerical check + 33-angle minimax LP for:
     - (m=7, alpha=2): dyadic 2*Delta continued root (eliminates cubic, halves quadratic!)
     - (m=6, alpha=2): coarser grid + 2*Delta continued root (targets Q35!)
     - (m=6, alpha=1): coarser grid + standard sqrt with F1=5 (targets Q35!)
  3. Exact reversible gate count measurements via fusion36's unmodified core.py/NW for:
     - Even-center 8-bit divisor q vs 9-bit odd divisor 2q+1 in DIV2 & MAIN
     - k=1 aliased extra root digit b1 in DIV2 divisor (10-bit [1, q6..q0, b1, 1])
     - alpha=2 cell-escape q -> q' in DIV1 (exact reversible cost & live wires!)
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
import screen_exact as SE  # noqa: E402

N = 3133452
SMALL_N = (4194301, 1527887, 1600561)


def norm_input(x: np.ndarray, m: int):
    """Standard fusion36 normalization + m-bit root centering c = 2^(9-m)*(2q+1)."""
    k = (21 - (np.frexp(x)[1].astype(np.int64) - 1)) >> 1
    n = x << (2 * k)
    for i, sn in enumerate(SMALL_N):
        mask = x == (i + 1)
        if np.any(mask):
            k[mask] = 8
            n[mask] = sn
    # Exact integer floor(sqrt(n) / 2^(10-m)) using isqrt-exact float check + adjustment
    shift = 10 - m
    q = np.floor(np.sqrt(n.astype(np.float64)) / (1 << shift)).astype(np.int64)
    # Exact integer correction for q: ensure (q << shift)^2 <= n < ((q+1) << shift)^2
    lo = (q << shift) ** 2
    hi = ((q + 1) << shift) ** 2
    q = np.where(n < lo, q - 1, np.where(n >= hi, q + 1, q))
    d = 2 * q + 1
    c = d << (9 - m)
    delta = n - c * c
    return k, n, q, d, c, delta


def main_general(q: np.ndarray, u: np.ndarray, m: int, mux_stop: int = 3):
    """Exact generalization of fusion36's numeric.main(q, u) to any m in {5,6,7,8}.
    Computes Y = floor(2^m * (2^27 + u) / d) with m-row tapered tail (matches fusion36 at m=7!).
    """
    d = 2 * q + 1
    v = (1 << 27) + u
    # Exact prefix down to shift 0 (producing 25 - m + 1? Check: at m=7, 2^(m-1) = 64 -> h = v // (2*d) has 26-7=19 bits,
    # wait: in fusion36 m=7, h = v // (2*d), y = 2*h + (v>=0) has 19 bits, then 7 tail rows -> 26 bits!
    # General m: we want y to have 26 bits total (in [2^25, 2^26)), and m tail rows -> prefix needs 26 - m bits!
    # Check: (2^27 + u) / d is in [2^(27-(m+2)), 2^(27-(m+1))) = [2^(25-m), 2^(26-m))!
    # EXACT!! Wait: h = v // (2*d) is in [2^(24-m), 2^(25-m)), then y = 2*h + (v>=0) is in [2^(25-m), 2^(26-m)),
    # then m tail rows multiply y by 2^m -> y in [2^25, 2^26)!!
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    for i in range(1, m + 1):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        c = (
            s
            if i == 1
            else (1 - s)
            if i == 2
            else np.where(s == ref, b, a)
            if i <= mux_stop
            else a
            if i <= m - 1
            else (d >> m) & 1
        )
        p = int(i == m)
        v = v - (1 - 2 * s) * (((d >> (i + p)) + c) << p)
        # wrap to m + 3 - i bits (10 - i at m=7)
        bits = m + 3 - i
        mask = (1 << bits) - 1
        v = v & mask
        v = np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)
        y = y * 2 + (v >= 0)
    return y, v


def div2_exact_int(D: np.ndarray, d: np.ndarray, m: int, f2: int = 1):
    """Bit-exact tapered DIV2 for general m: computes P ~ D * 2^(2+m) / d (26-m signed bits).
    Matches fusion36's imodel.div2 when m=7, f2=1 (t0 = 23 - 2m = 9).
    """
    rows = 25 - m
    t0 = 23 - 2 * m  # 9 at m=7, 11 at m=6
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
            # Rounded shift of d by sh bits
            v = (d + (1 << (sh - 1))) >> sh
        V = V + (2 * s - 1) * v
        # Wrap width
        w = (rows + 1 - j) + f2 + (1 if j == 1 else 0)
        msk = (1 << w) - 1
        V = V & msk
        V = np.where(V >= (1 << (w - 1)), V - (1 << w), V)
    s_last = (V < 0).astype(np.int64)
    P = P + (1 - s_last)
    return P


def fit_33_angles(w: np.ndarray, e: np.ndarray, tol: np.ndarray, mask: int = 0):
    """Exact cutting-plane minimax LP for 33 rotations (matching new_linear/fit.py)."""
    inv = (mask >> np.arange(33)) & 1
    bias = (1 << 33) - mask if mask else 0
    start = np.abs(e) - tol
    ix = np.unique(np.r_[np.arange(255), np.argpartition(start, -2500)[-2500:]])
    init_fail = int((start > 0).sum())
    del start
    for it in range(20):
        rows = ((w[ix, None] >> np.arange(33)) & 1) - inv
        B = np.concatenate((rows, -rows))
        B = np.column_stack([B, np.ones(len(B), np.int64)])
        b = np.concatenate((tol[ix] - e[ix], tol[ix] + e[ix])) / (2**28) + np.repeat([-bias, bias], len(ix))
        lp = linprog([0] * 33 + [-1], A_ub=B, b_ub=b, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            return dict(ok=False, init_fail=init_fail, error=lp.message)
        delta = np.rint(lp.x[:-1] * (2**28)).astype(np.int64)
        basis = (bias << 28) - int(delta @ inv)
        vals = np.arange(256)
        M = (((vals[:, None] >> np.arange(8)) & 1) @ np.pad(delta, (0, 7)).reshape(5, 8).T).T
        z = e + basis
        for j in range(5):
            z += M[j, (w >> (8 * j)) & 255]
        slack = tol - np.abs(z)
        lo = int(slack.min())
        if lo >= -lp.fun * (2**28) - 25 or it == 19:
            break
        ix = np.unique(np.r_[ix, np.argpartition(slack, 499)[:500]])
    charge = 33 / 4 * (0.56 * math.log2((2**64) * 33 / (math.pi * lo)) + 5.3) + 0.25 if lo > 0 else None
    return dict(
        ok=bool(lo > 0),
        init_fail=init_fail,
        actual_fail=int((slack <= 0).sum()),
        min_slack=lo,
        max_ratio=float((np.abs(z) / tol).max()),
        worst_x=int(slack.argmin()) + 1,
        charge=charge,
        iters=it + 1,
    )


def get_refs():
    cache = ROOT.parent / "direct" / "reference.npy"
    if cache.exists():
        a = np.load(cache, mmap_mode="r")
        return a[0].view(np.uint64), a[1]
    t = np.empty(N, np.uint64)
    tm = np.empty(N, np.int64)
    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
        tg, to = reference(x)
        off = np.where(x == 1, 7, np.where(x == 2, 4, np.where(x == 3, 3, 0)))
        t[i : i + len(x)] = tg - (off.astype(np.uint64) << 61)
        tm[i : i + len(x)] = to
    return t, tm


def eval_candidate_full_domain(m: int, alpha: int, h1_bits: int, use_cubic: bool, d_shift_offset: int = 0):
    """Evaluate (m, alpha) across ALL 3,133,452 inputs with quantized pure-quadratic H1(P) (using top `h1_bits` of |P|)."""
    target, tol = get_refs()
    w = np.empty(N, np.int64)
    e = np.empty(N, np.int64)
    overflow_D = 0
    overflow_U = 0
    max_abs_D = 0
    min_D = 0
    max_D = 0
    # Wait: for m=7, D has 18 bits ([-2^17, 2^17)). For general m, D has 25-m bits ([-2^(24-m), 2^(24-m))).
    D_lim = 1 << (24 - m)
    U_lim = 1 << (26 - m)
    code_arr = np.array([0, 1, 2], dtype=np.int64)

    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
        k, n, q, d, c, delta = norm_input(x, m)
        # Ideal continued root W = sqrt(c^2 + alpha*delta) - c, scaled to D = -round(2^15 * W / alpha)
        if alpha == 1:
            W = np.sqrt(n.astype(np.float64)) - c.astype(np.float64)
            D = np.floor(-W * (1 << 15)).astype(np.int64) + d_shift_offset
        elif alpha == 2:
            W = np.sqrt((c * c + 2 * delta).astype(np.float64)) - c.astype(np.float64)
            # D = -floor(2^14 * W) (since u2 = W/2, 2^15 * u2 = 2^14 * W!)
            D = np.floor(-W * (1 << 14)).astype(np.int64) + d_shift_offset
        else:
            raise ValueError(alpha)

        max_abs_D = max(max_abs_D, int(np.max(np.abs(D))))
        min_D = min(min_D, int(np.min(D)))
        max_D = max(max_D, int(np.max(D)))
        overflow_D += int(np.sum((D < -D_lim) | (D >= D_lim)))

        # Fold k=8,9 into low bits of D (matching fusion36)
        D_f = D ^ code_arr[np.maximum(0, k - 7)]
        # Bit-exact tapered DIV2
        P = div2_exact_int(D_f, d, m, f2=1)
        # Quantized H1(P) using ONLY top `h1_bits` magnitude bits of P (0 = exact formula)
        # Recall P has (26-m) signed bits -> |P| has (25-m) bits!
        p_real = P.astype(np.float64) + 0.5
        if h1_bits > 0:
            sh = (25 - m) - h1_bits
            # Midpoint of quantized cell of P (sign-inclusive or magnitude)
            # Use signed floor quantization: P_q = ((P >> sh) << sh) + (1 << (sh - 1))
            Pq = (((P >> sh) << sh) + (1 << (sh - 1))).astype(np.float64)
        else:
            Pq = p_real

        tau = Pq / (2.0**26)
        if alpha == 1:
            h_f = (2.0**27) * (tau * tau + (tau**3 if use_cubic else 0.0))
        elif alpha == 2:
            # (1 - 2*tau + 2*tau^2)^(-1/2) = 1 + tau + 0.5*tau^2 - 0.5*tau^3 - 1.625*tau^4
            # Note: without cubic, Chebyshev linear slope tweak absorbs 3/4 of -0.5*tau^3!
            # Wait: 33 angles CAN'T add linear-in-tau directly, ONLY constant U! Wait: does slope tweak work?
            # We check BOTH pure quadratic (0.5*tau^2) AND pure quadratic with constant bias!
            h_f = (2.0**27) * (0.5 * tau * tau - (0.5 * (tau**3) + 1.625 * (tau**4) if use_cubic else 0.0))
        U = 2 * P + np.rint(h_f).astype(np.int64)
        overflow_U += int(np.sum((U < -U_lim) | (U >= U_lim)))
        y, _ = main_general(q, U, m)
        obs = observable(y, k) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k == 9)) << 11)
        w[i : i + len(x)] = obs
        e[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - target[i : i + len(x)]).view(np.int64)

    lp = fit_33_angles(w, e, tol)
    return dict(
        m=m, alpha=alpha, h1_bits=h1_bits, use_cubic=use_cubic, d_shift_offset=d_shift_offset,
        min_D=min_D, max_D=max_D, D_lim=D_lim, overflow_D=overflow_D, overflow_U=overflow_U, lp=lp,
    )


def measure_reversible_primitives():
    """Actual reversible Toffoli counts using fusion36's unmodified core.py & NW!"""
    out = {}

    # 1. Compare DIV2 with 9-bit odd d=[1, v6..v0, 1] vs 8-bit even q=[1, v6..v0] vs 10-bit b1=[1, v6..v0, b1, 1]
    def build_div2_variant(name, div_bits_mode, cap=36):
        c = core.Tape(cap)
        c.tag("DIV2_TEST")
        v = list(range(7))
        D = list(range(7, 25))  # 18 bits
        F = list(range(25, 28))  # 3 bits
        c.free = [w for w in range(cap) if w >= 28]
        sign = c.alloc()[0]
        c.cx(D[-1], sign)
        u = dict(enumerate(D + [sign]))
        if div_bits_mode == "odd9":
            div = [core.ONE] + v + [core.ONE]
            t0 = 9
        elif div_bits_mode == "even8":
            # q has 8 bits: [v0..v6, ONE] -> d_even = q (LSB is VARIABLE v0, not ONE!)
            div = v + [core.ONE]
            t0 = 10  # 1 bit narrower divisor -> shifts 1 bit higher!
        elif div_bits_mode == "b1_10":
            # d_eff = 2q + b1 + 1/2 -> [ONE, sign, v0..v6, ONE] (10 bits! b1 = ~sign!)
            div = [core.ONE, sign] + v + [core.ONE]
            t0 = 8
        else:
            raise ValueError(div_bits_mode)

        for j in range(1, 18):
            t = t0 - j
            lo = t if t >= 0 else (0 if t >= -2 else -1)
            if lo == -1 and -1 not in u:
                u[-1] = c.alloc()[0]
            s = u[19 - j]
            win = [u[i] for i in range(lo, 19 - j)]
            if len(win) <= 1:
                continue
            if t >= 0:
                cin = None
                sub = div
            else:
                sh = -t + lo
                sub = div[sh:]
                cin = div[sh - 1] if sh - 1 >= 0 else s
            if cin == s or (s in sub):
                # Avoid self-control on b1_10 at j=1 (where s == sign): use ONE instead since sign is constant inside frame
                # For clean apples-to-apples row measurement, copy or note:
                sub = [core.ONE if w == s else w for w in sub]
                if cin == s:
                    cin = None
            core.row(c, s, sub, win, cin)
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        out[name] = dict(cap=cap, fwd=fw, rev=bw, total=fw + bw, peak=c.peak, free_end=len(c.free))

    build_div2_variant("div2_odd9_q36", "odd9", 36)
    build_div2_variant("div2_even8_q36", "even8", 36)
    build_div2_variant("div2_b1_10_q36", "b1_10", 36)

    # 2. Measure exact reversible cost of 7-bit controlled inc/dec on q (for alpha=2 cell escape q -> q +/- 1)!
    # When s1 == s2: add (+1 if s1==0 else -1) to 7-bit q (plus 1 overflow bit for q=127/256!).
    def build_q_escape(cap=36):
        c = core.Tape(cap)
        c.tag("QESC")
        q_wires = list(range(7))
        q_ov = 7  # 8th bit (overflow/underflow flag for q=127 or q=256)
        s1, s2 = 8, 9
        # Live wires at row 2 of DIV1: X(22) + F(4) + rare(1) = 27 -> 9 free on Q36!
        c.free = list(range(27, cap))
        # Compute en = ~(s1 ^ s2) (controlled inc/dec flag), direction dir = s1 (0:+1, 1:-1)
        # In-place controlled +1/-1 on 8-bit register [q0..q6, q_ov]:
        # Frame by dir (s1): XOR s1 into all 8 target bits, add en as carry-in to [None]*8, unframe!
        en = c.alloc()[0]
        c.cx(s1, en); c.cx(s2, en); c.x(en)
        tgt = q_wires + [q_ov]
        for w in tgt:
            c.cx(s1, w)
        # Add en to 8-bit target (src = [None]*8, cin = en):
        core.plus(c, [None] * 8, tgt, en)
        for w in tgt:
            c.cx(s1, w)
        c.x(en); c.cx(s2, en); c.cx(s1, en)
        c.free_([en])
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        # Remember: in DIV1, we apply q -> q' after row 2, AND MUST UNCOMPUTE q' -> q at end of DIV1!
        # And on the circuit adjoint (DIV1 reverse), we apply q -> q' and uncompute q' -> q AGAIN!
        # Wait: forward DIV1 needs compute(q->q') + uncompute(q'->q) = fw + bw!
        # Reverse DIV1 needs compute(q->q') + uncompute(q'->q) = fw + bw!
        # Total across whole circuit = 2 * (fw + bw)!
        out["q_escape_7b_plus_ov"] = dict(
            cap=cap, single_fwd=fw, single_rev=bw, pair=fw + bw, whole_circuit_4x=2 * (fw + bw), peak=c.peak
        )

    build_q_escape(36)
    return out


def q35_budget_table():
    """Exact Q35 calibrated budget for m in {5, 6, 7} using recode_bits = m - 2 (so live wires in MAIN = 33 -> C_fwd=2, C_rev=3!)."""
    # Check live wires at Q=35 for m=6:
    #   NORM: peak 35 (architecture/new_m6/norm_q34_35_proof.json checks Q35 NORM; note Q35 NORM adds ~1-3 T penalty)
    #   ROOT+CENTRE: live = 27 -> C = 8
    #   DIV1 (F1=5): live = 27 + 5 = 32 -> C = 3 (alpha=1); live = 28 + 5 = 33 -> C = 2 (alpha=0)
    #   DIV2 (F2=1): live = 30 -> C = 5
    #   MAIN (recode_bits = m - 2, i.e. 4 bits at m=6, 5 bits at m=7):
    #     reg has 30 - m wires (24 at m=6, 23 at m=7), v has m wires, F has 3 wires -> live = 33 -> C_fwd=2, C_rev=3!
    rows = []
    BASE_Q35 = 94.75 + 9.0 + 111.0 + 11.0 + SE.CONTROL_PHASE  # 464.6344 (excl. any Q35 NORM penalty)
    for m in (5, 6, 7):
        rc_f, rc_r = SE.root_centre_cost(m, 35)
        d1l_f, d1l_r, _ = SE.div1_linear_cost(m, 5, 35)
        d1s_f, d1s_r, _ = SE.div1_sqrt_cost(m, 5, 35)
        d2_f, d2_r, _ = SE.div2_exact_cost(m, 35)
        # MAIN with C_fwd=2, C_rev=3 (recode_bits = m - 2, n_pref = max(2, m-2)):
        n_pref = max(2, m - 2)
        n_tail = m
        n_body = 24 - n_pref - n_tail
        pf = sum(sum(SE.adder_cost((m - 1) if i == 0 else (m if i == 1 else m + 1), 2, 3)) for i in range(n_pref))
        bd = n_body * sum(SE.adder_cost(m + 1, 2, 3))
        tl = sum(sum(SE.adder_cost(((m + 3 - j) - int(j == m) - 1) + int(j == 3), 2, 3)) for j in range(1, m + 1))
        mtot = pf + bd + tl
        for alpha in (0, 1, 2):
            d1_tot = (d1l_f + d1l_r) if alpha == 0 else (d1s_f + d1s_r)
            bonus = 12.5 if alpha == 0 else 20.5
            arith = (rc_f + rc_r) + d1_tot + (d2_f + d2_r) + mtot
            known_cal = BASE_Q35 + arith - bonus
            rem_cal = (58000.0 / 35.0) - known_cal
            rows.append(dict(
                Q=35, m=m, alpha=alpha, recode_bits=n_pref,
                rc=rc_f + rc_r, d1=d1_tot, d2=d2_f + d2_r, main=mtot, arith=arith,
                known_cal=known_cal, rem_for_orient_recode_H1_cal=rem_cal,
            ))
    return rows


def main():
    print("=== 1. Q35 BUDGET TABLE (recode_bits = m - 2 -> live=33 in MAIN, C_fwd=2, C_rev=3) ===")
    q35 = q35_budget_table()
    for r in q35:
        print(
            f"  Q35 m={r['m']} a={r['alpha']} rec={r['recode_bits']}b | "
            f"RC={r['rc']:5.1f} D1={r['d1']:5.1f} D2={r['d2']:5.1f} MAIN={r['main']:5.1f} | "
            f"sum={r['arith']:6.1f} | rem(orient+rec+H1) < {r['rem_for_orient_recode_H1_cal']:6.1f}T"
        )

    print("\n=== 2. MEASURED REVERSIBLE PRIMITIVES (fusion36 core.py / NW) ===")
    prims = measure_reversible_primitives()
    for k, v in prims.items():
        print(f"  {k:22s}: {v}")

    print("\n=== 3. FULL-DOMAIN (N=3,133,452) NUMERICAL + 33-ANGLE LP TESTS ===")
    tests = [
        # Control check: m=7, a=1, h1_bits=11 (exact-ish) vs h1_bits=0 (ideal)
        (7, 1, 0, True, 0),
        # m=7, alpha=2 (2*Delta continued root): NO CUBIC! Test pure quadratic with 0 (exact), 9, 10, 11 top bits of P!
        (7, 2, 0, False, 0),
        (7, 2, 10, False, 0),
        (7, 2, 9, False, 0),
        (7, 2, 8, False, 0),
        # Test shifting D by -256 (or -130) to see if D fits in 18 bits for m=7, alpha=2!
        (7, 2, 0, False, -130),
        # m=6, alpha=2 (targets Q35): with & without cubic!
        (6, 2, 0, True, 0),
        (6, 2, 0, False, 0),
        # m=6, alpha=1 (targets Q35): with cubic
        (6, 1, 0, True, 0),
    ]
    full_res = []
    for m, alpha, hb, cub, doff in tests:
        res = eval_candidate_full_domain(m, alpha, hb, cub, doff)
        full_res.append(res)
        lp = res["lp"]
        print(
            f"  m={m} a={alpha} h1b={hb:2d} cub={int(cub)} doff={doff:4d} | "
            f"D=[{res['min_D']:7d},{res['max_D']:7d}] ovD={res['overflow_D']:4d} ovU={res['overflow_U']:4d} | "
            f"LP ok={lp['ok']} fail={lp.get('actual_fail')} slack={lp.get('min_slack')} "
            f"charge={lp.get('charge') if lp.get('charge') is None else round(lp['charge'], 3)}"
        )

    out = dict(q35_budgets=q35, measured_primitives=prims, full_domain_lp=full_res)
    (ROOT / "exp_deep_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved", ROOT / "exp_deep_results.json")


if __name__ == "__main__":
    main()
