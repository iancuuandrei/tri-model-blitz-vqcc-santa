"""Fixed tapered-tail screen for Curved-Grid Nonuniform DIV2 (Arch A & B)
using fusion36's exact tapered DIV2 tail schedule (second() from new_linear/screen.py)
so tail rounding does not pollute curvature accuracy.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, wrap, N
from numeric import main
from vendor import imodel as M


def ideal_u_from_p(p, kind="linear"):
    if kind == "linear":
        eps = -p.astype(np.float64) / float(1 << 25)
        return float(1 << 27) * (1.0 / np.sqrt(1.0 + eps) - 1.0)
    else:
        # After continued-root DIV1: delta = -p / 2^26, U = 2^27 * (1/(1+delta) - 1)
        delta = -p.astype(np.float64) / float(1 << 26)
        return float(1 << 27) * (1.0 / (1.0 + delta) - 1.0)


def exact_p_of_u(u, kind="linear"):
    """Exact p as a function of u = U/2."""
    xu = u.astype(np.float64) / float(1 << 26)
    if kind == "linear":
        return float(1 << 25) * (1.0 - 1.0 / ((1.0 + xu) ** 2))
    else:
        # 1 + xu = 1/(1+delta) => -delta = xu/(1+xu) => p = 2^26 * xu/(1+xu)
        return float(1 << 26) * (xu / (1.0 + xu))


def exact_eta_of_u(u, kind="linear"):
    """Exact 1/p'(u) - 1 as a function of u = U/2."""
    xu = u.astype(np.float64) / float(1 << 26)
    if kind == "linear":
        return ((1.0 + xu) ** 3) - 1.0
    else:
        # p'(u) = 1/(1+xu)^2 => 1/p'(u) - 1 = (1+xu)^2 - 1
        return ((1.0 + xu) ** 2) - 1.0


def exact_eta_of_p(p, kind="linear"):
    """Exact d(U/2)/dp - 1 as a function of p."""
    if kind == "linear":
        xp = p.astype(np.float64) / float(1 << 25)
        return ((1.0 - xp) ** (-1.5)) - 1.0
    else:
        xp = p.astype(np.float64) / float(1 << 26)
        return ((1.0 - xp) ** (-2.0)) - 1.0


def tapered_tail(r, d, i_start, i_end=-9, wrap_tail=True):
    """Exact tapered DIV2 tail identical to fusion36 / new_linear second().
    Input r is at scale 2*D (same as second(): r = 2*D before i=8).
    At step i:
      i >= 0: v = d << (i + 1)
      i == -1: v = 2 * ((d >> 1) + s)
      i == -2: v = 2 * ((d >> 2) + ((d >> 1) & 1)); old = s
      i <= -3: if i == -3: r += old ^ ((d >> 1) & 1)
               j = -(i + 1); v = (d >> j) + where(s, (d >> (j-1))&1, (d >> (j-2))&1)
    Returns signed quotient q_tail = sum_{i=i_start}^{i_end} a_i * 2^(i - i_end)
    Wait: second() returns p where p + 0.5 is the quotient; let's compute exact p_tail
    matching second() identically!
    """
    r = r.copy()
    # We accumulate p_tail in units of 1 (so 2*p_tail + 1 is in U units, matching 2*p + 1)
    # Wait: in second(), p starts at -(r<0) BEFORE i=8, and after each step p = 2*p + (r>=0).
    # That means before step i_start, the sign bit (r<0) IS digit i_start!
    # Let's track signed digits a_i = 1 - 2*s_i explicitly:
    # Step i has weight 2^(i + 9) in p (i=8 -> 2^17, ..., i=-9 -> 2^0), and final sign adds +0.5/-0.5!
    # Check: if p_val = sum_{i=i_start}^{-9} a_i * 2^(i+9) + (1 if r_final>=0 else -1)*0.5,
    # then 2*p_val = sum 2*a_i*2^(i+9) + (1 if r_final>=0 else -1), exact!
    # Even simpler: p_acc = -(r < 0) before i_start, then 2*p_acc + (r >= 0) after each step,
    # then p_acc + 0.5 == sum_{i=i_start}^{-9} a_i * 2^(i+9) * 0.5? Let's verify:
    # For i_start=8..-9 (18 steps): before i=8, s0 = (r<0) => a_8 = 1-2*s0.
    # Let's just sum a_i explicitly — crystal clear and impossible to get off-by-1!
    q_sum = np.zeros_like(r, dtype=np.int64)
    old = None
    max_wrap_err = 0
    for i in range(i_start, i_end - 1, -1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        if i >= 0:
            v = d << (i + 1)
        elif i == -1:
            v = 2 * ((d >> 1) + s)
        elif i == -2:
            v = 2 * ((d >> 2) + ((d >> 1) & 1))
            old = s
        else:
            j = -(i + 1)
            if i == -3:
                r = r + (old ^ ((d >> 1) & 1))
            v = (d >> j) + np.where(s, (d >> (j - 1)) & 1, (d >> (j - 2)) & 1)
        r_new = r + (2 * s - 1) * v
        if wrap_tail:
            r_w = wrap(r_new, i + 11)
            max_wrap_err = max(max_wrap_err, int(np.sum(r_w != r_new)))
            r = r_w
        else:
            r = r_new
        q_sum = q_sum + (a << (i + 9))
    # Final residual sign gives +0.5 or -0.5 in p -> +1 or -1 in 2p!
    # Wait: check equivalence with second()!
    # In second(): p = -s_8 * 2^18 + sum_{i=8}^{-9} (1 - s_{i-1}) * 2^(i+9)
    # = sum_{i=8}^{-9} (1 - 2*s_i) * 2^(i+8) ... wait:
    # Let's check: at step i=8, v = d << 9 = 512*d, whereas r = 2*D, so r / (2*d) = D/d.
    # Subtracting d * 2^9 from 2*D changes D/d by 2^8 = 256!
    # Wait: in second(), p = 2^9 * D / d! So changing D/d by 2^8 changes p by 2^17!!
    # So step i=8 has weight 2^17 in p, step i=-9 has weight 2^0 = 1 in p!
    # Wait: if step i=8 subtracts a_8 * 2^17 from p, then p_exact = sum_{i=8}^{-9} a_i * 2^(i+9) + r_end / (2*d) * 2^9?
    # Let's verify against second() directly on first call!
    u2_tail = 2 * q_sum + np.where(r >= 0, 1, -1)
    return u2_tail, r, max_wrap_err


def verify_tail_matches_second(D, d):
    P = second(D, d, more=False)
    u2, _, werr = tapered_tail(D * 2, d, 8, -9, wrap_tail=True)
    # Note: in second(), P + 0.5 => 2*P + 1 should equal u2!
    diff = u2 - (2 * P + 1)
    assert np.all(diff == 0), f"Mismatch with second(): max={np.max(np.abs(diff))}, min={diff.min()}, max={diff.max()}"
    assert werr == 0, f"Unexpected wrap err {werr}"


def arch_A(D, d, k=5, r_shift=0, mode="warp", lin_eta=False, kind="linear", n_extra=0, frac_k=0):
    """Curved-threshold DIV2 steps 1..k, mid-DIV2 slope warp, exact tapered DIV2 tail.
    frac_k: fractional rounding bits for curved step deltas (0 = integer units of r=2*D).
    """
    r = D.astype(np.int64) << (1 + frac_k)
    u_head = np.zeros_like(D, dtype=np.int64)
    prev_p = np.zeros_like(D, dtype=np.float64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        w = 1 << (18 - step)
        u_new = u_head + a * w
        p_new = exact_p_of_u(u_new, kind)
        dp = p_new - prev_p
        # In units of 2^(1+frac_k) * D = 2^(1+frac_k-9) * d * p = d * p * 2^(frac_k - 8)
        dr = np.rint(dp * d.astype(np.float64) * (2.0 ** (frac_k - 8))).astype(np.int64)
        r = r - dr
        u_head = u_new
        prev_p = p_new

    # Midpoint curvature centering
    coeff_q = 3.0 if kind == "linear" else 2.0  # in p = u - (coeff_q/4)*u^2/2^25
    # Center of du^2 in [0, 2^(36-2k)] is 2^(35-2k): in p-units (coeff_q/4)*2^(35-2k)/2^25 = coeff_q * 2^(8-2k)
    c_mid_p = coeff_q * (2.0 ** (8 - 2 * k))
    r = r + np.rint(c_mid_p * d.astype(np.float64) * (2.0 ** (frac_k - 8))).astype(np.int64)

    # Shift back to scale 2*D before warp & tail
    if frac_k > 0:
        r = (r + (1 << (frac_k - 1))) >> frac_k

    xu = u_head.astype(np.float64) / float(1 << 26)
    if lin_eta:
        eta = (3.0 if kind == "linear" else 2.0) * xu
    else:
        eta = exact_eta_of_u(u_head, kind)

    if mode == "exact_warp":
        r = np.rint(r.astype(np.float64) * (1.0 + eta)).astype(np.int64)
    elif mode == "warp":
        r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1)) if r_shift > 0 else r
        r = r + np.rint(eta * r_q.astype(np.float64)).astype(np.int64)

    # Check if r fits inside tapered tail starting at i = 8 - k (+ n_extra)
    u2_tail, _, werr = tapered_tail(r, d, 8 - k + n_extra, -9, wrap_tail=(n_extra == 0))
    U = 2 * u_head + u2_tail
    return U, dict(werr=werr, max_r=int(np.max(np.abs(r))))


def arch_B(D, d, k=5, r_shift=0, mode="warp", lin_eta=False, kind="linear", n_extra=1):
    """Ordinary linear DIV2 steps 1..k, mid-DIV2 slope warp (NO d!), ordinary tapered DIV2 tail,
    plus post-DIV2 k-bit-input bin offset Delta0(z_1..z_k).
    """
    r = D.astype(np.int64) * 2
    p_head = np.zeros_like(D, dtype=np.int64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        i = 9 - step
        v = d << (i + 1)
        r = r + (2 * s - 1) * v
        p_head = p_head + a * (1 << (18 - step))

    if lin_eta:
        eta = (1.5 * p_head.astype(np.float64) / float(1 << 25)) if kind == "linear" else (2.0 * p_head.astype(np.float64) / float(1 << 26))
    else:
        eta = exact_eta_of_p(p_head, kind)

    coeff_q = 3.0 if kind == "linear" else 2.0
    c_mid_U = coeff_q * (2.0 ** (9 - 2 * k))
    Delta0_U = np.rint(ideal_u_from_p(p_head, kind) - 2.0 * p_head + c_mid_U).astype(np.int64)

    if mode == "exact_warp":
        r = np.rint(r.astype(np.float64) * (1.0 + eta)).astype(np.int64)
    elif mode == "warp":
        r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1)) if r_shift > 0 else r
        r = r + np.rint(eta * r_q.astype(np.float64)).astype(np.int64)

    u2_tail, _, werr = tapered_tail(r, d, 8 - k + n_extra, -9, wrap_tail=(n_extra == 0))
    U = 2 * p_head + u2_tail + Delta0_U
    return U, dict(werr=werr, max_r=int(np.max(np.abs(r))))


def run():
    rng = np.random.default_rng(12345)
    S = 65536
    x = np.arange(1, S + 1, dtype=np.int64)
    x[512:] = rng.integers(513, N + 1, S - 512)
    k, n, q, d, g = inputx(x)
    h_ideal = float(1 << 27) * (4.0 * d / np.sqrt(n) - 1.0)
    tol = float(1 << 12) / np.sqrt(n)
    ref_y = float(1 << 36) / np.sqrt(n)
    m = x >= 4

    D5 = ~tapered(g, d, 5, 12, 5, "round")[0]
    verify_tail_matches_second(D5, d)
    print("Verified tapered_tail matches second() identically!", flush=True)

    for label, D, kind in [
        ("LINEAR f=5", D5, "linear"),
        ("LINEAR f=6", ~tapered(g, d, 5, 12, 6, "round")[0], "linear"),
    ]:
        P_lin = second(D, d, more=False)
        U_ideal_P = np.rint(ideal_u_from_p(P_lin + 0.5, kind)).astype(np.int64)
        print(f"\n=== {label} ===", flush=True)
        cases = [
            ("ideal_P",          lambda: (U_ideal_P, {})),
            ("A_k4_ex0",         lambda: arch_A(D, d, k=4, mode="exact_warp", kind=kind, n_extra=0)),
            ("A_k4_ex1",         lambda: arch_A(D, d, k=4, mode="exact_warp", kind=kind, n_extra=1)),
            ("A_k5_ex0",         lambda: arch_A(D, d, k=5, mode="exact_warp", kind=kind, n_extra=0)),
            ("A_k5_ex1",         lambda: arch_A(D, d, k=5, mode="exact_warp", kind=kind, n_extra=1)),
            ("A_k5_w6_ex1",      lambda: arch_A(D, d, k=5, r_shift=6, mode="warp", kind=kind, n_extra=1)),
            ("A_k5_w7_ex1",      lambda: arch_A(D, d, k=5, r_shift=7, mode="warp", kind=kind, n_extra=1)),
            ("A_k5_lin7_ex1",    lambda: arch_A(D, d, k=5, r_shift=7, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
            ("A_k5_lin8_ex1",    lambda: arch_A(D, d, k=5, r_shift=8, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
            ("A_k6_ex1",         lambda: arch_A(D, d, k=6, mode="exact_warp", kind=kind, n_extra=1)),
            ("A_k6_lin7_ex1",    lambda: arch_A(D, d, k=6, r_shift=7, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
            ("B_k5_ex0",         lambda: arch_B(D, d, k=5, mode="exact_warp", kind=kind, n_extra=0)),
            ("B_k5_ex1",         lambda: arch_B(D, d, k=5, mode="exact_warp", kind=kind, n_extra=1)),
            ("B_k5_w7_ex1",      lambda: arch_B(D, d, k=5, r_shift=7, mode="warp", kind=kind, n_extra=1)),
            ("B_k5_lin7_ex1",    lambda: arch_B(D, d, k=5, r_shift=7, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
            ("B_k6_ex1",         lambda: arch_B(D, d, k=6, mode="exact_warp", kind=kind, n_extra=1)),
            ("B_k6_lin7_ex1",    lambda: arch_B(D, d, k=6, r_shift=7, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
            ("B_k6_lin8_ex1",    lambda: arch_B(D, d, k=6, r_shift=8, mode="warp", lin_eta=True, kind=kind, n_extra=1)),
        ]
        for name, fn in cases:
            U, info = fn()
            oob = int(np.sum(((U < -(1 << 19)) | (U >= (1 << 19))) & m))
            Uc = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, _ = main(q, Uc)
            err = np.abs(y - ref_y)
            ratio = err / tol
            ue = np.abs(U - h_ideal)
            ce = np.abs(U - U_ideal_P)
            print(f"{name:16s} | max_ce={ce[m].max():5.1f} | max_ue={ue[m].max():5.2f} | ratio={ratio[m].max():6.4f} | bad={int(np.sum((ratio>1)&m)):4d} | oob={oob} | {info}", flush=True)


if __name__ == "__main__":
    run()
