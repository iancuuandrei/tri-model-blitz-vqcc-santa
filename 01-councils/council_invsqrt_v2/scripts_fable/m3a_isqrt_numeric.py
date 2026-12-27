# SPDX-License-Identifier: Apache-2.0
"""M3(a): exact in-place isqrt bijection M -> (s, r) and the series 1/s - r/(2 s^3) + 3 r^2/(8 s^5),
on all 3,133,452 inputs.

Part A  ranges / widths / injectivity of three bijections:
          round : s = round(sqrt M),  |r| <= s
          floor : s = floor(sqrt M),  0 <= r <= 2s
          odd   : s = floor(sqrt M) | 1 (what a non-restoring +-1 digit recurrence yields), -2s < r <= 2s
Part B  truncation error of the series after order 0..3 (units of the tolerance 2^-24 relative)
Part C  the leading 1/s: Euler-Goldschmidt products, per-s_hi Chebyshev cubic, digit recurrences
Part D  linear-term and quadratic-LUT precision sweeps
Part E  exact uint64 verifier check of complete integer datapaths (finalists), with rotation price
"""
import itertools
import time
import numpy as np
from numpy.polynomial import chebyshev as Ch
import v2lib as L

t0 = time.time()
OUT = {}

# ------------------------------------------------------------------ Part A + B
VAR = ("round", "floor", "odd")
stat = {v: dict(smin=1 << 30, smax=0, rmin=1 << 30, rmax=-(1 << 30), umax=0.0,
                trunc=[0.0, 0.0, 0.0, 0.0]) for v in VAR}
seen = {v: np.zeros(1 << 24, dtype=bool) for v in VAR}       # (s - 1024) << 13 | (r + 4096)
COEF = [1.0, -0.5, 0.375, -0.3125]


def split(n, var):
    sf = L.isqrt_vec(n)
    if var == "floor":
        s = sf
    elif var == "round":
        s = sf + ((n - sf * sf) > sf)
    else:
        s = sf | 1
    return s, n - s * s


for lo, x, k, n in L.chunks():
    for var in VAR:
        s, r = split(n, var)
        st = stat[var]
        st["smin"] = min(st["smin"], int(s.min())); st["smax"] = max(st["smax"], int(s.max()))
        st["rmin"] = min(st["rmin"], int(r.min())); st["rmax"] = max(st["rmax"], int(r.max()))
        key = ((s - 1024) << 13) | (r + 4096)
        assert (s * s + r == n).all()      # n -> (s, r) is injective; x <-> (k, n) needs k as well
        seen[var][key] = True
        u = r / (s * s).astype(np.float64)
        st["umax"] = max(st["umax"], float(np.abs(u).max()))
        acc = np.zeros(len(x))
        p = np.ones(len(x))
        for j in range(4):
            acc += COEF[j] * p
            p *= u
            e = np.abs(L.rel_err_units(np.exp2(k.astype(float)) * acc / s, k, n)).max()
            st["trunc"][j] = max(st["trunc"][j], float(e))
for var in VAR:
    st = stat[var]
    st["distinct_pairs"] = int(seen[var].sum())
    st["distinct_s"] = int(len({int(a) for a in np.flatnonzero(seen[var]) >> 13}))
    st["r_values_span"] = st["rmax"] - st["rmin"] + 1
    st["bits_s_variable"] = int(np.ceil(np.log2(st["distinct_s"])))
    st["bits_r"] = int(np.ceil(np.log2(st["r_values_span"])))
    st["log2_umax"] = round(float(np.log2(st["umax"])), 3)
    st["trunc_err_tol_units_order0..3"] = [round(v, 4) for v in st.pop("trunc")]
    print(var, st, flush=True)
del seen
OUT["A_B_bijections"] = stat

# ------------------------------------------------------------------ Part C: the leading 1/s
# Everything here is a function of s alone, so it is exact to enumerate s = 1024..2048.
S = np.arange(1024, 2049, dtype=np.int64)
inv = 1.0 / S
C = {}
for hb, cent in itertools.product((5, 6, 7), (0, 1)):
    lb = 11 - 1 - hb                       # s = 2^lb * s_hi + s_lo, s_hi has hb+1 bits (top bit 1)
    sh = S >> lb
    sl = S & ((1 << lb) - 1)
    if cent:                               # centred low part: anchor = s_hi + 1/2
        a = (sh * 2 + 1) * (1 << lb) / 2.0
        v = (S - a) / a
    else:
        a = (sh << lb).astype(float)
        v = sl / a
    for nf, lab in ((2, "(1-v)(1+v^2)"), (3, "(1-v)(1+v^2)(1+v^4)")):
        ap = (1 - v) * (1 + v * v) * ((1 + v ** 4) if nf == 3 else 1.0) / a
        C[f"EG hi{hb + 1}b lo{lb}b {'centred' if cent else 'plain'} {lab}"] = round(
            float(np.abs(ap / inv - 1).max() / L.TOLREL), 4)
    # Chebyshev-tweaked polynomial in s_lo, own coefficients per s_hi (near-minimax interpolation)
    for deg in (2, 3, 4):
        worst = 0.0
        for h in np.unique(sh):
            m = sh == h
            t = (S[m] - S[m].mean()) / max(1.0, (S[m].max() - S[m].min()) / 2.0)
            if m.sum() <= deg + 1:
                continue
            # discrete minimax via iteratively reweighted fit on the relative error
            A = Ch.chebvander(t, deg) * S[m][:, None]        # relative: s * p(t) ~ 1
            w = np.ones(m.sum()) / m.sum()
            best = np.inf
            for _ in range(80):                              # Lawson iteration -> discrete minimax
                sw = np.sqrt(w)
                co, *_ = np.linalg.lstsq(A * sw[:, None], sw, rcond=None)
                e = np.abs(A @ co - 1)
                best = min(best, float(e.max()))
                w = w * (e + 1e-300)
                w /= w.sum()
            e = np.array([best])
            worst = max(worst, float(e.max()))
        if not cent:
            C[f"Chebyshev deg{deg} in s_lo ({lb}b), table over s_hi ({hb + 1}b)"] = round(worst / L.TOLREL, 4)
OUT["C_leading_1_over_s_formula_error_tol_units"] = C
for kk, vv in C.items():
    print(f"  {kk:70s} {vv:12.4f}", flush=True)

# digit recurrence for 1/s: quotient of 2^B / s truncated to B fractional bits; the leading term
# must carry rel. error <= budget.  1/s in (2^-11, 2^-10], so B bits give rel. error <= s * 2^-B.
C2 = {}
for B in range(33, 40):
    q = np.array([(1 << B) // int(a) for a in S], dtype=np.float64)
    C2[f"floor(2^{B}/s) rel err tol units"] = round(float(np.abs(q / 2.0 ** B / inv - 1).max() / L.TOLREL), 4)
OUT["C_digit_recurrence_truncation"] = C2
print(C2, flush=True)

# ------------------------------------------------------------------ Part D + E: integer datapaths
# Word in units of 2^-64 turn:  theta = 2^k * [ A(s) - sign(r) * ((|r| * c1(s)) >> t1) + QLUT ]
#   A(s)   = round(2^(64-G) / s) << G ... leading term kept to (64-G) fractional bits (ideal source)
#   c1(s)  = round(2^F1 / (2 s^3)) kept to b1 significant bits
#   QLUT   = table over top ar bits of |r| and top as_ bits of (s - 1024), value = midrange of
#            3 r^2 / (8 s^5) * 2^64 over the cell, stored to qb bits
# The 2^k factor is applied to the finished word (the cost of doing that is priced elsewhere).
def run_design(var, b1, ar, as_, qb, lead_bits, word_lsb, collect_cells=None):
    chk = L.ExactCheck()
    rbits = 13 if var != "round" else 12
    cells = collect_cells
    for lo, x, k, n in L.chunks():
        s, r = split(n, var)
        sf = s.astype(np.float64)
        lead = np.round(np.exp2(float(lead_bits)) / sf)              # < 2^(lead_bits-10)
        ra = np.abs(r)
        c1 = np.exp2(63.0) / (2 * sf ** 3)                             # ~2^(63-31..34)
        e1 = np.floor(np.log2(c1))
        c1q = np.round(c1 / np.exp2(e1 - b1 + 1)) * np.exp2(e1 - b1 + 1)  # b1 significant bits
        lin = np.floor(ra * c1q)                                      # units 2^-63, exact in double (< 2^53)
        # quadratic cell index
        ci = ((ra >> (rbits - 1 - ar)) << as_) | (np.minimum(s - 1024, 1023) >> (10 - as_)) if (ar + as_) else np.zeros(len(x), np.int64)
        quad = 0.375 * r.astype(np.float64) ** 2 / sf ** 5             # in turns (k = 0)
        if cells is not None and "lo" in cells:
            np.minimum.at(cells["lo"], ci, quad)
            np.maximum.at(cells["hi"], ci, quad)
            continue
        qv = cells["val"][ci] if cells is not None else quad
        # assemble in float128-free way: integer parts in units 2^-64 turn (k = 0 scale)
        li = lead.astype(np.int64) << np.int64(64 - lead_bits)
        ti = li - np.sign(r) * (lin.astype(np.int64) << 1) + np.round(qv * np.exp2(64.0)).astype(np.int64)
        if word_lsb:
            ti = ((ti + (1 << (word_lsb - 1))) >> np.int64(word_lsb)) << np.int64(word_lsb)   # round word at its LSB
        theta = (ti.astype(np.uint64) << k.astype(np.uint64))          # exact mod 2^64 (k=10 -> x=1..3 wraps ok)
        chk.add(lo, theta)
    return chk


def quad_table(var, ar, as_, qb):
    ncell = 1 << (ar + as_)
    cells = dict(lo=np.full(ncell, np.inf), hi=np.full(ncell, -np.inf))
    run_design(var, 20, ar, as_, qb, 60, 0, collect_cells=cells)
    mid = np.where(np.isfinite(cells["lo"]), (cells["lo"] + cells["hi"]) / 2, 0.0)
    step = 2.0 ** -(10 + 24 + qb - 3) if qb else 0      # stored to qb bits below the 8-tol-unit level
    if qb:
        mid = np.round(mid / step) * step
    half = np.where(np.isfinite(cells["lo"]), (cells["hi"] - cells["lo"]) / 2, 0.0)
    return dict(val=mid), float(half.max()), int(np.isfinite(cells["lo"]).sum())


D = {}
E = {}
for var in ("round", "odd"):
    # D1: linear coefficient precision (quadratic exact, lead exact to 2^-60)
    for b1 in (11, 12, 13, 14, 15, 16):
        r_ = run_design(var, b1, 0, 0, 0, 60, 0, collect_cells=None).result()
        D[f"{var}: c1 to {b1} significant bits, exact quadratic"] = r_
        print(var, "b1", b1, r_, flush=True)
    # D2: quadratic LUT size (c1 at 16 bits)
    for ar, as_ in ((0, 0), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3), (5, 3), (5, 4), (6, 4)):
        tab, half, used = quad_table(var, ar, as_, 6)
        r_ = run_design(var, 16, ar, as_, 6, 60, 0, collect_cells=tab).result()
        r_["cells_used"] = used
        r_["cell_halfwidth_tol_units"] = round(half * 2.0 ** 34, 4)   # relative to 2^-10 phase floor
        D[f"{var}: quad LUT {ar}+{as_} address bits ({1 << (ar + as_)} entries)"] = r_
        print(var, "LUT", ar, as_, r_, flush=True)
OUT["D_precision_sweeps"] = D

# E: complete words with a finite rotation ladder.  Word LSB at 2^-(64-word_lsb) turn before the
# 2^k shift; n_rot counts the dyadic angles below the T gate (weights 2^-4 .. LSB) of the shifted
# word, i.e. the existing END convention: rotations = word bits below 2^-3 turn.
for var, b1, ar, as_ in (("round", 14, 3, 2), ("round", 15, 4, 3), ("odd", 15, 4, 3), ("odd", 16, 5, 4),
                         ("odd", 16, 6, 4)):
    tab, half, used = quad_table(var, ar, as_, 6)
    for lead_bits, word_lsb in ((40, 27), (40, 28), (40, 29)):
        n_rot = (64 - word_lsb) - 3
        r_ = run_design(var, b1, ar, as_, 6, lead_bits, word_lsb, collect_cells=tab).result(n_rot=n_rot)
        E[f"{var} c1={b1}b LUT={1 << (ar + as_)} word LSB 2^-{64 - word_lsb} (k=0)"] = r_
        print("E", var, b1, ar + as_, word_lsb, r_, flush=True)
OUT["E_exact_uint64_finalists"] = E
OUT["seconds"] = round(time.time() - t0, 1)
L.dump("m3a_results.json", OUT)
