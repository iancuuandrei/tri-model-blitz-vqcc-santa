"""Full-domain (all 3,133,452 inputs) verification + 33-angle LP phase fit
for Arch A (curved-threshold DIV2), Arch B (bijective online-warped split-DIV2),
and Arch G (signed-digit 3/2 P^2 after linear DIV1 + ordinary DIV2).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, wrap, N
from numeric import main
from router import observable
from screen_grid2 import ideal_u_from_p, exact_p_of_u, exact_eta_of_u, exact_eta_of_p, tapered_tail


def load_ref():
    a = np.load(ARCH / "direct" / "reference.npy", mmap_mode="r")
    return a[0].view(np.uint64), a[1]


def arch_A_exact_grid(D, d, k=5, r_shift=6, lin_eta=True, n_extra=1, frac_k=2):
    r = D.astype(np.int64) << (1 + frac_k)
    u_head = np.zeros_like(D, dtype=np.int64)
    prev_p = np.zeros_like(D, dtype=np.float64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        w = 1 << (18 - step)
        u_new = u_head + a * w
        p_new = exact_p_of_u(u_new, "linear")
        dp = p_new - prev_p
        dr = np.rint(dp * d.astype(np.float64) * (2.0 ** (frac_k - 8))).astype(np.int64)
        r = r - dr
        u_head = u_new
        prev_p = p_new
    c_mid_p = 3.0 * (2.0 ** (8 - 2 * k))
    r = r + np.rint(c_mid_p * d.astype(np.float64) * (2.0 ** (frac_k - 8))).astype(np.int64)
    if frac_k > 0:
        r = (r + (1 << (frac_k - 1))) >> frac_k
    xu = u_head.astype(np.float64) / float(1 << 26)
    eta = (3.0 * xu) if lin_eta else exact_eta_of_u(u_head, "linear")
    r_q = ((r >> r_shift) << r_shift) + (1 << (r_shift - 1)) if r_shift > 0 else r
    r = r + np.rint(eta * r_q.astype(np.float64)).astype(np.int64)
    u2_tail, _, werr = tapered_tail(r, d, 8 - k + n_extra, -9, wrap_tail=(n_extra == 0))
    return 2 * u_head + u2_tail, werr


def arch_B_integer(D, d, k=5, s_lo=5, n_extra=1, lin_eta=True):
    """Exact 100%-integer Arch B with fixed nearest-integer shift (num + 2^24) >> 25."""
    r = D.astype(np.int64) * 2
    p_head = np.zeros_like(D, dtype=np.int64)
    for step in range(1, k + 1):
        s = (r < 0).astype(np.int64)
        a = 1 - 2 * s
        i = 9 - step
        v = d << (i + 1)
        r = r + (2 * s - 1) * v
        p_head = p_head + a * (1 << (18 - step))

    D_k = r >> 1
    D_hi = D_k >> s_lo
    D_mid = (D_hi << s_lo) + (1 << (s_lo - 1)) if s_lo > 0 else D_k

    if lin_eta:
        num = 3 * p_head * D_mid
        Delta_r = (num + (1 << 24)) >> 25
    else:
        eta = exact_eta_of_p(p_head, "linear")
        Delta_r = np.rint(2.0 * eta * D_mid.astype(np.float64)).astype(np.int64)

    r_prime = (D_k << 1) + Delta_r
    c_mid_U = 3.0 * (2.0 ** (9 - 2 * k))
    Delta0_U = np.rint(ideal_u_from_p(p_head, "linear") - 2.0 * p_head + c_mid_U).astype(np.int64)

    u2_tail, _, werr = tapered_tail(r_prime, d, 8 - k + n_extra, -9, wrap_tail=(n_extra == 0))
    U = 2 * p_head + u2_tail + Delta0_U
    return U, werr


def arch_G_signed_digit(P, depth=14, cubic_bits=4, shift=-2):
    def z(i):
        return (P < 0).astype(np.int64) if i == 1 else ((~P) >> (19 - i)) & 1

    w4 = np.full_like(P, 3072 * 4, dtype=np.int64)
    for i in range(1, depth):
        zi = z(i)
        for j in range(i + 1, depth + 1 - i):
            w4 -= (3 * (zi ^ z(j))) << (14 - i - j)
    w = (w4 + 2) >> 2
    u_top = np.zeros(len(P), dtype=np.float64)
    for j in range(1, cubic_bits + 1):
        u_top += (1 - 2 * z(j)) * (2.0 ** (18 - j))
    cub = np.rint(1.25 * (u_top ** 3) / float(1 << 50)).astype(np.int64)
    return 2 * P + 1 + w + cub + shift


def check_B_injectivity_fixed(k=5, s_lo=5):
    max_d = 1 << (18 - k)
    D_vals = np.arange(-max_d, max_d, dtype=np.int64)
    D_hi = D_vals >> s_lo
    D_mid = (D_hi << s_lo) + (1 << (s_lo - 1)) if s_lo > 0 else D_vals
    collisions = 0
    min_gap = 999
    max_abs_dr = 0
    for idx in range(-(1 << (k - 1)), 1 << (k - 1)):
        p_head = (2 * idx + 1) << (18 - k)
        num = 3 * p_head * D_mid
        Delta_r = (num + (1 << 24)) >> 25
        rp = (D_vals << 1) + Delta_r
        gaps = np.diff(rp)
        min_gap = min(min_gap, int(gaps.min()))
        collisions += int(np.sum(gaps <= 0))
        max_abs_dr = max(max_abs_dr, int(np.max(np.abs(Delta_r))))
    return dict(k=k, s_lo=s_lo, collisions=collisions, min_gap=min_gap, max_abs_dr=max_abs_dr)


def lp_fit_full(w, e, tol, mask=0):
    inv = (mask >> np.arange(33)) & 1
    bias = (1 << 33) - mask if mask else 0
    start = np.abs(e) - tol
    ix = np.unique(np.r_[np.arange(255), np.argpartition(start, -2500)[-2500:]])
    init = dict(
        plain_failed=int((start > 0).sum()),
        plain_min_slack=int(-start.max()),
        plain_worst=int(np.argmax(start) + 1),
    )
    del start
    for it in range(20):
        rows = ((w[ix, None] >> np.arange(33)) & 1) - inv
        B = np.concatenate((rows, -rows))
        B = np.column_stack([B, np.ones(len(B), np.int64)])
        b = np.concatenate((tol[ix] - e[ix], tol[ix] + e[ix])) / (2 ** 28) + np.repeat([-bias, bias], len(ix))
        lp = linprog([0] * 33 + [-1], A_ub=B, b_ub=b, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            return dict(**init, error=lp.message)
        delta = np.rint(lp.x[:-1] * (2 ** 28)).astype(np.int64)
        basis = (bias << 28) - int(delta @ inv)
        vals = np.arange(256)
        M = (((vals[:, None] >> np.arange(8)) & 1) @ np.pad(delta, (0, 7)).reshape(5, 8).T).T
        z = e + basis
        for j in range(5):
            z += M[j, (w >> (8 * j)) & 255]
        slack = tol - np.abs(z)
        lo = slack.min()
        if lo >= -lp.fun * (2 ** 28) - 25 or it == 19:
            break
        ix = np.unique(np.r_[ix, np.argpartition(slack, 499)[:500]])
    m = int(lo)
    charge = 33 / 4 * (0.56 * math.log2(2 ** 64 * 33 / (math.pi * m)) + 5.3) + 0.25 if m > 0 else None
    return dict(
        **init,
        min_slack=m,
        actual_failed=int((slack <= 0).sum()),
        max_ratio=float((np.abs(z) / tol).max()),
        worst_x=int(slack.argmin()) + 1,
        charge=round(charge, 6) if charge else None,
        iterations=it + 1,
    )


def main_run():
    inj = [check_B_injectivity_fixed(k, s_lo) for k in (5, 6) for s_lo in (5, 6)]
    print("Injectivity (fixed rounding):", inj, flush=True)

    target_all, tol_all = load_ref()
    configs = [
        ("B_k5_s5_ex1_f5", dict(arch="B", f=5, k=5, s_lo=5, n_extra=1)),
        ("B_k6_s5_ex1_f5", dict(arch="B", f=5, k=6, s_lo=5, n_extra=1)),
        ("B_k5_s5_ex1_f6", dict(arch="B", f=6, k=5, s_lo=5, n_extra=1)),
        ("B_k6_s5_ex1_f6", dict(arch="B", f=6, k=6, s_lo=5, n_extra=1)),
        ("A_k5_f2_ex1_f5", dict(arch="A", f=5, k=5, r_shift=6, n_extra=1)),
        ("G_d14_c4_f5",    dict(arch="G", f=5, depth=14, cubic_bits=4, shift=-4)),
        ("G_d13_c4_f5",    dict(arch="G", f=5, depth=13, cubic_bits=4, shift=-4)),
    ]
    out = dict(injectivity=inj, full_domain=[])
    code_arr = np.array([0, 1, 2], dtype=np.int64)
    for name, cfg in configs:
        t0 = time.time()
        w_all = np.empty(N, np.int64)
        e_all = np.empty(N, np.int64)
        oob_cnt = 0
        werr_tot = 0
        unique_post = 0
        for i in range(0, N, 65536):
            x = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
            k_arr, n, q, d, g = inputx(x)
            code = code_arr[np.maximum(0, k_arr - 7)]
            D = ~tapered(g, d, 5, 12, cfg["f"], "round")[0]
            if cfg["arch"] == "G":
                P = second(D, d, more=False) ^ code
                U = arch_G_signed_digit(P, depth=cfg["depth"], cubic_bits=cfg["cubic_bits"], shift=cfg["shift"])
                werr = 0
            elif cfg["arch"] == "B":
                U, werr = arch_B_integer(D, d, k=cfg["k"], s_lo=cfg["s_lo"], n_extra=cfg["n_extra"], lin_eta=True)
                U = U ^ (2 * code)
            else:
                U, werr = arch_A_exact_grid(D, d, k=cfg["k"], r_shift=cfg["r_shift"], lin_eta=True, n_extra=cfg["n_extra"], frac_k=2)
                U = U ^ (2 * code)
            werr_tot += int(werr)
            bad_u = (U < -(1 << 19)) | (U >= (1 << 19))
            oob_cnt += int(np.sum(bad_u))
            Uc = np.clip(U, -(1 << 19), (1 << 19) - 1)
            y, r_m = main(q, Uc)
            if i == 0:
                unique_post = len(set(zip(q[:255] % 8, y[:255], r_m[:255] % 4)))
            obs = observable(y, k_arr) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k_arr == 9)) << 11)
            e_all[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - target_all[i : i + len(x)]).view(np.int64)
            w_all[i : i + len(x)] = obs
        fit = lp_fit_full(w_all, e_all, tol_all)
        rec = dict(name=name, cfg=cfg, oob=oob_cnt, werr=werr_tot, unique_post=unique_post, secs=round(time.time() - t0, 1), **fit)
        out["full_domain"].append(rec)
        print(
            f"{name:16s} | oob={oob_cnt:2d} werr={werr_tot:2d} uniq={unique_post:3d} | fail={fit.get('actual_failed',-1):4d} "
            f"| slack={fit.get('min_slack',-1):11d} | charge={str(fit.get('charge')):>10s} | ratio={fit.get('max_ratio',-1):.4f} | {rec['secs']}s",
            flush=True,
        )
        (HERE / "full_domain.json").write_text(json.dumps(out, indent=2) + "\n")
        del w_all, e_all


if __name__ == "__main__":
    main_run()
