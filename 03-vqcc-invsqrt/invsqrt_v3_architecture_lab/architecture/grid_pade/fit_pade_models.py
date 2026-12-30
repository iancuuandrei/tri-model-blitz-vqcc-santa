"""Full-domain (N=3,133,452) integer accuracy and 33-angle minimax LP evaluation
for rational / Pade InvSqrt coordinates (with exact tapered mux rounding & virtual +0.5):
  1. P2a Exact Mobius: fusion36 continued-root DIV1 + shifted-denominator DIV2 (d + s_q, b=7,8,9)
  2. P1 [1/1] Pade:    linear DIV1 (f=5) + shifted-denominator DIV2 (d - 1.5 w_q, b=8,9)
  3. L3 Scaled-Root:   3*Delta -> coeff-1 continued-root DIV1 (f=3,4) -> 11-bit odd DIV2 (3d, 19 rows) + 4/5-bit cubic
"""
import os, sys, json, math, time, warnings
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
from numeric import main as bm_main, reference
from router import observable
from vendor import imodel as M

N = 3133452
SPECIAL = (4194301, 1527887, 1600561)


def inputx(x):
    k = (21 - (np.frexp(x)[1].astype(np.int64) - 1)) >> 1
    n = x << (2 * k)
    for i, smalln in enumerate(SPECIAL):
        m = x == (i + 1)
        if m.any():
            k[m] = 8
            n[m] = smalln
    q = np.sqrt(n.astype(np.float64)).astype(np.int64) >> 3
    while True:
        s8 = 8 * q
        hi = (s8 + 8) * (s8 + 8) <= n
        lo = s8 * s8 > n
        if not (hi.any() or lo.any()):
            break
        q = np.where(hi, q + 1, np.where(lo, q - 1, q))
    d = 2 * q + 1
    g = n - 16 * d * d
    return k, n, q, d, g


def wrap(r, w):
    m = 1 << w
    return ((r + (m >> 1)) & (m - 1)) - (m >> 1)


def load_refs():
    ref_path = ROOT.parent / "direct" / "reference.npy"
    a = np.load(ref_path, mmap_mode="r")
    tg = a[0].view(np.uint64)
    to = a[1]
    for xs in (np.arange(1, 17, dtype=np.int64), np.arange(N - 12, N + 1, dtype=np.int64)):
        t_chk, to_chk = reference(xs)
        off = np.where(xs == 1, 7, np.where(xs == 2, 4, np.where(xs == 3, 3, 0))).astype(np.uint64)
        assert np.array_equal(tg[xs - 1], t_chk - (off << 61))
        assert np.array_equal(to[xs - 1], to_chk)
    return tg, to


def div1_linear(g, d, f=5):
    r = g << f
    out = -(r < 0).astype(np.int64)
    for i in range(5, -13, -1):
        s = (r < 0).astype(np.int64)
        j = -(i + f)
        if j <= 0:
            v = d << (-j)
        else:
            v = (d >> j) + ((d >> (j - 1)) & 1)
        r = wrap(r + (2 * s - 1) * v, i + 10 + f)
        out = 2 * out + (r >= 0)
    return ~out


def div2_shifted_mux(D, d_scaled, b_frac, f2=1):
    """18-step tapered mux-rounded DIV2 dividing (D + 0.5) by d_scaled * 2^(-b_frac)."""
    r = (2 * D + 1) << (f2 - 1)
    p = -(r < 0).astype(np.int64)
    for i in range(8, -10, -1):
        s = (r < 0).astype(np.int64)
        sh = i + f2 - b_frac
        if sh >= 0:
            v = d_scaled << sh
        elif sh == -1:
            v = (d_scaled >> 1) + s
        else:
            j = -sh
            v = (d_scaled >> j) + np.where(s, (d_scaled >> (j - 1)) & 1, (d_scaled >> (j - 2)) & 1)
        r = r + (2 * s - 1) * v
        p = 2 * p + (r >= 0)
    return p


def div1_lambda3(g, d, f=4):
    """Exact coeff-1 continued square root for 16*(d - u)^2 = 16*d^2 + 3*g, 18 steps -> 19-bit U_int."""
    r = (-3 * g) << f
    S = d << 16
    U_acc = np.zeros_like(g)
    for m in range(18):
        s = (r < 0).astype(np.int64)
        sigma = 1 - 2 * s
        sh = (6 - m + f) - 16
        if sh >= 0:
            v = S << sh
        else:
            j = -sh
            v = (S >> j) + ((S >> (j - 1)) & 1)
        dsh = 6 - 2 * m + f
        diag = (1 << dsh) if dsh >= 0 else 0
        r = r - sigma * v + diag
        step_S = 1 << (17 - m)
        S = S - sigma * step_S
        U_acc = U_acc + sigma * (1 << (17 - m))
    return U_acc - (r < 0).astype(np.int64)


def div2_3d_mux(U_int, d, f2=1):
    """19-step (i=8..-10) tapered mux-rounded DIV2 dividing (U_int + 0.5) by 11-bit odd d3 = 3*d."""
    d3 = 3 * d
    r = (2 * U_int + 1) << (f2 - 1)
    p = -(r < 0).astype(np.int64)
    for i in range(8, -11, -1):
        s = (r < 0).astype(np.int64)
        sh = i + f2
        if sh >= 0:
            v = d3 << sh
        elif sh == -1:
            v = (d3 >> 1) + s
        elif sh == -2:
            v = (d3 >> 2) + ((d3 >> 1) & 1)
        else:
            j = -sh
            v = (d3 >> j) + np.where(s, (d3 >> (j - 1)) & 1, (d3 >> (j - 2)) & 1)
        r = r + (2 * s - 1) * v
        p = 2 * p + (r >= 0)
    return p


def run_model_and_lp(name, eval_fn, tg, to, code=(0, 1, 2)):
    t0 = time.time()
    w = np.empty(N, np.int64)
    e = np.empty(N, np.int64)
    oob = 0
    u_min, u_max = 10**9, -10**9
    unique = {}
    for i in range(0, N, 65536):
        x = np.arange(i + 1, min(N, i + 65536) + 1, dtype=np.int64)
        k, n, q, d, g = inputx(x)
        P, U = eval_fn(x, k, q, d, g, code)
        u_min = min(u_min, int(U.min()))
        u_max = max(u_max, int(U.max()))
        bad_u = (U < -(1 << 19)) | (U >= (1 << 19))
        if bad_u.any():
            oob += int(bad_u.sum())
            U = np.clip(U, -(1 << 19), (1 << 19) - 1)
        y, r = bm_main(q, U)
        bad_y = (y < (1 << 25)) | (y >= (1 << 26))
        if bad_y.any():
            oob += int(bad_y.sum())
        obs = observable(y, k) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (k == 9)) << 11)
        e[i : i + len(x)] = ((obs.astype(np.uint64) << 28) - tg[i : i + len(x)]).view(np.int64)
        w[i : i + len(x)] = obs
        if i == 0:
            unique = dict(
                post=len(set(zip((q[:255] % 8).tolist(), y[:255].tolist(), (r[:255] % 4).tolist()))),
                pre=len(set(zip(q[:255].tolist(), P[:255].tolist()))),
            )

    start = np.abs(e) - to
    plain_failed = int((start > 0).sum())
    ix = np.unique(np.r_[np.arange(255), np.argpartition(start, -2500)[-2500:]])
    del start
    min_slack = -10**18
    charge = None
    actual_failed = N
    worst_x = 0
    iters = 0
    for it in range(20):
        iters = it + 1
        rows = (w[ix, None] >> np.arange(33)) & 1
        B = np.concatenate((rows, -rows))
        B = np.column_stack([B, np.ones(len(B), np.int64)])
        b = np.concatenate((to[ix] - e[ix], to[ix] + e[ix])) / (2.0**28)
        lp = linprog([0] * 33 + [-1], A_ub=B, b_ub=b, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            break
        delta = np.rint(lp.x[:-1] * (2**28)).astype(np.int64)
        vals = np.arange(256)
        Mt = (((vals[:, None] >> np.arange(8)) & 1) @ np.pad(delta, (0, 7)).reshape(5, 8).T).T
        z = e.copy()
        for j in range(5):
            z += Mt[j, (w >> (8 * j)) & 255]
        slack = to - np.abs(z)
        lo = int(slack.min())
        min_slack = lo
        actual_failed = int((slack <= 0).sum())
        worst_x = int(slack.argmin()) + 1
        if lo >= -lp.fun * (2**28) - 25 or it == 19:
            break
        ix = np.unique(np.r_[ix, np.argpartition(slack, 499)[:500]])
    if min_slack > 0:
        charge = 33.0 / 4.0 * (0.56 * math.log2((2.0**64) * 33.0 / (math.pi * min_slack)) + 5.3) + 0.25

    res = dict(
        name=name,
        oob=oob,
        u_range=[u_min, u_max],
        unique=unique,
        plain_failed=plain_failed,
        actual_failed=actual_failed,
        min_slack=min_slack,
        worst_x=worst_x,
        charge=round(charge, 6) if charge is not None else None,
        iters=iters,
        elapsed_s=round(time.time() - t0, 2),
    )
    print(
        f"{name:26s} oob={oob:2d} plain_f={plain_failed:6d} lp_f={actual_failed:6d} "
        f"slack={min_slack:11d} charge={str(res['charge']):10s} U=[{u_min},{u_max}] ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def make_p2a(b_frac, f2=1):
    def fn(x, k, q, d, g, code):
        s_dict, _ = M.div1(q, g)
        D = M.div2_dividend(s_dict, k * 0)
        sh = 17 - b_frac
        s_q = ((-D) + (1 << (sh - 1))) >> sh
        d_sc = (d << b_frac) + s_q
        P = div2_shifted_mux(D, d_sc, b_frac, f2=f2)
        P_c = P ^ np.array(code, dtype=np.int64)[np.maximum(0, k - 7)]
        U = 2 * P_c - 1
        return P_c, U
    return fn


def make_p1(b_frac, f1=5, f2=1):
    def fn(x, k, q, d, g, code):
        D = div1_linear(g, d, f=f1)
        sh = 18 - b_frac
        shift_q = (3 * D + (1 << (sh - 1))) >> sh
        d_sc = (d << b_frac) - shift_q
        P = div2_shifted_mux(D, d_sc, b_frac, f2=f2)
        P_c = P ^ np.array(code, dtype=np.int64)[np.maximum(0, k - 7)]
        U = 2 * P_c - 1
        return P_c, U
    return fn


def make_lambda3(f1, cub_bits=4, f2=1):
    nb = 1 << (cub_bits - 1)
    sh = 18 - (cub_bits - 1)
    mids = (np.arange(nb) + 0.5) / nb
    tab = np.rint(16.0 * (mids**3)).astype(np.int64)

    def fn(x, k, q, d, g, code):
        U_int = div1_lambda3(g, d, f=f1)
        P = div2_3d_mux(U_int, d, f2=f2)
        P_c = P ^ np.array(code, dtype=np.int64)[np.maximum(0, k - 7)]
        mag = np.where(P_c < 0, ~P_c, P_c)
        idx = np.minimum(mag >> sh, nb - 1)
        cub = np.where(P_c < 0, -tab[idx], tab[idx])
        U = 2 * P_c + 1 - cub
        return P_c, U
    return fn


if __name__ == "__main__":
    tg, to = load_refs()
    print("Reference cache verified.", flush=True)
    tests = [
        ("P2a_mobius_b7_f2=1", make_p2a(7, f2=1)),
        ("P2a_mobius_b8_f2=1", make_p2a(8, f2=1)),
        ("P2a_mobius_b8_f2=2", make_p2a(8, f2=2)),
        ("P1_pade11_f5_b8_f2=1", make_p1(8, f1=5, f2=1)),
        ("P1_pade11_f5_b8_f2=2", make_p1(8, f1=5, f2=2)),
        ("P1_pade11_f5_b9_f2=2", make_p1(9, f1=5, f2=2)),
        ("L3_f3_f2=1_cub4", make_lambda3(f1=3, cub_bits=4, f2=1)),
        ("L3_f4_f2=1_cub4", make_lambda3(f1=4, cub_bits=4, f2=1)),
        ("L3_f4_f2=1_cub5", make_lambda3(f1=4, cub_bits=5, f2=1)),
        ("L3_f4_f2=2_cub4", make_lambda3(f1=4, cub_bits=4, f2=2)),
    ]
    out = [run_model_and_lp(nm, fn, tg, to) for nm, fn in tests]
    (ROOT / "fit_pade_models.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved fit_pade_models.json")
