# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Full-Domain 3,133,452-Input Numerical + FOLD_K + SMALL_N + Exact LP Screen
for the 18-bit P_18 -> 19-bit U_19 (`U19_B`: U = 2*U_19 + c0, ZERO U[0] wire!) architecture.
"""
from __future__ import annotations

import os, sys, time, math, json
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
ROUTER_OPT = ARCH / "router_opt"
for _p in (HERE, SKIP, SKIP / "vendor", Q36BE, ROUTER_OPT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import imodel as M
from norm_root import SMALL_N
from numeric import main as skip_main, reference
from exception import offset
from router_opt import observable_lin

N_DOMAIN = 3133452
REF_CACHE = SKIP / "tmp" / "reference.npz"


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def load_domain():
    t0 = time.time()
    x = np.arange(1, N_DOMAIN + 1, dtype=np.int64)
    k, n, q, dr = M.norm_root(x)
    k_route = k.copy()
    q_in = q.copy()
    dr_in = dr.copy()
    _, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        k_route[j - 1] = 8
        q_in[j - 1] = q3[j - 1]
        dr_in[j - 1] = dr3[j - 1]
    if REF_CACHE.exists():
        z = np.load(REF_CACHE)
        target = z["target"].astype(np.uint64)
        tol = z["tol"].astype(np.int64)
    else:
        target, tol = reference(x)
    print(f"Loaded 3.13M domain in {time.time() - t0:.2f}s", flush=True)
    return x, k_route, q_in, dr_in, target, tol


def _wrap_chk(U, bits):
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    ovf = int(np.count_nonzero((U < lo) | (U > hi)))
    m = 1 << bits
    W = U & (m - 1)
    W = np.where(W >= (m >> 1), W - m, W)
    return W, ovf


def div1_model(Q, delta, rows=16, F1=5, adapt_upto=15):
    """Exact continued-root DIV1 with configurable rows (16 -> D17, 17 -> D18) and F1 in {4, 5}."""
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    if F1 == 5:
        low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    elif F1 == 4:
        low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    else:
        raise ValueError(F1)

    def digit(pos, j):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    tot_ovf = 0
    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif F1 == 5:
            if j <= adapt_upto:
                cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
            else:
                cin = digit(-6, j)
        else:  # F1 == 4
            if j <= adapt_upto:
                cin = np.where(s[j] == s[6], digit(-6, j), digit(-5, j))
            else:
                cin = digit(-5, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            if F1 == 5:
                ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
            else:
                ext = (s[6] ^ s[4]) << (F1 - 4)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ovf = _wrap_chk(U, 15 - j + F1)
        tot_ovf += ovf
        s[j + 1] = (U < 0).astype(np.int64)
    # Build D of width (rows + 1)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    D = M._wrap(D, W)
    return s, D, tot_ovf


def div2_17_model(Q, D17, mode="mux", j9_mode="s"):
    """Exact 17-row DIV2 taking 17-bit signed D17 (+1 sign wire = 18 wires) -> 18-bit signed P18.

    Position scale: D17 is in [-2^16, 2^16-1], V = D17 << 1 (units 2^-1, positions -1..16).
    Row j (1..17) subtracts/adds d * 2^(8 - j):
      j = 1..8 : t = 8 - j >= 0, exact (lo = t, cin = 0)
      j = 9    : t = -1, lo = 0, cin = z_9 ('s') or 1 - z_9 ('1ms')
      j = 10   : t = -2, lo = 0, cin = digit(-1, 10) = v[0]
      j = 11..17:
        mode == 'mux' : physical u[-1] allocated at j=11 holding z_10 ^ v[0];
                        lo = -1, cin = digit(-2) if z_j else digit(-3)
        mode == 'm16' : physical u[-1], mux j=11..16, dm1 j=17 (cin = digit(-2))
        mode == 'dm1' : VIRTUAL u[-1] (NO u[-1] wire!!): lo = -1 with u[-1] = z_10 ^ v[0] ^ sum_prev,
                        cin = digit(-2, j) (equivalent to physical u[-1] with cin = digit(-2)!)
        mode == 'f2_0': NO u[-1] at all! lo = 0 for j=11..17, cin = digit(-1, j)!
    """
    V = D17.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos, j):
        i = pos - (8 - j)
        if i == 0 or i == 8:
            return 1
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return 0

    tot_ovf = 0
    for j in range(1, 18):
        if j <= 8:
            p = 8 - j
            cin = 0
            ext = 0
        elif j == 9:
            p = 0
            cin = z[9] if j9_mode == "s" else (1 - z[9])
            ext = 0
        elif j == 10:
            p = 0
            cin = digit(-1, 10)  # v[0]
            ext = 0
        else:
            if mode == "f2_0":
                p = 0
                cin = digit(-1, j)
                ext = 0
            else:
                p = -1
                ext = (z[10] ^ (Q & 1)) if j == 11 else 0
                if mode == "mux" or (mode == "m16" and j <= 16):
                    cin = np.where(z[j] == 1, digit(-2, j), digit(-3, j))
                else:  # 'dm1' or (m16 at j=17)
                    cin = digit(-2, j)
        T = np.zeros_like(V)
        for pos in range(p, 18):
            T = T + (digit(pos, j) << (pos + 1))
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V, ovf = _wrap_chk(V, (17 if j == 1 else 18 - j) + 1)
        tot_ovf += ovf
        z[j + 1] = (V < 0).astype(np.int64)

    P18 = -(z[1] << 17)
    for j in range(2, 19):
        P18 = P18 + ((1 - z[j]) << (18 - j))
    return z, P18, tot_ovf


def h19_table(L=6, kind="exact", shift=0, depth=12, cub_mode="exact"):
    """Build H_19(T) table for T = P_18 >> L, indexed by T + (1 << (17 - L)).
    T has W_T = 18 - L signed bits, representing p_mid = (T + 0.5) * 2^(L - 25).
    H_19(T) approximates 2^26 * (p^2 + p^3) with exact parity (H_19(T) ^ T) & 1 == 0!
    """
    W_T = 18 - L
    half = 1 << (W_T - 1)
    t = np.arange(-half, half, dtype=np.int64)
    if kind == "exact":
        p = (t + 0.5) * (2.0 ** (L - 25))
        h = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64) + shift
    elif kind == "folded":
        # Folded triangular half-grid square on W_T bits:
        # z(1) = sign(t), z(i) = (~t >> (W_T - i)) & 1 for i = 2..W_T
        def z(i):
            return (t < 0).astype(np.int64) if i == 1 else (~t >> (W_T - i)) & 1

        # Exact square of (2*t + 1)/2^(W_T) * 1024:
        # In skip (W_T=12, 2048): w = 2048 - sum_{i<j, i+j<=depth} (z_i ^ z_j) << (13 - i - j).
        # Here for 1024 (half of 2048): w = 1024 - sum_{i<j, i+j<=depth} (z_i ^ z_j) << (12 - i - j)!
        w = np.full_like(t, 1024)
        for i in range(1, W_T + 1):
            for j in range(i + 1, W_T + 1):
                if i + j <= depth:
                    w -= (z(i) ^ z(j)) << (12 - i - j)
        # Cubic on top 4 bits (sign + 3 magnitude bits):
        # mag = (t ^ (t >> 15)) >> (W_T - 4) in 0..7
        mag = (t ^ (t >> 15)) >> (W_T - 4)
        sgn = 1 - 2 * (t < 0).astype(np.int64)
        if cub_mode == "exact":
            # Exact midpoint cube: (mag + 0.5)^3 / 8^3 * 4
            # mag=0..7: 0.001, 0.026, 0.122, 0.335, 0.712, 1.30, 2.15, 3.30 -> [0,0,0,0,1,1,2,3]
            lut = np.array([0, 0, 0, 0, 1, 1, 2, 3], dtype=np.int64)
            cub = lut[mag] * sgn
        elif cub_mode == "lin2":
            # Super-cheap 2-bit cubic! bit1 = A & (B | C) = [mag >= 5] or A & B = [mag >= 6]
            # [0,0,0,0,1,1,2,4] or [0,0,0,0,0,1,2,3]
            lut = np.array([0, 0, 0, 0, 0, 1, 2, 3], dtype=np.int64)
            cub = lut[mag] * sgn
        elif cub_mode == "ab_only":
            # 1-AND cubic: [0,0,0,0,1,1,3,3] or [0,0,0,0,0,0,2,3]
            lut = np.array([0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
            cub = lut[mag] * sgn
        elif cub_mode == "zero":
            cub = np.zeros_like(t)
        else:
            raise ValueError(cub_mode)
        h = w + cub + shift
    else:
        raise ValueError(kind)
    # Enforce parity (h ^ t) & 1 == 0 for 0-T c0 = U19[L+1] ^ U19[0]
    h ^= (h ^ t) & 1
    return h


def solve_lp_3m(w, k_route, x, target, tol, drop_bit0=False):
    """Exact cutting-plane minimax LP on all 3,133,452 inputs using HiGHS."""
    n_rot = 32 if drop_bit0 else 33
    w_eff = (w & ~np.int64(1)) if drop_bit0 else w
    off = offset(x).astype(np.uint64)
    err0 = ((w_eff.astype(np.uint64) << 28) + (off << 61) - target).view(np.int64)

    # Seed active set with worst extremal indices across k classes + random sample
    n = len(x)
    idx_set = set(range(0, 64))
    # Top/bottom err0 / tol
    ratio = err0.astype(np.float64) / tol.astype(np.float64)
    for arr in (err0 - tol, -err0 - tol):
        top = np.argpartition(arr, -200)[-200:]
        idx_set.update(int(i) for i in top)
    for kk in range(10):
        m = np.flatnonzero(k_route == kk)
        if len(m):
            sub_r = err0[m]
            idx_set.add(int(m[np.argmax(sub_r)]))
            idx_set.add(int(m[np.argmin(sub_r)]))
            if len(m) > 20:
                rng = np.random.default_rng(100 + kk)
                idx_set.update(int(i) for i in rng.choice(m, 30, replace=False))

    bits_range = np.arange(1 if drop_bit0 else 0, 33, dtype=np.int64)
    # Variables: [d_0..d_{n_rot-1}, bias, t_margin]
    # Maximize t_margin s.t. |err0 + sum d_j * w_j + bias| + t_margin <= tol
    c_obj = np.zeros(n_rot + 2, dtype=np.float64)
    c_obj[-1] = -1.0
    bounds = [(None, None)] * (n_rot + 2)

    for it in range(15):
        idx = np.array(sorted(idx_set), dtype=np.int64)
        A_bits = ((w_eff[idx, None] >> bits_range[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(idx), 1), dtype=np.float64)
        # err0 + A*d + bias + t <= tol
        # -err0 - A*d - bias + t <= tol
        A_ub = np.vstack([
            np.hstack([A_bits, ones, ones]),
            np.hstack([-A_bits, -ones, ones]),
        ])
        b_ub = np.concatenate([
            (tol[idx] - err0[idx]).astype(np.float64),
            (tol[idx] + err0[idx]).astype(np.float64),
        ])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return -10**18, -1, None
        sol = res.x
        d_int = np.rint(sol[:n_rot]).astype(np.int64)
        bias_int = int(round(sol[n_rot]))
        # Evaluate on all 3.13M in chunks to save RAM
        worst_slack = 10**18
        worst_i = -1
        new_viols = []
        t_est = sol[-1]
        for lo in range(0, n, 262144):
            hi = min(lo + 262144, n)
            ws = w_eff[lo:hi]
            acc = err0[lo:hi] + bias_int
            for j, b in enumerate(bits_range):
                if d_int[j] != 0:
                    acc = acc + ((ws >> b) & 1) * d_int[j]
            sl = tol[lo:hi] - np.abs(acc)
            mn_i = int(np.argmin(sl))
            mn = int(sl[mn_i])
            if mn < worst_slack:
                worst_slack = mn
                worst_i = lo + mn_i
            bad = np.flatnonzero(sl < t_est - 2.0)
            if len(bad):
                if len(bad) > 64:
                    bad = bad[np.argpartition(sl[bad], 64)[:64]]
                new_viols.extend(int(lo + b) for b in bad)
        added = [i for i in new_viols if i not in idx_set]
        if not added:
            return worst_slack, worst_i, (d_int, bias_int)
        idx_set.update(added)
    return worst_slack, worst_i, (d_int, bias_int)


def run_screen():
    x, k_route, q_in, dr_in, target, tol = load_domain()

    # 1. Precompute DIV1 variants
    print("\n=== Step 1: DIV1 variants ===", flush=True)
    _, D18_f5, ovf18 = div1_model(q_in, dr_in, rows=17, F1=5)
    _, D17_f5, ovf17_5 = div1_model(q_in, dr_in, rows=16, F1=5)
    _, D17_f4, ovf17_4 = div1_model(q_in, dr_in, rows=16, F1=4)
    print(f"DIV1 D18(F5): ovf={ovf18}, range=[{D18_f5.min()}, {D18_f5.max()}]")
    print(f"DIV1 D17(F5): ovf={ovf17_5}, range=[{D17_f5.min()}, {D17_f5.max()}], D17==D18>>1: {np.array_equal(D17_f5, D18_f5 >> 1)}")
    print(f"DIV1 D17(F4): ovf={ovf17_4}, range=[{D17_f4.min()}, {D17_f4.max()}], max|diff F5|: {np.max(np.abs(D17_f4 - D17_f5))}")

    # 2. Screen DIV2_17 variants (NO fold first to see raw precision!)
    print("\n=== Step 2: DIV2_17 -> P_18 -> U_19 -> BM (ZERO taps, NO fold, x>=1) ===", flush=True)
    div2_configs = [
        ("D18_ref->P18", None, None, None),
        ("D17_F5 + D2_17_mux_s",   D17_f5, "mux",  "s"),
        ("D17_F5 + D2_17_mux_1ms", D17_f5, "mux",  "1ms"),
        ("D17_F5 + D2_17_m16_1ms", D17_f5, "m16",  "1ms"),
        ("D17_F5 + D2_17_dm1_s",   D17_f5, "dm1",  "s"),
        ("D17_F5 + D2_17_dm1_1ms", D17_f5, "dm1",  "1ms"),
        ("D17_F5 + D2_17_f2_0_s",  D17_f5, "f2_0", "s"),
        ("D17_F4 + D2_17_mux_1ms", D17_f4, "mux",  "1ms"),
        ("D17_F4 + D2_17_dm1_1ms", D17_f4, "dm1",  "1ms"),
    ]

    # Precompute D18_ref P18
    z18_ref, _ = M.div2(q_in, D18_f5, rows=18)
    _, P19_ref = M.quotient(z18_ref)
    P18_cache = {"D18_ref->P18": (P19_ref >> 1, 0)}
    for name, D_arr, mode, j9 in div2_configs[1:]:
        _, P18, ovf = div2_17_model(q_in, D_arr, mode=mode, j9_mode=j9)
        P18_cache[name] = (P18, ovf)
        print(f"  {name:24s}: ovf={ovf}, P18=[{P18.min()}, {P18.max()}], max|dP|={np.max(np.abs(P18 - (P19_ref>>1)))}", flush=True)

    # 3. Screen (frontend, L, curve, c0) with exact 3.13M LP (on x >= 4 first, then with FOLD_K + SMALL_N!)
    print("\n=== Step 3: Exact 3.13M LP Screen (x>=1 with current SMALL_N, zero taps, NO fold yet) ===", flush=True)
    # Wait: test on x >= 4 first so SMALL_N doesn't mask the true bulk margin, AND print x=1..3 separately!
    m4 = x >= 4
    results = []
    for name in [cfg[0] for cfg in div2_configs]:
        P18, ovf = P18_cache[name]
        for L, kind, depth, cub_mode, shift in [
            (6, "exact",  12, "exact", 0),
            (7, "exact",  12, "exact", 0),
            (6, "folded", 12, "exact", -2),
            (6, "folded", 11, "exact", -2),
            (7, "folded", 12, "exact", -2),
            (7, "folded", 11, "exact", -2),
            (7, "folded", 11, "lin2",  -2),
            (7, "folded", 11, "zero",  -2),
        ]:
            if name not in ("D18_ref->P18", "D17_F5 + D2_17_mux_1ms", "D17_F5 + D2_17_dm1_1ms") and kind == "folded":
                continue
            h = h19_table(L=L, kind=kind, shift=shift, depth=depth, cub_mode=cub_mode)
            W_T = 18 - L
            half = 1 << (W_T - 1)
            T = P18 >> L
            U19 = 2 * P18 + h[T + half]
            u_min, u_max = int(U19.min()), int(U19.max())
            u_ovf = int(np.count_nonzero((U19 < -(1 << 18)) | (U19 >= (1 << 18))))
            sgn_bad = int(np.count_nonzero((U19 ^ P18) < 0))
            C = (U19 >> (L + 1)) - T
            c_min, c_max = int(C.min()), int(C.max())
            for c0 in (0, 1):
                if kind == "folded" and c0 == 1:
                    continue
                U = 2 * U19 + c0
                y, _ = skip_main(q_in, U)
                w = observable_lin(y, k_route, fmask=3, drop_bit0=False)
                # Solve LP on x >= 4 (3,133,449 inputs!)
                m33, wx33, sol33 = solve_lp_3m(w[m4], k_route[m4], x[m4], target[m4], tol[m4], drop_bit0=False)
                # Also check 32-rot if m33 > 80M
                m32, wx32 = -10**18, -1
                if m33 > 70_000_000:
                    m32, wx32, _ = solve_lp_3m(w[m4], k_route[m4], x[m4], target[m4], tol[m4], drop_bit0=True)
                p33 = phase_charge(m33, 33)
                p32 = phase_charge(m32, 32)
                tag = f"L={L} {kind:6s} d={depth} {cub_mode:5s} s={shift:+d} c0={c0}"
                print(
                    f"  {name:24s} | {tag:34s} | U19=[{u_min},{u_max}] ovf={u_ovf} sgn={sgn_bad} C=[{c_min},{c_max}] | "
                    f"M33={m33:+12,d} (wx={wx33+4 if wx33>=0 else -1}, {p33:.2f}T) | "
                    f"M32={m32:+12,d} ({p32:.2f}T)",
                    flush=True,
                )
                results.append(dict(
                    front=name, L=L, kind=kind, depth=depth, cub_mode=cub_mode, shift=shift, c0=c0,
                    u_min=u_min, u_max=u_max, u_ovf=u_ovf, sgn_bad=sgn_bad, c_min=c_min, c_max=c_max,
                    m33=int(m33), wx33=int(wx33 + 4 if wx33 >= 0 else -1), p33=round(p33, 4),
                    m32=int(m32), p32=round(p32, 4),
                ))

    (HERE / "phase1_u19_raw_screen.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {len(results)} configs to phase1_u19_raw_screen.json", flush=True)


if __name__ == "__main__":
    run_screen()
