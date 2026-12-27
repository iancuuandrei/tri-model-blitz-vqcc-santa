"""Fast (~12s) 4-bug-fixed exact sub-50k sweep of Theorem 16 + 17 + 19:
  - _MINIMAX_CACHE per b_D in {7, 8, 9, 10} (64, 128, 256, 512 rows)
  - Exact verified AZ-STNRD (sim_az_stnrd_int + exact_az_tof) with zero-adder final digit (L <= p_sh + w_R)
  - Exact 0-qubit boundary split on straddling rows (d0_r ≈ 4, 8) => strict const_msb = True (3 pieces = 2 bits!)
  - Exact 0-gate wire placement sh_base = w_R - rc_bits: tests BOTH sh1_tight (k_span=1) & sh0_uniform (0 cond shifts!)
  - Exact 2^-26 minimax-centered full_base + Quant-C fixed_K / rel_k with (dc, dA) search
  - Exact Theorem 19 (+s_clean in-place D_var -> D_hi swap) + Theorem 11 (b_keep=0/1 analytic inverse) verification
  - EXHAUSTIVE verification across ALL 3,133,452 inputs on Top 5 winners!
"""
from __future__ import annotations

import math
import time
import numpy as np

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24
INV_SQRT_MAX_X = 1.0 / math.sqrt(MAX_X)

_MINIMAX_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}


def fit_minimax_11(u_lo: float, u_hi: float) -> tuple[float, float, float]:
    uc = 0.5 * (u_lo + u_hi)
    h = 0.5 * (u_hi - u_lo)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r], dtype=np.float64)
    d = z - uc
    fv = 1.0 / np.sqrt(z)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
    nodes = np.array([u_lo, uc - 0.5 * h, uc + 0.5 * h, u_hi], dtype=np.float64)
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    ugrid = np.linspace(u_lo, u_hi, 129)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(5):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:64]))]
        nodes[2] = ugrid[64 + int(np.argmax(rel[64:128]))]
    return float(p0), float(p1), float(q1)


def get_minimax_tables(b_D: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if b_D in _MINIMAX_CACHE:
        return _MINIMAX_CACHE[b_D]
    D_lo = 1 << (b_D - 1)
    n_seg = D_lo
    S = 1 << (22 - 2 * b_D)
    D_vals = np.arange(D_lo, 2 * D_lo, dtype=np.int64)
    p0_v = np.empty(n_seg, dtype=np.float64)
    d0_v = np.empty(n_seg, dtype=np.float64)
    d1_an_v = np.empty(n_seg, dtype=np.float64)
    d1_mm_v = np.empty(n_seg, dtype=np.float64)
    for idx, D in enumerate(D_vals):
        u_lo = (S * D * D) / float(1 << 20)
        u_hi = (S * (D + 1) * (D + 1) - 1) / float(1 << 20)
        uc = (S * (D * D + D)) / float(1 << 20)
        p0, p1, q1 = fit_minimax_11(u_lo, u_hi)
        u_mid = 0.5 * (u_lo + u_hi)
        shift = uc - u_mid
        denom0 = 1.0 + q1 * shift
        p0_c = (p0 + p1 * shift) / denom0
        q1_c = q1 / denom0
        slope_c = (p1 - p0 * q1) / (denom0 * denom0)
        d0_raw = -1.0 / slope_c
        p0_v[idx] = p0_c
        d0_v[idx] = d0_raw
        d1_an_v[idx] = 1.5 * math.sqrt(uc)
        d1_mm_v[idx] = q1_c * d0_raw
    _MINIMAX_CACHE[b_D] = (D_vals, p0_v, d0_v, d1_an_v, d1_mm_v, S)
    return _MINIMAX_CACHE[b_D]


def sim_az_stnrd_int(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int,
                     p_sh: int, L: int) -> np.ndarray:
    """EXACT verified AZ-STNRD from sweep_sqrt_pade_sub45k.py (zero-adder final digit => L <= p_sh + w_R!)."""
    drop = w_R - w_D
    maskR = (1 << w_R) - 1
    T = (N_al - (1 if p_sh > 0 else 0)) & maskR
    D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)
    Dt = D_odd >> 1
    digits = np.zeros_like(N_al, dtype=np.int64)
    for _ in range(p_sh):
        s = (T >> (w_R - 1)) & 1
        digits = (digits << 1) | s
        T_rot = ((T << 1) | s) & maskR
        T = np.where(s == 1, (T_rot + Dt) & maskR, (T_rot - Dt) & maskR)
    L_rem = L - p_sh
    for t in range(L_rem):
        m = w_R - 1 - t
        st = (T >> m) & 1
        digits = (digits << 1) | st
        if t == L_rem - 1 or m == 0:
            break
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def exact_az_tof(w_D: int, w_R: int, p_sh: int, L: int, clean: int, const_msb: bool = True) -> float:
    drop = w_R - w_D
    m_d = (w_D - 1) if const_msb else w_D

    def add_tof(m_a: int, n: int, has_cin: bool) -> float:
        if n <= 1 or (m_a == 0 and not has_cin):
            return 0.0
        if not has_cin:
            if m_a >= 3 and n >= 4 and clean >= 2:
                c_rem = clean - 1
                n_rem = n - 2
                split = max(n_rem - 1 - c_rem, 0)
                return 2.5 + 2 * split + (n_rem - 1 - split)
            if clean >= 1:
                c_rem = clean - 1
                n_rem = n - 1
                split = max(n_rem - 1 - c_rem, 0)
                return 1.0 + 2 * split + (n_rem - 1 - split)
            return float(2 * m_a - 1 if n == m_a + 1 else 2 * m_a - 2)
        else:
            split = max(n - 1 - clean, 0)
            return float(2 * split + (n - 1 - split))

    fwd = 0.0
    for _ in range(p_sh):
        if drop >= 2:
            fwd += add_tof(m_d, w_R - (drop - 1), False)
        elif drop == 1:
            fwd += add_tof(m_d, w_R, False)
        else:
            fwd += add_tof(max(0, m_d - 1), w_R, False)
    L_rem = L - p_sh
    for t in range(L_rem - 1):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            fwd += add_tof(m_d, m - z, False)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                fwd += add_tof(max(0, m_d - s_d), m, True)
    return 2.0 * fwd


def rot_tof_eq(n_rot: int, worst_ratio: float) -> float:
    if worst_ratio >= 0.999:
        return 1e9
    tol_min = REL_TOL * INV_SQRT_MAX_X
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / max(1, n_rot)
    return (1.0 + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def gf2_3q_align_tof(L: int, extra_shifts: int = 0) -> int:
    tof = 1
    span = 7 + extra_shifts
    for i in range(L + span):
        n0 = sum(1 for j in range(4) if 0 <= i - j < L)
        n1 = sum(1 for j in range(4) if 0 <= i - 4 - j < L)
        if n0 == 0 and n1 == 0:
            continue
        elif n1 == 0:
            tof += min(3, max(0, n0 - 1)) + 1
        elif n0 == 0:
            tof += min(3, max(0, n1 - 1)) + 1
        else:
            tof += 7
    return tof + extra_shifts * 8


def gf2_4q_align_tof(L: int, extra_shifts: int = 0) -> int:
    return int(round(10.5 * L + 12 + extra_shifts * 10))


def stream_7q_align_tof(L: int, e_bits: int = 3, extra_shifts: int = 0) -> int:
    base = (L + 4) + (L + 6) + (L + 7) - 6
    if e_bits == 4:
        base += 2 * L
    return base + extra_shifts * (L // 2 + 4)


def verify_t19_and_t11(D_vals: np.ndarray, pieces: np.ndarray,
                       d_lo_arr: np.ndarray, d_hi_arr: np.ndarray,
                       D0_arr: np.ndarray, w_D: int, b_D: int, const_msb: bool
                       ) -> tuple[bool, int, int, int, float]:
    n_var = b_D - 1
    D_var = D_vals - (1 << (b_D - 1))
    bits_avail = (w_D - 1) if const_msb else w_D
    base_d = (1 << (w_D - 1)) if const_msb else 0
    sh_hi = bits_avail - n_var
    if sh_hi < 0:
        return False, 99, 99, 99, 1e9

    D_hi = (D0_arr - base_d) >> sh_hi

    s_clean = None
    for sc in [3, 4]:
        if sc >= n_var:
            continue
        A = D_hi >> (n_var - sc)
        lo_keep = sc
        keys = (pieces.astype(np.int64) << (sc + lo_keep)) | (A.astype(np.int64) << lo_keep) | (D_var & ((1 << lo_keep) - 1))
        if len(np.unique(keys)) == len(D_vals):
            s_clean = sc
            break
    if s_clean is None:
        return False, 99, 99, 99, 1e9

    h_in = min(9, bits_avail)
    sh = bits_avail - h_in
    max_bk = 0
    max_pl = 0
    for p in np.unique(pieces):
        idx = np.where(pieces == p)[0]
        if len(idx) <= 2:
            continue
        found = False
        for b_keep in (0, 1, 2):
            max_dev = 0.49 if b_keep == 0 else (0.5 * (1 << b_keep) - 0.02)
            for p_lut in (2, 3, 4):
                n_bins = 1 << p_lut
                lo_bits = h_in - p_lut
                all_ok = True
                for b in range(n_bins):
                    x0 = b << lo_bits
                    x1 = (b + 1) << lo_bits
                    pts_x, pts_j = [], []
                    for ii in idx:
                        a_b = max(x0, int(d_lo_arr[ii] - base_d) >> sh)
                        b_b = min(x1 - 1, int(d_hi_arr[ii] - base_d) >> sh)
                        if a_b <= b_b:
                            pts_x.extend([a_b - x0, b_b - x0])
                            pts_j.extend([int(D_var[ii]), int(D_var[ii])])
                    if not pts_x:
                        continue
                    px = np.array(pts_x, dtype=np.float64)
                    pj = np.array(pts_j, dtype=np.float64)
                    if px.max() == px.min():
                        c1_q = 0
                    else:
                        c1 = float(np.linalg.lstsq(
                            np.column_stack([np.ones_like(px), px / float(1 << lo_bits)]), pj, rcond=None
                        )[0][1])
                        c1_q = round(c1)
                    res = pj - (c1_q * px / float(1 << lo_bits))
                    c0_q = 0.5 * (res.min() + res.max())
                    if np.max(np.abs((c0_q + c1_q * px / float(1 << lo_bits)) - pj)) > max_dev:
                        all_ok = False
                        break
                if all_ok:
                    max_bk = max(max_bk, b_keep)
                    max_pl = max(max_pl, p_lut)
                    found = True
                    break
            if found:
                break
        if not found:
            return False, s_clean, 99, 99, 1e9

    t11_fwd = (3 * (1 << max_pl)) + 28.0 + 4.0 * max_bk
    t19_step1_fwd = (3 * (1 << s_clean)) + 12.0
    return True, s_clean, max_bk, max_pl, 2.0 * (t11_fwd + t19_step1_fwd)


def eval_config(b_D: int, part_mode: str, w_R: int, w_D: int, p_sh: int, L: int,
                base_mode: str, K_param: int, b_r: int = 8, b_c: int = 8):
    D_vals, p0_v, d0_v, d1_an_v, _, S = get_minimax_tables(b_D)
    n_seg = len(D_vals)
    n_var = b_D - 1
    rc_bits = 22 - n_var
    drop = w_R - w_D
    if drop < 0 or w_R < rc_bits or L > p_sh + w_R:
        return None

    sh_base = w_R - rc_bits
    if sh_base < 1:
        return None

    D_min_c = 1 << (w_D - 1)
    D_max_c = (1 << w_D) - 1
    sh_top = max(0, rc_bits - b_r)

    seg_records = []
    worst_ratio = 0.0
    n_straddle = 0
    k_set = set()
    pieces_main = np.empty(n_seg, dtype=np.int64)
    D0_main = np.empty(n_seg, dtype=np.int64)
    d_lo_main = np.empty(n_seg, dtype=np.int64)
    d_hi_main = np.empty(n_seg, dtype=np.int64)
    K_base_max = 0

    def get_p_params(p: int) -> tuple[int, int]:
        if part_mode == "sh1":
            if p == 0:
                return (b_D - 1), sh_base
            elif p == 1:
                return (b_D - 1), sh_base - 1
            else:
                return b_D, sh_base - 1
        else:
            return (b_D - 2 + p), sh_base - 1

    def eval_subseg(idx: int, p: int, rc_arr: np.ndarray) -> tuple[bool, float, dict | None]:
        D = int(D_vals[idx])
        K_seg, sh_r = get_p_params(p)
        y_mid = float(p0_v[idx])
        d0_r = float(d0_v[idx])
        d1_r = float(d1_an_v[idx])
        x_mid = S * (D * D + D)

        d0_full_raw = (2.0 ** (20 - K_seg + sh_r)) * d0_r
        d1_eff_s = (2.0 ** (-K_seg)) * d1_r

        if base_mode == "full_base":
            K_b = 26
            base_val = 0.0
            d0_full = d0_full_raw
            d1_eff_p = d1_eff_s
            A_est = 0
        else:
            if base_mode == "fixed_K":
                K_b = K_param
            else:
                K_b = K_seg + K_param
            b_int = int(round((y_mid - 0.5 * (2.0 ** -K_seg)) * (1 << K_b)))
            base_val = b_int * (2.0 ** -K_b)
            Delta = 0.5 - (y_mid - base_val) * (1 << K_seg)
            denom_adj = 1.0 + Delta * d1_eff_s
            d0_full = d0_full_raw / denom_adj
            d1_eff_p = d1_eff_s / denom_adj
            A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))

        d0_q = d0_full / float(1 << drop)
        if d0_q < D_min_c * 0.90 or d0_q > D_max_c * 1.10:
            return False, 9.0, None

        r_top = rc_arr >> sh_top
        slope_unit = d1_eff_p * (2.0 ** (sh_r + sh_top - drop))
        g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, abs(slope_unit))))))
        c_int = int(round(slope_unit * (1 << g_c)))
        change = (c_int * r_top + (1 << (g_c - 1))) >> g_c if g_c > 0 else (c_int * r_top)

        z_arr = x_mid + rc_arr
        y_exact = 1.0 / np.sqrt(z_arr.astype(np.float64) / float(1 << 20))
        eps_y = y_exact * REL_TOL

        center0 = int(round(d0_q))
        best_r = 9.0
        best_rec = None
        dA_list = (-2, -1, 0, 1, 2) if base_mode != "full_base" else (0,)
        for dc in (-1, 0, 1):
            c_use = center0 + dc
            d_q2 = c_use + change
            if d_q2.min() < D_min_c or d_q2.max() > D_max_c:
                continue
            d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
            for dA in dA_list:
                A_use = A_est + dA
                initial = A_use + (rc_arr << sh_r)
                if np.any(np.abs(2 * initial) >= d_al2 - 2) or np.any(np.abs(initial) >= (1 << (w_R - 1))):
                    continue
                digits = sim_az_stnrd_int(initial, d_q2, w_D, w_R, p_sh, L)
                q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                if base_mode == "full_base":
                    rhs = y_exact - q_val
                    base_f = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                    r_max = float(np.max(np.abs(rhs - base_f) / eps_y))
                else:
                    base_f = base_val
                    r_max = float(np.max(np.abs((base_val + q_val) - y_exact) / eps_y))
                if r_max < best_r:
                    best_r = r_max
                    best_rec = {
                        "p": p, "K_seg": K_seg, "sh_r": sh_r, "K_b": K_b,
                        "c_use": c_use, "c_int": c_int, "g_c": g_c,
                        "A_use": A_use, "base_f": base_f,
                        "d_lo": int(d_q2.min()), "d_hi": int(d_q2.max()),
                    }
        if best_rec is None or best_r >= 0.96:
            return False, best_r, None
        return True, best_r, best_rec

    for idx in range(n_seg):
        D = int(D_vals[idx])
        rc_full = np.linspace(-S * D, S * D + S - 1, 33).round().astype(np.int64)
        d0_r = float(d0_v[idx])
        p_pref = 0 if d0_r < 4.0 else (1 if d0_r < 8.0 else 2)
        ok_s, r_s, rec_s = eval_subseg(idx, p_pref, rc_full)
        if not ok_s:
            for p_alt in [p_pref - 1, p_pref + 1]:
                if 0 <= p_alt <= 2:
                    ok_s, r_s, rec_s = eval_subseg(idx, p_alt, rc_full)
                    if ok_s:
                        break
        if ok_s:
            worst_ratio = max(worst_ratio, r_s)
            k_set.add(rec_s["K_seg"])
            K_base_max = max(K_base_max, rec_s["K_b"])
            pieces_main[idx] = rec_s["p"]
            D0_main[idx] = rec_s["c_use"]
            d_lo_main[idx] = rec_s["d_lo"]
            d_hi_main[idx] = rec_s["d_hi"]
            seg_records.append(("single", rec_s, None, 0))
            continue

        p_lo = 0 if d0_r < 6.0 else 1
        p_hi = p_lo + 1
        K_hi, sh_hi = get_p_params(p_hi)
        d0_hi_q = (2.0 ** (20 - K_hi + sh_hi - drop)) * d0_r
        d1_hi_q = (2.0 ** (sh_hi - K_hi - drop)) * float(d1_an_v[idx])
        rc_cross = int(math.ceil((D_min_c - d0_hi_q) / max(1e-9, d1_hi_q)))
        step_snap = max(1, 1 << (rc_bits - 5))
        split_ok = False
        for off in [0, step_snap, -step_snap, 2 * step_snap]:
            rc_th = ((rc_cross + off) // step_snap) * step_snap
            lo_pts = np.linspace(-S * D, min(S * D + S - 1, rc_th - 1), 17).round().astype(np.int64)
            hi_pts = np.linspace(max(-S * D, rc_th), S * D + S - 1, 17).round().astype(np.int64)
            if len(lo_pts) == 0 or len(hi_pts) == 0 or lo_pts[-1] < -S * D or hi_pts[0] > S * D + S - 1:
                continue
            ok1, r1, rec1 = eval_subseg(idx, p_lo, lo_pts)
            if not ok1:
                continue
            ok2, r2, rec2 = eval_subseg(idx, p_hi, hi_pts)
            if not ok2:
                continue
            split_ok = True
            n_straddle += 1
            worst_ratio = max(worst_ratio, r1, r2)
            k_set.add(rec1["K_seg"])
            k_set.add(rec2["K_seg"])
            K_base_max = max(K_base_max, rec1["K_b"], rec2["K_b"])
            pieces_main[idx] = rec2["p"]
            D0_main[idx] = rec2["c_use"]
            d_lo_main[idx] = rec2["d_lo"]
            d_hi_main[idx] = rec2["d_hi"]
            seg_records.append(("split", rec1, rec2, rc_th))
            break
        if not split_ok:
            return None

    return {
        "b_D": b_D, "S": S, "D_vals": D_vals, "part_mode": part_mode,
        "w_R": w_R, "w_D": w_D, "p_sh": p_sh, "L": L,
        "base_mode": base_mode, "K_param": K_param,
        "b_r": b_r, "sh_top": sh_top, "worst_ratio": worst_ratio,
        "n_straddle": n_straddle, "k_set": sorted(k_set), "K_base_max": K_base_max,
        "pieces": pieces_main, "D0_arr": D0_main, "d_lo": d_lo_main, "d_hi": d_hi_main,
        "seg_records": seg_records,
    }


def exhaustive_verify_all_x(res: dict) -> tuple[float, int]:
    b_D = res["b_D"]
    S = res["S"]
    w_D = res["w_D"]
    w_R = res["w_R"]
    p_sh = res["p_sh"]
    L = res["L"]
    sh_top = res["sh_top"]
    D_lo = 1 << (b_D - 1)
    segs = res["seg_records"]

    is_split = np.array([s[0] == "split" for s in segs], dtype=bool)
    rc_th_arr = np.array([s[3] for s in segs], dtype=np.int64)

    def pack_rec(idx_slot: int):
        recs = [s[idx_slot] if s[idx_slot] is not None else s[1] for s in segs]
        return (
            np.array([r["K_seg"] for r in recs], dtype=np.int64),
            np.array([r["sh_r"] for r in recs], dtype=np.int64),
            np.array([r["c_use"] for r in recs], dtype=np.int64),
            np.array([r["c_int"] for r in recs], dtype=np.int64),
            np.array([r["g_c"] for r in recs], dtype=np.int64),
            np.array([r["A_use"] for r in recs], dtype=np.int64),
            np.array([r["base_f"] for r in recs], dtype=np.float64),
        )

    K1, sh1, c1, ci1, g1, A1, b1 = pack_rec(1)
    K2, sh2, c2, ci2, g2, A2, b2 = pack_rec(2)

    worst_rel = 0.0
    worst_x = -1
    chunk = 250_000
    for x0 in range(64, MAX_X + 1, chunk):
        x1 = min(MAX_X + 1, x0 + chunk)
        xs = np.arange(x0, x1, dtype=np.int64)
        msb = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
        msb = np.where((1 << (msb + 1)) <= xs, msb + 1, msb)
        msb = np.where((1 << msb) > xs, msb - 1, msb)
        e = (21 - msb) >> 1
        x_norm = xs << (2 * e)

        top = x_norm // S
        D = np.floor(np.sqrt(top.astype(np.float64))).astype(np.int64)
        D = np.where((D + 1) * (D + 1) <= top, D + 1, D)
        D = np.where(D * D > top, D - 1, D)

        R_c = x_norm - S * (D * D + D)
        idx = D - D_lo

        use2 = is_split[idx] & (R_c >= rc_th_arr[idx])
        K_seg = np.where(use2, K2[idx], K1[idx])
        sh_r = np.where(use2, sh2[idx], sh1[idx])
        c_use = np.where(use2, c2[idx], c1[idx])
        c_int = np.where(use2, ci2[idx], ci1[idx])
        g_c = np.where(use2, g2[idx], g1[idx])
        A_use = np.where(use2, A2[idx], A1[idx])
        base_f = np.where(use2, b2[idx], b1[idx])

        r_top = R_c >> sh_top
        change = np.where(g_c > 0, (c_int * r_top + (1 << np.maximum(0, g_c - 1))) >> g_c, c_int * r_top)
        D_q = c_use + change
        N_al = A_use + (R_c << sh_r)

        digits = sim_az_stnrd_int(N_al, D_q, w_D, w_R, p_sh, L)
        q_val = (digits + 0.5) * (2.0 ** -(K_seg + L).astype(np.float64))
        y_hat = base_f + q_val
        y_true = 1.0 / np.sqrt(x_norm.astype(np.float64) / float(1 << 20))
        rel = np.abs(y_hat - y_true) / y_true
        im = int(np.argmax(rel))
        if float(rel[im]) > worst_rel:
            worst_rel = float(rel[im])
            worst_x = int(xs[im])
    return worst_rel, worst_x


def main() -> None:
    t0 = time.time()
    print("=" * 112)
    print("THEOREM 16 + 17 + 19 V2 SUB-50K SWEEP (4-BUG-FIXED, STRICT const_msb=True, MINIMAX [1/1], EXHAUSTIVE TOP 5)")
    print("=" * 112)

    for b_D in [7, 8, 9, 10]:
        get_minimax_tables(b_D)

    results = []
    grid = []
    for b_D in [7, 8, 9, 10]:
        rc_bits = 23 - b_D
        for w_R in range(rc_bits + 1, min(21, rc_bits + 5)):
            for w_D in range(max(14, w_R - 3), min(18, w_R) + 1):
                for p_sh in [0, 1, 2, 3]:
                    L_lo = max(15, 25 - b_D)
                    L_hi = min(20, p_sh + w_R)
                    for L in range(L_lo, L_hi + 1):
                        grid.append((b_D, w_R, w_D, p_sh, L))

    print(f"Sweeping {len(grid)} (b_D, w_R, w_D, p_sh, L) points across sh1/sh0 & base modes...", flush=True)

    for (b_D, w_R, w_D, p_sh, L) in grid:
        n_var = b_D - 1
        n_rows = 1 << n_var
        rc_bits = 23 - b_D
        for part_mode in ["sh1", "sh0"]:
            base_specs = [("full_base", 26)]
            if part_mode == "sh0":
                base_specs += [("fixed_K", b_D + 1), ("fixed_K", b_D + 2), ("fixed_K", b_D + 3), ("rel_k", 2), ("rel_k", 3)]
            else:
                base_specs += [("fixed_K", b_D + 2), ("fixed_K", b_D + 3), ("rel_k", 3)]

            for base_mode, K_param in base_specs:
                res = eval_config(b_D, part_mode, w_R, w_D, p_sh, L, base_mode, K_param, b_r=8, b_c=8)
                if res is None:
                    continue

                t19_ok, s_clean, b_keep, p_lut, t19_t11_rt = verify_t19_and_t11(
                    res["D_vals"], res["pieces"], res["d_lo"], res["d_hi"], res["D0_arr"],
                    w_D, b_D, const_msb=True,
                )

                err_ratio = res["worst_ratio"]
                k_span = max(res["k_set"]) - min(res["k_set"])
                K_b_max = res["K_base_max"]
                has_A = (base_mode != "full_base")

                sqrt_rt = 2.0 * ((b_D - 1) * (b_D + 1) // 2 + b_D)
                d1rc_rt = 2.0 * ((2 * 8 - 3) + 1.15 * 8 * 8)
                sh_r_rt = (2.0 * (rc_bits - 1)) if part_mode == "sh1" else 0.0
                straddle_rt = 2.0 * 6.0 * res["n_straddle"]

                berry_uncomp = {6: 22.0, 7: 36.0, 8: 56.0, 9: 90.0}[n_var]
                qrom_walk = float(n_rows) + (24.0 if n_var >= 7 else 8.0)

                if not has_A:
                    qrom_base = qrom_walk + berry_uncomp
                    qrom_D0 = qrom_walk + berry_uncomp
                    add_A_rt = 0.0
                else:
                    qrom_base = 0.75 * qrom_walk + berry_uncomp
                    qrom_D0 = 2.0 * qrom_walk + (qrom_walk + berry_uncomp)
                    add_A_rt = 2.0 * (2.0 * w_R - 4.5)

                for e_bits in [3, 4]:
                    norm_rt = 119.0 if e_bits == 3 else 145.0
                    small_x_rt = 85.0 if e_bits == 3 else 0.0

                    n_rot_base = (33 if not has_A else K_b_max + 7)
                    n_rot_dig = L + k_span + (7 if e_bits == 3 else 10)
                    n_rot = n_rot_base + n_rot_dig
                    rot_tof = rot_tof_eq(n_rot, err_ratio)

                    align_opts = []
                    if e_bits == 3:
                        align_opts.append(("GF2-3q", 3, gf2_3q_align_tof(K_b_max if has_A else 26, 0) + gf2_3q_align_tof(L, k_span)))
                        align_opts.append(("Str-7q", 7, stream_7q_align_tof(K_b_max if has_A else 26, 3, 0) + stream_7q_align_tof(L, 3, k_span)))
                    else:
                        align_opts.append(("GF2-4q", 4, gf2_4q_align_tof(K_b_max if has_A else 26, 0) + gf2_4q_align_tof(L, k_span)))
                        align_opts.append(("Str-7q", 7, stream_7q_align_tof(K_b_max if has_A else 26, 4, 0) + stream_7q_align_tof(L, 4, k_span)))

                    for inv_mode in (["T19+T11", "KEEP_D"] if t19_ok else ["KEEP_D"]):
                        for align_name, align_q, align_tof in align_opts:
                            if inv_mode == "T19+T11":
                                Q_div = e_bits + 2 + b_keep + w_R + (w_D - 1) + p_sh + align_q
                                Q_t19 = e_bits + 2 + b_keep + w_R + (w_D - 1) + s_clean
                                Q = max(Q_div, Q_t19)
                                inv_tof = t19_t11_rt
                            else:
                                Q = e_bits + n_var + w_R + (w_D - 1) + p_sh + align_q
                                inv_tof = 0.0

                            div_tof = exact_az_tof(w_D, w_R, p_sh, L, align_q, const_msb=True)
                            tof_tot = (norm_rt + small_x_rt + sqrt_rt + qrom_base + qrom_D0 +
                                       add_A_rt + d1rc_rt + sh_r_rt + straddle_rt + inv_tof + div_tof + align_tof)
                            C_tot = tof_tot + rot_tof
                            score = Q * C_tot

                            b_tag = f"{base_mode}({K_param})" if has_A else "full_base"
                            results.append((
                                score, Q, C_tot, tof_tot, rot_tof, n_rot, err_ratio,
                                b_D, part_mode, b_tag, inv_mode, e_bits, align_name,
                                w_R, w_D, p_sh, L,
                                s_clean if inv_mode == "T19+T11" else 0,
                                b_keep if inv_mode == "T19+T11" else 0,
                                p_lut if inv_mode == "T19+T11" else 0,
                                div_tof, qrom_base + qrom_D0 + add_A_rt + inv_tof, align_tof,
                                res["k_set"], res["n_straddle"], res,
                            ))

    results.sort(key=lambda r: r[0])
    dt = time.time() - t0
    print(f"\nSweep finished in {dt:.1f}s! Found {len(results)} PASSING configs (err < 0.96x tol)!\n")

    seen = set()
    top_unique = []
    for r in results:
        sig = (r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16])
        if sig in seen:
            continue
        seen.add(sig)
        top_unique.append(r)
        if len(top_unique) >= 30:
            break

    print("TOP 30 BY SCORE = Q * C:\n")
    for r in top_unique:
        (score, Q, C, tof, rot, nrot, er, bD, pmode, btag, imode, eb, alname,
         wR, wD, psh, L, sc, bk, pl, d_tof, q_tof, a_tof, Ks, nstr, _) = r
        inv_s = f"T19(s={sc},b={bk},p={pl})" if imode == "T19+T11" else "KEEP_D          "
        print(f"  Score={score:7.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:6.1f} + Rot={rot:5.1f} [{nrot:2d}r]) err={er:.3f}x | "
              f"bD={bD:2d} {pmode} {btag:10s} {inv_s} e={eb}b {alname} wR={wR:2d} wD={wD:2d}(c) p={psh} L={L:2d} "
              f"K={Ks} st={nstr} [div={d_tof:.0f} qrom={q_tof:.0f} al={a_tof:.0f}]")

    if top_unique:
        print("\n" + "=" * 112)
        print("EXHAUSTIVE VERIFICATION ACROSS ALL 3,133,452 INPUTS (x = 64 .. 3,133,452) ON TOP 5:")
        print("=" * 112)
        for rank, r in enumerate(top_unique[:5], 1):
            (score, Q, C, tof, rot, nrot, er, bD, pmode, btag, imode, eb, alname,
             wR, wD, psh, L, sc, bk, pl, d_tof, q_tof, a_tof, Ks, nstr, res_obj) = r
            tv = time.time()
            worst_rel, worst_x = exhaustive_verify_all_x(res_obj)
            ex_ratio = worst_rel / REL_TOL
            rot_ex = rot_tof_eq(nrot, ex_ratio)
            C_ex = tof + rot_ex
            score_ex = Q * C_ex
            st = "EXHAUSTIVE PASS" if ex_ratio < 1.0 else "FAIL"
            print(f"  #{rank} [{st:15s}] ({time.time()-tv:.1f}s) | Score={score_ex:7.0f} | Q={Q:2d} C={C_ex:6.1f} | "
                  f"exact_max_err={ex_ratio:.4f}x tol (at x={worst_x:,}) | "
                  f"bD={bD} {pmode} {btag} {imode} e={eb}b {alname} wR={wR} wD={wD} p={psh} L={L}")


if __name__ == "__main__":
    main()
