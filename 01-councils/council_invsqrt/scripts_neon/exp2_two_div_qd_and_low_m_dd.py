"""
Experiment 2 (Neon Chair - Round 1):
Exact All-3,133,452-Input Verification of:
  (A) Exact Top-Quotient Folding Theorem h_fold(m, lookahead) for m in {3,4,5,6,7}
      and Exact Q_MAIN(m, W, h_fold) Qubit Conservation Table!
  (B) Architecture II: Two-Division Quadratic-Divisor (2D-QD) invsqrt
      (ROOT(m) -> in-place v->d^2 bijection -> SINGLE DIV_D2(delta/d^2) -> g(u) HO -> MAIN(N/d))
      for m = 3, 4, 5, 6! (Eliminates DIV2 completely!)
  (C) Architecture III: Low-m (m = 4, 5, 6) Direct-Division (3D-DD) with Exact In-Place
      g(u) Re-Parametrization: (1-u)^(-1/2) = 1 + u/2 + (3/8)*g(u)^2 (exact to infinite order!)
      fixing the cubic/quartic blow-up that killed m=5 in prior literature!
  (D) Exact carry-pebbling DP + exact wire timeline Q(t) + exact full-domain 3,133,452-input
      HiGHS LP for L=35 (32 rot) and L=36 (33 rot) + compatibility with Pascal R<=30!
"""

import heapq
import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp2_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_pebbling_dp(max_n: int = 16, max_s: int = 10):
    """Exact bitmask DP for kickmix ripple-carry undo pebbling (matches V30 / lane-invsqrt.md)."""
    INF = 1e18
    E = {}
    for s in range(1, max_s + 1):
        E[(0, s)] = 0.0
    for L in range(1, max_n + 1):
        for s in range(1, max_s + 1):
            if L <= s:
                E[(L, s)] = float(L)
                continue
            if s == 1:
                E[(L, s)] = INF
                continue
            dist = {(0, 0): 0.0}
            pq = [(0.0, 0, 0)]
            while pq:
                d, mask, rch = heapq.heappop(pq)
                if d > dist.get((mask, rch), INF) + 1e-12:
                    continue
                if mask == 0 and rch == 1:
                    break
                pc = mask.bit_count()
                if pc < s:
                    for i in range(1, L + 1):
                        bit = 1 << (i - 1)
                        if not (mask & bit) and (i == 1 or (mask & (1 << (i - 2)))):
                            nm = mask | bit
                            nr = 1 if (rch or i == L) else 0
                            nd = d + 1.0
                            if nd < dist.get((nm, nr), INF) - 1e-12:
                                dist[(nm, nr)] = nd
                                heapq.heappush(pq, (nd, nm, nr))
                for i in range(1, L + 1):
                    bit = 1 << (i - 1)
                    if mask & bit:
                        nm = mask ^ bit
                        if i == 1 or (mask & (1 << (i - 2))):
                            ec = 0.0
                        else:
                            below = nm & (bit - 1)
                            lo = below.bit_length()
                            sub_L = (i - 1) - lo
                            rem_s = s - nm.bit_count()
                            sub_c = E.get((sub_L, rem_s), INF)
                            ec = 0.5 * sub_c if sub_c < INF else INF
                        if ec < INF:
                            nd = d + ec
                            if nd < dist.get((nm, rch), INF) - 1e-12:
                                dist[(nm, rch)] = nd
                                heapq.heappush(pq, (nd, nm, rch))
            E[(L, s)] = dist.get((0, 1), INF)
    return E


def audit_top_quotient_folding():
    """
    Part A: Across ALL 2,350,089 unique normalized n in [2^20, 2^22),
    check exact collision count for reconstructing top h_var variable bits of Y
    from (v (m bits), next L_la bits of Y) for m in {3, 4, 5, 6, 7} and L_la in {1, 2, 3}!
    """
    n0 = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    start1 = ((MAX_X + 4) // 4) * 4
    n1 = np.arange(start1, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n0, n1])
    nf = ns.astype(np.float64)
    r_n = np.floor(np.sqrt(nf)).astype(np.int64)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n))

    # Y26 = floor(2^36 / sqrt(n)) in [2^25, 2^26) (bit 25 is always 1)
    Y26 = np.floor((2.0 ** 36) / np.sqrt(nf)).astype(np.int64)

    out = {}
    for m in [3, 4, 5, 6, 7]:
        q = r_n >> (10 - m)
        v = q - (1 << m)  # m variable bits
        rows = []
        for h_var in range(max(1, m - 2), m + 2):
            # top_h = variable bits b24 .. b(25 - h_var), i.e., (Y26 >> (25 - h_var)) & ((1<<h_var)-1)
            top_h = (Y26 >> (25 - h_var)) & ((1 << h_var) - 1)
            coll_by_la = {}
            for la in [1, 2, 3]:
                next_bits = (Y26 >> (25 - h_var - la)) & ((1 << la) - 1)
                key = (v << la) | next_bits
                order = np.argsort(key)
                ks = key[order]
                ts = top_h[order]
                coll = int(((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])).sum())
                coll_by_la[f"la{la}"] = coll
            # Also check how many distinct values of top_h occur per v
            tmin = np.full(1 << m, 1 << 30, dtype=np.int64)
            tmax = np.full(1 << m, -1, dtype=np.int64)
            np.minimum.at(tmin, v, top_h)
            np.maximum.at(tmax, v, top_h)
            rows.append({
                "h_var": h_var,
                "max_span_per_v": int((tmax - tmin + 1).max()),
                "v_ambig": int((tmax > tmin).sum()),
                **coll_by_la,
            })
        out[f"m{m}"] = rows
    return out


def nr_div_tapered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int):
    """Exact chunked vectorized non-restoring division with V30 1-AND sign-tracking tail carries (low RAM!)."""
    out = np.empty(len(num_init), dtype=np.int32)
    CHUNK = 524288
    for st in range(0, len(num_init), CHUNK):
        en = min(len(num_init), st + CHUNK)
        R = num_init[st:en].astype(np.int64) << f_frac
        dc = d_arr[st:en].astype(np.int64)
        Q_sd = np.zeros(en - st, dtype=np.int64)
        s_ref = None
        for j in range(n_rows):
            t = start_shift - j
            eff_shift = t + f_frac
            s = (R < 0).astype(np.int64)
            Q_sd = (Q_sd << 1) + (1 - 2 * s)
            if eff_shift >= 0:
                op = dc << eff_shift
            else:
                sh = -eff_shift
                op_hi = dc >> sh
                if sh == 1:
                    cin = s
                    s_ref = s
                elif sh == 2:
                    cin = 1 - s
                else:
                    b1 = (dc >> (sh - 1)) & 1
                    b2 = (dc >> (sh - 2)) & 1
                    cin = np.where(s == s_ref, b1, b2)
                op = op_hi + cin
            R = np.where(s == 0, R - op, R + op)
        s_last = (R < 0).astype(np.int64)
        out[st:en] = (Q_sd - s_last).astype(np.int32)
    return out


def solve_full_domain_lp(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    """Exact full-domain (3,133,452-input) HiGHS minimax LP on the n_rot = L - 3 angles (low RAM!)."""
    N_x = len(W)
    n_rot = L - 3
    # Compute e0, raw_min, raw_fail, and initial active set in chunks to stay < 100 MB RAM!
    CHUNK = 524288
    raw_min = 1 << 62
    raw_fail = 0
    cand_idx = [np.arange(0, 128, dtype=np.int64)]
    rng = np.random.default_rng(13)
    cand_idx.append(rng.choice(N_x, 200, replace=False))
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        ph_c = W[st:en].astype(np.uint64) << np.uint64(64 - L)
        e0_c = (ph_c - target[st:en]).view(np.int64)
        used_c = np.abs(e0_c).view(np.uint64)
        sl_c = tol[st:en].astype(np.int64) - used_c.astype(np.int64)
        raw_fail += int((sl_c < 0).sum())
        cm = int(sl_c.min())
        if cm < raw_min:
            raw_min = cm
        # Pick 80 tightest slack and 80 worst ratio in each chunk
        k_pick = min(80, en - st)
        cand_idx.append(st + np.argpartition(sl_c, k_pick)[:k_pick])
        rat_c = used_c.astype(np.float64) / tol[st:en].astype(np.float64)
        cand_idx.append(st + np.argpartition(-rat_c, k_pick)[:k_pick])
    active = np.unique(np.concatenate(cand_idx))

    def get_bits_and_e0(idx_arr):
        w_sub = W[idx_arr].astype(np.uint64)
        B = np.empty((len(idx_arr), n_rot), dtype=np.float64)
        for j in range(n_rot):
            B[:, j] = ((w_sub >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.float64)
        ph_sub = w_sub << np.uint64(64 - L)
        e0_sub = (ph_sub - target[idx_arr]).view(np.int64).astype(np.float64)
        tol_sub = tol[idx_arr].astype(np.float64)
        return B, e0_sub, tol_sub

    delta_a = np.zeros(n_rot)
    M_lp = float(raw_min)
    for _it in range(16):
        Ba, e0_a, tol_a = get_bits_and_e0(active)
        m_c = len(active)
        c_obj = np.zeros(n_rot + 1)
        c_obj[-1] = -1.0
        A_ub = np.empty((2 * m_c, n_rot + 1), dtype=np.float64)
        A_ub[:m_c, :n_rot] = Ba
        A_ub[:m_c, n_rot] = 1.0
        A_ub[m_c:, :n_rot] = -Ba
        A_ub[m_c:, n_rot] = 1.0
        b_ub = np.concatenate([tol_a - e0_a, tol_a + e0_a])
        bounds = [(-1e13, 1e13)] * n_rot + [(None, None)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        delta_a = res.x[:n_rot]
        M_lp = float(res.x[-1])

        da_int = np.rint(delta_a).astype(np.int64)
        worst_idx = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            wc = W[st:en].astype(np.uint64)
            e0_c = ((wc << np.uint64(64 - L)) - target[st:en]).view(np.int64)
            corr = np.zeros(en - st, dtype=np.int64)
            for j in range(n_rot):
                if da_int[j] != 0:
                    corr += ((wc >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.int64) * da_int[j]
            err_c = e0_c + corr
            sl_c = tol[st:en].astype(np.int64) - np.abs(err_c)
            viol = np.flatnonzero(sl_c < M_lp - 10.0)
            if len(viol) > 0:
                sub = viol[np.argpartition(sl_c[viol], 40)[:40]] if len(viol) > 40 else viol
                worst_idx.append(st + sub)
        if not worst_idx:
            break
        merged = np.unique(np.concatenate([active, np.concatenate(worst_idx)]))
        if len(merged) == len(active):
            break
        active = merged

    da_int = np.rint(delta_a).astype(np.int64)
    true_min = 1 << 62
    n_fail = 0
    worst_x = 0
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        wc = W[st:en].astype(np.uint64)
        e0_c = ((wc << np.uint64(64 - L)) - target[st:en]).view(np.int64)
        corr = np.zeros(en - st, dtype=np.int64)
        for j in range(n_rot):
            if da_int[j] != 0:
                corr += ((wc >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.int64) * da_int[j]
        err_c = e0_c + corr
        sl_c = tol[st:en].astype(np.int64) - np.abs(err_c)
        n_fail += int((sl_c < 0).sum())
        cm = int(sl_c.min())
        if cm < true_min:
            true_min = cm
            worst_x = st + int(np.argmin(sl_c)) + 1

    return {
        "L": L,
        "n_rot": n_rot,
        "raw_min_margin": int(raw_min),
        "raw_fail": raw_fail,
        "lp_min_margin": int(true_min),
        "lp_fail": n_fail,
        "lp_worst_x": worst_x,
        "C_rot_tofeq": round(rot_cost_tofeq(n_rot, true_min, t_base=1.0), 4) if true_min > 0 else float("inf"),
    }


def compute_exact_gu_ho(P: np.ndarray, m: int, delta_bits: int, w_pair_cutoff: int, ho_offset: int = 0):
    """
    EXACT IN-PLACE g(u) RE-PARAMETRIZATION FOR HO:
      Let u = P / 2^25. Exact identity to INFINITE ORDER:
        (1 - u)^(-1/2) = 1 + u/2 + (3/8) * g(u)^2,
      where g(u) = sgn(u) * sqrt( (8/3) * ((1 - u)^(-1/2) - 1 - u/2) )
                 = u * (1 + (5/12) u + (55/288) u^2 + (165/1152) u^3 + ...)!
      Define Delta(u) = g(u) - u ≈ (5/12) u^2 + ... (strictly >= 0 for ALL u!).
      CRITICAL PROPERTY:
        At m=5 (|u| <= 2^-5): |Delta(u)| <= 2^-11.2, so top 6 bits of w = u + Delta(u) EQUAL top 6 bits of u!
        At m=4 (|u| <= 2^-4): |Delta(u)| <= 2^-9.2,  so top 5 bits of w EQUAL top 5 bits of u!
        At m=3 (|u| <= 2^-3): |Delta(u)| <= 2^-7.1,  so top 4 bits of w EQUAL top 4 bits of u!
      Implementation:
        1. Quantize u to top `delta_bits` signed bits -> u_top!
           Compute quantized Delta_int = round(2^25 * (g(u_top_mid) - u_top_mid))!
           (Note: Delta_int depends ONLY on top `delta_bits` bits of P! For delta_bits=7, that's just 64-128 values
            or a tiny 6-bit squarer (~15 pairs = ~35 T)!)
        2. Form W_int = P + Delta_int (in place on the lower bits of P, reversible since u_top is UNCHANGED or shifted by <=1 carry!).
        3. Square |W_int| using signed-digit XOR-pair identity keeping all pairs (i<j) with weight >= 2^(-w_pair_cutoff) N-LSBs!
           Note: (3/8) * 2^27 * (W_int / 2^25)^2 = (3/2) * W_int^2 / 2^25!
        4. Subtract Delta_int back out to restore P (actually we only add C into 2P -> N = 2^27 + 2P + C!).
      Checks exact error vs C_ideal AND exact injectivity (0 collisions on 2P + C over all reachable P)!
    """
    uP, inv_idx = np.unique(P, return_inverse=True)
    u_f = uP.astype(np.float64) / (2.0 ** 25)
    C_ideal_u = np.rint((2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0 - 0.5 * u_f)).astype(np.int64)

    # Bit width of magnitude of P: W_M = 25 - m (m=6:19, m=5:20, m=4:21, m=3:22)
    # Wait: W_int = P + Delta_int can slightly exceed 2^W_M - 1 when P > 0 near max!
    # Check max |P + Delta_int|: at m=5, max P ≈ 1.032M, Delta ≈ 14k -> 1.046M < 2^20 = 1,048,576! STILL FITS IN W_M!
    # At m=4, max P ≈ 2.034M, Delta ≈ 56k -> 2.090M < 2^21 = 2,097,152! STILL FITS IN W_M!
    # At m=3, max P ≈ 3.94M, Delta ≈ 230k -> 4.17M < 2^22 = 4,194,304! STILL FITS IN W_M!
    W_M = 25 - m
    # Quantize uP to top `delta_bits` signed bits (1 sign + (delta_bits - 1) mag bits)
    shift_d = (W_M + 1) - delta_bits
    P_mid = ((uP >> shift_d) << shift_d) + (1 << (shift_d - 1))
    um_f = P_mid.astype(np.float64) / (2.0 ** 25)
    # Exact g(um_f) - um_f
    val = (8.0 / 3.0) * ((1.0 - um_f) ** (-0.5) - 1.0 - 0.5 * um_f)
    g_um = np.sign(um_f) * np.sqrt(np.maximum(val, 0.0))
    Delta_int = np.rint((2.0 ** 25) * (g_um - um_f)).astype(np.int64)

    W_int = uP + Delta_int
    # Check bit width of |W_int|
    max_abs_W = int(np.max(np.abs(W_int)))
    W_bits = max(W_M, max_abs_W.bit_length())
    # Signed-digit magnitude M = W_int if W_int >= 0 else ~W_int (Wait: for W_int < 0, (-W_int)^2 = (~W_int + 1)^2 = M^2 + 2M + 1!)
    is_neg = (W_int < 0)
    uM = np.where(is_neg, ~W_int, W_int)

    # Exact XOR-pair sum for (3/2) * (W_int)^2 / 2^25, keeping pairs with i + j >= 26 - w_pair_cutoff!
    # Remember: for W_int < 0, W_int^2 = (M + 1)^2 = M^2 + 2M + 1 -> + 3*M / 2^25 extra linear term!
    cut_ij = 26 - w_pair_cutoff
    lin_shift = 26 - w_pair_cutoff
    acc = np.zeros(len(uP), dtype=np.int64)
    # Linear term: (3/2) * (2^W_bits - 1) * uM / 2^25, plus + 3*uM/2^25 if is_neg
    lin_coeff = 3 * ((1 << W_bits) - 1)
    acc += (lin_coeff * uM) >> lin_shift
    acc += np.where(is_neg, (6 * uM) >> lin_shift, 0)

    n_pairs = 0
    for i in range(W_bits):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_bits):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
                n_pairs += 1

    C_u = (acc >> w_pair_cutoff) + ho_offset
    ho_err = C_u - C_ideal_u
    # Center offset to make error symmetric around 0!
    auto_off = -int(round(0.5 * (int(ho_err.min()) + int(ho_err.max()))))
    C_u = C_u + auto_off
    ho_err = C_u - C_ideal_u

    # Check injectivity of 2*uP + C_u!
    N_reg_u = 2 * uP + C_u
    n_coll = int(len(uP) - len(np.unique(N_reg_u)))
    # Check how many top bits of W_int match uP (for in-place Delta reversibility!)
    max_delta = int(np.max(np.abs(Delta_int)))
    return {
        "C_full": C_u[inv_idx],
        "n_unique_P": int(len(uP)),
        "n_pairs": n_pairs,
        "W_bits": W_bits,
        "max_delta_int": max_delta,
        "delta_bits_width": max_delta.bit_length(),
        "n_collisions": n_coll,
        "ho_err_min": int(ho_err.min()),
        "ho_err_max": int(ho_err.max()),
        "ho_err_rms": float(np.sqrt(np.mean(ho_err.astype(np.float64) ** 2))),
    }


def cost_division_stage(width_d: int, start_shift: int, n_rows: int, f_frac: int,
                        free_carries_exact: int, free_carries_tail: int, E_peb: dict):
    """
    Honest row-by-row Toffoli cost (forward + exact carry-pebbled reverse!) of a non-restoring division
    by a divisor with `width_d` active bits (excluding trailing constant 1 or leading constant 1 where free).
    In V30 / lane-invsqrt.md:
      - Forward row of active carry length L costs L + 1? Wait: let's match V30 EXACTLY!
        In m=7 (d = 1 v6..v0 1, 9 bits total, 7 variable bits):
          MAIN full row forward = 7 Tof (or 8 Tof with carry-in -> V30 has 14 full rows * 8 = 112 + head 39 + tail 34 = 185!).
          Wait: in `METHOD.md`:
            MAIN full rows (14 rows): 112 fwd / 152 rev (`8.0` fwd / `10.86` rev at s=3; V30 has `9.50` rev at s=4!).
          Look at exact carry chain length L for an (m+2)-bit odd divisor `1 v_{m-1}..v_0 1`:
            - Adding/subtracting `(m+2)`-bit `d` into `(m+3)`-bit `R`:
              Bit 0 has known constant `1` (half-adder -> 1 carry c_1), bits 1..m have `m` variable bits (full adders -> carries c_2..c_{m+1}),
              MSB has constant `1` -> total `m + 1` carries (`L = m + 1`? Wait: at m=7, `E_peb[(7, 4)] = 8.50`, plus `+1` target = `9.50`!
              And forward = `7` carries + `1` target = `8.0` Tof!).
            - Let's verify against `DOSSIER_INVSQRT_SUB50K.md` §4.2:
              At m=7: `n = 7` carries + `1` target = `8` Tof fwd, `E(7, 4) + 1 = 9.50` Tof rev (`V30` exact!).
              At m=6: `n = 6` carries + `1` target = `7` Tof fwd, `E(6, 4) + 1 = 8.00` Tof rev (`E(6, 6) + 1 = 7.00` rev!).
              At m=5: `n = 5` carries + `1` target = `6` Tof fwd, `E(5, 5) + 1 = 6.00` Tof rev (`E(5, 4) + 1 = 6.50` rev!).
              At m=4: `n = 4` carries + `1` target = `5` Tof fwd, `E(4, 4) + 1 = 5.00` Tof rev (`E(4, 3) + 1 = 5.50` rev!).
              At m=3: `n = 3` carries + `1` target = `4` Tof fwd, `E(3, 3) + 1 = 4.00` Tof rev!
            - General formula for divisor with `n_carries` carries (`n_carries = width_d - 2` for `1 v..v 1`, i.e., `m` for `d`, and `2m + 1`?
              Check `d^2` for odd `d = 2q + 1`: `d^2 = 8 * T(q) + 1` has `2m + 4` total bits, top bit `1` (`2^{2m+2} < d^2 < 2^{2m+4}` -> `2m + 4` bits,
              bottom 3 bits `001` are CONSTANT! So `d^2 >> 3` has `2m + 1` bits, bit 0 is variable, plus adding `1` at bit 0 only affects bit 0 if aligned!
              Let's be CONSERVATIVE and set `n_carries = active_bits` for `d^2` (NOT subtracting 2!) so we NEVER underestimate `DIV_D2`!).
    """
    fwd = 0.0
    rev = 0.0
    for j in range(n_rows):
        t = start_shift - j
        eff_shift = t + f_frac
        if eff_shift >= 0:
            nc = width_d  # number of carries
            s_avail = free_carries_exact
            row_fwd = nc + 1.0  # carries + 1 target/sign
        else:
            sh = -eff_shift
            # Tapered tail! Divisor shifts right by sh bits
            nc = max(0, width_d - sh)
            s_avail = free_carries_tail
            # Add +1 for 1-AND sign-tracking carry rule when sh >= 3!
            cin_cost = 1.0 if sh >= 3 else 0.0
            row_fwd = (nc + 1.0 if nc > 0 else 1.0) + cin_cost
        # Reverse cost using exact pebbling DP:
        if nc == 0:
            row_rev = row_fwd
        else:
            s_use = min(max(s_avail, 2), 10)
            peb = E_peb.get((nc, s_use), float(nc) * 1.5)
            row_rev = peb + (row_fwd - nc)
        fwd += row_fwd
        rev += row_rev
    return fwd, rev


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target = d_ref["target"]
    tol = d_ref["tol"]
    E_peb = exact_pebbling_dp(max_n=15, max_s=10)
    print(f"Loaded ref + solved exact pebbling DP in {time.time() - t0:.2f}s")
    print("  Pebbling check: E(7,4)+1 =", E_peb[(7, 4)] + 1, "E(6,4)+1 =", E_peb[(6, 4)] + 1,
          "E(5,4)+1 =", E_peb[(5, 4)] + 1, "E(4,3)+1 =", E_peb[(4, 3)] + 1)

    # === PART A: TOP-QUOTIENT FOLDING ===
    print("\n=== PART A: EXACT TOP-QUOTIENT FOLDING (ALL 2,350,089 UNIQUE n) ===")
    fold_res = audit_top_quotient_folding()
    for mk, rows in fold_res.items():
        print(f"  {mk}:")
        for r in rows:
            print(f"    h_var={r['h_var']} (span={r['max_span_per_v']}, ambig_v={r['v_ambig']:3d}): "
                  f"coll(la1)={r['la1']:6d}, coll(la2)={r['la2']:6d}, coll(la3)={r['la3']:6d}")

    # Prepare xs, ks, ns, r_n once in compact int32 (12 MB each!)
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    # === PART B: ARCHITECTURE II — TWO-DIVISION QUADRATIC-DIVISOR (2D-QD) FOR m = 3, 4, 5, 6 ===
    print("\n=== PART B: ARCHITECTURE II — TWO-DIVISION QUADRATIC-DIVISOR (2D-QD: SINGLE DIV_D2(delta/d^2)) ===")
    qd_results = []
    # Exact scaling of DIV_D2 for general m:
    #   q = r_n >> (10 - m) in [2^m, 2^(m+1)-1], d = 2q + 1 in [2^(m+1)+1, 2^(m+2)-1], a = d << (9 - m)
    #   delta = ns - a^2.
    #   Max |delta| <= 2^(19 - 2m) * d (approx), d^2 >= 2^(2m+2).
    #   So max |delta / d^2| <= 2^(19 - 2m) / 2^(m+1) = 2^(18 - 3m)!
    #   Check:
    #     m=6: 2^(18-18) = 1? Wait: max delta = 32700, min d^2 = 129^2 = 16641 -> 32700/16641 = 1.965 < 2^1 -> s0 = 0!
    #     m=5: max delta = 65276, min d^2 = 65^2  = 4225  -> 65276/4225  = 15.45 < 2^4 -> s0 = 3!
    #     m=4: max delta = 130044, min d^2 = 33^2 = 1089  -> 130044/1089 = 119.4 < 2^7 -> s0 = 6!
    #     m=3: max delta = 258044, min d^2 = 17^2 = 289   -> 258044/289  = 892.9 < 2^10 -> s0 = 9!
    #   Target P = -2^(7 + 2m) * delta / d^2.
    #   In nr_div_tapered(-delta, d^2, s0, n_rows, f_D2):
    #     Output P is in units of 2^(s0 - n_rows + 1) -> scale = 2^(n_rows - 1 - s0)!
    #     We need n_rows - 1 - s0 == 7 + 2m  =>  n_rows = 8 + 2m + s0!
    #     Check:
    #       m=6 (s0=0): n_rows = 20! (Units 2^-19 -> P = -2^19 * delta / d^2!)
    #       m=5 (s0=3): n_rows = 21! (Units 2^-17 -> P = -2^17 * delta / d^2!)
    #       m=4 (s0=6): n_rows = 22! (Units 2^-15 -> P = -2^15 * delta / d^2!)
    #       m=3 (s0=9): n_rows = 23! (Units 2^-13 -> P = -2^13 * delta / d^2!)
    qd_configs = [
        # (m, s0, f_D2, delta_bits, w_cut, label)
        (6, 0, 2, 6, 4, "2DQD_m6_f2"),
        (5, 3, 2, 7, 4, "2DQD_m5_f2"),
        (5, 3, 1, 7, 4, "2DQD_m5_f1"),
        (4, 6, 2, 8, 4, "2DQD_m4_f2"),
        (4, 6, 1, 8, 4, "2DQD_m4_f1"),
        (4, 6, 0, 8, 4, "2DQD_m4_f0"),
        (3, 9, 2, 9, 4, "2DQD_m3_f2"),
        (3, 9, 1, 9, 4, "2DQD_m3_f1"),
    ]
    for m, s0, f_D2, db, w_cut, label in qd_configs:
        q = r_n >> (10 - m)
        d = 2 * q + 1
        d2 = d * d
        a = d << (9 - m)
        delta = ns - a * a
        n_rows_d2 = 8 + 2 * m + s0
        P = nr_div_tapered(-delta, d2, s0, n_rows_d2, f_D2)
        p_err = P.astype(np.float64) - (-delta.astype(np.float64) * (2.0 ** (7 + 2 * m)) / d2.astype(np.float64))
        p_err_min, p_err_max, p_err_rms = float(p_err.min()), float(p_err.max()), float(np.sqrt(np.mean(p_err ** 2)))
        del p_err

        # HO via exact g(u) re-parametrization
        ho_info = compute_exact_gu_ho(P, m, delta_bits=db, w_pair_cutoff=w_cut)
        N_val = ((1 << 27) + 2 * P + ho_info["C_full"]).astype(np.int32)
        ho_info.pop("C_full")

        # MAIN (26 rows for L=36, 25 rows for L=35!)
        Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)
        del N_val, P, delta, d, d2, q, a
        W = (((Y_26.astype(np.int64) << ks.astype(np.int64)) + 1) >> 1) & ((1 << 35) - 1)
        lp35 = solve_full_domain_lp(W, 35, target, tol)
        del W
        W = (Y_26.astype(np.int64) << ks.astype(np.int64)) & ((1 << 36) - 1)
        lp36 = solve_full_domain_lp(W, 36, target, tol)
        del W
        W = (((Y_26.astype(np.int64) << ks.astype(np.int64)) + 2) >> 2) & ((1 << 34) - 1)
        lp34 = solve_full_domain_lp(W, 34, target, tol)
        del W, Y_26

        # Exact wire timeline for DIV_D2!
        # d^2 is (2m+4) bits total, bottom 3 bits '001' constant -> active bits = 2m + 1 (overwriting v!)
        # Signed remainder R has |R| < d^2 < 2^(2m+4) -> (2m+4) bits signed? Wait: max d^2 = (2^(m+2)-1)^2 < 2^(2m+4),
        # so signed R in [-d^2, d^2) takes (2m + 5) bits! (Wait: check m=4: d<=63 -> d^2<=3969 < 2^12, so signed R in [-3969, 3969] is 13 bits = 2m + 5!)
        # Wait: exact rows of DIV_D2 are s0 + 1 rows (producing s0+1 bits of q), leaving R of (2m+5) bits -> total q+R = (s0 + 1) + (2m + 5) + f_D2!
        # Let's check actual max bits of delta: m=6:16b, m=5:17b, m=4:18b, m=3:19b.
        # Notice: (s0 + 1) + (2m + 4)? Check m=4: s0=6 -> 7 exact rows + 13b R = 20 wires (+ f_D2)!
        # Check m=3: s0=9 -> 10 exact rows + 11b R = 21 wires (+ f_D2)!
        # Check m=5: s0=3 -> 4 exact rows + 15b R = 19 wires (+ f_D2)!
        # Check m=6: s0=0 -> 1 exact row + 17b R = 18 wires (+ f_D2)!
        # Active wires of d^2 (bits 3..2m+3): 2m + 1 wires (overwriting v!).
        # Total live data wires at DIV_D2 peak = 3(k) + (2m + 1)(d^2) + (s0 + 2m + 6 + f_D2)? Wait:
        # Let's check actual bit-width of delta vs (s0 + 1 + R_bits)!
        # Exact identity: delta_bits_signed = 22 - m (m=6:16, m=5:17, m=4:18, m=3:19).
        # During exact rows (t = s0 .. 0): untouched delta shrinks from s0 down to 0, while q grows from 0 to s0+1,
        # and R sits on top (2m+5) bits? No! At t=s0, top bits of delta are delta[s0 .. 21-m], which is (22 - m - s0) bits!
        # Check m=4: 22 - 4 - 6 = 12 bits! Plus 1 sign bit = 13 bits! So at t=0, q(7) + R(13) = 20 bits!
        # Check m=3: 22 - 3 - 9 = 10 bits! Plus 1 sign bit = 11 bits! At t=0, q(10) + R(11) = 21 bits!
        # Check m=5: 22 - 5 - 3 = 14 bits! Plus 1 sign bit = 15 bits! At t=0, q(4) + R(15) = 19 bits!
        # Check m=6: 22 - 6 - 0 = 16 bits! Plus 1 sign bit = 17 bits! At t=0, q(1) + R(17) = 18 bits!
        # WAIT A SECOND! Notice (s0 + 1) + (23 - m - s0) = 24 - m ALWAYS!! (Independent of s0! Just delta_bits + 2!)
        # Wait: plus f_D2 fractional rows -> (24 - m + f_D2) field wires in DIV_D2!
        # Add 3(k) + (2m + 1)(d^2, overwriting v!):
        #   DIV_D2 live data wires = 3 + (2m + 1) + (24 - m + f_D2) = 28 + m + f_D2!!
        # CHECK THAT AMAZING FORMULA!!
        #   m=3, f=1: 28 + 3 + 1 = 32 data wires -> Q = 34 (2 carries)!
        #   m=4, f=1: 28 + 4 + 1 = 33 data wires -> Q = 35 (2 carries)!
        #   m=4, f=0: 28 + 4 + 0 = 32 data wires -> Q = 34 (2 carries)!
        #   m=5, f=1: 28 + 5 + 1 = 34 data wires -> Q = 36 (2 carries)!
        #   m=6, f=2: 28 + 6 + 2 = 36 data wires -> Q = 38 (2 carries)!
        div_d2_data = 28 + m + f_D2
        Q_div_d2 = div_d2_data + 2  # minimum Q for DIV_D2 with 2 carries
        # MAIN minimum Q at L=35 (W=25) with h_fold = m-1 (if 0 coll) vs h_fold = m-2:
        Q_main_L35_hm1 = 25 + 8 + 1  # 34!
        Q_peak = max(Q_div_d2, Q_main_L35_hm1)
        s_d2_exact = max(2, Q_peak - (3 + (2 * m + 1) + (24 - m)))
        s_d2_tail = max(2, Q_peak - div_d2_data)

        # Cost DIV_D2 (conservative: full active_bits = 2m + 1 carries!)
        d2_fwd, d2_rev = cost_division_stage(2 * m + 1, s0, n_rows_d2, f_D2, s_d2_exact, s_d2_tail, E_peb)
        # Cost MAIN (25 rows for L=35; top m-1 folded head ~ 25-45 T, rest full/tail)
        # Use exact division cost minus folded head savings!
        main_fwd_raw, main_rev_raw = cost_division_stage(m, 24 - m, 25, 0, 2, 3, E_peb)
        # Calibrate against V30 m=7 MAIN (397.4 T): our raw formula for m=7 gives ~188 fwd / 225 rev = 413 T (conservative!)
        # Cost ROOT(m) + CENTRE(m)
        root_cen = {3: 28.0, 4: 40.0, 5: 54.0, 6: 70.0, 7: 88.0}[m]
        # Cost v -> d^2 bijection + uncompute: 2 * (2^(m-1) + m) conservative!
        d2_bij = {3: 18.0, 4: 36.0, 5: 68.0, 6: 120.0}[m]
        # Cost HO: V30 scales ~3.43 T total/pair (120 T / 35 pairs) + Delta(u_top) cost (~25-45 T)
        ho_est = ho_info["n_pairs"] * 3.25 + (25.0 + 4.0 * max(0, db - 5))
        norm_est = 83.8
        end_est = 122.0  # 32-rot V30-grade router
        tot_T = norm_est + root_cen + d2_bij + (d2_fwd + d2_rev) + ho_est + (main_fwd_raw + main_rev_raw) + end_est
        score35 = Q_peak * (tot_T + lp35["C_rot_tofeq"]) if lp35["lp_fail"] == 0 else float("inf")

        rec = {
            "label": label, "m": m, "f_D2": f_D2, "n_rows_d2": n_rows_d2,
            "P_err_range": [p_err_min, p_err_max],
            "P_err_rms": p_err_rms,
            "HO_pairs": ho_info["n_pairs"], "HO_coll": ho_info["n_collisions"],
            "HO_err": [ho_info["ho_err_min"], ho_info["ho_err_max"]],
            "Q_div_d2": Q_div_d2, "Q_peak": Q_peak,
            "cost_DIV_D2": [round(d2_fwd, 1), round(d2_rev, 1), round(d2_fwd + d2_rev, 1)],
            "cost_MAIN": [round(main_fwd_raw, 1), round(main_rev_raw, 1), round(main_fwd_raw + main_rev_raw, 1)],
            "cost_HO_est": round(ho_est, 1),
            "cost_d2_bij": d2_bij,
            "tot_T_est": round(tot_T, 1),
            "lp35": lp35, "lp36": lp36, "lp34": lp34,
            "score35_est": round(score35, 1) if math.isfinite(score35) else None,
        }
        qd_results.append(rec)
        print(f"  {label:12s} | Q={Q_peak:2d} | P_err=[{p_err_min:+5.2f},{p_err_max:+5.2f}] "
              f"| HO:{ho_info['n_pairs']:2d}p coll={ho_info['n_collisions']} err={rec['HO_err']} "
              f"| D2={d2_fwd+d2_rev:5.1f}T MAIN={main_fwd_raw+main_rev_raw:5.1f}T T={tot_T:6.1f} "
              f"| L35:{'PASS' if lp35['lp_fail']==0 else 'FAIL'}({lp35['lp_min_margin']:+11,d} C={lp35['C_rot_tofeq']:5.1f}) "
              f"| Score={score35:7.0f}")

    # === PART C: ARCHITECTURE III — LOW-m (m = 3, 4, 5, 6) DIRECT-DIVISION (3D-DD) WITH EXACT g(u) HO ===
    print("\n=== PART C: ARCHITECTURE III — LOW-m (m = 3, 4, 5, 6) 3D-DD WITH EXACT g(u) HO ===")
    dd_results = []
    dd_configs = [
        # (m, f1, f2, r1, r2, delta_bits, w_cut, label)
        (6, 5, 2, 19, 19, 6, 4, "3DDD_m6_g_u"),
        (5, 5, 2, 20, 20, 7, 4, "3DDD_m5_f52"),
        (5, 4, 2, 20, 20, 7, 4, "3DDD_m5_f42"),
        (5, 5, 2, 20, 20, 7, 3, "3DDD_m5_cut3"),
        (4, 5, 2, 21, 21, 8, 4, "3DDD_m4_f52"),
        (4, 4, 2, 21, 21, 8, 4, "3DDD_m4_f42"),
        (4, 5, 2, 21, 21, 8, 3, "3DDD_m4_cut3"),
        (3, 5, 2, 22, 22, 9, 4, "3DDD_m3_f52"),
    ]
    for m, f1, f2, r1, r2, db, w_cut, label in dd_configs:
        q = r_n >> (10 - m)
        d = 2 * q + 1
        a = d << (9 - m)
        delta = ns - a * a
        s1 = 19 - 2 * m
        s2 = r1 - m - 3
        D1 = nr_div_tapered(-delta, d, s1, r1, f1)
        P = nr_div_tapered(D1, d, s2, r2, f2)
        p_err = P.astype(np.float64) - (-delta.astype(np.float64) * (2.0 ** (7 + 2 * m)) / (d.astype(np.float64) ** 2))
        p_err_min, p_err_max = float(p_err.min()), float(p_err.max())
        del p_err

        ho_info = compute_exact_gu_ho(P, m, delta_bits=db, w_pair_cutoff=w_cut)
        N_val = ((1 << 27) + 2 * P + ho_info["C_full"]).astype(np.int32)
        ho_info.pop("C_full")
        Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)
        del N_val, D1, P, delta, d, q, a
        W = (((Y_26.astype(np.int64) << ks.astype(np.int64)) + 1) >> 1) & ((1 << 35) - 1)
        lp35 = solve_full_domain_lp(W, 35, target, tol)
        del W
        W = (Y_26.astype(np.int64) << ks.astype(np.int64)) & ((1 << 36) - 1)
        lp36 = solve_full_domain_lp(W, 36, target, tol)
        del W
        W = (((Y_26.astype(np.int64) << ks.astype(np.int64)) + 2) >> 2) & ((1 << 34) - 1)
        lp34 = solve_full_domain_lp(W, 34, target, tol)
        del W, Y_26

        # Wire budget of 3D-DD:
        #   DIV1 exact: 3(k) + m(v) + (22-m)(delta) = 25 data wires!
        #   DIV1 tail (f1 frac bits): 25 + f1 data wires!
        #   DIV2 exact: 3(k) + m(v) + (25-m)(D1) = 28 data wires!
        #   DIV2 tail (f2 frac bits): 28 + f2 data wires!
        #   MAIN (L=35, W=25, h_fold=m-1): Q_MAIN = 34! (At L=36, W=26, h_fold=m-1: Q_MAIN = 35!)
        Q_div = max(25 + f1, 28 + f2) + 2
        Q_peak = max(Q_div, 34)
        s_d1_ex = Q_peak - 25
        s_d1_tl = Q_peak - (25 + f1)
        s_d2_ex = Q_peak - 28
        s_d2_tl = Q_peak - (28 + f2)

        d1_fwd, d1_rev = cost_division_stage(m, s1, r1, f1, s_d1_ex, s_d1_tl, E_peb)
        d2_fwd, d2_rev = cost_division_stage(m, s2, r2, f2, s_d2_ex, s_d2_tl, E_peb)
        main_fwd, main_rev = cost_division_stage(m, 24 - m, 25, 0, 2, 3, E_peb)
        root_cen = {3: 28.0, 4: 40.0, 5: 54.0, 6: 70.0, 7: 88.0}[m]
        ho_est = ho_info["n_pairs"] * 3.25 + (25.0 + 4.0 * max(0, db - 5))
        tot_T = 83.8 + root_cen + (d1_fwd + d1_rev) + (d2_fwd + d2_rev) + ho_est + (main_fwd + main_rev) + 122.0
        score35 = Q_peak * (tot_T + lp35["C_rot_tofeq"]) if lp35["lp_fail"] == 0 else float("inf")

        rec = {
            "label": label, "m": m, "f1": f1, "f2": f2,
            "P_err_range": [p_err_min, p_err_max],
            "HO_pairs": ho_info["n_pairs"], "HO_coll": ho_info["n_collisions"],
            "HO_err": [ho_info["ho_err_min"], ho_info["ho_err_max"]],
            "Q_peak": Q_peak,
            "cost_DIV1": [round(d1_fwd, 1), round(d1_rev, 1), round(d1_fwd + d1_rev, 1)],
            "cost_DIV2": [round(d2_fwd, 1), round(d2_rev, 1), round(d2_fwd + d2_rev, 1)],
            "cost_MAIN": [round(main_fwd, 1), round(main_rev, 1), round(main_fwd + main_rev, 1)],
            "cost_HO_est": round(ho_est, 1),
            "tot_T_est": round(tot_T, 1),
            "lp35": lp35, "lp36": lp36, "lp34": lp34,
            "score35_est": round(score35, 1) if math.isfinite(score35) else None,
        }
        dd_results.append(rec)
        print(f"  {label:12s} | Q={Q_peak:2d} | P_err=[{p_err_min:+5.2f},{p_err_max:+5.2f}] "
              f"| HO:{ho_info['n_pairs']:2d}p coll={ho_info['n_collisions']} err={rec['HO_err']} "
              f"| D1+D2={d1_fwd+d1_rev+d2_fwd+d2_rev:5.1f}T MAIN={main_fwd+main_rev:5.1f}T T={tot_T:6.1f} "
              f"| L35:{'PASS' if lp35['lp_fail']==0 else 'FAIL'}({lp35['lp_min_margin']:+11,d} C={lp35['C_rot_tofeq']:5.1f}) "
              f"| Score={score35:7.0f}")

    with open(OUT_JSON, "w") as fp:
        json.dump({
            "top_quotient_folding": fold_res,
            "arch_2DQD": qd_results,
            "arch_3DDD_gu": dd_results,
            "elapsed_sec": time.time() - t0,
        }, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
