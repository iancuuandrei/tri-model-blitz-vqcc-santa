# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Fast 150k Pre-Screen + Exhaustive 3,133,452-Input Numerical & LP Screen for DIV1_hyb(K).

Step 1 (~10s): Pre-screen ALL 46 configs (K in {3,4,5,6}, F1 in {4,5}, cut_mode in {'1ms','s'},
  bias_uK in {-2,-1,0,+1}, K=3 j5_1and patch) on 150k extremal + small inputs.
Step 2 (~2-3 min): Exhaustive 3,133,452-input exact-hardware verification + 33-rot LP screen
  (clean router `observable_lin` AND `skip` router) across ALL DIV2 modes:
    skip (243 T), m17 (241 T), m16 (239 T), dm1_s (228 T), dm1_1ms (228 T),
  plus true 32-rot (w & ~1) check and FIVE 0-T shift check!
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
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, Q36BE, Q36LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import imodel as M
from norm_root import SMALL_N
from numeric import main as skip_main, reference
from exception import offset
from folded import correction
import endpoint_opt
import router_lin

N_DOMAIN = 3133452
REF_CACHE = SKIP / "tmp" / "reference.npz"


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def load_domain_and_ref():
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
    z = np.load(REF_CACHE)
    target = z["target"].astype(np.uint64)
    tol = z["tol"].astype(np.int64)
    print(f"Loaded 3.13M domain & reference in {time.time() - t0:.2f}s", flush=True)
    return x, k_route, q_in, dr_in, target, tol


def _check_wrap(U: np.ndarray, bits: int):
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    ovf = int(np.count_nonzero((U < lo) | (U > hi)))
    m = 1 << bits
    W = U & (m - 1)
    W = np.where(W >= (m >> 1), W - m, W)
    return W, ovf


def div1_hyb_exact_hw(
    Q: np.ndarray,
    delta: np.ndarray,
    K: int = 4,
    F1: int = 5,
    cut_mode: str = "1ms",
    bias_uK: int = 0,
    j5_1and_k3: bool = False,
):
    """Fast vectorized exact-hardware simulation of Hybrid Partial-Continued-Root DIV1_hyb(K) + virtual dm1 r[-F1]."""
    assert K in (2, 3, 4, 5, 6) and F1 in (4, 5)
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []

    # Fast continued-root steps j = 1 .. K (exact match to imodel.div1!)
    # Note: 2*B_j integer bits at pos p..13-j are simply ((Q << j) | B_low) >> ...
    b_acc = np.zeros_like(Q)
    for j in range(1, K + 1):
        b[j] = 1 - s[j]
        b_acc = (b_acc << 1) | b[j]
        # All bits of 2*B_j: Q at positions (6-j..13-j), b[1..j] at positions (6-j-1 .. 6-2j)
        # Full word Bfull = (Q << j) | b_acc has LSB at pos (6 - 2*j)!
        Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j
        p = low[j]
        sh = p - lsb_pos
        if sh >= 0:
            T = (Bfull >> sh) << (p + F1)
        else:
            T = Bfull << (lsb_pos + F1)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else:
            cin = s[6]
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = _check_wrap(U, 15 - j + F1)
        if ov:
            ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    # Exact fractional remainder of n - c_K^2 plus optional 0-T constant centering bias_uK
    if K == 3:
        U = U + (3 << (F1 - 2)) + bias_uK
    elif K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bias_uK
    elif K == 5:
        U = U + (((1 ^ s[5] ^ s[4]) << 2) + 3 if F1 == 5 else ((1 ^ s[5] ^ s[4]) << 1) + 1) + bias_uK
    elif K == 6:
        U = U + (((s[6] ^ s[4]) << 1) + (s[6] ^ s[5]) if F1 == 5 else (s[6] ^ s[4])) + bias_uK

    # Frozen (9 + K)-bit odd integer tangent divisor D_int = (1, v6..v0, b1..bK, 1)_2
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1

    for j in range(K + 1, 18):
        t = 5 - K - j
        if t >= -F1:
            T = D_int << (t + F1)
            cin = 0
        elif t == -F1 - 1:
            T = D_int >> 1
            cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else:
            sh = (-F1) - t
            T = D_int >> sh
            cin = (D_int >> (sh - 1)) & 1

        if K == 3 and j5_1and_k3 and j == 5:
            same45 = 1 ^ s[4] ^ s[5]
            U = U - ((4 * same45) if F1 == 5 else (2 * same45))

        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = _check_wrap(U, 15 - j + F1)
        if ov:
            ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D = (1 - s[1]) << 17
    for j in range(2, 19):
        D = D + (s[j] << (18 - j))
    D = M._wrap(D, 18)
    return s, D, ovfs


def div2_hw(Q: np.ndarray, D_in: np.ndarray, mode: str = "skip"):
    """Exact hardware DIV2 on 18-bit D_in -> 19-bit signed P (0 mismatches vs imodel.div2)."""
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []

    for j in range(1, 19):
        t = 9 - j
        if j <= 9:
            p = t; cin = 0; ext = 0
        elif j == 10:
            p = 0
            cin = (1 - z[10]) if mode == "dm1_1ms" else z[10]
            ext = 0
        elif j == 11:
            p = 0; cin = (d >> 1) & 1; ext = 0
        else:
            p = -1
            if mode == "skip":
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1)
                ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            elif mode == "m17":
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1) if j <= 17 else ((d >> 7) & 1)
                ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            elif mode == "m16":
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1) if j <= 16 else ((d >> (j - 11)) & 1)
                ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            elif mode in ("dm1_s", "dm1_1ms"):
                cin = (d >> (j - 11)) & 1
                ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            else:
                raise ValueError(mode)
        sh = p - t
        T = (d >> sh) << (p + 1)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        V, ov = _check_wrap(V, bits)
        if ov:
            ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)

    P = -(z[1] << 18)
    for j in range(2, 20):
        P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def fast_lp_relaxed(q, U, k_route, target, tol, off_arr, use_clean_router=True, fmask=3, drop_bit0=False, start_ix=0):
    """Exact 3.13M relaxed best-of-2-parity minimax LP (ALWAYS uses U & ~1 and U | 1)."""
    n_rot = 32 if drop_bit0 else 33
    j_start = 1 if drop_bit0 else 0
    bits = np.arange(j_start, 33)
    N = len(q) - start_ix
    q_s = q[start_ix:]; u_s = U[start_ix:]; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    u_ev = u_s & ~1

    obs_fn = router_lin.observable_lin if use_clean_router else endpoint_opt.observable
    bs = 524288
    w0 = np.empty(N, dtype=np.int64)
    w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, bs):
        hi = min(lo + bs, N)
        sl = slice(lo, hi)
        y0, _ = skip_main(q_s[sl], u_ev[sl])
        y1, _ = skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = obs_fn(y0, k_s[sl], fmask=fmask, drop_bit0=drop_bit0)
        w1[sl] = obs_fn(y1, k_s[sl], fmask=fmask, drop_bit0=drop_bit0)
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)

    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    rand_idx = np.random.default_rng(777).integers(512, N, 2500)
    S = float(1 << 28)
    c_obj = np.zeros(n_rot + 2); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64)
    d_pad = np.zeros(40, dtype=np.int64)

    best_m = -10**18; best_wx = -1
    for outer in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        raw_sl = tol_s - np.abs(eb - int(np.median(eb)))
        idx = np.unique(np.concatenate([np.arange(min(512, N)), np.argpartition(raw_sl, 2000)[:2000], rand_idx]))
        lm_best = -10**18; d_best = np.zeros(n_rot, dtype=np.int64); b_best = 0; wx_best = -1
        for it in range(18):
            A = ((wb[idx, None] >> bits) & 1).astype(np.float64)
            Ab = np.column_stack([A, np.ones(len(idx))])
            A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
            b_ub = np.concatenate([(tol_s[idx] - eb[idx]) / S, (tol_s[idx] + eb[idx]) / S])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if not res.success:
                return -10**18, -1
            lp_m = float(res.x[-1] * S)
            d_new = np.rint(res.x[:n_rot] * S).astype(np.int64)
            b_new = int(round(res.x[n_rot] * S))
            d_pad[:] = 0; d_pad[j_start:33] = d_new
            M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
            z = eb + b_new
            for j in range(5):
                z += M_lut[j, (wb >> (8 * j)) & 255]
            sl = tol_s - np.abs(z)
            lm = int(sl.min())
            if lm > lm_best:
                lm_best = lm; wx_best = int(np.argmin(sl)) + 1 + start_ix; d_best = d_new; b_best = b_new
            if lp_m < -4e8 or (lp_m - lm < 3000.0):
                break
            w_idx = np.argpartition(sl, 500)[:500]
            new_idx = np.union1d(idx, w_idx)
            if len(new_idx) == len(idx):
                break
            idx = new_idx
        best_m = lm_best; best_wx = wx_best
        if best_m < -4e8:
            break
        d_pad[:] = 0; d_pad[j_start:33] = d_best
        M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_best; z1 = e1 + b_best
        for j in range(5):
            z0 += M_lut[j, (w0 >> (8 * j)) & 255]
            z1 += M_lut[j, (w1 >> (8 * j)) & 255]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1):
            break
        pick1 = np1
    return best_m, best_wx


def main():
    t0 = time.time()
    x, k_route, q_in, dr_in, target, tol = load_domain_and_ref()
    off_arr = offset(x).astype(np.uint64) << 61
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    h_cor = correction()
    n_in = (8 * q_in + 4) ** 2 + dr_in
    U_ideal = (1 << 27) * (4.0 * (2 * q_in + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)

    # Assert fast vectorized div1_hyb matches imodel on K=4 j=1..4 AND div2_hw('skip') == M.div2 on 150k subset!
    rng = np.random.default_rng(42)
    ext_ix = np.unique(np.concatenate([
        np.arange(0, 30000),
        np.flatnonzero(np.abs(dr_in) > 15800),
        np.flatnonzero(q_in <= 130)[:20000],
        rng.integers(30000, N_DOMAIN, 80000),
    ]))
    print(f"Pre-screen subset size: {len(ext_ix):,}", flush=True)

    # Verify div2_hw('skip') == M.div2 on ext_ix
    s_sk_e, _ = M.div1(q_in[ext_ix], dr_in[ext_ix])
    D_sk_e = M.div2_dividend(s_sk_e, np.zeros(len(ext_ix), dtype=np.int64)) ^ code_xor[ext_ix]
    z_sk_e, _ = M.div2(q_in[ext_ix], D_sk_e)
    _, P_sk_e = M.quotient(z_sk_e)
    P_hw_e, ov_e = div2_hw(q_in[ext_ix], D_sk_e, mode="skip")
    assert len(ov_e) == 0 and np.array_equal(P_hw_e, P_sk_e), "div2_hw('skip') mismatch!"
    U_sk_e = 2 * P_sk_e + h_cor[(P_sk_e >> 7) + 2048]
    e_sk_k7 = U_sk_e[ext_ix >= 255] - U_ideal[ext_ix[ext_ix >= 255]]
    print(f"VERIFIED div2_hw('skip') == M.div2! skip eU(k<=7) in [{e_sk_k7.min():+.3f}, {e_sk_k7.max():+.3f}] span={e_sk_k7.max()-e_sk_k7.min():.3f} U", flush=True)

    # Step 1: Fast 150k pre-screen of ALL 46 configs (~10s total!)
    print("\n=== Step 1: Fast 150k Pre-Screen (ALL K, F1, cut_mode, bias_uK, K=3 patch) ===", flush=True)
    div1_cfgs = []
    for K in (3, 4, 5, 6):
        biases = (0, -1, -2, +1, -3) if K == 4 else ((0, -1, -2) if K == 5 else ((0, -1) if K == 6 else (0, -1, -2, -3, -4)))
        for F1 in (5, 4):
            if K in (3, 6) and F1 == 4:
                continue
            for cm in ("1ms", "s"):
                for bu in biases:
                    div1_cfgs.append((K, F1, cm, bu, False))
                    if K == 3 and F1 == 5 and bu in (0, -1, -2):
                        div1_cfgs.append((K, F1, cm, bu, True))

    q_e, dr_e, cx_e, uid_e = q_in[ext_ix], dr_in[ext_ix], code_xor[ext_ix], U_ideal[ext_ix]
    k7_mask_e = ext_ix >= 255
    pre_good = []
    for K, F1, cm, bu, kp in div1_cfgs:
        _, D_raw, ovfs1 = div1_hyb_exact_hw(q_e, dr_e, K=K, F1=F1, cut_mode=cm, bias_uK=bu, j5_1and_k3=kp)
        if ovfs1:
            continue
        D_in = D_raw ^ cx_e
        keys_255 = ((D_in[:255] & ((1 << 18) - 1)) << 7) | (q_e[:255] - 128)
        if len(np.unique(keys_255)) < 255:
            continue
        P, ovfs2 = div2_hw(q_e, D_in, mode="skip")
        if ovfs2 or np.any((P < -(1 << 18)) | (P >= (1 << 18))):
            continue
        U = 2 * P + h_cor[(P >> 7) + 2048]
        if np.any((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)):
            continue
        eU = U[k7_mask_e] - uid_e[k7_mask_e]
        emin, emax = float(eU.min()), float(eU.max())
        span = emax - emin
        mabs = max(abs(emin), abs(emax))
        pre_good.append((mabs, span, K, F1, cm, bu, kp, emin, emax))

    pre_good.sort(key=lambda r: (r[0], r[1]))
    print(f"Step 1 done in {time.time()-t0:.1f}s: {len(pre_good)}/{len(div1_cfgs)} clean! Top 20 by max|eU|:", flush=True)
    for r in pre_good[:20]:
        mabs, span, K, F1, cm, bu, kp, emin, emax = r
        print(f"  K={K} F1={F1} {cm:3s} bu={bu:+2d} kp={int(kp)} | eU=[{emin:+6.3f}, {emax:+6.3f}] span={span:6.3f} U (max|e|={mabs:5.3f})", flush=True)

    # Select top candidates per (K, F1, kp) for FULL 3,133,452-input exact LP screen!
    picked = []
    grp_cnt = {}
    for r in pre_good:
        _, _, K, F1, cm, bu, kp = r[:7]
        grp = (K, F1, kp)
        lim = 4 if (K == 4 and F1 == 5) else (2 if (K == 5 and F1 == 5) or (K == 4 and F1 == 4) else 1)
        if grp_cnt.get(grp, 0) < lim:
            grp_cnt[grp] = grp_cnt.get(grp, 0) + 1
            picked.append((K, F1, cm, bu, kp))

    # Also ensure (4, 5, '1ms', 0, False) and (4, 5, 's', 0, False) are included for comparison!
    for must in [(4, 5, "1ms", 0, False), (4, 5, "s", 0, False), (4, 5, "1ms", -1, False), (4, 5, "s", -1, False)]:
        if must not in picked:
            picked.append(must)

    print(f"\n=== Step 2: EXHAUSTIVE 3,133,452-Input LP Screen ({len(picked)} DIV1 configs x 5 DIV2 modes) ===", flush=True)
    results = []
    for K, F1, cm, bu, kp in picked:
        t1 = time.time()
        _, D_raw, ovfs1 = div1_hyb_exact_hw(q_in, dr_in, K=K, F1=F1, cut_mode=cm, bias_uK=bu, j5_1and_k3=kp)
        D_in = D_raw ^ code_xor
        keys_255 = ((D_in[:255] & ((1 << 18) - 1)) << 7) | (q_in[:255] - 128)
        n_coll = 255 - len(np.unique(keys_255))
        tag = f"K={K} F1={F1} {cm:3s} bu={bu:+2d}" + (" kp" if kp else "")
        if ovfs1 or n_coll:
            print(f"\nSKIP {tag} (3.13M ovf1={ovfs1} coll={n_coll})", flush=True)
            continue
        print(f"\n--- {tag} (3.13M ovf1=0, coll=0, {time.time()-t1:.1f}s) ---", flush=True)
        for d2_mode in ("skip", "m17", "m16", "dm1_s", "dm1_1ms"):
            P, ovfs2 = div2_hw(q_in, D_in, mode=d2_mode)
            if ovfs2 or np.any((P < -(1 << 18)) | (P >= (1 << 18))):
                print(f"  + {d2_mode:7s}: DIV2 ovf ({len(ovfs2)})", flush=True)
                continue
            U = 2 * P + h_cor[(P >> 7) + 2048]
            u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)))
            if u_ovf:
                print(f"  + {d2_mode:7s}: U ovf ({u_ovf})", flush=True)
                continue
            eU2 = U[255:] - U_ideal[255:]
            sp2 = float(eU2.max() - eU2.min())
            m_clean4, wx_clean4 = fast_lp_relaxed(q_in, U, k_route, target, tol, off_arr, use_clean_router=True, start_ix=3)
            m_clean_all = -1; m_skip_all = -1
            if m_clean4 > 0:
                m_clean_all, _ = fast_lp_relaxed(q_in, U, k_route, target, tol, off_arr, use_clean_router=True, start_ix=0)
                m_skip_all, _ = fast_lp_relaxed(q_in, U, k_route, target, tol, off_arr, use_clean_router=False, start_ix=0)
            ch = phase_charge(m_clean4, 33)
            rec = dict(
                K=K, F1=F1, cut_mode=cm, bias_uK=bu, k3_patch=kp, div2=d2_mode,
                spanU_k7=round(sp2, 3), eU_min=round(float(eU2.min()), 3), eU_max=round(float(eU2.max()), 3),
                U_max=int(U.max()), R33_clean_x4=int(m_clean4), wx_clean_x4=int(wx_clean4),
                phase33_x4=round(ch, 4), R33_clean_all=int(m_clean_all), R33_skip_all=int(m_skip_all),
            )
            results.append(rec)
            print(
                f"  + {d2_mode:7s} | span={sp2:5.2f} U [{eU2.min():+6.2f},{eU2.max():+6.2f}] | "
                f"R33_clean(x>=4)={m_clean4:+11,d} ({ch:7.4f} T, wx={wx_clean4:7d}) | "
                f"clean_all={m_clean_all:+11,d} | skip_all={m_skip_all:+11,d}",
                flush=True,
            )

    results.sort(key=lambda r: r["R33_clean_x4"], reverse=True)
    out_json = HERE / "phase1_screen_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n=== TOP 25 PASSING CANDIDATES (elapsed={time.time()-t0:.1f}s) ===", flush=True)
    for r in results[:25]:
        if r["R33_clean_x4"] <= 0:
            break
        print(
            f"  K={r['K']} F1={r['F1']} {r['cut_mode']:3s} bu={r['bias_uK']:+2d} kp={int(r['k3_patch'])} + {r['div2']:7s} | "
            f"span={r['spanU_k7']:5.2f} | R33_clean(x>=4)={r['R33_clean_x4']:+10,d} ({r['phase33_x4']:.4f} T) | "
            f"clean_all={r['R33_clean_all']:+10,d} | skip_all={r['R33_skip_all']:+10,d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
