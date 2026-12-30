# SPDX-License-Identifier: Apache-2.0
"""Check TWO more high-leverage opportunities in parallel:
1. Recalibrated CODE=(0, c8, c9) on D[0..2] (checking x=4..255 slack FIRST, then recalibrating SMALL_N for c8!):
   Can a different (c8, c9) drop FOLD_K rev (9.00 -> 8.00 T) AND/OR END.class (9.50 -> 9.00 T Rank-2 Q2)?
2. END.digits (7.00 T) + END.undigits (13.50 T) = 20.50 T AND END.class Rank-2 Q2 on EXISTING CODE=(0,1,2)
   using a MUCH deeper Dual-(U,V) + SAT/nullspace search!
   Also check exact symplectic/degree-2/3 structure of q18 (currently 6.50 T) and v[2]=q17 (free3 unlock)!
"""
import os, sys, time, random
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from numeric import M, reference
from exception import adjust_pre_div2, offset
from folded import correction
from scale import low_carries
from rare import cols
import build_q36_back_end as bq
import bm_opt, endpoint_opt as eo

def main():
    t0 = time.time()
    cfg = bq.load_config(BACKEND / "champion_config.json")
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    coeff = eo.fit_bareiss(cfg["witness"], cfg["boundary"], cfg["mask_int"], taps=taps, fmask=cfg["fmask"])
    delta = np.array(coeff["delta"], dtype=np.int64)
    bias = int(coeff["bias"])
    margin = int(coeff["margin"])
    corr = correction()

    # Check ALL (c7, c8, c9) in {0..3}^3 (distinct!) on x = 4..255!
    x252 = np.arange(4, 256, dtype=np.int64)
    k_raw, _, q252, dr252 = M.norm_root(x252)
    s252, _ = M.div1(q252, dr252)
    D252_raw = M.div2_dividend(s252, np.zeros_like(x252))
    t_ref252, tol252 = reference(x252)

    print("=== 1. Valid distinct (c7, c8, c9) in {0..7}^3 passing slack >= margin on x=4..255 ===", flush=True)
    # Wait: c7 MUST be 0 because k=7 has x=64..255 AND we don't want to XOR D on k=7 (unless c7=0)!
    # Actually check c7=0 first, AND check c7 in {1,2,3} (note FOLD_K fwd doesn't have e=[k==7] live, only g=[k>=8] and i=[k==8], so c7 MUST be 0!)
    valid_c89 = []
    for c8 in range(1, 8):
        for c9 in range(1, 8):
            if c8 == c9: continue
            code_arr = np.array([0, c8, c9], dtype=np.int64)[np.maximum(0, k_raw - 7)]
            D_try = D252_raw ^ code_arr
            z, _ = M.div2(q252, D_try)
            _, P = M.quotient(z)
            if np.any((P < -262144) | (P >= 262144)): continue
            u = 2 * P + corr[(P >> 7) + 2048]
            if np.any((u < -524288) | (u >= 524288) | ((u ^ P) < 0)): continue
            y, r = bm_opt.adjusted(q252, u, k_raw, taps=taps)
            w = eo.observable(y, k_raw, fmask=cfg["fmask"])
            A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (A @ delta).astype(np.uint64)
            err = (phi - t_ref252).view(np.int64)
            sl = tol252 - np.abs(err)
            min_sl = int(sl.min())
            if min_sl >= margin:
                valid_c89.append((c8, c9, min_sl))
    print(f"  Valid (0, c8, c9) on x=4..255: {len(valid_c89)}/42: {[(c8,c9,f'{ms:,}') for c8,c9,ms in valid_c89]}", flush=True)

    # For each valid (c8, c9), check if SMALL_N has valid replacements for x=1,2,3 at k=8 with D^c8!
    # Wait: for x=1,2,3 at k=8, we only need to scan near the known SMALL_N values!
    x3 = np.array([1, 2, 3], dtype=np.int64)
    t_ref3, tol3 = reference(x3)
    from norm_root import SMALL_N
    for c8, c9, min_sl in valid_c89:
        # Find valid SMALL_N for c8 around SMALL_N[j] +- 256 (with low 3 bits unique & odd!)
        found3 = []
        for j, n0 in enumerate(SMALL_N):
            cands = np.arange(max(1 << 20, n0 - 200), min((1 << 22) - 1, n0 + 201), dtype=np.int64)
            _, _, qc, drc = M.norm_root(cands)
            sc, _ = M.div1(qc, drc)
            Dc = M.div2_dividend(sc, np.zeros_like(cands)) ^ c8
            zc, _ = M.div2(qc, Dc)
            _, Pc = M.quotient(zc)
            uc = 2 * Pc + corr[(Pc >> 7) + 2048]
            kc = np.full_like(cands, 8)
            yc, rc = bm_opt.adjusted(qc, uc, kc, taps=taps)
            wc = eo.observable(yc, kc, fmask=cfg["fmask"])
            Ac = ((wc[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phic = (wc.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (Ac @ delta).astype(np.uint64)
            # Check same octant as original offset(x) = (7, 4, 3)!
            oct_orig = [7, 4, 3][j]
            err = (phic + np.uint64(oct_orig << 61) - np.uint64(int(t_ref3[j]))).view(np.int64)
            sl = int(tol3[j]) - np.abs(err)
            ok = sl >= margin
            found3.append(cands[ok].tolist()[:4])
        print(f"  CODE=(0,{c8},{c9}): SMALL_N cands (same octs): x1={found3[0][:2]}, x2={found3[1][:2]}, x3={found3[2][:2]}")

    # =========================================================================
    # 2. Deep search for 9.00-T Rank-2 Q2 on BOTH (0,1,2) and (0,2,1) POST!
    #    AND check FOLD_K 8.00-T (Rank-1 PRE_NINE -> Affine PRE_NINE? Or Rank-2 Q2 + Rank-1 p9!)
    # =========================================================================
    print("\n=== 2. Testing CODE=(0,2,1) and CODE=(0,1,2) for 9.00-T END.class Rank-2 Q2 & 8.00-T FOLD_K ===", flush=True)
    # Build full 255-row PRE & POST for (0, 2, 1) using valid SMALL_N!
    for c8, c9, min_sl in valid_c89:
        # Pick 1 valid SMALL_N triple for c8
        sn = []
        for j, n0 in enumerate(SMALL_N):
            cands = np.arange(max(1 << 20, n0 - 200), min((1 << 22) - 1, n0 + 201), dtype=np.int64)
            _, _, qc, drc = M.norm_root(cands)
            sc, _ = M.div1(qc, drc)
            Dc = M.div2_dividend(sc, np.zeros_like(cands)) ^ c8
            zc, _ = M.div2(qc, Dc)
            _, Pc = M.quotient(zc)
            uc = 2 * Pc + corr[(Pc >> 7) + 2048]
            kc = np.full_like(cands, 8)
            yc, _ = bm_opt.adjusted(qc, uc, kc, taps=taps)
            wc = eo.observable(yc, kc, fmask=cfg["fmask"])
            Ac = ((wc[:, None] >> np.arange(33, dtype=np.int64)) & 1)
            phic = (wc.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1 << 64) - 1)) + (Ac @ delta).astype(np.uint64)
            oct_orig = [7, 4, 3][j]
            sl = int(tol3[j]) - np.abs((phic + np.uint64(oct_orig << 61) - np.uint64(int(t_ref3[j]))).view(np.int64))
            ok = cands[sl >= margin]
            if len(ok) == 0: break
            # Prefer odd with same low-3 bits if possible, else first odd
            odds = [int(v) for v in ok if v & 1]
            sn.append(odds[0] if odds else int(ok[0]))
        if len(sn) < 3:
            continue
        x255 = np.arange(1, 256, dtype=np.int64)
        k_r, _, q_all, dr_all = M.norm_root(x255)
        _, _, q3, dr3 = M.norm_root(np.array(sn, dtype=np.int64))
        q_all[:3] = q3; dr_all[:3] = dr3; k_r[:3] = 8
        s_all, _ = M.div1(q_all, dr_all)
        D_all = M.div2_dividend(s_all, np.zeros_like(x255)) ^ np.array([0, c8, c9], dtype=np.int64)[np.maximum(0, k_r - 7)]
        z_all, _ = M.div2(q_all, D_all)
        _, P_all = M.quotient(z_all)
        u_all = 2 * P_all + corr[(P_all >> 7) + 2048]
        y_all, r_all = bm_opt.adjusted(q_all, u_all, k_r, taps=taps)
        v_all = q_all - 128

        post = cols(y_all, 25) + cols(v_all, 3) + cols(r_all, 2)
        X_post = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in post])
        yk8 = (k_r >= 8).astype(np.uint8)
        rng = random.Random(2026 + c8 * 10 + c9)
        bq1 = eo._search_dual_q1(X_post, yk8, rng, n_u=2000)
        r2_hit = None
        for surv, l0_m, la_m, lb_m in bq1[:8]:
            q1_v = eo._eval_mask(X_post, l0_m) ^ (eo._eval_mask(X_post, la_m) & eo._eval_mask(X_post, lb_m))
            s_ix = np.flatnonzero(q1_v == 1)
            r2 = eo._try_rank2_q2(X_post[s_ix], yk8[s_ix], rng, n_trials=2500)
            if r2 is not None:
                r2_hit = (surv, (l0_m, la_m, lb_m), r2)
                break
        print(f"  POST CODE=(0,{c8},{c9}) sn={sn}: top5_q1={[z[0] for z in bq1[:5]]}, Rank-2 Q2 (9.00T, -0.50T!)? {r2_hit is not None}", flush=True)
        if r2_hit is not None:
            print(f"    *** JACKPOT 9.00-T Rank-2 Q2: surv={r2_hit[0]}, q1={r2_hit[1]}, q2={r2_hit[2]} ***")

    print(f"\nDone in {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
