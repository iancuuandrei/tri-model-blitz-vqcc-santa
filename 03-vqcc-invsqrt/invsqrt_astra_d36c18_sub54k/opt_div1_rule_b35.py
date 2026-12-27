"""Fast (<15s) 1-AND carry-rule optimizer for ARCH B-35 (r1=17, F1=4, 1 pure-XOR wire -> Q=35!)
AND exact truncated check for ARCH D-36 (r1=18, F1=5, r2=18, F2=1, 1 pure-XOR wire -> Q=36, 32 rots!).
"""
from __future__ import annotations

import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import _wrap


def div1_delta_d_opt(Q: np.ndarray, delta: np.ndarray, rows: int = 17, F1: int = 4, rule_id: int = 0):
    """Truncated delta/d DIV1 with `rows` rows and `F1` fractional wires (15 + F1 wires total).
    When rows == 14 + F1: leaves 0 remainder wires!
    When rows == 13 + F1: leaves 1 pure-XOR bottom wire at pos -F1 (rebuilt in <=5 Tof in undo!).
    Tests improved 1-AND carry rules (matching jakedamico div1rules.py)!
    """
    d = 2 * Q + 1
    V = _wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (V < 0).astype(np.int64)}
    s_ref = None
    fwd_tof = 0
    for j in range(1, rows + 1):
        sh = 6 - j
        sj = s[j]
        if sh >= -F1:
            T = d << (sh + F1)
            cin = 0
            p = sh
            fwd_tof += 8
        else:
            p = -F1
            i_lo = p - sh  # 1, 2, ...
            T = (d >> i_lo) << (p + F1)
            n_var = max(0, 8 - i_lo)
            d_m1 = (d >> (i_lo - 1)) & 1 if (i_lo - 1) <= 8 else 0
            d_m2 = (d >> (i_lo - 2)) & 1 if (i_lo >= 2 and i_lo - 2 <= 8) else 0
            if i_lo == 1:
                # Dropped bit is d[0] = 1 -> exact 0.5!
                # Rounding unbiased: if sj==1 (add d), carry 1 gives ceil; if sj==0 (sub d), carry 0 gives floor!
                # Wait: -(1-2*sj)*(T + cin) = (2*sj - 1)*(T + cin).
                # Exact drop is (2*sj - 1) * 0.5:
                #   if sj==0 (sub): exact is -(T + 0.5). cin=0 -> -T (+0.5 err), cin=1 -> -(T+1) (-0.5 err).
                #   if sj==1 (add): exact is +(T + 0.5). cin=0 -> +T (-0.5 err), cin=1 -> +(T+1) (+0.5 err).
                # Notice: cin = sj ALWAYS gives +0.5 err! cin = 1-sj ALWAYS gives -0.5 err!
                # THAT'S WHY `cin = sj` BIASED V BY +0.5 ON EVERY SINGLE INPUT!!
                # Instead, cin = 0 or cin = 1 gives ZERO MEAN BIAS (alternates +0.5/-0.5 with sj)!!
                if rule_id == 0:
                    cin = sj  # old biased rule
                elif rule_id == 1:
                    cin = 0   # zero-bias!
                elif rule_id == 2:
                    cin = 1   # zero-bias!
                else:
                    cin = sj ^ ((d >> 1) & 1)  # round-to-even!
                s_ref = sj
                fwd_tof += n_var + 1
            elif i_lo == 2:
                # Exact dropped fraction is (2*d[1] + 1) / 4 = 0.25 (if d[1]=0) or 0.75 (if d[1]=1)!
                # So d[1] IS the nearest integer (err = +-0.25)!
                if rule_id == 0:
                    cin = 1 - sj
                    s_ref = sj
                else:
                    # Wait: residual from i_lo=1 was +0.5*(2*sj_prev-1) if cin_1=0 (or -0.5*(2*sj_prev-1) if cin_1=1)!
                    # If rule_id in (1, 2): when sj == s_ref, errors add -> pick d_m1 (or 1-sj)!
                    # Let's test exact residual-cancelling 0-AND & 1-AND rules!
                    if rule_id == 1:
                        # After cin_1 = 0: V_err = +0.5*(1 - 2*s_ref).
                        # At i_lo=2, want to cancel V_err! Exact drop is 0.25 + 0.5*d[1].
                        # Adding -(1-2*sj)*(cin - (0.25 + 0.5*d[1])) to V_err:
                        # If sj == s_ref: choose cin = 1 if d[1]=1 else (1 if want cancel) => cin = d_m1 | (sj == s_ref)?
                        # Wait: check sign!
                        #   V_new = V_exact + V_err - (1 - 2*sj)*(cin - frac).
                        #   If s_ref=0: V_err = +0.5. If sj=0: -(cin - frac) -> want cin > frac -> cin = 1!
                        #   If s_ref=0: V_err = +0.5. If sj=1: +(cin - frac) -> want cin < frac -> cin = 0!
                        #   If s_ref=1: V_err = -0.5. If sj=0: -(cin - frac) -> want cin < frac -> cin = 0!
                        #   If s_ref=1: V_err = -0.5. If sj=1: +(cin - frac) -> want cin > frac -> cin = 1!
                        # OMG!! FOR ALL 4 CASES: `cin = (sj == s_ref)` = `1 ^ sj ^ s_ref` (0 ANDs!! JUST 1 XOR!!)
                        # cancels BOTH V_err (+-0.5) AND moves residual to +-0.25!!
                        cin = 1 ^ sj ^ s_ref
                    elif rule_id == 2:
                        # After cin_1 = 1: V_err = -0.5*(1 - 2*s_ref) => want cin = (sj != s_ref) = sj ^ s_ref (0 ANDs!)
                        cin = sj ^ s_ref
                    else:
                        cin = d_m1
                fwd_tof += n_var + 1
            else:
                if rule_id == 0:
                    cin = np.where(sj == s_ref, d_m2, d_m1)
                    fwd_tof += n_var + 2
                elif rule_id in (1, 2):
                    # Standard nearest-half rounding with 1-AND carry cancellation using s_ref:
                    # Try plain d_m1 (0 AND!) vs 1-AND!
                    if rule_id == 1:
                        cin = d_m1  # 0 ANDs!
                        fwd_tof += n_var + 1
                    else:
                        cin = np.where(sj == s_ref, d_m1, d_m2)
                        fwd_tof += n_var + 2
                else:
                    # 1-AND residual-cancelling on previous sign s[j-1]:
                    # Remember V_err after row j-1 is driven by (1-2*s[j-1])!
                    # If sj == s[j-1]: round UP (d_m1 | d_m2); else round DOWN (d_m1 & d_m2)?
                    # Wait: check! In 19ac00a3612d, cin = d_m1 if (sj != s_ref) else d_m2!
                    cin = np.where(sj == s[j - 1], d_m1 | d_m2, d_m1 & d_m2)
                    fwd_tof += n_var + 2
        V = V - (1 - 2 * sj) * (T + (cin << (p + F1)))
        V = _wrap(V, max(16 - j + F1, 1))
        s[j + 1] = (V < 0).astype(np.int64)
    Q1 = -(s[1] << rows)
    for j in range(2, rows + 2):
        Q1 = Q1 + ((1 - s[j]) << (rows + 1 - j))
    return s, Q1, fwd_tof


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    mask64 = xs_samp >= 64
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    q1_true = delta7.astype(np.float64) / d7.astype(np.float64)

    print("=== 1. TEST ZERO-BIAS CARRY RULES ON DIV1 (r1=17 F1=4 AND r1=18 F1=4,5) ===", flush=True)
    for r1, F1 in [(17, 4), (18, 4), (18, 5)]:
        for rid in (0, 1, 2, 3):
            s1, Q1, tof1 = div1_delta_d_opt(Q7, delta7, rows=r1, F1=F1, rule_id=rid)
            q1_hat = (2 * Q1 + 1).astype(np.float64) * (2.0 ** (5 - r1))
            n_err = -float(1 << 26) * (q1_hat - q1_true) / (32.0 * d7.astype(np.float64))
            e = n_err[mask64]
            print(f"  r1={r1} F1={F1} rule={rid} (tof={tof1:3d}): N_err in [{e.min():+6.2f}, {e.max():+6.2f}], "
                  f"mean={e.mean():+5.2f}, rms={np.sqrt(np.mean(e**2)):.3f}", flush=True)

    # 2. Test FULL ARCH B-35 (r1=17 F1=4 rule=1/2/3 + r2=17 F2=1 -> 1 pure-XOR wire each!)
    #    AND ARCH D-36 (r1=18 F1=5 rule=1/2 + r2=18 F2=1 -> 1 pure-XOR wire each, 2^27 scale!)
    from test_theorem28_arch_b35 import div2_from_q1_trunc_fixed
    from test_theorem35_h1 import build_t35_h1_tables
    from verify_arch_b35_3m import eval_t35_clamped
    y0, slope = build_t35_h1_tables()

    print("\n=== 2. ARCH B-35 (Q=35, r1=17 F1=4 + r2=17 F2=1, 1 PURE-XOR WIRE EACH!) ===", flush=True)
    for rid in (1, 2, 3):
        s1, Q1, tof1 = div1_delta_d_opt(Q7, delta7, rows=17, F1=4, rule_id=rid)
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=17, rows2=17, F2=1, fold_k8=True)
        raw_N, _ = eval_t35_clamped(P18, y0, slope, b_l=5)
        wr = int(np.count_nonzero((raw_N < -(1 << 18)) | (raw_N >= (1 << 18))))
        Nreg = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 19)
        y_bm, _ = f.bm_u19_fast(Q7, Nreg, tail=8, mode="1wire_frac")
        W = f.build_word_36(k7, y_bm, digits=26)
        r33 = eval_word_and_lp(xs_samp, W, n_rots=33, max_iter=10)
        r32 = eval_word_and_lp(xs_samp, W, n_rots=32, max_iter=10)
        print(
            f"  ARCH B-35 (r1=17 F1=4 rule={rid} d1={tof1} d2={tof2}): wr={wr} raw={r33['raw_r']:.3f} | "
            f"33r: f={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
            flush=True,
        )

    print("\n=== 3. ARCH B-35 (Q=35, r1=18 F1=4 ZERO-LEFTOVER-WIRE + r2=17 F2=0? No, F1=4 r1=18 -> 19b D) ===", flush=True)
    # Also test ARCH D-36 (Q=36, r1=18 F1=4/5 + r2=18 F2=1 -> 20-bit N_reg20, exact 19ac MAIN!)
    import sys
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    for F1, rid in [(4, 1), (4, 2), (5, 1), (5, 2)]:
        s1, Q1, tof1 = div1_delta_d_opt(Q7, delta7, rows=18, F1=F1, rule_id=rid)
        z2, P19, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=18, rows2=18, F2=1, fold_k8=True)
        # 2^27 scale: 2*P19 + 1 ≈ -2^27*(eps/2) => eps = -(2*P19+1)/2^26!
        # Clamp top bin so N_reg20 < 2^19:
        Pf = (2 * P19 + 1).astype(np.float64)
        eps_h = -Pf / float(1 << 26)
        d_eps20 = np.floor((1 << 27) * (0.375 * eps_h**2 - 0.3125 * eps_h**3 + (35/128) * eps_h**4) + 0.5).astype(np.int64)
        N20_raw = np.clip(2 * P19 + d_eps20, -(1 << 19), (1 << 19) - 1)
        N20 = _wrap(N20_raw ^ (k7 == 9).astype(np.int64), 20)
        y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
        W = f.build_word_36(k7, y_m, digits=26)
        r33 = eval_word_and_lp(xs_samp, W, n_rots=33, max_iter=10)
        r32 = eval_word_and_lp(xs_samp, W, n_rots=32, max_iter=10)
        print(
            f"  ARCH D-36 (r1=18 F1={F1} rule={rid} d1={tof1} d2={tof2}): raw={r33['raw_r']:.3f} | "
            f"33r: f={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
            flush=True,
        )

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
