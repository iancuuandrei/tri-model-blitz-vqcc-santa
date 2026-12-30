# SPDX-License-Identifier: Apache-2.0
"""Diagnose DIV1, DIV2, and P->U error budgets on p0.npy and base.npy (read-only)."""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
import verify_final_champions as VFC
import test_tapered_a0 as A0
import test_breakthrough as TB
from short_parity import lp, apply, objective, N, S

def eval_u_lp(p0, base, u, base_cfg):
    w = np.empty(N, np.int64)
    for i in range(0, N, 65536):
        sl = slice(i, min(N, i + 65536))
        y, _ = E.main_m(p0["q"][sl].astype(np.int64), u[sl], 6)
        w[sl] = T.obs_standard(y, p0["k"][sl].astype(np.int64))
    return w, lp(w, base_cfg, base, 0)

def main():
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    base_cfg = specs[0]["lp"]

    p = p0["p"].astype(np.int64)
    q = p0["q"].astype(np.int64)
    k = p0["k"].astype(np.int64)
    xs = np.arange(1, N + 1, dtype=np.int64)

    n = np.empty(N, dtype=np.int64)
    n[3:] = xs[3:] << (2 * k[3:])
    for i in range(3):
        n[i] = sn0[i]
    c = (2 * q + 1) * 8.0
    t_ex = (c - np.sqrt(n.astype(np.float64))) / c
    p_ex = (1 << 26) * t_ex
    u_ex = (1 << 27) * (c / np.sqrt(n.astype(np.float64)) - 1.0)
    f_ex = u_ex - 2.0 * p_ex

    # 1. Inspect worst 2*(P - P_ex) across q and t:
    dp2 = 2.0 * (p - p_ex)
    m4 = xs >= 4
    print("=== 2*(P - P_ex) by q quartile (k<=7) ===")
    m_norm = m4 & (k <= 7)
    for qlo, qhi in [(64, 79), (80, 95), (96, 111), (112, 127)]:
        mq = m_norm & (q >= qlo) & (q <= qhi)
        v = dp2[mq]
        print(f"  q in [{qlo:3d},{qhi:3d}]: min={v.min():+7.3f}, max={v.max():+7.3f}, mean={v.mean():+6.3f}, std={v.std():.3f}")

    # Check DIV1 vs DIV2 contribution on a 100k sample + extremal indices:
    idx_bad = np.argsort(dp2)[:50]
    idx_hi = np.argsort(dp2)[-50:]
    idx_samp = np.unique(np.r_[np.arange(1, 256), np.arange(1, N + 1, 30), idx_bad + 1, idx_hi + 1])
    ks, ns, qs, drs = FD.norm_root_full_m(idx_samp, 6, small_n=sn0)
    s1, _, _ = VFC.div1_a1_m6_exact_ext(qs, drs, m=6, F1=5)
    D = E.div2_dividend_m(s1, 18)
    z2, _, _ = A0.tapered_odd_div(qs, D, 6, K=11, rows=19, F=1)
    P_chk = -(z2[1] << 19)
    for j in range(2, 21):
        P_chk += (1 - z2[j]) << (20 - j)
    # Exact D for alpha=1: t = (c - sqrt(n))/c, c^2 - n = -dr, so 2c*t - c*t^2... wait:
    # For alpha=1: D_exact = 2^20 * t * d / 2^? Let's compute D_ex directly!
    cs = (2 * qs + 1) * 8.0
    ts = (cs - np.sqrt(ns.astype(np.float64))) / cs
    # P_ex = 2^26 * ts. In DIV2: P ≈ D * 2^11 / d? Let's check D / (P_ex * d / 2^?):
    d_int = 2 * qs + 1
    D_ex = (1 << 26) * ts * d_int / float(1 << 14)  # wait let's check scale!
    ratio = np.median(D[np.abs(P_chk) > 10000] / (P_chk[np.abs(P_chk) > 10000] * d_int[np.abs(P_chk) > 10000]))
    scale_pow = round(-math.log2(ratio))
    print(f"\nDIV2 scale check: D / (P * d) ~ 2^-{scale_pow}")
    D_ex = (1 << 26) * ts * d_int / float(1 << scale_pow)
    P_from_D_ex = D * float(1 << scale_pow) / d_int
    err_div1_in_U = 2.0 * (P_from_D_ex - (1 << 26) * ts)
    err_div2_in_U = 2.0 * (P_chk - P_from_D_ex)
    print(f"DIV1 error in U: min={err_div1_in_U.min():+7.3f}, max={err_div1_in_U.max():+7.3f}, mean={err_div1_in_U.mean():+6.3f}, std={err_div1_in_U.std():.3f}")
    print(f"DIV2 error in U: min={err_div2_in_U.min():+7.3f}, max={err_div2_in_U.max():+7.3f}, mean={err_div2_in_U.mean():+6.3f}, std={err_div2_in_U.std():.3f}")
    print(f"Total (no fold): min={(err_div1_in_U+err_div2_in_U).min():+7.3f}, max={(err_div1_in_U+err_div2_in_U).max():+7.3f}, mean={(err_div1_in_U+err_div2_in_U).mean():+6.3f}")

    # 2. Oracle ceiling on LP margin using exact f_ex(P) = 2^27 * t_p^2 / (1 - t_p) where t_p = P / 2^26!
    tp = p.astype(np.float64) / float(1 << 26)
    f_exact_p = (1 << 27) * (tp * tp) / (1.0 - tp)
    print("\n=== ORACLE CEILING ON p0.npy (exact 3,133,452 LP, mask=0, 33 angles) ===")
    for name, f_cand in [
        ("exact_f(P)+1_even", (np.rint(f_exact_p + 1.0).astype(np.int64) & ~1)),
        ("exact_f(P)+1_exact_int", np.rint(f_exact_p + 1.0).astype(np.int64)),
        ("exact_f(P)+1_step2_in_P(step4_U)", (np.rint((f_exact_p + 1.0) / 4.0).astype(np.int64) * 4)),
        ("exact_f(P)+1_step4_in_P(step8_U)", (np.rint((f_exact_p + 1.0) / 8.0).astype(np.int64) * 8)),
        ("exact_f(P)+2_even", (np.rint(f_exact_p + 2.0).astype(np.int64) & ~1)),
        ("exact_f(P)+0_even", (np.rint(f_exact_p).astype(np.int64) & ~1)),
    ]:
        # Cap to avoid U >= 2^20
        u = np.minimum(2 * p + f_cand, (1 << 20) - 1)
        _, res = eval_u_lp(p0, base, u, base_cfg)
        m_val = res.get("margin", res.get("negative_screen"))
        ph = res.get("phase")
        print(f"  {name:34s}: margin={m_val}, phase={ph}, u_range=[{u.min()},{u.max()}]", flush=True)

if __name__ == "__main__":
    main()
