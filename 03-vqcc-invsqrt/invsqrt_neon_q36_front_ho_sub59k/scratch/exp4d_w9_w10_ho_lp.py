"""Scratch Exp 4d: Re-test ALL W9 & W10 DD7 HO tables with `fold = U` (0 overflow!)
AND test Early FOLD_K on `D` (with bias=-2 and/or XOR-mask on D[0..1] avoiding x=4,16 overflow!)
AND test `r1 = 7, r2 = 3`!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(3, str(WS))
from scratch.exp4b_earlyfold_and_ho_lp import build_tables, price_rot, N, BS

def main():
    tabs = build_tables()
    t0 = time.time()
    k_all = np.empty(N, np.int8)
    q_all = np.empty(N, np.int16)
    dr_all = np.empty(N, np.int32)
    tr_val = np.empty(N, np.uint64)
    tr_tol = np.empty(N, np.int64)
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, n, q, dr = num44.M.norm_root(x)
        k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt
    print(f"Precomputed in {time.time()-t0:.1f}s\n", flush=True)

    # First diagnose WHY fold=D had bad=3M on x=4..63!
    x_s = np.arange(1, 256, dtype=np.int64)
    k_s, n_s, q_s, dr_s = num44.M.norm_root(x_s)
    d_s = 2 * q_s + 1
    a_s, _ = a38.div(d_s, 7, dr_s, 5, 18, 5, 0, 0)
    a_inv_s = ~a_s
    CODE = np.array([0, 1, 3, 2], np.int64)
    cd_s = CODE[np.maximum(0, k_s - 7)]
    p_u, _ = a38.div(d_s, 7, a_inv_s, 8, 18, 2, 0, 3)
    p_d, _ = a38.div(d_s, 7, a_inv_s ^ cd_s, 8, 18, 2, 0, 3)
    print("Check x=4,16,64 (k=9,8,7) for fold=D:")
    for xi in (4, 8, 16, 32, 64):
        idx = xi - 1
        print(f"  x={xi:2d} k={k_s[idx]} cd={cd_s[idx]} a_inv={a_inv_s[idx]} a_inv^cd={a_inv_s[idx]^cd_s[idx]} p_u={p_u[idx]} p_d={p_d[idx]} diff_p={p_d[idx]-p_u[idx]}")
    # AHA!! LOOK AT `a_inv_s` BIT POSITION!!
    # `a_inv_s` is `a38.div(..., top=5, rows=18, frac=5)` -> `a_inv` is in `[-2^18, 2^18)`,
    # and in `DIV2`, `a_inv` is shifted LEFT by `f2=2`, so `1` unit of `a_inv` changes `P` by `2^{18-8-1}/d ≈ 512/257 ≈ 2`!!
    # Wait: `3` units of `a_inv` changes `P` by `6` -> `U` by `12` -> STILL way inside `tol` for `x <= 63`!
    # Check max|err|/tol on x=4..63 for fold=D vs fold=U!
    C_ref = tabs["ref_walsh_q14_q6"]
    for fw, b in [("U", 0), ("D", 0), ("D", -4), ("D_bit0", 0)]:
        if fw == "D":
            pp, _ = a38.div(d_s, 7, a_inv_s ^ cd_s, 8, 18, 2, 0, 3)
            uu = 2 * pp + C_ref[(pp >> 7) + 2048] + b
        elif fw == "D_bit0":
            # Park ONLY k>=8 (1 bit!) on D[0] (changes a_inv by +-1 -> P by +-2 -> U by +-4!),
            # and park k=9 (1 bit) on U[0] (or D[1])? Check D[0] = (k>=8) only first!
            pp, _ = a38.div(d_s, 7, a_inv_s ^ (k_s >= 8).astype(np.int64), 8, 18, 2, 0, 3)
            uu = 2 * pp + C_ref[(pp >> 7) + 2048] + b
        else:
            pp = p_u
            uu = (2 * pp + C_ref[(pp >> 7) + 2048] + b) ^ cd_s
        ov_ix = np.flatnonzero((uu >= 524288) | (uu < -524288))
        yy, _ = num44.main(q_s, np.clip(uu, -524288, 524287))
        ww = observable(yy, np.where(x_s <= 3, 8, k_s))
        tv, tt = num44.reference(x_s)
        ee = ((ww.astype(np.uint64) << 28) - tv).view(np.int64)
        mx = np.max(np.abs(ee[3:]) / tt[3:])
        w_ix = 3 + int(np.argmax(np.abs(ee[3:]) / tt[3:]))
        print(f"  x=4..255 check {fw:6s} b={b:+d}: ov_x={x_s[ov_ix].tolist()} max|err|/tol={mx:.4f} at x={x_s[w_ix]} (k={k_s[w_ix]}, p={pp[w_ix]}, u={uu[w_ix]})")

    print("\n=== FULL 3.13M LP OF ALL W9 & W10 DD7 HO TABLES (WITH fold=U!) ===", flush=True)
    tests = [
        ("ref_walsh_q14_q6",      "U", 0, 3, 0),
        ("ref_walsh_q14_q6",      "U", 7, 3, 0),
        ("ref_walsh_q14_q6",      "D", 0, 3, -2),
        ("W9_ideal_round",        "U", 0, 3, 0),
        ("W9_clk5_s12_s13",       "U", 0, 3, 0),
        ("W9_clk5_4pop_3q",       "U", 0, 3, 0),
        ("W10_d12_clk5_qpop",     "U", 0, 3, 0),
        ("W10_d12_clk4_qpop",     "U", 0, 3, 0),
        ("W10_d12_clk5_qpop_r14", "U", 0, 3, 0),
        ("W10_d12_clk5_s13exact", "U", 0, 3, 0),
        ("W10_d12_clk4_s13exact", "U", 0, 3, 0),
        ("W10_d12_clk5_3q_0and",  "U", 0, 3, 0),
    ]
    for nm, fold_where, r1, r2, bias in tests:
        C_tab = tabs[nm]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            d = 2 * q + 1
            dr = dr_all[sl].astype(np.int64)
            cd = CODE[np.maximum(0, k - 7)]
            a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
            a_inv = ~a
            if fold_where == "D": a_inv = a_inv ^ cd
            p, _ = a38.div(d, 7, a_inv, 8, 18, 2, 0, r2)
            u = 2 * p + C_tab[(p >> 7) + 2048] + bias
            if fold_where == "U": u = u ^ cd
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"{nm:24s} fold={fold_where:2s} r1={r1} r2={r2} b={bias:+d} | ov={u_over} bad={fitres['fit']['bad']:4d} "
              f"margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

if __name__ == "__main__":
    main()
