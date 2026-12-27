"""Fast (5s) verification of ALL Theorem-36-clean ARCH D-36 (Q=36, m=7, delta/d carry-bank + T35 H1 + 24w MAIN + 32r DROP7) configs!"""
from __future__ import annotations

import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from test_b35_d36_clean import eval_t35_h1_generic
from fast_b35_d36 import div2_clean

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)

    print("=== ARCH D-36 (Q=36, P19 -> T35 H1 -> N_reg20 -> 24-wire MAIN, 33r & 32r DROP7!) ===", flush=True)
    for tag, r1, F1, rule1, r2, F2 in [
        ("D36-0 r1=18 F1=4 1and | r2=18 F2=0 (0+0 XOR!)", 18, 4, "1and", 18, 0),
        ("D36-A r1=18 F1=4 1and | r2=18 F2=1 (0+1 XOR!)", 18, 4, "1and", 18, 1),
        ("D36-A0 r1=18 F1=4 0and| r2=18 F2=1 (0+1 XOR!)", 18, 4, "0and", 18, 1),
        ("D36-B r1=18 F1=5 1and | r2=18 F2=1 (1+1 XOR!)", 18, 5, "1and", 18, 1),
        ("D36-B0 r1=18 F1=5 0and| r2=18 F2=1 (1+1 XOR!)", 18, 5, "0and", 18, 1),
        ("D36-C r1=17 F1=4 1and | r2=18 F2=1 (1+0 XOR!)", 17, 4, "1and", 18, 1),
    ]:
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
        z2, P19, d2, ovf = div2_clean(Q7, Q1, k7, rows1=r1, rows2=r2, F2=F2, fold_k8=True)
        raw_N, _, _, _ = eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=0)
        ex_hi = int(raw_N.max()) - ((1 << 19) - 1)
        clamp = max(0, ex_hi)
        raw_N, _, _, _ = eval_t35_h1_generic(P19, bits_P=19, b_l=5, clamp_top=clamp)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        N20 = _wrap(raw_N ^ (k7 == 9).astype(np.int64), 20)
        y_m, _ = imodel.main_div(Q7, N20, tail=7, top=18)
        W = f.build_word_36(k7, y_m, digits=26)
        r33 = eval_word_and_lp(xs_samp, W, n_rots=33, max_iter=6)
        r32 = eval_word_and_lp(xs_samp, W, n_rots=32, max_iter=6)
        print(
            f"  {tag} (d1={d1:3d},d2={d2:3d},ovf={ovf},cl={clamp},wr={wr}) | "
            f"33r: f={r33['fail']:2d} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']:2d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
            flush=True,
        )
    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
