# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (< 30s!) 3.13M span + optimal-shift LP screen of optimized skip DIV1_quad + DIV2!
First prints exact U-error span (excluding k>=8 small x) & optimal constant shift `sh` in 0.2s/config,
then runs exact 3.13M LP ONLY on promising configs (span7 <= 16.5)!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36_BE = ARCH / "q36_back_end"
for _p in (Q36_BE, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import bm_opt
import endpoint_opt
from folded import correction
from screen_div1_quad_opt import div1_quad_sim, div2_skip_sim


def main():
    t0 = time.time()
    h_u = np.asarray(correction(), dtype=np.int64)
    h_tab = h_u >> 1
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    u_id = (2.0**27) * (4.0 * d / np.sqrt(n.astype(float)) - 1.0)
    mask7 = (k <= 7)

    # First check SKIP_BASE exact U-error span & bias!
    D_cache = {}
    def get_D(p_min, mux_upto, j6_cin):
        key = (p_min, mux_upto, j6_cin)
        if key not in D_cache:
            D_cache[key] = div1_quad_sim(q, delta, p_min=p_min, mux_upto=mux_upto, j6_cin=j6_cin)
        return D_cache[key]

    configs = [
        # Baseline
        ("BASE p=-5 m15 D2full s",       -5, 15, "a",   "full", "s",   "D"),
        # p = -5 with DIV2 optimizations (m18, m17, m16, m15, dm1)
        ("p=-5 m15 D2m18 s",             -5, 15, "a",   "m18",  "s",   "D"),
        ("p=-5 m15 D2m17 s",             -5, 15, "a",   "m17",  "s",   "D"),
        ("p=-5 m15 D2m16 s",             -5, 15, "a",   "m16",  "s",   "D"),
        ("p=-5 m15 D2m15 s",             -5, 15, "a",   "m15",  "s",   "D"),
        ("p=-5 m15 D2dm1 s",             -5, 15, "a",   "dm1",  "s",   "D"),
        ("p=-5 m15 D2dm1 1ms",           -5, 15, "a",   "dm1",  "1ms", "D"),
        # p = -5 dropping DIV1 muxes (m6=NO mux, m8, m10, m12, m13, m14)
        ("p=-5 m14 D2full s",            -5, 14, "a",   "full", "s",   "D"),
        ("p=-5 m13 D2full s",            -5, 13, "a",   "full", "s",   "D"),
        ("p=-5 m12 D2full s",            -5, 12, "a",   "full", "s",   "D"),
        ("p=-5 m10 D2full s",            -5, 10, "a",   "full", "s",   "D"),
        ("p=-5 m8  D2full s",            -5,  8, "a",   "full", "s",   "D"),
        ("p=-5 m6  D2full s",            -5,  6, "a",   "full", "s",   "D"),
        ("p=-5 m6  D2m18  s",            -5,  6, "a",   "m18",  "s",   "D"),
        ("p=-5 m6  D2m17  s",            -5,  6, "a",   "m17",  "s",   "D"),
        ("p=-5 m6  D2dm1  1ms",          -5,  6, "a",   "dm1",  "1ms", "D"),
        ("p=-5 m6  j6=1ma D2full s",     -5,  6, "1ma", "full", "s",   "D"),
        ("p=-5 m6  j6=1ma D2dm1  1ms",   -5,  6, "1ma", "dm1",  "1ms", "D"),
        # p = -4 (DROP r[-5]!! -35 to -64 T!!)
        ("p=-4 m15 D2full s",            -4, 15, "a",   "full", "s",   "D"),
        ("p=-4 m15 D2m18  s",            -4, 15, "a",   "m18",  "s",   "D"),
        ("p=-4 m15 D2m17  s",            -4, 15, "a",   "m17",  "s",   "D"),
        ("p=-4 m15 D2dm1  1ms",          -4, 15, "a",   "dm1",  "1ms", "D"),
        ("p=-4 m12 D2full s",            -4, 12, "a",   "full", "s",   "D"),
        ("p=-4 m10 D2full s",            -4, 10, "a",   "full", "s",   "D"),
        ("p=-4 m6  D2full s",            -4,  6, "a",   "full", "s",   "D"),
        ("p=-4 m6  D2full 1ms",          -4,  6, "a",   "full", "1ms", "D"),
        ("p=-4 m6  D2m18  s",            -4,  6, "a",   "m18",  "s",   "D"),
        ("p=-4 m6  D2dm1  1ms",          -4,  6, "a",   "dm1",  "1ms", "D"),
        ("p=-4 m6  j6=1ma D2full s",     -4,  6, "1ma", "full", "s",   "D"),
        ("p=-4 m6  j6=dm1 D2full s",     -4,  6, "dm1", "full", "s",   "D"),
        # Also test fk_pos='U' for p=-4 (in case D^code_k hurts small x)
        ("p=-4 m6  D2full s fk=U",       -4,  6, "a",   "full", "s",   "U"),
        ("p=-4 m15 D2full s fk=U",       -4, 15, "a",   "full", "s",   "U"),
        ("p=-5 m6  D2full s fk=U",       -5,  6, "a",   "full", "s",   "U"),
    ]

    print(f"{'Label':28s} | {'sp7':6s} {'mid7':6s} {'sh*':4s} {'C':8s} | {'LP33':14s} {'R33':14s} | {'x1..3 max_e/tol'}", flush=True)
    for label, p_min, mux_upto, j6_cin, d2_mode, j10_mode, fk_pos in configs:
        D = get_D(p_min, mux_upto, j6_cin)
        D_in = (D ^ code_k) if fk_pos == "D" else D
        P = div2_skip_sim(q, D_in, mode=d2_mode, j10_mode=j10_mode)
        T = P >> 7
        H0 = P + h_tab[T + 2048]
        U0 = ((H0 << 1) | (T & 1)) ^ (code_k if fk_pos == "U" else 0)
        eU = (U0 - u_id)[mask7]
        sp7 = float(eU.max() - eU.min())
        mid7 = 0.5 * float(eU.max() + eU.min())
        sh_opt = int(round(-mid7 / 2.0))
        # Clamp sh so H stays in [-262144, 262143]
        h_max = int(H0.max())
        h_min = int(H0.min())
        if h_max + sh_opt > 262143:
            sh_opt = 262143 - h_max
        if h_min + sh_opt < -262144:
            sh_opt = -262144 - h_min
        H = H0 + sh_opt
        C = ((P & 127) + h_tab[T + 2048] + sh_opt) >> 7
        c_str = f"[{int(C.min()):+d},{int(C.max())}]"
        if sp7 > 16.5 or int(np.sum((H ^ P) < 0)) > 0:
            print(f"{label:28s} | {sp7:6.2f} {mid7:+6.2f} {sh_opt:+4d} {c_str:8s} | SKIP (sp={sp7:.2f} ovf={int(np.sum((H^P)<0))})", flush=True)
            continue
        U = ((H << 1) | (T & 1)) ^ (code_k if fk_pos == "U" else 0)
        y0, _ = bm_opt.adjusted(q, U, k)
        w0 = endpoint_opt.observable(y0, k)
        m33, ch33, _ = ps.solve_lp_exact(w0, off, target, tol, 33)
        y1, _ = bm_opt.adjusted(q, U ^ 1, k)
        w1 = endpoint_opt.observable(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
        # Check x=1,2,3 error ratio:
        e_sm = np.abs(e0[:3] - med) / tol[:3]
        tag = "*" if (m33 > 0 or mr33 > 0) else " "
        print(
            f"{label:28s} | {sp7:6.2f} {mid7:+6.2f} {sh_opt:+4d} {c_str:8s} | "
            f"{m33/1e6:+6.1f}M({ch33:5.1f}) {mr33/1e6:+6.1f}M({chr33:5.1f}){tag}| sm={e_sm.max():.2f}",
            flush=True,
        )
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
