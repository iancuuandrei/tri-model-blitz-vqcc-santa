"""Council #4 Round 1 (Neon) — Script 07:
THE DEFINITIVE CLEAN TEST OF STRIDED-COSET BABAI-LLL OBQ (PURE RAW-H M5 — NO SCHUR APPROX, NO RE-RELAXATION!)
FOR IN-THE-LOOP PER-WORD DON'T-CARE / ZERO-CCX PIGGYBACK CO-TRAINING!

Tests whether PURE M5_rawH Strided-Coset Babai-LLL OBQ WITH 30-40% FREE DON'T-CARE BITS
(strictly pinned to arbitrary compiler piggyback fill p_{d,k}, costing 0 extra CCX!)
LITERALLY BEATS UNCOMPRESSED (0% DC!) #48 Wave-12 sin^2 QAT!

Also tests FULL bit-0 pinned to exact GF(2) Piggyback span B_msb + Strided Babai-LLL OBQ on upper bits!
CPU-only, <= 180 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
from importlib import import_module
m02 = import_module("02_quantization_arena_m24")
m06 = import_module("06_strided_babai_inloop_piggyback_and_iterated_obq")

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")


def main():
    t0 = time.time()
    M, tp, tq, sc = m02.build_m24()
    results = {}

    for cname, brots in [("S2_6_40_15", [7, 6]), ("U_6_40_15", [7, 6])]:
        R, B, C, tie = m02.make_tie_map(cname)
        model = m02.TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
        U_i, W_i = m02.polar_quartimax_tied_init(model, seed=0)
        U_c, W_c, e_cont = m02.converge_prebasin(model, U_i, W_i, maxiter=1600)
        Z_d = model.projectors(U_c)
        Y_c = np.einsum("rbc,rbp->rcp", W_c, Z_d[model.tie])
        A_d = np.zeros((model.nd, model.npair))
        for r in range(R): np.add.at(A_d, model.tie[r], W_c[r] @ Y_c[r])
        E = m02.build_hub_tree(U_c, np.sum(A_d * A_d, axis=1) ** 0.9)
        a_c = m02.encode_angles(U_c, E)
        _, _, _, _, h_raw, h_schur = model.tied_response_and_stiffness(a_c, W_c, E)
        print(f"\n=== {cname} (nd={model.nd}) | e_cont={1e3*e_cont:.3f} mHa ===")
        c_res = dict(e_cont_mHa=1e3 * e_cont, brots={})

        for brot in brots:
            half_mod = float(1 << (brot - 1))
            unit = np.pi / half_mod
            ones = np.ones(a_c.shape, dtype=np.int64)
            zeros = np.zeros(a_c.shape, dtype=np.int64)

            q_w12, W_w12, e_w12 = m02.run_M1_wave12_sin2(model, a_c, W_c, E, brot)
            q_m5, W_m5, e_m5 = m06.run_strided_babai_obq(model, a_c, W_c, E, brot, ones, zeros,
                                                         schur_project=False, iter_relax=False)
            eq_w12 = float(np.sqrt(max(e_w12 ** 2 - e_cont ** 2, 0.0)))
            eq_m5 = float(np.sqrt(max(e_m5 ** 2 - e_cont ** 2, 0.0)))
            print(f"  [brot={brot} BASE] Wave12_sin2(0% DC)={1e3*e_w12:.2f} (eq={1e3*eq_w12:.2f}) | "
                  f"M5_rawH(0% DC)={1e3*e_m5:.2f} (eq={1e3*eq_m5:.2f}) mHa")

            b_res = dict(
                wave12_0dc_mHa=round(1e3 * e_w12, 3), wave12_0dc_eq_mHa=round(1e3 * eq_w12, 3),
                m5_0dc_mHa=round(1e3 * e_m5, 3), m5_0dc_eq_mHa=round(1e3 * eq_m5, 3),
                cases={},
            )
            rng = np.random.default_rng(2026 + brot)
            for eps in (0.05, 0.10, 0.20):
                k_dc, dc_frac = m06.fable_waterfill_dc_bits(h_raw, brot, eps)
                strides = (1 << k_dc).astype(np.int64)
                piggy_fill = np.where(strides > 1, rng.integers(0, 1 << (brot - 2), size=a_c.shape) % strides, 0).astype(np.int64)

                # Post-Hoc Stage B on M5 (replace DC bits + refit W)
                q_post = (q_m5 & ~(strides - 1)) | piggy_fill
                U_post = m02.forward_angles(q_post * unit, E)[0]
                e_post_raw = model.eval_e2(U_post, W_m5)
                W_post = model.refit_W(U_post, W_m5, maxiter=250)
                e_post_ref = model.eval_e2(U_post, W_post)

                # CLEAN IN-THE-LOOP STRIDED-COSET BABAI-LLL OBQ (pure raw-H M5!)
                q_in, W_in, e_in = m06.run_strided_babai_obq(model, a_c, W_c, E, brot, strides, piggy_fill,
                                                             schur_project=False, iter_relax=False)
                eq_in = float(np.sqrt(max(e_in ** 2 - e_cont ** 2, 0.0)))
                dc_quad_post = float(np.sqrt(max(e_post_ref ** 2 - e_m5 ** 2, 0.0)))
                dc_quad_in = float(np.sqrt(max(e_in ** 2 - e_m5 ** 2, 0.0)))

                b_res["cases"][f"eps_{eps:.2f}"] = dict(
                    dc_frac_pct=round(100.0 * dc_frac, 2),
                    post_raw_mHa=round(1e3 * e_post_raw, 3),
                    post_refit_mHa=round(1e3 * e_post_ref, 3),
                    inloop_strided_m5_mHa=round(1e3 * e_in, 3),
                    inloop_eq_mHa=round(1e3 * eq_in, 3),
                    dc_quad_post_mHa=round(1e3 * dc_quad_post, 3),
                    dc_quad_inloop_mHa=round(1e3 * dc_quad_in, 3),
                    beats_wave12_0dc=bool(e_in < e_w12),
                    delta_vs_wave12_0dc_mHa=round(1e3 * (e_in - e_w12), 3),
                    delta_vs_m5_0dc_mHa=round(1e3 * (e_in - e_m5), 3),
                )
                beat_str = "BEATS 0%-DC WAVE12!!" if e_in < e_w12 else "above Wave12"
                print(f"    [eps={eps:.2f} | DC={100*dc_frac:4.1f}%] PostHoc={1e3*e_post_raw:6.2f}->{1e3*e_post_ref:6.2f} | "
                      f"CLEAN_STRIDED_M5={1e3*e_in:6.2f} mHa (eq={1e3*eq_in:5.2f} | dc_quad: {1e3*dc_quad_post:5.1f}->{1e3*dc_quad_in:4.1f}) "
                      f"[{1e3*(e_in-e_w12):+6.2f} vs W12: {beat_str}]")

            # Also test 100% bit-0 pinned (stride=2 EVERYWHERE on random parity!) with CLEAN STRIDED M5!
            p_b0 = rng.integers(0, 2, size=a_c.shape, dtype=np.int64)
            s_b0 = np.full(a_c.shape, 2, dtype=np.int64)
            q_b0, W_b0, e_b0 = m06.run_strided_babai_obq(model, a_c, W_c, E, brot, s_b0, p_b0,
                                                         schur_project=False, iter_relax=False)
            b_res["cases"]["all_bit0_pinned_rand_parity"] = dict(
                inloop_strided_m5_mHa=round(1e3 * e_b0, 3),
                delta_vs_wave12_0dc_mHa=round(1e3 * (e_b0 - e_w12), 3),
            )
            print(f"    [ALL bit-0 pinned rand] CLEAN_STRIDED_M5={1e3*e_b0:6.2f} mHa ({1e3*(e_b0-e_w12):+6.2f} vs W12)")
            c_res["brots"][str(brot)] = b_res
        results[cname] = c_res

    cur_mb, peak_mb = m06.rss_mb()
    out = dict(results=results, rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "07_clean_strided_babai_inloop_dc.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 07_clean_strided_babai_inloop_dc.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
