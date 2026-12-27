# SPDX-License-Identifier: Apache-2.0
"""Fast zero-trust unit test + realistic near-20mHa throughput benchmark for libfemoco_fast.so v2."""
from __future__ import annotations

import math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "data/official/verifiers"))
sys.path.insert(0, str(HERE))

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from femoco_fast import FemocoFastSolver, balanced_depth7_tree, decode_batch_fast, optimize_1body_fast
from gpu_qat_crack import encode_signed_gauge, signed_theta_to_words


def main():
    t0 = time.time()
    cache = np.load(BASE / "moonshot_dfthcsos/femoco_cache.npz")
    eigh = np.load(BASE / "moonshot_dfthcsos/femoco_eigh.npz")
    G = np.ascontiguousarray(eigh["G_target"], dtype=np.float64)
    S = np.asarray(cache["S"], dtype=np.float64)
    beta1 = float(cache["beta_1"])
    ref = {
        "orbitals": int(cache["orbitals"]), "electrons": int(cache["electrons"]),
        "ecore": float(cache["ecore"]), "oei": cache["oei"], "tei": cache["tei"], "h1_thc": cache["h1_thc"],
    }
    tree = balanced_depth7_tree()
    R, B, C = 8, 127, 50
    rng = np.random.default_rng(42)
    s_rand = rng.integers(-32, 32, size=(R * B, 75), dtype=np.int32)
    words2 = np.where(s_rand >= 0, s_rand, s_rand + 128).astype(np.int32)

    # 1. Signed-gauge bit6 == bit5 & decode parity
    assert np.all(((words2 >> 6) & 1) == ((words2 >> 5) & 1))
    u_cpp = decode_batch_fast(tree, words2, brot=7)
    u_off = reconstruct_u_vectors(words2 / 64.0, tree)
    print(f"[TEST 1] Signed-gauge decode parity: max_abs_err = {np.max(np.abs(u_cpp - u_off)):.3e}", flush=True)
    assert np.max(np.abs(u_cpp - u_off)) < 1e-13

    # 2. Exact error_2 + single-flip parity vs official
    w = rng.normal(0.0, 0.01, size=(R, B, C))
    W = np.zeros((R, C))
    words1 = np.zeros((76, 75), dtype=np.int32)
    m_off = evaluate_dfthc_angle_words(
        np.vstack([words1, words2]), w, W, S, beta1, ref, brot=7, tree_edges=tree, energy_upper=UPPER_ENERGY
    )
    solver = FemocoFastSolver(R, B, C, tree, G, brot=7, gauge_mode=2, num_threads=3)
    ts = time.time()
    solver.set_state(words2, w)
    print(f"[TEST 2] Exact error_2 parity: diff={abs(solver.error2()-m_off['error_2']):.3e} (init {(time.time()-ts)*1e3:.0f} ms)", flush=True)
    assert abs(solver.error2() - m_off["error_2"]) < 1e-10

    for t_test in (0, 40, 74):
        old_w = int(words2[2 * B + 17, t_test])
        s_old = old_w if old_w < 64 else old_w - 128
        s_new = s_old + 1 if s_old < 31 else s_old - 1
        cand_w = s_new if s_new >= 0 else s_new + 128
        d_fast = solver.eval_single_flip(2, 17, t_test, cand_w)
        w2m = words2.copy(); w2m[2 * B + 17, t_test] = cand_w
        m_mod = evaluate_dfthc_angle_words(
            np.vstack([words1, w2m]), w, W, S, beta1, ref, brot=7, tree_edges=tree, energy_upper=UPPER_ENERGY
        )
        d_ex = m_mod["error_2"] ** 2 - m_off["error_2"] ** 2
        print(f"  [TEST 3] Edge t={t_test:2d}: fast={d_fast:+.6e}, exact={d_ex:+.6e}, err={abs(d_fast-d_ex):.3e}", flush=True)
        assert abs(d_fast - d_ex) < 1e-10
    solver.close()

    # 3. Realistic near-20mHa benchmark! Build synthetic G_near = X^T X + 0.022*noise so error_2 ~ 22 mHa!
    tril_i, tril_j = np.tril_indices(76)
    sc = np.where(tril_i == tril_j, 1.0, math.sqrt(2.0))
    U3 = u_cpp.reshape(R, B, 76)
    Phi = U3[:, :, tril_i] * U3[:, :, tril_j] * sc
    X = np.einsum("rbc,rbm->rcm", w, Phi).reshape(R * C, 2926)
    noise = rng.normal(0.0, 1.0, size=(2926, 2926))
    noise = 0.5 * (noise + noise.T)
    noise *= 0.022 / np.linalg.norm(noise)
    G_near = np.ascontiguousarray(X.T @ X + noise, dtype=np.float64)

    s_near = FemocoFastSolver(R, B, C, tree, G_near, brot=7, gauge_mode=2, num_threads=3)
    s_near.set_state(words2, w)
    t1 = time.time()
    st1 = s_near.sweep_2body(radius=1, temp=0.0, max_edge_nnz=3000, seed=1)
    dt1 = time.time() - t1
    e_sync = s_near.exact_resync_error2()
    print(f"[REAL BENCH r=1 ALL 75 edges @ ~22 mHa] {dt1*1e3:6.1f} ms | "
          f"evals={st1['evals']:,} ({st1['evals']/dt1:,.0f} evals/s!) | acc={st1['accepted']} | "
          f"e2={e_sync*1e3:.4f} mHa | drift={abs(st1['error2']-e_sync):.2e}", flush=True)
    assert abs(st1["error2"] - e_sync) < 1e-8

    t2 = time.time()
    st2 = s_near.sweep_2body(radius=0, temp=0.0, max_edge_nnz=200, seed=2)
    dt2 = time.time() - t2
    print(f"[REAL BENCH EXHAUSTIVE leaf @ ~22 mHa]  {dt2*1e3:6.1f} ms | "
          f"evals={st2['evals']:,} ({st2['evals']/dt2:,.0f} evals/s!) | acc={st2['accepted']}", flush=True)
    s_near.close()

    # 4. 1-body Signed-Gauge benchmark on FeMoCo h1_base!
    h1p = ref["h1_thc"] - 0.5 * ref["electrons"] * S + beta1 * np.eye(76)
    h1p = 0.5 * (h1p + h1p.T)
    ev, V = np.linalg.eigh(h1p)
    th1, _ = encode_signed_gauge(V.T, tree)
    w1_init = signed_theta_to_words(th1, brot=7)
    t3 = time.time()
    w1_opt, u1_opt, e1_opt, nev1 = optimize_1body_fast(
        tree, h1p, ev, w1_init, brot=7, gauge_mode=2, n_sweeps=6, exhaustive=True, do_pair_flips=True
    )
    dt3 = time.time() - t3
    assert np.all(((w1_opt >> 6) & 1) == ((w1_opt >> 5) & 1))
    print(f"[1-BODY BENCH signed exhaustive+pair]   {dt3*1e3:6.1f} ms | evals={nev1:,} ({nev1/dt3:,.0f}/s) | err1={e1_opt*1e3:.3f} mHa", flush=True)
    print(f"\nALL TESTS & BENCHMARKS PASSED in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
