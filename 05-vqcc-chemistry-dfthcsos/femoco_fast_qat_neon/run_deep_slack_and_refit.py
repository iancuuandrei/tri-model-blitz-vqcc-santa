# SPDX-License-Identifier: Apache-2.0
"""Stage 1: Deep libfemoco_fast discrete brot=7 CD + FP64 w-refit on (9, 127, 45)
starting from guarded.npz (exact signed gauge), unlocking maximum error_2 slack!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data" / "official" / "verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import (
    encode_signed_gauge,
    load_femoco_data,
    signed_theta_to_words,
    w_refit_fp64,
)
from femoco_fast import FemocoFastSolver

N = 76


def main():
    t0 = time.time()
    data = load_femoco_data(K_z=750)
    g_path = BASE / "sota_strike" / "chem_astra_8_127_50" / "guarded.npz"
    z = np.load(g_path, allow_pickle=False)
    w_all0 = z["angle_words"].astype(np.int64)
    w0 = z["W"].astype(np.float64)
    H2_I0 = z["H2_I"].astype(np.float64)
    W0 = H2_I0 - np.sum(w0, axis=1)
    edges = z["tree_edges"].astype(np.int64)
    R, B, C = w0.shape

    # Exact signed-gauge re-encode of guarded.npz (0.000000 mHa loss!)
    u_orig = reconstruct_u_vectors(w_all0 / 64.0, edges)
    th_sg, _ = encode_signed_gauge(u_orig, edges)
    w_all_sg = signed_theta_to_words(th_sg, brot=7).astype(np.int32)
    assert np.all(((w_all_sg >> 6) & 1) == ((w_all_sg >> 5) & 1))
    m0 = evaluate_dfthc_angle_words(
        w_all_sg, w0, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    print(
        f"[INIT SIGNED-GAUGE] e1={m0['error_1']*1e3:.6f} e2={m0['error_2']*1e3:.6f} mHa "
        f"Lam={m0['Lambda']:.4f} E_gap={m0['E_gap']:.7f} lam_eff={m0['lambda_eff']:.6f}",
        flush=True,
    )

    words1 = w_all_sg[:76].copy()
    words2 = w_all_sg[76:].copy()
    w = w0.copy()

    solver = FemocoFastSolver(R, B, C, edges, data["G"], brot=7, gauge_mode=2, num_threads=2)
    solver.set_state(words2, w)
    e2_cur = solver.exact_resync_error2()
    print(f"[SOLVER INIT] e2={e2_cur*1e3:.6f} mHa", flush=True)

    out_ckpt = HERE / "deep_slack_9_127_45.npz"
    for rd in range(1, 13):
        tr = time.time()
        rad = 2 if rd in (4, 8) else 1
        st = solver.sweep_2body(radius=rad, temp=0.0, max_edge_nnz=3000, seed=2026 + rd * 97)
        words2, _, U_c = solver.get_state()
        e2_cd = solver.exact_resync_error2()
        w, _ = w_refit_fp64(data, U_c, w, iters=120, lam_reg=1e-8)
        solver.set_w(w)
        e2_exact = solver.exact_resync_error2()
        dt = time.time() - tr
        print(
            f"[RD {rd:2d}/12 rad={rad}] evals={st['evals']:,} acc={st['accepted']:4d} | "
            f"e2_cd={e2_cd*1e3:.5f} -> e2_w={e2_exact*1e3:.5f} mHa | dt={dt:.1f}s (tot={time.time()-t0:.1f}s)",
            flush=True,
        )
        np.savez(
            out_ckpt,
            words1=words1.astype(np.int32),
            words2=words2.reshape(R * B, 75).astype(np.int32),
            w=w.astype(np.float64),
            W=W0.astype(np.float64),
            tree_edges=edges.astype(np.int64),
            brot=np.int64(7),
            gauge="signed",
            e2_exact=np.float64(e2_exact),
        )
        if st["accepted"] < 25 and rd >= 6:
            print("[CONVERGED] <25 accepts, stopping deep slack sweep.", flush=True)
            break

    solver.close()
    print(f"[DONE] Saved {out_ckpt} | final e2={e2_exact*1e3:.6f} mHa", flush=True)


if __name__ == "__main__":
    main()
