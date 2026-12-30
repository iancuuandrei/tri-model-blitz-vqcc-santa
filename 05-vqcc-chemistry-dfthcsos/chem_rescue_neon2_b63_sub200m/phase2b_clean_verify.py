# SPDX-License-Identifier: Apache-2.0
"""Phase 2B: Lambda-Preserving C++20 Discrete Rescue + Official Raw-FCIDUMP Verification.

Applies our C++20 coupled 1/2/3-angle (top-300 rows) + 1/2-angle (remaining rows) +
simultaneous 2-row coordinated moves WITHOUT unregularized W drift (preserving lambda_eff
via exact fixed-W + coupled lambda-constrained W/H2_I polish), then verifies BEFORE and
AFTER on BOTH 26_63_20_repair_snap.npz and 24_63_24_repair_snap.npz with the unmodified
official raw-FCIDUMP evaluator!
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import gc
import json
import math
import pathlib
import subprocess
import sys
import time
import numpy as np

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")
sys.path.insert(0, str(R135))
sys.path.insert(0, str(OUT))

from phase2_discrete_rescue import (
    load_dll, decode_rows, canonicalize_zero_carrier, build_state,
    rank_rows_by_leverage, build_high_value_pairs, peak_rss_mb, N, D, I_IDX, J_IDX, SCALE,
)
from snap132 import snap_h2i_manifold
import coupled as co
from chemistry import Chemistry


def clean_rescue_one(tag: str, src_path: pathlib.Path, dll, M):
    print(f"\n=== PHASE 2B CLEAN LAMBDA-PRESERVING RESCUE: {tag} ===", flush=True)
    t0 = time.time()
    with np.load(src_path, allow_pickle=False) as z:
        q_full = z["angle_words"].astype(np.uint8).copy()
        w = np.ascontiguousarray(z["W"].astype(np.float64))
        edges = np.ascontiguousarray(z["tree_edges"].astype(np.int32))
        h2i_orig = z["H2_I"].astype(np.float64).copy()
        h1i_orig = z["H1_I"]
        hsym_orig = z["Hsym_lower"]

    r, b, c = w.shape
    o_orig = h2i_orig - w.sum(1)
    q2 = np.ascontiguousarray(q_full[N:].copy())
    u, P, Y, E, e2_init = build_state(M, q2, w, edges)
    print(f"[{tag}] Start e2={e2_init:.6f} mHa ({e2_init**2:.2f} mHa^2) | RSS={peak_rss_mb():.1f} MB", flush=True)

    # Fixed-W coupled 1/2/3-angle (top-300 rows) + 1/2-angle (all remaining rows) + 2-row pairs!
    # Holding W fixed during angle moves guarantees ZERO lambda_eff inflation!
    order, g2 = rank_rows_by_leverage(P, Y, w)
    top_n = min(300, r * b)
    top_ord = np.ascontiguousarray(order[:top_n], dtype=np.int32)
    dF1 = ct.c_double(0.0)
    acc1 = dll.sweep_multiangle(
        r, b, c,
        edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
        q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        w.ctypes.data_as(ct.POINTER(ct.c_double)),
        P.ctypes.data_as(ct.POINTER(ct.c_double)),
        Y.ctypes.data_as(ct.POINTER(ct.c_double)),
        E.ctypes.data_as(ct.POINTER(ct.c_double)),
        top_ord.ctypes.data_as(ct.POINTER(ct.c_int32)),
        top_n, 1, 0, 0, ct.byref(dF1),
    )
    e2_1 = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
    print(f"[{tag}] top-300 1/2/3-ang (fixed-W): acc={acc1} dF={dF1.value*1e6:.3f} mHa^2 e2={e2_1:.5f} mHa", flush=True)

    rest_ord = np.ascontiguousarray(order[top_n:], dtype=np.int32)
    dF2 = ct.c_double(0.0)
    acc2 = dll.sweep_multiangle(
        r, b, c,
        edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
        q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        w.ctypes.data_as(ct.POINTER(ct.c_double)),
        P.ctypes.data_as(ct.POINTER(ct.c_double)),
        Y.ctypes.data_as(ct.POINTER(ct.c_double)),
        E.ctypes.data_as(ct.POINTER(ct.c_double)),
        rest_ord.ctypes.data_as(ct.POINTER(ct.c_int32)),
        len(rest_ord), 0, 0, 0, ct.byref(dF2),
    )
    e2_2 = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
    print(f"[{tag}] rest-{len(rest_ord)} 1/2-ang (fixed-W): acc={acc2} dF={dF2.value*1e6:.3f} mHa^2 e2={e2_2:.5f} mHa", flush=True)

    u = decode_rows(q2, edges).reshape(r, b, N)
    pair_arr = build_high_value_pairs(u, g2, n_same=150, n_cross=80)
    n_pairs = len(pair_arr) // 2
    dF3 = ct.c_double(0.0)
    acc3 = dll.sweep_row_pairs(
        r, b, c,
        edges.ctypes.data_as(ct.POINTER(ct.c_int32)),
        q2.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        w.ctypes.data_as(ct.POINTER(ct.c_double)),
        P.ctypes.data_as(ct.POINTER(ct.c_double)),
        Y.ctypes.data_as(ct.POINTER(ct.c_double)),
        E.ctypes.data_as(ct.POINTER(ct.c_double)),
        pair_arr.ctypes.data_as(ct.POINTER(ct.c_int32)),
        n_pairs, 0, ct.byref(dF3),
    )
    e2_3 = math.sqrt(max(float(np.sum(E * E)), 0.0)) * 1000.0
    print(f"[{tag}] 2-row pairs ({n_pairs}, fixed-W): acc={acc3} dF={dF3.value*1e6:.3f} mHa^2 e2={e2_3:.5f} mHa", flush=True)

    del E, P, Y
    gc.collect()

    q2_can, proj_drift = canonicalize_zero_carrier(q2, edges)
    u_fin = decode_rows(q2_can, edges).reshape(r, b, N)
    # Keep W strictly lambda-matched & polish H2_I / 1-body on exact gap manifold!
    chem = Chemistry()
    Y_fin = co.tensor(u_fin, w)
    w_fin, o_fin = co.gap_retract(chem, Y_fin, w.copy(), o_orig.copy())
    H_one = chem.base - co.unpack(o_fin.ravel() @ co.tensor(u_fin, w_fin))
    q1_new, _, _ = co.polish_one(H_one, q_full[:N].copy(), edges.astype(np.int64), rounds=10, protected=np.zeros(75, dtype=bool))
    q1_can, _ = canonicalize_zero_carrier(q1_new, edges)
    u1_can = decode_rows(q1_can, edges)
    o_snap, snap_info = snap_h2i_manifold(u1_can, u_fin, w_fin, o_fin, chem.base, chem.g0, gap_target=3.91491205, max_iter=60)
    if snap_info["end_e1_mHa"] < snap_info["start_e1_mHa"]:
        o_fin = o_snap

    q_out = np.vstack([q1_can, q2_can]).astype(np.uint8)
    out_npz = OUT / f"{tag}_phase2_clean.npz"
    np.savez(
        out_npz,
        brot=np.int64(7),
        angle_words=q_out,
        tree_edges=edges.astype(np.int64),
        U=u_fin,
        W=w_fin,
        H2_I=o_fin + w_fin.sum(1),
        H1_I=h1i_orig,
        Hsym_lower=hsym_orig,
    )
    print(f"[{tag}] Saved {out_npz.name} in {time.time()-t0:.1f}s | RSS={peak_rss_mb():.1f} MB", flush=True)
    return dict(
        tag=tag, out_npz=str(out_npz),
        acc_top300=acc1, dF_top300_mHa2=round(dF1.value * 1e6, 4),
        acc_rest=acc2, dF_rest_mHa2=round(dF2.value * 1e6, 4),
        acc_pairs=acc3, dF_pairs_mHa2=round(dF3.value * 1e6, 4),
        e2_start_mHa=round(e2_init, 6), e2_post_angles_mHa=round(e2_3, 6),
        proj_drift=proj_drift,
    )


def main():
    dll = load_dll()
    M = np.load(R135 / "M.npy", mmap_mode="r")
    r26 = clean_rescue_one("26_63_20", R135 / "exports" / "26_63_20_repair_snap.npz", dll, M)
    r24 = clean_rescue_one("24_63_24", R135 / "exports" / "24_63_24_repair_snap.npz", dll, M)
    rss_search = peak_rss_mb()

    verify_targets = [
        str(R135 / "exports" / "26_63_20_repair_snap.npz"),
        r26["out_npz"],
        str(R135 / "exports" / "24_63_24_repair_snap.npz"),
        r24["out_npz"],
    ]
    print("\n=== OFFICIAL UNMODIFIED RAW-FCIDUMP VERIFICATION (BEFORE & AFTER) ===", flush=True)
    out_raw = OUT / "phase2_verified_raw.json"
    cmd = [sys.executable, "-B", "-u", "-c",
           f"import sys, pathlib; sys.path.insert(0, r'{OUT}'); from verify_raw_local import verify_files; verify_files({verify_targets!r}, pathlib.Path(r'{out_raw}'))"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(proc.stdout, flush=True)

    summary = dict(
        peak_rss_mb_search=round(rss_search, 2),
        clean_rescues={"26_63_20": r26, "24_63_24": r24},
        verified_raw=json.loads(out_raw.read_text()),
    )
    (OUT / "phase2b_clean_rescue.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved phase2b_clean_rescue.json | Search Peak RSS = {rss_search:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
