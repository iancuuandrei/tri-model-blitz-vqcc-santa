# SPDX-License-Identifier: Apache-2.0
"""Official Clean-Room Verification + 64-Shot #143 Compiler Wrapper (CPU-only, read-only #143!).

Two modes:
  --mode chem    : Unmodified official raw-FCIDUMP `evaluate_dfthc_angle_words` + exact 15-batch
                   follower constraint audit (`inspect_batch_structure`). Uses <= 450 MB RSS.
  --mode compile : Runs `#143` `v10_mega_compile_v143.main(...)` through read-only `compiler_shim`
                   (ZERO writes outside our workspace!), 64-shot bidirectional native Kickmix
                   verification on all 15 loaders + official walk score! Uses <= 240 MB RSS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np


def run_chem_verify(npz_path: Path, out_json: Path, shape_str: str | None = None) -> dict:
    from core_neon3 import PINS, check_rss, digest, verify_pins
    from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
    from compiler_shim import install_readonly_guard143

    install_readonly_guard143(max_rss_bytes=450_000_000)
    from v10_mega_compile_v143 import inspect_batch_structure

    t0 = time.monotonic()
    verify_pins()
    ref_data = ref.load_reference(ref.check_fcidump())
    z = np.load(npz_path, allow_pickle=False)
    q = z["angle_words"].astype(np.uint8)
    w = z["W"].astype(np.float64)
    o = z["H2_I"].astype(np.float64)
    edges = z["tree_edges"].astype(np.int64)
    r, b, c = map(int, w.shape)
    res = dm.evaluate_dfthc_angle_words(
        q,
        edges,
        w,
        o,
        ref_data["h1_thc"],
        ref_data["tei"],
        float(ref_data["ecore"]),
        float(ref_data["electrons"]),
        ref.load_fixed_shifts(),
    )
    batches = []
    for k in range(15):
        prev = np.zeros((len(q), 5), dtype=np.uint8) if k == 0 else q[:, 5 * (k - 1) : 5 * k]
        nxt = q[:, 5 * k : 5 * (k + 1)]
        sk = inspect_batch_structure(prev, nxt)
        batches.append(dict(batch=k, **sk))

    rss_mb = check_rss("raw_fcidump_verify")
    out = dict(
        verified_by="unmodified_dfthcsos_raw_fcidump",
        pins=PINS,
        input=str(npz_path),
        input_sha256=digest(npz_path),
        shape=shape_str or f"{r}/{b}/{c}",
        A=int(len(q)),
        error_1_mHa=float(res["error_1"]) * 1000.0,
        error_2_mHa=float(res["error_2"]) * 1000.0,
        error_1=float(res["error_1"]),
        error_2=float(res["error_2"]),
        Lambda=float(res["Lambda"]),
        E_gap=float(res["E_gap"]),
        lambda_eff=float(res["lambda_eff"]),
        gap_in_domain=bool(res["gap_in_domain"]),
        passes=bool(res["passes"]),
        batches=batches,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(rss_mb, 2),
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[RAW FCIDUMP VERIFY] {npz_path.name} ({out['shape']}) | "
        f"e1={out['error_1_mHa']:.6f} mHa  e2={out['error_2_mHa']:.6f} mHa  "
        f"lam_eff={out['lambda_eff']:.6f}  E_gap={out['E_gap']:.6f}  "
        f"PASS={out['passes']}  rss={out['peak_rss_mb']}MB",
        flush=True,
    )
    print(
        "  Batches (k: m/L):",
        [(bk["batch"], bk["m"], bk["L"]) for bk in batches],
        flush=True,
    )
    return out


def run_compile(npz_path: Path, out_dir: Path, shape_str: str, lam: float, deep: bool = False, fast: bool = False) -> int:
    from compiler_shim import install_readonly_guard143

    install_readonly_guard143(max_rss_bytes=240_000_000)
    import v10_mega_compile_v143 as comp

    # Extract standalone tree_edges.npy in out_dir so verify_family_64shot can hash submission + edges cleanly
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(npz_path, allow_pickle=False)
    te_p = out_dir / "tree_edges.npy"
    np.save(te_p, z["tree_edges"])

    argv = [
        "--input", str(npz_path),
        "--out", str(out_dir),
        "--shape", shape_str,
        "--lam", f"{lam:.12f}",
        "--verify-shots", "64",
        "--sub-npz", str(npz_path),
        "--tree-edges", str(te_p),
    ]
    if deep:
        argv.append("--deep")
    elif fast:
        argv.append("--fast")
    return comp.main(argv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["chem", "compile"], required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="11/127/35")
    ap.add_argument("--lam", type=float, default=46.94)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    if args.mode == "chem":
        run_chem_verify(Path(args.npz), Path(args.out), args.shape)
    else:
        sys.exit(run_compile(Path(args.npz), Path(args.out), args.shape, args.lam, deep=args.deep, fast=args.fast))


if __name__ == "__main__":
    main()
