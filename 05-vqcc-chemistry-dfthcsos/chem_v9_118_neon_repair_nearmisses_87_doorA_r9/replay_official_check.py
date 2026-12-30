# SPDX-License-Identifier: Apache-2.0
"""Standalone low-RSS (<= 300 MB) official raw-FCIDUMP verifier using unmodified dfthcsos.scoreinfra.dfthc_math."""
from __future__ import annotations

import ctypes as ct
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

# Enforce hard Windows working-set cap of 265 MB (strictly <= 300 MB) BEFORE NumPy/SciPy import!
_k32 = ct.WinDLL("kernel32", use_last_error=True)
assert _k32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1), ct.c_size_t(2 * 1024**2), ct.c_size_t(265 * 1024**2), 4)

import numpy as np

from chem_core import WS_ROOT, load_table, peak_rss_bytes, replay_official_low_rss, sha256_file


def main():
    targets = sys.argv[1:]
    if not targets:
        print("Usage: python -B replay_official_check.py <npz_path> [cont:]<npz_path> ...")
        return
    results = {}
    for spec in targets:
        is_cont = spec.startswith("cont:")
        p = Path(spec[5:] if is_cont else spec)
        t = load_table(p, is_continuous_105=is_cont)
        if is_cont:
            from chem_core import build_Y, get_ctx, unpack_sym
            ctx = get_ctx()
            Y = build_Y(t["U"], t["W"])
            h1p = ctx["base"] - unpack_sym(t["native_o"].ravel() @ Y)
            _, V = np.linalg.eigh(h1p)
            u_all = np.vstack([V.T, t["U"].reshape(-1, 76)])
            off = replay_official_low_rss(None, None, u_all, t["W"], t["native_o"], raw_fcidump=True)
        else:
            off = replay_official_low_rss(t["angle_words"], t["tree_edges"], None, t["W"], t["native_o"], raw_fcidump=True)
        rec = {
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
            "continuous": is_cont,
            "e1_mHa": float(off["error_1"]) * 1e3,
            "e2_mHa": float(off["error_2"]) * 1e3,
            "Lambda": float(off["Lambda"]),
            "E_gap": float(off["E_gap"]),
            "lambda_eff": float(off["lambda_eff"]),
            "gap_in_domain": bool(off["gap_in_domain"]),
            "peak_rss_bytes": peak_rss_bytes(),
        }
        results[p.name] = rec
        print(
            f"  [RAW FCIDUMP] {p.name}: e1={rec['e1_mHa']:.6f} e2={rec['e2_mHa']:.6f} "
            f"lam_eff={rec['lambda_eff']:.6f} gap={rec['E_gap']:.6f} peak_rss={rec['peak_rss_bytes']/(1024**2):.1f} MB",
            flush=True,
        )
    (WS_ROOT / "official_raw_replays.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
