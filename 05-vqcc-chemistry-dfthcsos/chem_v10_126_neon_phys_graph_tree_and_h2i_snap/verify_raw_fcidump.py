# SPDX-License-Identifier: Apache-2.0
"""Honest independent raw-FCIDUMP verification via unmodified evaluate_dfthc_angle_words.

Enforces CPU-only, 1-thread BLAS/OMP, hard RSS cap <= 255 MB (via guard126),
and pins SHA-256 digests of the official FCIDUMP, fixed shifts, and evaluator.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RSS126", "250000000")

from guard126 import (
    N,
    ROOT,
    audit_mixed_ranks,
    dm,
    load_fixed_shifts,
    peak_rss_bytes,
    ref,
    save_json,
    sha256_file,
    validate_tree,
)
from dfthcsos import verify as official_verify
import numpy as np


def verify_files(paths: list[Path], out_json: Path) -> None:
    t0 = time.perf_counter()
    fcidump_path = ref.check_fcidump()
    pins = {
        "FCIDUMP": sha256_file(fcidump_path),
        "fixed_shifts": sha256_file(ref.PACKAGED_FIXED_SHIFTS),
        "dfthc_math": sha256_file(dm.__file__),
        "reference": sha256_file(ref.__file__),
        "verify": sha256_file(official_verify.__file__),
    }
    assert pins["FCIDUMP"] == "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
    assert pins["fixed_shifts"] == "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87"
    assert pins["dfthc_math"] == "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8"

    raw = ref.load_reference(fcidump_path)
    for arr in raw.values():
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False

    f_shifts, S, beta_1 = load_fixed_shifts()
    records = []
    for p in paths:
        p = Path(p).resolve()
        digest = sha256_file(p)
        z = ref.load_factorization(p)
        w = np.asarray(z["W"], dtype=np.float64)
        o = np.asarray(z["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
        with np.load(p, allow_pickle=False) as arc:
            q = np.array(arc["angle_words"], dtype=np.uint8)
            edges = validate_tree(arc["tree_edges"])
            brot = int(arc["brot"])
        assert brot == 7 and q.shape == (N + w.shape[0] * w.shape[1], N - 1)
        u_dec = dm.reconstruct_u_vectors(q[N:].astype(np.float64) / 64.0, edges).reshape(w.shape[0], w.shape[1], N)
        u_dec /= np.linalg.norm(u_dec, axis=-1, keepdims=True)
        u_diff = float(np.max(np.abs(z["U"] - u_dec)))
        assert u_diff < 1e-12, f"U mismatch {u_diff}"

        metrics = dm.evaluate_dfthc_angle_words(
            q, w, o, S, beta_1, raw, brot=brot, tree_edges=edges, energy_upper=ref.UPPER_ENERGY
        )
        passed = bool(official_verify.passes_accuracy(metrics))
        ranks = audit_mixed_ranks(q)
        rec = dict(
            file=str(p),
            name=p.name,
            sha256=digest,
            shape=list(w.shape),
            max_U_diff=u_diff,
            e1_mHa=1000.0 * float(metrics["error_1"]),
            e2_mHa=1000.0 * float(metrics["error_2"]),
            Lambda=float(metrics["Lambda"]),
            E_SOS=float(metrics["E_SOS"]),
            E_gap=float(metrics["E_gap"]),
            lambda_eff=float(metrics["lambda_eff"]),
            gap_in_domain=bool(metrics["gap_in_domain"]),
            passes_accuracy=passed,
            ranks=ranks,
            peak_rss_bytes=peak_rss_bytes(),
        )
        records.append(rec)
        print(
            f"[RAW REPLAY] {p.name:38s} | PASS={str(passed):5s} | "
            f"e1={rec['e1_mHa']:8.4f} e2={rec['e2_mHa']:8.4f} mHa | "
            f"lam={rec['lambda_eff']:.6f} gap={rec['E_gap']:.7f} | "
            f"M16={ranks['sum_M16']:3d} M8={ranks['sum_M8']:3d} | rss={rec['peak_rss_bytes']/1e6:.1f}MB",
            flush=True,
        )
        gc.collect()

    save_json(
        out_json,
        dict(
            pins=pins,
            elapsed_s=round(time.perf_counter() - t0, 2),
            peak_rss_bytes=peak_rss_bytes(),
            checks=records,
        ),
    )


if __name__ == "__main__":
    assert len(sys.argv) >= 3, "Usage: verify_raw_fcidump.py <out.json> <file1.npz> [file2.npz ...]"
    out_p = Path(sys.argv[1])
    files = [Path(a) for a in sys.argv[2:]]
    verify_files(files, out_p)
