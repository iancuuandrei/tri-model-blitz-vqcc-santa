# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Build a trusted pair-space reference cache from the OFFICIAL FCIDUMP reader.

Uses only ``dfthcsos.scoreinfra.reference`` (checksum-verified FCIDUMP and
fixed shifts) so every later fast metric is anchored to the verifier's own
inputs.  Writes ``ref_cache.npz`` next to this file:

* ``H2_mat`` (2926, 2926): packed pair-space target
  ``G[(pq),(rs)] = s_pq s_rs * [(pq|rs) + (S_pq d_rs + d_pq S_rs)/2]``
  with ``s = 1`` on diagonal pairs and ``sqrt(2)`` off the diagonal, so that
  ``error_2 = || Xpk^T Xpk - H2_mat ||_F`` for ``Xpk[m] = s * X_m[rows, cols]``.
* ``h1_thc``, ``oei``, ``S`` (float32-rounded, as the verifier), ``beta_1``,
  ``ecore``, ``electrons``, ``rows``, ``cols``, ``scale_pair``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "data" / "official" / "verifiers"))

from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower  # noqa: E402
from dfthcsos.scoreinfra.reference import (  # noqa: E402
    ORBITALS,
    check_fcidump,
    load_fixed_shifts,
    load_reference,
)


def main() -> None:
    t0 = time.time()
    ref = load_reference(check_fcidump())
    print(f"parsed FCIDUMP in {time.time() - t0:.1f}s", flush=True)
    fixed = load_fixed_shifts()
    n = ORBITALS
    S = np.asarray(symmetric_from_lower(fixed["Hsym_lower"], n), dtype=np.float64)
    beta_1 = float(fixed["H1_I"]) - 0.5 * float(np.trace(S))
    tei = ref["tei"]
    rows, cols = np.tril_indices(n)
    scale = np.where(rows == cols, 1.0, np.sqrt(2.0))
    G = tei[rows, cols][:, rows, cols].astype(np.float64)
    eye = np.eye(n)
    G += 0.5 * (S[rows, cols][:, None] * eye[rows, cols][None, :]
                + eye[rows, cols][:, None] * S[rows, cols][None, :])
    G *= scale[:, None] * scale[None, :]
    G = 0.5 * (G + G.T)
    np.savez(
        HERE / "ref_cache.npz",
        H2_mat=G, h1_thc=ref["h1_thc"], oei=ref["oei"], S=S, beta_1=beta_1,
        ecore=float(ref["ecore"]), electrons=int(ref["electrons"]),
        rows=rows, cols=cols, scale_pair=scale,
        H1_I=fixed["H1_I"], Hsym_lower=fixed["Hsym_lower"],
    )
    # Also keep the full float32-rounded tei for exact official cross-checks.
    np.save(HERE / "runs" / "tei_official_f32.npy", tei.astype(np.float32))
    print(f"wrote ref_cache.npz in {time.time() - t0:.1f}s; ||G||_F = {np.linalg.norm(G):.6f}")


if __name__ == "__main__":
    main()
