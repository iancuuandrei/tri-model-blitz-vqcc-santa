# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Clean-Room Packed Target & Context Builder (`prep_raw_159.py`).

Parses ONLY the unmodified packaged FeMoCo76o113e FCIDUMP (`dfthcsos.scoreinfra.reference`)
and fixed shifts (stopping before N^4 expansion so Peak RSS stays <= 160 MB <= 220 MB!)
and writes `repair_9_127_48/M_packed.npy` (2926x2926 float64, 68.5 MB) and
`repair_9_127_48/context_159.npz` for pure-CPU discrete repair.
"""
from __future__ import annotations

from inspect import getsource
import numpy as np

import guard159 as g

g.setup_apache_paths()
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

N = 76
I, J = np.tril_indices(N)
D = len(I)
SC = np.sqrt(1.0 + (I != J))
EXPECTED_FCIDUMP_SHA = "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"


def build_raw_cache() -> dict:
    out_dir = g.WORK_DIR / "repair_9_127_48"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "M_packed.npy"
    ctx_path = out_dir / "context_159.npz"
    meta_path = out_dir / "raw_cache_meta.json"

    p_fci = ref.check_fcidump()
    sha = g.sha256_file(p_fci)
    assert sha == EXPECTED_FCIDUMP_SHA == ref.FCIDUMP_SHA256

    if m_path.exists() and ctx_path.exists() and meta_path.exists():
        return dict(m_path=str(m_path), ctx_path=str(ctx_path), cached=True)

    # Exact unmodified reference parser up to h2_lower (before N^4 expansion, <= 150 MB RSS!)
    code = getsource(ref.load_reference).split("    tei = _h2_full_from_lower")[0]
    ns = vars(ref).copy()
    exec("from __future__ import annotations\n" + code + "    return oei, h2_lower, ecore, num_electrons\n", ns)
    oei, h2_lower, ecore, eta = ns["load_reference"](p_fci)
    assert int(eta) == 113 and oei.shape == (N, N) and h2_lower.shape == (D, D)

    ix = np.arange(N)
    h1_thc = oei.astype(np.float64).copy()
    for j_o in ix:
        hi = np.maximum(ix, j_o)
        ij = hi * (hi + 1) // 2 + np.minimum(ix, j_o)
        h1_thc -= 0.5 * h2_lower[np.ix_(ij, ij)].astype(np.float64)

    fixed = ref.load_fixed_shifts()
    S = np.asarray(dm.symmetric_from_lower(fixed["Hsym_lower"], N), dtype=np.float64)
    beta = float(fixed["H1_I"].item()) - 0.5 * float(np.trace(S))
    base = h1_thc - 0.5 * float(eta) * S + beta * np.eye(N)
    g0 = float(ref.UPPER_ENERGY) - (float(ecore) - float(eta) * beta)

    # Build packed isometric target M = sc_i sc_j * (h2_lower + 0.5*(I_i S_j + S_i I_j))
    M = np.empty((D, D), dtype=np.float64)
    eye_low = (I == J).astype(np.float64)
    s_low = S[I, J]
    for r0 in range(0, D, 128):
        sl = slice(r0, min(D, r0 + 128))
        blk = h2_lower[sl].astype(np.float64)
        blk += 0.5 * (eye_low[sl, None] * s_low[None, :] + s_low[sl, None] * eye_low[None, :])
        blk *= SC[sl, None] * SC[None, :]
        M[sl] = blk
    del h2_lower

    np.save(m_path, M)
    del M
    np.savez(
        ctx_path,
        h1_thc=h1_thc,
        base=base,
        S=S,
        beta=np.float64(beta),
        ecore=np.float64(ecore),
        eta=np.int64(eta),
        g0=np.float64(g0),
        H1_I=fixed["H1_I"],
        Hsym_lower=fixed["Hsym_lower"],
    )
    meta = dict(
        fcidump_sha256=sha,
        M_packed_sha256=g.sha256_file(m_path),
        context_sha256=g.sha256_file(ctx_path),
        ecore=float(ecore),
        eta=int(eta),
        beta=float(beta),
        g0=float(g0),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(meta_path, meta)
    print(f"[prep_raw_159] Built M_packed & context_159! peak_rss={meta['peak_rss_mb']} MB", flush=True)
    return meta


if __name__ == "__main__":
    build_raw_cache()
