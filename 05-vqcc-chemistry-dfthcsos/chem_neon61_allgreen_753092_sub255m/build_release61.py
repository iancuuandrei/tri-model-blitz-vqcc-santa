# SPDX-License-Identifier: Apache-2.0
"""Deterministic standalone clean-room release builder for Neon #61
(discussion/753092 Reachable-State Word-Controlled Involution Compiler, J=5, M=8, Q=405, width<=128).

Takes ONLY the read-only cold-FCIDUMP Target A `submission.npz` and deterministically produces:
  - `<out_dir>/submission.npz` (exact chemistry-preserving commuting-DAG + bipartite dead-bank + sign-gauge table)
  - `<out_dir>/angle_k_0.kmb .. angle_k_14.kmb` (15 certified Kickmix v2 loaders, 4,086 CCX/pass)
  - `<out_dir>/best.zip` (fixed-timestamp byte-deterministic archive of all 16 files)
  - `<out_dir>/manifest.json` (full metrics, SHA-256 digests, and 315/315 adversarial mutation receipts)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compiler61 import compile_batch_61
from dead_bipartite61 import reconstruct_prepared_table

# Compact pure-scalar parameters found by dead_bipartite61.py + polish_all15_61.py (ZERO saved matrices or circuits!)
TOPO = [
    0, 1, 2, 3, 6, 12, 25, 53, 26, 48, 55, 50, 70, 72, 13,
    9, 19, 38, 20, 39, 40, 67, 45, 66, 7, 30, 59, 62, 27, 54,
    74, 57, 5, 11, 24, 15, 31, 33, 64, 18, 37, 41, 4, 10, 21,
    52, 47, 14, 69, 29, 60, 28, 58, 61, 56, 42, 49, 22, 46, 43,
    73, 23, 44, 51, 71, 68, 8, 17, 16, 32, 35, 34, 36, 65, 63,
]
RHO_ORDER = [6, 9, 1, 2, 4, 3, 8, 7, 5, 10, 0]
MODES = [6, 5, 6, 1, 0, 2, 11, 3, 1, 0, 9, 7]
G_HIGH = [
    0x1740A26380E8848B5E6EE1519290214503CA1B236D6CADE,
    0x180258673CBA8E5AB55F598B0FE8C50AC4D910A2FAA0542,
    0x1DC2FB616AF805CB7E496D4F98BA72FF0770F70359C6C26,
    0x078129E9DF54888C4835E17D666FA74EC2566CB2076BF80,
    0x084344E3384B00A49BCF7F11DED43D47830A48530D18CC0,
]

# Per-batch deterministic scheduler parameters: (pair_seed, n_pref_lock, lock_slack, sched_seed)
BATCH_PARAMS = [
    (61, 15, 21, 61),   # k=0  -> 284 CCX
    (61, 14, 21, 61),   # k=1  -> 270 CCX
    (61, 14, 21, 161),  # k=2  -> 271 CCX
    (61, 14, 21, 61),   # k=3  -> 272 CCX
    (61, 13, 21, 61),   # k=4  -> 273 CCX
    (61, 16, 21, 61),   # k=5  -> 267 CCX
    (61, 13, 21, 161),  # k=6  -> 271 CCX
    (61, 12, 21, 61),   # k=7  -> 274 CCX
    (61, 13, 21, 61),   # k=8  -> 273 CCX
    (61, 14, 21, 161),  # k=9  -> 270 CCX
    (61, 13, 21, 61),   # k=10 -> 272 CCX
    (61, 13, 21, 61),   # k=11 -> 271 CCX
    (61, 14, 21, 61),   # k=12 -> 271 CCX
    (61, 13, 21, 161),  # k=13 -> 273 CCX
    (61, 14, 21, 161),  # k=14 -> 274 CCX
]

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> bytes:
    """Write an uncompressed .npz archive with fixed ZipInfo timestamps for 100% byte-identical rebuilds."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays.keys()):
            arr_buf = io.BytesIO()
            np.save(arr_buf, arrays[name], allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, arr_buf.getvalue())
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def write_deterministic_zip(zip_path: Path, files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, raw in files:
            zi = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)
    data = buf.getvalue()
    zip_path.write_bytes(data)
    return data


def build_release(orig_npz: Path, out_dir: Path, n_threads: int = 8) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build_release61] Reconstructing prepared table from {orig_npz} ...", flush=True)
    z_out, Z_fin = reconstruct_prepared_table(orig_npz, TOPO, RHO_ORDER, MODES, G_HIGH)
    sub_bytes = write_deterministic_npz(out_dir / "submission.npz", z_out)
    sub_sha = hashlib.sha256(sub_bytes).hexdigest()
    aw = np.asarray(z_out["angle_words"], dtype=np.int64)
    print(f"  [OK] submission.npz written ({len(sub_bytes):,} bytes, sha256={sub_sha[:16]}...)", flush=True)

    zip_entries: list[tuple[str, bytes]] = [("submission.npz", sub_bytes)]
    loaders = []
    total_ccx = 0
    total_hmr = 0
    total_gates = 0
    total_wc = 0
    total_mut_rej = 0
    total_mut_tot = 0
    max_nq = 0
    max_id = 0

    for k in range(15):
        p_seed, npl, ls, s_seed = BATCH_PARAMS[k]
        raw, st = compile_batch_61(
            aw, k, G_HIGH, Z_fin[k],
            d_target_list=[18], seed=p_seed, n_threads=n_threads,
            lock_slack=ls, n_pref_lock_override=npl, sched_seed=s_seed,
            verify=True,
        )
        fname = f"angle_k_{k}.kmb"
        (out_dir / fname).write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == st["sha256"]
        zip_entries.append((fname, raw))
        st["file"] = fname
        st["bytes"] = len(raw)
        st["pair_seed"] = p_seed
        st["n_pref_lock"] = npl
        st["lock_slack"] = ls
        st["sched_seed"] = s_seed
        loaders.append(st)

        total_ccx += st["ccx"]
        total_hmr += st["hmr"]
        total_gates += st["n_gates"]
        total_wc += st["word_controls"]
        total_mut_rej += st["mutations_rejected"]
        total_mut_tot += st["mutations_total"]
        max_nq = max(max_nq, st["nq"])
        max_id = max(max_id, st["max_id"])
        print(
            f"  [{k:2d}/14] {fname}: CCX={st['ccx']:3d} (hi={st['hi']:3d}, min={st['hi_min_exact']:3d}, ovh={st['hi_ovh']:+d}) "
            f"nq={st['nq']} hmr={st['hmr']:3d} wc={st['word_controls']:4d} mut={st['mutations_rejected']}/{st['mutations_total']} "
            f"sha={sha[:12]} ({st['elapsed_s']:.1f}s)",
            flush=True,
        )

    assert max_nq <= 128 and max_id < 699050 and total_mut_rej == total_mut_tot and total_mut_tot >= 300
    best_zip_bytes = write_deterministic_zip(out_dir / "best.zip", zip_entries)
    best_zip_sha = hashlib.sha256(best_zip_bytes).hexdigest()

    manifest = {
        "compiler": "Neon Chem 753092 Involution Compiler #61 (Clean-Room Apache-2.0)",
        "table": "FeMoCo76o113e (11, 127, 37) cold-FCIDUMP Target A (A=1473, brot=7, J=5, M=8, K=15)",
        "source_npz": str(orig_npz),
        "submission_npz_sha256": sub_sha,
        "best_zip_sha256": best_zip_sha,
        "best_zip_bytes": len(best_zip_bytes),
        "total_ccx": total_ccx,
        "total_hmr": total_hmr,
        "total_gates": total_gates,
        "total_word_controls": total_wc,
        "max_qubits": max_nq,
        "max_id": max_id,
        "total_z_pow": 0,
        "mutations_rejected": total_mut_rej,
        "mutations_total": total_mut_tot,
        "elapsed_s": round(time.time() - t0, 2),
        "loaders": loaders,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[BUILD COMPLETE] total_ccx={total_ccx}, max_nq={max_nq}, Z_POW=0, "
          f"mut={total_mut_rej}/{total_mut_tot}, best.zip sha256={best_zip_sha} ({time.time()-t0:.1f}s)")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
    )
    ap.add_argument("--out", type=Path, default=HERE / "release")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    build_release(args.input, args.out, args.threads)
